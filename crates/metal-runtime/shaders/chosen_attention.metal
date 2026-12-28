#include <metal_stdlib>
using namespace metal;

// ===== Attention over chosen positions =====
// A position is one token of the history. Histories hold `float` or `half`, so the kernels that
// touch one exist in both forms, named *_f32 and *_f16.

#define CHOSEN_INSTANTIATE(NAME, FUNCTION, TYPE) \
    template [[host_name(NAME)]] kernel decltype(FUNCTION<TYPE>) FUNCTION<TYPE>;

struct HeadsParams {
    uint width;
    uint input_stride;  // values between two heads of the input
    uint rows;          // the input of a head is the mean of this many rows
    uint row_stride;    // values between two of those rows
    uint pairs;         // value i < pairs is rotated with value i + pairs
    float epsilon;
};

inline float heads_mean(device const float* x, uint i, constant HeadsParams& p)
{
    float sum = 0.0f;
    for (uint row = 0u; row < p.rows; row++) { sum += x[row * p.row_stride + i]; }
    return sum / float(p.rows);
}

// RMS norm of each head with the weight 1 + w, then the rotation.
template <typename T, typename Table>
inline void normalized_head(device const float* x, device const float* weight,
                            Table rotation, device T* output,
                            constant HeadsParams& p, uint lane, uint lanes)
{
    float squares = 0.0f;
    for (uint i = lane; i < p.width; i += lanes) {
        const float value = heads_mean(x, i, p);
        squares = fma(value, value, squares);
    }
    const float inverse = 1.0f / sqrt(simd_sum(squares) / float(p.width) + p.epsilon);
    for (uint i = lane; i < p.width; i += lanes) {
        float value = heads_mean(x, i, p) * inverse * (1.0f + weight[i]);
        if (i < 2u * p.pairs) {
            const bool first = i < p.pairs;
            const uint other = first ? i + p.pairs : i - p.pairs;
            const float partner = heads_mean(x, other, p) * inverse * (1.0f + weight[other]);
            const float2 turn = rotation[min(i, other)];
            value = value * turn.x + (first ? -partner : partner) * turn.y;
        }
        output[i] = T(value);
    }
}

// Dispatch: threadgroups=(heads, 1, 1), threads=(32, 1, 1).
template <typename T>
kernel void attention_heads(
    device const float*    input     [[buffer(0)]],
    device const float*    weight    [[buffer(1)]],
    constant float2*       rotation  [[buffer(2)]],  // (cos, sin) of each pair
    device T*              output    [[buffer(3)]],
    constant HeadsParams&  p         [[buffer(4)]],
    uint head  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]])
{
    normalized_head(input + head * p.input_stride, weight, rotation,
                    output + head * p.width, p, lane, lanes);
}
CHOSEN_INSTANTIATE("attention_heads_f32", attention_heads, float)
CHOSEN_INSTANTIATE("attention_heads_f16", attention_heads, half)

// The group uses the position of its first row, including when rows are averaged.
// Dispatch: threadgroups=(heads, groups, 1), threads=(32, 1, 1).
template <typename T>
kernel void attention_history(
    device const float*    input     [[buffer(0)]],
    device const float*    weight    [[buffer(1)]],
    device const float2*   rotation  [[buffer(2)]],
    device T*              output    [[buffer(3)]],
    constant HeadsParams&  p         [[buffer(4)]],
    uint2 at   [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]])
{
    const uint first = at.y * p.rows;
    normalized_head(input + first * p.row_stride + at.x * p.input_stride,
                    weight, rotation + first * p.pairs,
                    output + (at.y * grid.x + at.x) * p.width, p, lane, lanes);
}
CHOSEN_INSTANTIATE("attention_history_f32", attention_history, float)
CHOSEN_INSTANTIATE("attention_history_f16", attention_history, half)

// Each half of the rows has its own inline turns, below the setBytes limit.
// Dispatch: threadgroups=(heads, queries, 1), threads=(32, 1, 1).
kernel void attention_queries(
    device const float*    input     [[buffer(0)]],
    device const float*    weight    [[buffer(1)]],
    constant float2*       first     [[buffer(2)]],
    device float*          output    [[buffer(3)]],
    constant HeadsParams&  p         [[buffer(4)]],
    constant float2*       second    [[buffer(5)]],
    uint2 at   [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]])
{
    const uint split = (grid.y + 1u) / 2u;
    constant float2* turns = at.y < split ? first + at.y * p.pairs
                                         : second + (at.y - split) * p.pairs;
    normalized_head(input + at.y * p.row_stride + at.x * p.input_stride, weight, turns,
                    output + (at.y * grid.x + at.x) * p.width, p, lane, lanes);
}

// Dispatch: elementwise over `count` values.
template <typename T>
kernel void attention_store(
    device const float*  input   [[buffer(0)]],
    device T*            output  [[buffer(1)]],
    constant uint&       count   [[buffer(2)]],
    uint n [[thread_position_in_grid]])
{
    if (n < count) { output[n] = T(input[n]); }
}
CHOSEN_INSTANTIATE("attention_store_f32", attention_store, float)
CHOSEN_INSTANTIATE("attention_store_f16", attention_store, half)

struct IndexParams {
    uint keys;   // scores per row, including padding
    uint first;  // visible positions for the first query
    uint group;
    uint keep;
    uint heads;
    uint width;
    float scale;
};

// scores[n] = scale * sum over the query heads of max(0, query . key[n]). NaN counts as 0.
// Dispatch: elementwise over (keys, queries).
template <typename T>
kernel void index_scores(
    device const float4*   queries  [[buffer(0)]],
    device const T*        keys     [[buffer(1)]],
    device float*          scores   [[buffer(2)]],
    constant IndexParams&  p        [[buffer(3)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint n = at.x;
    const uint groups = (p.first + at.y) / p.group;
    if (groups <= p.keep || n >= groups) { return; }
    const uint quads = p.width / 4u;
    device const T* key = keys + ulong(n) * quads;
    device const float4* query = queries + ulong(at.y) * p.heads * quads;
    float total = 0.0f;
    for (uint head = 0u; head < p.heads; head++) {
        float sum = 0.0f;
        for (uint i = 0u; i < quads; i++) { sum += dot(query[head * quads + i], float4(key[i])); }
        total += sum > 0.0f ? sum : 0.0f;
    }
    scores[ulong(at.y) * p.keys + n] = total * p.scale;
}
CHOSEN_INSTANTIATE("index_scores_f32", index_scores, float4)
CHOSEN_INSTANTIATE("index_scores_f16", index_scores, half4)

constant constexpr uint CHOOSE_THREADS = 256u;
constant constexpr uint CHOOSE_SIMDGROUPS = 8u;
constant constexpr uint NO_POSITION = 0xffffffffu;

// A larger score has a larger key, equal scores have the same key and NaN has the smallest.
inline uint score_key(float score)
{
    const uint bits = as_type<uint>(score);
    if ((bits & 0x7fffffffu) > 0x7f800000u) { return 0u; }
    if ((bits << 1) == 0u) { return 0x80000000u; }
    return (bits >> 31) != 0u ? ~bits : bits | 0x80000000u;
}

struct ChooseParams {
    uint first;   // visible positions for the first query
    uint keep;    // most groups to keep
    uint group;   // positions in a group
    uint last;    // last query, whose list survives the batch
};

// Lists the positions of the best `keep` groups in ascending order, then the tail, then
// NO_POSITION up to keep * group + group - 1 entries. Equal scores go to the lower group.
// Dispatch: threadgroups=(queries, 1, 1), threads=(256, 1, 1).
kernel void choose_positions(
    device const float*     all_scores [[buffer(0)]],
    device uint*            final_list [[buffer(1)]],
    constant ChooseParams&  p          [[buffer(2)]],
    device uint*            earlier    [[buffer(3)]],
    uint row       [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint lane      [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint reached[32][CHOOSE_SIMDGROUPS];
    threadgroup uint2 found[CHOOSE_THREADS];
    const uint length = p.keep * p.group + p.group - 1u;
    device uint* positions = row == p.last ? final_list : earlier + row * length;
    const uint stored = p.first + row;
    const uint groups = stored / p.group;
    if (groups <= p.keep) {
        for (uint i = tid; i < length; i += CHOOSE_THREADS) {
            positions[i] = i < stored ? i : NO_POSITION;
        }
        return;
    }

    const uint tail = stored % p.group;
    const uint stride = (p.first + p.last) / p.group;
    device const float* scores = all_scores + ulong(row) * stride;
    const uint share = (groups + CHOOSE_THREADS - 1u) / CHOOSE_THREADS;
    const uint begin = min(tid * share, groups);
    const uint end = min(begin + share, groups);

    // The key of the last group that is kept: the largest key that `keep` groups reach.
    uint threshold = 0u;
    for (uint round = 0u; round < 32u; round++) {
        const uint candidate = threshold | (0x80000000u >> round);
        uint count = 0u;
        for (uint n = begin; n < end; n++) { count += uint(score_key(scores[n]) >= candidate); }
        count = simd_sum(count);
        if (lane == 0u) { reached[round][simdgroup] = count; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        count = 0u;
        for (uint s = 0u; s < CHOOSE_SIMDGROUPS; s++) { count += reached[round][s]; }
        if (count >= p.keep) { threshold = candidate; }
    }

    // Groups above the threshold are all kept, groups at the threshold as far as there is room.
    uint2 mine = 0u;
    for (uint n = begin; n < end; n++) {
        const uint key = score_key(scores[n]);
        mine += uint2(key > threshold, key == threshold);
    }
    found[tid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint above = 0u;
    uint2 before = 0u;
    for (uint t = 0u; t < CHOOSE_THREADS; t++) {
        above += found[t].x;
        if (t < tid) { before += found[t]; }
    }
    const uint room = p.keep - above;
    uint equal = before.y;
    uint rank = before.x + min(equal, room);
    for (uint n = begin; n < end; n++) {
        const uint key = score_key(scores[n]);
        if (key < threshold) { continue; }
        if (key == threshold && equal++ >= room) { continue; }
        for (uint i = 0u; i < p.group; i++) { positions[rank * p.group + i] = n * p.group + i; }
        rank++;
    }

    const uint listed = p.keep * p.group;
    for (uint i = listed + tid; i < length; i += CHOOSE_THREADS) {
        positions[i] = i - listed < tail ? groups * p.group + i - listed : NO_POSITION;
    }
}

constant constexpr uint CHOSEN_BLOCK = 32u;
constant constexpr uint CHOSEN_HEADS = 8u;

struct ChosenParams {
    uint length;           // space for one list
    uint blocks;           // space per task chunk, in blocks
    uint first;            // visible positions for the first query
    uint last;             // last query
    uint group;            // positions in one complete group
    uint key_heads;
    uint heads_per_key;    // query heads that share a key head
    uint chunks;           // tasks that share those
    uint width;
    float scale;
};

// A single call can also read a list chosen for a different history length.
inline uint chosen_length(constant ChosenParams& p, uint row)
{
    const uint stored = p.first + row;
    const uint limit = p.last == 0u ? p.length : p.length + 1u - p.group + stored % p.group;
    return clamp(stored, 1u, limit);
}

// The part of a task holds groups of four values: the sums of each head, then the best scores of
// the heads, then their total weights.
constant constexpr uint CHOSEN_SCORES = CHOSEN_HEADS / 4u;
inline uint chosen_best_at(constant ChosenParams& p) { return CHOSEN_HEADS * (p.width / 4u); }
inline uint chosen_total_at(constant ChosenParams& p) { return chosen_best_at(p) + CHOSEN_SCORES; }
inline uint chosen_stride(constant ChosenParams& p) { return chosen_total_at(p) + CHOSEN_SCORES; }

// The first step of softmax(scale * query . keys) * values over the listed positions. A task takes
// CHOSEN_BLOCK entries of the list, one for each lane, and up to CHOSEN_HEADS query heads that share
// a key head, so it reads a key once for all of them. It weighs an entry relative to the best score
// of its own block. Entries that are not positions of the history weigh nothing.
// Dispatch: threadgroups=(key_heads * chunks * blocks, queries, 1), threads=(32, 1, 1).
template <typename T>
kernel void chosen_parts(
    device const float4*    queries    [[buffer(0)]],
    device const T*         keys       [[buffer(1)]],  // [stored, key_heads, width]
    device const T*         values     [[buffer(2)]],
    device const uint*      positions  [[buffer(3)]],
    device float4*          parts      [[buffer(4)]],
    constant ChosenParams&  p          [[buffer(5)]],
    device const uint*      earlier    [[buffer(6)]],
    uint2 at  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 weights[CHOSEN_BLOCK][2];
    const uint task = at.x;
    const uint stored = p.first + at.y;
    const uint length = chosen_length(p, at.y);
    const uint begin = task % p.blocks * CHOSEN_BLOCK;
    if (begin >= length) { return; }
    const uint count = min(CHOSEN_BLOCK, length - begin);
    const uint chunk = task / p.blocks % p.chunks;
    const uint key_head = task / p.blocks / p.chunks;
    const uint first_head = key_head * p.heads_per_key + chunk * CHOSEN_HEADS;
    const uint heads = min(CHOSEN_HEADS, p.heads_per_key - chunk * CHOSEN_HEADS);
    // A lane takes up to two groups of four values of a head.
    const uint quads = p.width / 4u;
    const bool has[2] = {lane < quads, lane + 32u < quads};
    const ulong stride = ulong(p.key_heads) * quads;
    const ulong first = ulong(key_head) * quads + lane;
    device const uint* listed = (at.y == p.last ? positions : earlier + at.y * p.length) + begin;
    const uint row_head = at.y * p.key_heads * p.heads_per_key;

    float4 query[CHOSEN_HEADS][2];
    for (uint h = 0u; h < CHOSEN_HEADS; h++) {
        for (uint i = 0u; i < 2u; i++) {
            const uint quad = lane + 32u * i;
            query[h][i] = h < heads && has[i]
                ? queries[(row_head + first_head + h) * quads + quad] * p.scale : float4(0.0f);
        }
    }

    // Four entries at a time. Every lane has every score, four of them store the scores.
    float4 best[2] = {float4(-INFINITY), float4(-INFINITY)};
    for (uint n = 0u; n < count; n += 4u) {
        bool here[4];
        float4x4 key[2];
        for (uint j = 0u; j < 4u; j++) {
            const uint position = n + j < count ? listed[n + j] : NO_POSITION;
            here[j] = position < stored;
            for (uint i = 0u; i < 2u; i++) {
                key[i][j] = here[j] && has[i]
                    ? float4(keys[position * stride + first + 32u * i]) : float4(0.0f);
            }
        }
        key[0] = transpose(key[0]);
        key[1] = transpose(key[1]);
        float4 score[CHOSEN_HEADS];
        for (uint h = 0u; h < CHOSEN_HEADS; h++) {
            float4 sum = query[h][0][0] * key[0][0];
            for (uint c = 1u; c < 4u; c++) { sum = fma(float4(query[h][0][c]), key[0][c], sum); }
            for (uint c = 0u; c < 4u; c++) { sum = fma(float4(query[h][1][c]), key[1][c], sum); }
            score[h] = simd_sum(sum);
        }
        for (uint j = 0u; j < 4u; j++) {
            float4 low = float4(score[0][j], score[1][j], score[2][j], score[3][j]);
            float4 high = float4(score[4][j], score[5][j], score[6][j], score[7][j]);
            if (!here[j]) { low = high = float4(-INFINITY); }
            best[0] = max(best[0], low);
            best[1] = max(best[1], high);
            if (lane == j) { weights[n + j][0] = low; weights[n + j][1] = high; }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float4 total[2] = {float4(0.0f), float4(0.0f)};
    if (lane < count) {
        for (uint i = 0u; i < 2u; i++) {
            // If nothing in the block has a score, all of its weights are 0.
            const float4 base = select(best[i], float4(0.0f), best[i] == -INFINITY);
            total[i] = exp(weights[lane][i] - base);
            weights[lane][i] = total[i];
        }
    }
    total[0] = simd_sum(total[0]);
    total[1] = simd_sum(total[1]);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float4 sum[CHOSEN_HEADS][2];
    for (uint h = 0u; h < CHOSEN_HEADS; h++) { sum[h][0] = sum[h][1] = float4(0.0f); }
    for (uint n = 0u; n < count; n += 4u) {
        float4 value[4][2];
        float4 weight[4][2];
        for (uint j = 0u; j < 4u; j++) {
            const uint position = n + j < count ? listed[n + j] : NO_POSITION;
            const bool here = position < stored;
            for (uint i = 0u; i < 2u; i++) {
                value[j][i] = here && has[i]
                    ? float4(values[position * stride + first + 32u * i]) : float4(0.0f);
                weight[j][i] = here ? weights[n + j][i] : float4(0.0f);
            }
        }
        for (uint h = 0u; h < CHOSEN_HEADS; h++) {
            for (uint i = 0u; i < 2u; i++) {
                for (uint j = 0u; j < 4u; j++) {
                    sum[h][i] = fma(float4(weight[j][h / 4u][h % 4u]), value[j][i], sum[h][i]);
                }
            }
        }
    }

    const ulong index = ulong(at.y) * p.key_heads * p.chunks * p.blocks + task;
    device float4* part = parts + index * chosen_stride(p);
    for (uint h = 0u; h < heads; h++) {
        for (uint i = 0u; i < 2u; i++) {
            if (has[i]) { part[h * quads + lane + 32u * i] = sum[h][i]; }
        }
    }
    if (lane < CHOSEN_SCORES) {
        part[chosen_best_at(p) + lane] = best[lane];
        part[chosen_total_at(p) + lane] = total[lane];
    }
}
CHOSEN_INSTANTIATE("chosen_parts_f32", chosen_parts, float4)
CHOSEN_INSTANTIATE("chosen_parts_f16", chosen_parts, half4)

// The second step: joins the parts of each query head. A head with nothing left, or with a score
// that is NaN or +infinity, is zero.
// Dispatch: threadgroups=(heads, queries, 1), threads=(32, 1, 1).
kernel void chosen_join(
    device const float4*    parts   [[buffer(0)]],
    device float4*          output  [[buffer(1)]],
    constant ChosenParams&  p       [[buffer(2)]],
    uint2 at  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint quads = p.width / 4u;
    const uint stride = chosen_stride(p);
    const uint head = at.x;
    const uint blocks = (chosen_length(p, at.y) + CHOSEN_BLOCK - 1u) / CHOSEN_BLOCK;
    const uint place = head % p.heads_per_key;
    const uint chunk = head / p.heads_per_key * p.chunks + place / CHOSEN_HEADS;
    const uint h = place % CHOSEN_HEADS;
    const uint best_at = chosen_best_at(p) + h / 4u;
    const uint total_at = chosen_total_at(p) + h / 4u;
    const ulong index = ulong(at.y) * p.key_heads * p.chunks + chunk;
    device const float4* first = parts + index * p.blocks * stride;

    float best = -INFINITY;
    for (uint s = lane; s < blocks; s += 32u) {
        best = max(best, first[s * stride + best_at][h % 4u]);
    }
    best = simd_max(best);

    float total = 0.0f;
    float4 sum[2] = {float4(0.0f), float4(0.0f)};
    for (uint s = 0u; s < blocks; s += 4u) {
        float4 high = float4(-INFINITY);
        float4 weight = 0.0f;
        float4 part[4][2];
        for (uint j = 0u; j < 4u; j++) {
            const bool here = s + j < blocks;
            device const float4* from = first + (s + j) * stride;
            if (here) {
                high[j] = from[best_at][h % 4u];
                weight[j] = from[total_at][h % 4u];
            }
            for (uint i = 0u; i < 2u; i++) {
                const uint quad = lane + 32u * i;
                part[j][i] = here && quad < quads ? from[h * quads + quad] : float4(0.0f);
            }
        }
        const float4 factor = exp(high - best);
        for (uint j = 0u; j < 4u; j++) {
            total = fma(factor[j], weight[j], total);
            for (uint i = 0u; i < 2u; i++) { sum[i] = fma(float4(factor[j]), part[j][i], sum[i]); }
        }
    }
    // The best finite score weighs 1. A total that is not positive is NaN.
    const bool valid = total > 0.0f;
    for (uint i = 0u; i < 2u; i++) {
        const uint quad = lane + 32u * i;
        if (quad < quads) { output[(at.y * p.key_heads * p.heads_per_key + head) * quads + quad] = valid ? sum[i] / total : float4(0.0f); }
    }
}
