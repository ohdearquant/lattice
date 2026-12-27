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
    device const float* x = input + head * p.input_stride;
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
        output[head * p.width + i] = T(value);
    }
}
CHOSEN_INSTANTIATE("attention_heads_f32", attention_heads, float)
CHOSEN_INSTANTIATE("attention_heads_f16", attention_heads, half)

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
    uint keys;
    uint heads;
    uint width;
    float scale;
};

// scores[n] = scale * sum over the query heads of max(0, query . key[n]). NaN counts as 0.
// Dispatch: elementwise over the keys.
template <typename T>
kernel void index_scores(
    device const float4*   queries  [[buffer(0)]],
    device const T*        keys     [[buffer(1)]],
    device float*          scores   [[buffer(2)]],
    constant IndexParams&  p        [[buffer(3)]],
    uint n [[thread_position_in_grid]])
{
    if (n >= p.keys) { return; }
    const uint quads = p.width / 4u;
    device const T* key = keys + ulong(n) * quads;
    float total = 0.0f;
    for (uint head = 0u; head < p.heads; head++) {
        float sum = 0.0f;
        for (uint i = 0u; i < quads; i++) { sum += dot(queries[head * quads + i], float4(key[i])); }
        total += sum > 0.0f ? sum : 0.0f;
    }
    scores[n] = total * p.scale;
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
    uint groups;  // groups with a score
    uint keep;    // most groups to keep
    uint group;   // positions in a group
    uint tail;    // positions after the last group, all kept
};

// Lists the positions of the best `keep` groups in ascending order, then the tail, then
// NO_POSITION up to keep * group + group - 1 entries. Equal scores go to the lower group.
// Dispatch: threadgroups=(1, 1, 1), threads=(256, 1, 1).
kernel void choose_positions(
    device const float*     scores     [[buffer(0)]],
    device uint*            positions  [[buffer(1)]],
    constant ChooseParams&  p          [[buffer(2)]],
    uint tid       [[thread_index_in_threadgroup]],
    uint lane      [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint reached[32][CHOOSE_SIMDGROUPS];
    threadgroup uint2 found[CHOOSE_THREADS];
    const uint length = p.keep * p.group + p.group - 1u;
    if (p.groups <= p.keep) {
        const uint stored = p.groups * p.group + p.tail;
        for (uint i = tid; i < length; i += CHOOSE_THREADS) {
            positions[i] = i < stored ? i : NO_POSITION;
        }
        return;
    }

    const uint share = (p.groups + CHOOSE_THREADS - 1u) / CHOOSE_THREADS;
    const uint begin = min(tid * share, p.groups);
    const uint end = min(begin + share, p.groups);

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
        positions[i] = i - listed < p.tail ? p.groups * p.group + i - listed : NO_POSITION;
    }
}

constant constexpr uint CHOSEN_MAX_POSITIONS = 2056u;
constant constexpr uint CHOSEN_MAX_QUADS = 64u;
constant constexpr uint CHOSEN_SIMDGROUPS = 8u;

struct ChosenParams {
    uint length;           // entries of the list
    uint stored;           // positions in the history
    uint key_heads;
    uint heads_per_key;    // query heads that share a key head
    uint width;
    float scale;
};

// out[head] = softmax(scale * query[head] . keys) * values over the listed positions. Entries that
// are not positions of the history are skipped. A head with nothing left, or with a score that is
// NaN or +infinity, is zero. One query head per threadgroup.
// Dispatch: threadgroups=(heads, 1, 1), threads=(256, 1, 1).
template <typename T>
kernel void chosen_attention(
    device const float4*    queries    [[buffer(0)]],
    device const T*         keys       [[buffer(1)]],  // [stored, key_heads, width]
    device const T*         values     [[buffer(2)]],
    device const uint*      positions  [[buffer(3)]],
    device float4*          output     [[buffer(4)]],
    constant ChosenParams&  p          [[buffer(5)]],
    uint head      [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint tcount    [[threads_per_threadgroup]],
    uint lane      [[thread_index_in_simdgroup]],
    uint lanes     [[threads_per_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup float weights[CHOSEN_MAX_POSITIONS];
    threadgroup float reduced[CHOSEN_SIMDGROUPS];
    threadgroup float4 partial[CHOSEN_SIMDGROUPS][CHOSEN_MAX_QUADS];
    const uint quads = p.width / 4u;
    const ulong stride = ulong(p.key_heads) * quads;
    const ulong first = head / p.heads_per_key * quads;
    device const float4* query = queries + head * quads;

    float best = -INFINITY;
    for (uint n = tid; n < p.length; n += tcount) {
        float score = -INFINITY;
        if (positions[n] < p.stored) {
            device const T* key = keys + positions[n] * stride + first;
            score = 0.0f;
            for (uint i = 0u; i < quads; i++) { score += dot(query[i], float4(key[i])); }
            score *= p.scale;
        }
        weights[n] = score;
        best = max(best, score);
    }
    best = simd_max(best);
    if (lane == 0u) { reduced[simdgroup] = best; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < CHOSEN_SIMDGROUPS; s++) { best = max(best, reduced[s]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    for (uint n = tid; n < p.length; n += tcount) {
        weights[n] = exp(weights[n] - best);
        total += weights[n];
    }
    total = simd_sum(total);
    if (lane == 0u) { reduced[simdgroup] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each simdgroup sums its share of the positions, each lane every 32nd group of four values.
    for (uint quad = lane; quad < quads; quad += lanes) {
        float4 sum = 0.0f;
        for (uint n = simdgroup; n < p.length; n += CHOSEN_SIMDGROUPS) {
            if (positions[n] >= p.stored) { continue; }
            sum += weights[n] * float4(values[positions[n] * stride + first + quad]);
        }
        partial[simdgroup][quad] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup != 0u) { return; }
    total = 0.0f;
    for (uint s = 0u; s < CHOSEN_SIMDGROUPS; s++) { total += reduced[s]; }
    // The best finite score weighs 1. A total that is not positive is NaN.
    const bool valid = total > 0.0f;
    for (uint quad = lane; quad < quads; quad += lanes) {
        float4 sum = 0.0f;
        for (uint s = 0u; s < CHOSEN_SIMDGROUPS; s++) { sum += partial[s][quad]; }
        output[head * quads + quad] = valid ? sum / total : float4(0.0f);
    }
}
CHOSEN_INSTANTIATE("chosen_attention_f32", chosen_attention, float4)
CHOSEN_INSTANTIATE("chosen_attention_f16", chosen_attention, half4)
