// ===== Mixture-of-experts step over 4-bit experts =====
// Compiled after gemv_q4.metal, whose block helpers it uses.
//
// A route holds K chosen experts, best first, in 32-bit words:
//   [0, K)    expert ids
//   [K, 2K)   weights (float)
//   [2K, 3K)  slots the experts' matrices are read from
//   [3K]      number of chosen experts that have no slot
// An expert without a slot makes the output NaN. No other expert takes its place.

constant constexpr uint EXPERT_MAX_CHOSEN = 16u;
constant constexpr uint EXPERT_NO_SLOT = 0xffffffffu;

struct ExpertRouteParams {
    uint experts;
    uint chosen;
};

// Bit tests, so that they hold in a library compiled with fast math.
inline bool expert_is_nan(float v) { return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u; }
inline bool expert_is_inf(float v) { return (as_type<uint>(v) & 0x7fffffffu) == 0x7f800000u; }

// NaN ranks below every number, a larger score ranks higher, and equal scores or two NaNs go to
// the lower id.
inline bool expert_ranks_above(float a, uint ia, float b, uint ib)
{
    const bool na = expert_is_nan(a);
    const bool nb = expert_is_nan(b);
    if (na != nb) { return nb; }
    if (!na && a != b) { return a > b; }
    return ia < ib;
}

// Zero marks a consumed candidate. All NaNs tie below -infinity, and both zeros tie.
inline uint expert_score_key(float score)
{
    if (expert_is_nan(score)) { return 1u; }
    const uint bits = score == 0.0f ? 0u : as_type<uint>(score);
    return (bits >> 31) ? ~bits : bits ^ 0x80000000u;
}

inline void expert_rank(device const float* scores, threadgroup uint* ranked,
                        constant ExpertRouteParams& p, uint tid, uint tcount)
{
    if (p.experts == 256u && p.chosen == 8u) {
        // One SIMD group owns the row. Its lane order need not match threadgroup order.
        if (simd_min(tid) != 0u) { return; }
        tid = simd_prefix_exclusive_sum(1u);
        tcount = simd_sum(1u);
        if (tcount == 32u) {
            uint keys[8];
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                keys[j] = expert_score_key(scores[tid + 32u * j]);
            }
            for (uint r = 0; r < 8; ++r) {
                uint best = 0u, id = 256u;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    if (keys[j] > best) { best = keys[j]; id = tid + 32u * j; }
                }
                const uint top = simd_max(best);
                const uint winner = simd_min(best == top ? id : 256u);
                if (tid == 0u) { ranked[r] = winner; }
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    if (tid + 32u * j == winner) { keys[j] = 0u; }
                }
            }
            return;
        }
    }
    for (uint e = tid; e < p.experts; e += tcount) {
        const float score = scores[e];
        uint rank = 0u;
        for (uint other = 0u; other < p.experts; other++) {
            rank += uint(expert_ranks_above(scores[other], other, score, e));
        }
        if (rank < p.chosen) { ranked[rank] = e; }
    }
}

// Keeps the K experts with the best scores and weighs them by a softmax over these scores, which
// equals a softmax over all scores divided by the share of the chosen ones. Experts are ranked by
// score, because the rounding of a softmax can make two different scores equal.
// Dispatch: threadgroups=(vectors, 1, 1), threads=(256, 1, 1).
kernel void expert_route(
    device const float*          all_scores [[buffer(0)]],
    device const uint*           slots   [[buffer(1)]],
    device uint*                 all_routes [[buffer(2)]],
    constant ExpertRouteParams&  p       [[buffer(3)]],
    uint token   [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tcount  [[threads_per_threadgroup]])
{
    threadgroup uint ranked[EXPERT_MAX_CHOSEN];
    device const float* scores = all_scores + token * p.experts;
    device uint* route = all_routes + token * (3u * p.chosen + 1u);
    expert_rank(scores, ranked, p, tid, tcount);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) { return; }

    // The best score decides how non-finite scores weigh. If it is infinite, the experts equal to
    // it share the weight. If it is NaN, every score is NaN and all chosen experts weigh the same.
    const float best = scores[ranked[0]];
    float weights[EXPERT_MAX_CHOSEN];
    float total = 0.0f;
    for (uint k = 0u; k < p.chosen; k++) {
        const float score = scores[ranked[k]];
        float weight;
        if (expert_is_nan(best)) {
            weight = 1.0f;
        } else if (expert_is_nan(score)) {
            weight = 0.0f;
        } else if (expert_is_inf(best)) {
            weight = score == best ? 1.0f : 0.0f;
        } else {
            weight = expert_is_inf(score) ? 0.0f : exp(score - best);
        }
        weights[k] = weight;
        total += weight;
    }
    uint missing = 0u;
    for (uint k = 0u; k < p.chosen; k++) {
        const uint slot = slots[ranked[k]];
        missing += uint(slot == EXPERT_NO_SLOT);
        route[k] = ranked[k];
        route[p.chosen + k] = as_type<uint>(weights[k] / total);
        route[2u * p.chosen + k] = slot;
    }
    route[3u * p.chosen] = missing;
}

// The route of an expert that always runs: id and slot 0, weighted by the sigmoid of its score.
// Dispatch: one thread per token.
kernel void expert_gate(
    device const float*  score  [[buffer(0)]],
    device uint*         routes [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    device uint* route = routes + 4u * i;
    route[0] = 0u;
    route[1] = as_type<uint>(1.0f / (1.0f + exp(-score[i])));
    route[2] = 0u;
    route[3] = 0u;
}

struct ExpertParams {
    // Bytes between the matrices of two slots.
    ulong gate_stride;
    ulong up_stride;
    ulong down_stride;
    uint hidden;
    uint width;
    uint chosen;
    uint add;
};

inline void expert_first_row(device const float* x, device const uchar* gate,
                             device const uchar* up, device float* inner,
                             constant ExpertParams& p, threadgroup float2* partial,
                             uint slot, uint n, uint lane, uint simdgroup)
{
    const uint blocks = p.hidden / Q4_BLOCK_WEIGHTS;
    const ulong row = ulong(n) * (blocks * Q4_BLOCK_BYTES);
    device const uchar* gate_row = gate + slot * p.gate_stride + row;
    device const uchar* up_row = up + slot * p.up_stride + row;
    const uint part = lane % 4u;
    float2 sum = 0.0f;
    for (uint b = simdgroup * Q4_BLOCKS_PER_SIMDGROUP + lane / 4u; b < blocks; b += Q4_BLOCKS_PER_PASS) {
        const Q4Input input = q4_input(x + b * Q4_BLOCK_WEIGHTS + part * 8u);
        sum.x += q4_dot(gate_row + b * Q4_BLOCK_BYTES, part, input);
        sum.y += q4_dot(up_row + b * Q4_BLOCK_BYTES, part, input);
    }
    sum = simd_sum(sum);
    if (lane == 0u) { partial[simdgroup] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0u || simdgroup != 0u) { return; }
    sum = partial[0] + partial[1] + partial[2] + partial[3];
    inner[n] = sum.x / (1.0f + exp(-sum.x)) * sum.y;
}

inline float2 expert_down_pair(device const float* values, device const uchar* down,
                               constant ExpertParams& p, uint slot, uint row, uint lane)
{
    const uint blocks = p.width / Q4_BLOCK_WEIGHTS;
    const uint row_bytes = blocks * Q4_BLOCK_BYTES;
    const uint part = lane % 4u;
    device const uchar* first = down + slot * p.down_stride + ulong(row) * row_bytes;
    float2 product = 0.0f;
    for (uint b = lane / 4u; b < blocks; b += Q4_BLOCKS_PER_SIMDGROUP) {
        const Q4Input input = q4_input(values + b * Q4_BLOCK_WEIGHTS + part * 8u);
        device const uchar* block = first + b * Q4_BLOCK_BYTES;
        product.x += q4_dot(block, part, input);
        product.y += q4_dot(block + row_bytes, part, input);
    }
    return simd_sum(product);
}

// max(v, 0)^2, except that a NaN stays one.
template <typename T>
inline T expert_squared_relu(T v) { return select(v * v, T(0.0f), v < T(0.0f)); }

// Two rows of an expert without a gate, from the even row n on.
inline void expert_squared_pair(device const float* x, device const uchar* up, device float* inner,
                                constant ExpertParams& p, threadgroup float2* partial,
                                uint slot, uint n, uint lane, uint simdgroup)
{
    const uint blocks = p.hidden / Q4_BLOCK_WEIGHTS;
    const uint row_bytes = blocks * Q4_BLOCK_BYTES;
    const uint part = lane % 4u;
    device const uchar* first = up + slot * p.up_stride + ulong(n) * row_bytes;
    float2 sum = 0.0f;
    for (uint b = simdgroup * Q4_BLOCKS_PER_SIMDGROUP + lane / 4u; b < blocks; b += Q4_BLOCKS_PER_PASS) {
        const Q4Input input = q4_input(x + b * Q4_BLOCK_WEIGHTS + part * 8u);
        device const uchar* block = first + b * Q4_BLOCK_BYTES;
        sum.x += q4_dot(block, part, input);
        sum.y += q4_dot(block + row_bytes, part, input);
    }
    sum = simd_sum(sum);
    if (lane == 0u) { partial[simdgroup] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0u || simdgroup != 0u) { return; }
    sum = expert_squared_relu(partial[0] + partial[1] + partial[2] + partial[3]);
    inner[n] = sum.x;
    inner[n + 1u] = sum.y;
}

// inner[rank][n] = silu(gate[n] . x) * (up[n] . x), for every chosen expert.
// Dispatch: threadgroups=(width, chosen, 1), threads=(128, 1, 1).
kernel void expert_first_q4(
    device const float*     x      [[buffer(0)]],
    device const uchar*     gate   [[buffer(1)]],
    device const uchar*     up     [[buffer(2)]],
    device const uint*      route  [[buffer(3)]],
    device float*           inner  [[buffer(4)]],
    constant ExpertParams&  p      [[buffer(5)]],
    uint2 group    [[threadgroup_position_in_grid]],
    uint lane      [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 partial[Q4_SIMDGROUPS];
    const uint rank = group.y;
    const uint slot = route[2u * p.chosen + rank];
    if (slot == EXPERT_NO_SLOT) { return; }
    expert_first_row(x, gate, up, inner + ulong(rank) * p.width, p, partial,
                     slot, group.x, lane, simdgroup);
}

// out[n] = sum over the ranks of weight * (down[n] . inner[rank]), added to out if `add` is set.
// Two rows per threadgroup. A simdgroup computes the whole product of a rank, and one thread adds
// the products in rank order, starting from out: the result is the same, bit for bit, if the ranks
// are split over several dispatches.
// Dispatch: threadgroups=(hidden / 2, 1, 1), threads=(128, 1, 1).
kernel void expert_second_q4(
    device const float*     inner  [[buffer(0)]],
    device const uchar*     down   [[buffer(1)]],
    device const uint*      route  [[buffer(2)]],
    device float*           out    [[buffer(3)]],
    constant ExpertParams&  p      [[buffer(4)]],
    uint group     [[threadgroup_position_in_grid]],
    uint lane      [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 products[EXPERT_MAX_CHOSEN];
    const uint row = group * 2u;
    for (uint rank = simdgroup; rank < p.chosen; rank += Q4_SIMDGROUPS) {
        const uint slot = route[2u * p.chosen + rank];
        float2 product = NAN;
        if (slot != EXPERT_NO_SLOT) {
            device const float* values = inner + ulong(rank) * p.width;
            product = expert_down_pair(values, down, p, slot, row, lane);
        }
        if (lane == 0u) { products[rank] = product; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0u || simdgroup != 0u) { return; }
    float2 sum = p.add != 0u ? float2(out[row], out[row + 1u]) : float2(0.0f);
    for (uint rank = 0u; rank < p.chosen; rank++) {
        sum += as_type<float>(route[p.chosen + rank]) * products[rank];
    }
    out[row] = sum.x;
    out[row + 1u] = sum.y;
}
