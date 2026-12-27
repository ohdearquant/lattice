#include <metal_stdlib>
using namespace metal;

// ===== Attention over a run of positions =====
// A query reads the latest positions of a history, its own position last. The history is a ring:
// position p is in place p % capacity. It holds `float` or `half`, so the first kernel exists in both
// forms, named *_f32 and *_f16.

#define RUN_INSTANTIATE(NAME, FUNCTION, TYPE) \
    template [[host_name(NAME)]] kernel decltype(FUNCTION<TYPE>) FUNCTION<TYPE>;

constant constexpr uint RUN_BLOCK = 32u;  // positions read together, one for each lane
constant constexpr uint RUN_MOST_HEADS = 8u;

// The host sets these when it builds a pipeline. No other source in the library may use the numbers.
constant uint RUN_HEADS [[function_constant(64)]];   // query heads of a task, 4 or 8
constant uint RUN_GROUPS [[function_constant(65)]];  // groups of 4 values of a head for a lane, 1 or 2
constant bool RUN_BIAS [[function_constant(66)]];
constant bool RUN_SINK [[function_constant(67)]];

struct RunParams {
    uint length;         // positions that are read
    uint span;           // how many of them a task takes, whole blocks
    uint tasks;          // tasks that share them
    uint start;          // place of the first
    uint capacity;       // places of the ring
    uint key_heads;
    uint heads_per_key;  // query heads that share a key head
    uint chunks;         // tasks that share those
    uint width;
    uint extent;         // distances that have a bias
    float scale;
};

// The part of a task holds groups of four values: the sums of each head, then the best scores of
// the heads, then their total weights.
inline uint run_best_at(constant RunParams& p) { return RUN_HEADS * (p.width / 4u); }
inline uint run_total_at(constant RunParams& p) { return run_best_at(p) + RUN_HEADS / 4u; }
inline uint run_stride(constant RunParams& p) { return run_total_at(p) + RUN_HEADS / 4u; }

// The place of entry n of the run.
inline uint run_place(uint n, constant RunParams& p)
{
    const uint place = p.start + n;
    return place < p.capacity ? place : place - p.capacity;
}

// The first step of softmax(scale * query . keys + bias) * values over the run. A task takes one or
// more blocks and up to RUN_HEADS query heads that share a key head, so it reads a key once for all
// of them. It weighs a position relative to the best score so far.
// Dispatch: threadgroups=(key_heads * chunks * tasks, 1, 1), threads=(32, 1, 1).
template <typename T>
kernel void run_parts(
    device const float4*  queries  [[buffer(0)]],
    device const T*       keys     [[buffer(1)]],  // [capacity, key_heads, width]
    device const T*       values   [[buffer(2)]],
    device float4*        parts    [[buffer(3)]],
    constant RunParams&   p        [[buffer(4)]],
    device const float*   bias     [[buffer(5), function_constant(RUN_BIAS)]],  // [heads, extent]
    uint task [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 weights[RUN_BLOCK][2];
    const uint begin = task % p.tasks * p.span;
    const uint end = min(begin + p.span, p.length);
    const uint chunk = task / p.tasks % p.chunks;
    const uint key_head = task / p.tasks / p.chunks;
    const uint first_head = key_head * p.heads_per_key + chunk * RUN_HEADS;
    const uint heads = min(RUN_HEADS, p.heads_per_key - chunk * RUN_HEADS);
    const uint quads = p.width / 4u;
    const bool has[2] = {lane < quads, lane + 32u < quads};
    const ulong stride = ulong(p.key_heads) * quads;
    const ulong first = ulong(key_head) * quads + lane;

    float4 query[RUN_MOST_HEADS][2];
    float4 sum[RUN_MOST_HEADS][2];
    for (uint h = 0u; h < RUN_HEADS; h++) {
        for (uint i = 0u; i < RUN_GROUPS; i++) {
            query[h][i] = h < heads && has[i]
                ? queries[(first_head + h) * quads + lane + 32u * i] * p.scale : float4(0.0f);
            sum[h][i] = float4(0.0f);
        }
    }
    float4 best[2] = {float4(-INFINITY), float4(-INFINITY)};
    float4 total[2] = {float4(0.0f), float4(0.0f)};

    for (uint block = begin; block < end; block += RUN_BLOCK) {
        const uint count = min(RUN_BLOCK, end - block);

        // Four positions at a time. A lane keeps the scores of one position.
        float4 own[2] = {float4(-INFINITY), float4(-INFINITY)};
        for (uint n = 0u; n < count; n += 4u) {
            float4x4 key[2];
            for (uint j = 0u; j < 4u; j++) {
                const bool here = n + j < count;
                const ulong at = run_place(block + n + j, p) * stride + first;
                for (uint i = 0u; i < RUN_GROUPS; i++) {
                    key[i][j] = here && has[i] ? float4(keys[at + 32u * i]) : float4(0.0f);
                }
            }
            for (uint i = 0u; i < RUN_GROUPS; i++) { key[i] = transpose(key[i]); }
            const bool mine = lane < count && lane / 4u == n / 4u;
            for (uint h = 0u; h < RUN_HEADS; h++) {
                float4 score = float4(0.0f);
                for (uint i = 0u; i < RUN_GROUPS; i++) {
                    for (uint c = 0u; c < 4u; c++) {
                        score = fma(float4(query[h][i][c]), key[i][c], score);
                    }
                }
                score = simd_sum(score);
                if (mine) { own[h / 4u][h % 4u] = score[lane % 4u]; }
            }
        }
        if (RUN_BIAS) {
            // Past the end of the run it wraps to a number above every extent.
            const uint distance = p.length - 1u - (block + lane);
            if (distance < p.extent) {
                for (uint h = 0u; h < heads; h++) {
                    own[h / 4u][h % 4u] += bias[ulong(first_head + h) * p.extent + distance];
                }
            }
        }

        float4 keep[2];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < RUN_HEADS / 4u; i++) {
            const float4 high = max(best[i], simd_max(own[i]));
            // As long as nothing has a score, all weights are 0.
            const float4 base = select(high, float4(0.0f), high == -INFINITY);
            const float4 weight = exp(own[i] - base);
            keep[i] = exp(best[i] - base);
            total[i] = fma(total[i], keep[i], simd_sum(weight));
            weights[lane][i] = weight;
            best[i] = high;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 0u; h < RUN_HEADS; h++) {
            for (uint i = 0u; i < RUN_GROUPS; i++) { sum[h][i] *= keep[h / 4u][h % 4u]; }
        }

        for (uint n = 0u; n < count; n += 4u) {
            float4 value[4][2];
            float4 weight[4][2];
            for (uint j = 0u; j < 4u; j++) {
                const bool here = n + j < count;
                const ulong at = run_place(block + n + j, p) * stride + first;
                for (uint i = 0u; i < RUN_GROUPS; i++) {
                    value[j][i] = here && has[i] ? float4(values[at + 32u * i]) : float4(0.0f);
                }
                for (uint i = 0u; i < RUN_HEADS / 4u; i++) { weight[j][i] = weights[n + j][i]; }
            }
            for (uint h = 0u; h < RUN_HEADS; h++) {
                for (uint i = 0u; i < RUN_GROUPS; i++) {
                    for (uint j = 0u; j < 4u; j++) {
                        sum[h][i] = fma(float4(weight[j][h / 4u][h % 4u]), value[j][i], sum[h][i]);
                    }
                }
            }
        }
    }

    device float4* part = parts + ulong(task) * run_stride(p);
    for (uint h = 0u; h < heads; h++) {
        for (uint i = 0u; i < RUN_GROUPS; i++) {
            if (has[i]) { part[h * quads + lane + 32u * i] = sum[h][i]; }
        }
    }
    if (lane < RUN_HEADS / 4u) {
        part[run_best_at(p) + lane] = best[lane];
        part[run_total_at(p) + lane] = total[lane];
    }
}
RUN_INSTANTIATE("run_parts_f32", run_parts, float4)
RUN_INSTANTIATE("run_parts_f16", run_parts, half4)

// The second step: joins the parts of each query head and its sink, a score without a value. A head
// with nothing left, or with a score that is NaN or +infinity, is zero.
// Dispatch: threadgroups=(heads, 1, 1), threads=(32, 1, 1).
kernel void run_join(
    device const float4*  parts   [[buffer(0)]],
    device float4*        output  [[buffer(1)]],
    constant RunParams&   p       [[buffer(2)]],
    device const float*   sink    [[buffer(3), function_constant(RUN_SINK)]],  // [heads]
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint quads = p.width / 4u;
    const bool has[2] = {lane < quads, lane + 32u < quads};
    const uint stride = run_stride(p);
    const uint place = head % p.heads_per_key;
    const uint chunk = head / p.heads_per_key * p.chunks + place / RUN_HEADS;
    const uint h = place % RUN_HEADS;
    const uint best_at = run_best_at(p) + h / 4u;
    const uint total_at = run_total_at(p) + h / 4u;
    device const float4* first = parts + ulong(chunk) * p.tasks * stride;

    float best = -INFINITY;
    for (uint s = lane; s < p.tasks; s += 32u) {
        best = max(best, first[s * stride + best_at][h % 4u]);
    }
    best = simd_max(best);

    float total = 0.0f;
    float4 sum[2] = {float4(0.0f), float4(0.0f)};
    for (uint s = 0u; s < p.tasks; s++) {
        device const float4* from = first + s * stride;
        const float factor = exp(from[best_at][h % 4u] - best);
        total = fma(factor, from[total_at][h % 4u], total);
        for (uint i = 0u; i < RUN_GROUPS; i++) {
            if (has[i]) {
                sum[i] = fma(float4(factor), from[h * quads + lane + 32u * i], sum[i]);
            }
        }
    }
    // Infinite for a sink far above the scores. The head is zero then.
    if (RUN_SINK) { total += exp(sink[head] - best); }
    // The best finite score weighs 1. A total that is not positive is NaN.
    const bool valid = total > 0.0f;
    for (uint i = 0u; i < RUN_GROUPS; i++) {
        if (has[i]) {
            output[head * quads + lane + 32u * i] = valid ? sum[i] / total : float4(0.0f);
        }
    }
}
