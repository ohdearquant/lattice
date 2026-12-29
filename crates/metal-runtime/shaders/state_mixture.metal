#include <metal_stdlib>
using namespace metal;

struct MixtureParams {
    uint width;
    uint states;
    uint queries;
    float epsilon;
    float scale;
};

inline device const float* mixture_state(
    uint i, device const float* s0, device const float* s1,
    device const float* s2, device const float* s3, device const float* s4,
    device const float* s5, device const float* s6, device const float* s7)
{
    return i == 0u ? s0 : i == 1u ? s1 : i == 2u ? s2 : i == 3u ? s3 :
           i == 4u ? s4 : i == 5u ? s5 : i == 6u ? s6 : s7;
}

// One threadgroup per token. Each simdgroup normalizes one state for all queries.
// Only the inverse norms and query weights need to survive the reductions.
kernel void state_mixture(
    device const float* s0 [[buffer(0)]],
    device const float* s1 [[buffer(1)]],
    device const float* s2 [[buffer(2)]],
    device const float* s3 [[buffer(3)]],
    device const float* s4 [[buffer(4)]],
    device const float* s5 [[buffer(5)]],
    device const float* s6 [[buffer(6)]],
    device const float* s7 [[buffer(7)]],
    device const float* q0 [[buffer(8)]],
    device const float* q1 [[buffer(9)]],
    device const float* q2 [[buffer(10)]],
    device const float* q3 [[buffer(11)]],
    device float* output   [[buffer(12)]],
    constant MixtureParams& p [[buffer(13)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float inverse[8];
    threadgroup float weights[4][8];
    if (sid < p.states) {
        device const float* x = mixture_state(sid, s0, s1, s2, s3, s4, s5, s6, s7);
        float squares = 0.0f;
        for (ulong j = lane; j < p.width; j += 32u) {
            squares = fma(x[j], x[j], squares);
        }
        const float inv = 1.0f / sqrt(simd_sum(squares) / float(p.width) + p.epsilon);
        if (lane == 0u) { inverse[sid] = inv; }
        for (uint i = 0u; i < p.queries; ++i) {
            device const float* q = i == 0u ? q0 : i == 1u ? q1 : i == 2u ? q2 : q3;
            float score = 0.0f;
            for (ulong j = lane; j < p.width; j += 32u) {
                score = fma(x[j] * inv, q[j], score);
            }
            score = simd_sum(score) * p.scale;
            if (lane == 0u) { weights[i][sid] = score; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.queries) {
        threadgroup float* w = weights[tid];
        float peak = w[0];
        for (uint s = 1u; s < p.states; ++s) { peak = max(peak, w[s]); }
        float total = 0.0f;
        for (uint s = 0u; s < p.states; ++s) {
            w[s] = exp(w[s] - peak);
            total += w[s];
        }
        for (uint s = 0u; s < p.states; ++s) { w[s] /= total; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ulong j = tid; j < p.width; j += 256u) {
        float4 sums = float4(0.0f);
        for (uint s = 0u; s < p.states; ++s) {
            device const float* x = mixture_state(s, s0, s1, s2, s3, s4, s5, s6, s7);
            const float value = x[j] * inverse[s];
            for (uint i = 0u; i < p.queries; ++i) {
                sums[i] = fma(weights[i][s], value, sums[i]);
            }
        }
        for (uint i = 0u; i < p.queries; ++i) {
            output[ulong(i) * p.width + j] = sums[i];
        }
    }
}
