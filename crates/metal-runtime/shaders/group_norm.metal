#include <metal_stdlib>
using namespace metal;

// ===== RMS norm of consecutive groups =====

struct GroupNormParams {
    uint width;
    float epsilon;
};

// output = input / sqrt(mean of the squares of its group + epsilon) * (1 + weight)
// Dispatch: threadgroups=(groups, 1, 1), threads=(32, 1, 1).
kernel void group_norm(
    device const float*        input   [[buffer(0)]],
    device const float*        weight  [[buffer(1)]],
    device float*              output  [[buffer(2)]],
    constant GroupNormParams&  p       [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]])
{
    const ulong start = ulong(group) * p.width;
    device const float* x = input + start;
    float squares = 0.0f;
    for (uint i = lane; i < p.width; i += lanes) { squares = fma(x[i], x[i], squares); }
    const float inverse = 1.0f / sqrt(simd_sum(squares) / float(p.width) + p.epsilon);
    for (uint i = lane; i < p.width; i += lanes) {
        output[start + i] = x[i] * inverse * (1.0f + weight[start + i]);
    }
}
