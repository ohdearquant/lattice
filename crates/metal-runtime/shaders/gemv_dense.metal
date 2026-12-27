#include <metal_stdlib>
using namespace metal;

// ===== Product of a matrix of plain floats with one vector =====

inline float dense_value(float value) { return value; }
// A BF16 value is the upper half of a 32-bit float.
inline float dense_value(ushort value) { return as_type<float>(uint(value) << 16u); }

// y = weights * x, one row per threadgroup.
// Dispatch: threadgroups=(rows, 1, 1), threads=(32, 1, 1).
template <typename T>
kernel void gemv_dense(
    device const float*  x        [[buffer(0)]],
    device const T*      weights  [[buffer(1)]],
    device float*        y        [[buffer(2)]],
    constant uint&       columns  [[buffer(3)]],
    uint row   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]])
{
    device const T* values = weights + ulong(row) * columns;
    float sum = 0.0f;
    for (uint i = lane; i < columns; i += lanes) { sum = fma(dense_value(values[i]), x[i], sum); }
    sum = simd_sum(sum);
    if (lane == 0u) { y[row] = sum; }
}
template [[host_name("gemv_dense_f32")]] kernel decltype(gemv_dense<float>) gemv_dense<float>;
template [[host_name("gemv_dense_bf16")]] kernel decltype(gemv_dense<ushort>) gemv_dense<ushort>;
