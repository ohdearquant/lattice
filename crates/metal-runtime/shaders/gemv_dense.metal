#include <metal_stdlib>
using namespace metal;

// ===== Product of a matrix of plain floats with one vector =====

constant constexpr uint DENSE_SIMDGROUPS = 8u;

inline float dense_value(float value) { return value; }
// A BF16 value is the upper half of a 32-bit float.
inline float dense_value(ushort value) { return as_type<float>(uint(value) << 16u); }

// Four neighbouring values. A packed vector needs only the alignment of one value.
inline float4 dense_values(device const float* p) { return float4(*(device const packed_float4*)p); }
inline float4 dense_values(device const ushort* p) {
    return as_type<float4>(uint4(ushort4(*(device const packed_ushort4*)p)) << 16u);
}

// y = weights * x, one row per threadgroup.
// A lane waits for the values of each addition, so a long row takes as long as its longest chain of
// additions. Eight simdgroups share the row and every addition takes four columns.
// Dispatch: threadgroups=(rows, 1, 1), threads=(256, 1, 1).
template <typename T>
kernel void gemv_dense(
    device const float*  x        [[buffer(0)]],
    device const T*      weights  [[buffer(1)]],
    device float*        y        [[buffer(2)]],
    constant uint&       columns  [[buffer(3)]],
    uint row       [[threadgroup_position_in_grid]],
    uint lane      [[thread_index_in_simdgroup]],
    uint lanes     [[threads_per_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[DENSE_SIMDGROUPS];
    device const T* values = weights + ulong(row) * columns;
    const uint first = simdgroup * lanes + lane;
    const uint fours = columns / 4u;
    float4 sums = 0.0f;
    for (uint i = first; i < fours; i += DENSE_SIMDGROUPS * lanes) {
        sums = fma(dense_values(values + i * 4u), dense_values(x + i * 4u), sums);
    }
    float sum = (sums.x + sums.y) + (sums.z + sums.w);
    if (first < columns % 4u) {
        const uint i = fours * 4u + first;
        sum = fma(dense_value(values[i]), x[i], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) { partial[simdgroup] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (first != 0u) { return; }
    sum = partial[0];
    for (uint s = 1u; s < DENSE_SIMDGROUPS; s++) { sum += partial[s]; }
    y[row] = sum;
}
template [[host_name("gemv_dense_f32")]] kernel decltype(gemv_dense<float>) gemv_dense<float>;
template [[host_name("gemv_dense_bf16")]] kernel decltype(gemv_dense<ushort>) gemv_dense<ushort>;
