#include <metal_stdlib>
using namespace metal;

// ===== RMS norm of consecutive groups =====

constant constexpr uint NORM_SIMDGROUPS = 8u;

struct GroupNormParams {
    uint width;
    float epsilon;
};

// Scale 0 uses 1 + weight, 1 uses the weight, 2 omits the weight.
// Each thread takes every 256th run of four values. The first threads take the one to three values
// after the last run.
// Dispatch: threadgroups=(groups, rows, 1), threads=(256, 1, 1).
template <uint Scale>
kernel void norm_rows(
    device const float*        input   [[buffer(0)]],
    device const float*        weight  [[buffer(1)]],
    device float*              output  [[buffer(2)]],
    constant GroupNormParams&  p       [[buffer(3)]],
    uint2 at       [[threadgroup_position_in_grid]],
    uint2 grid     [[threadgroups_per_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint2 threads  [[threads_per_threadgroup]],
    uint lane      [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[NORM_SIMDGROUPS];
    const uint tcount = threads.x;
    const ulong start = (ulong(at.y) * grid.x + at.x) * p.width;
    device const float* x = input + start;
    device const float* w = weight + ulong(at.x) * p.width;
    device float* y = output + start;
    device const packed_float4* x4 = (device const packed_float4*)x;
    device const packed_float4* w4 = (device const packed_float4*)w;
    device packed_float4* y4 = (device packed_float4*)y;
    const uint runs = p.width / 4u;
    const bool tail = tid < p.width % 4u;
    const uint last = 4u * runs + tid;

    float squares = 0.0f;
    for (uint i = tid; i < runs; i += tcount) {
        const float4 values = float4(x4[i]);
        squares += dot(values, values);
    }
    if (tail) { squares += x[last] * x[last]; }
    squares = simd_sum(squares);
    if (lane == 0u) { partial[simdgroup] = squares; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    squares = 0.0f;
    for (uint s = 0u; s < NORM_SIMDGROUPS; s++) { squares += partial[s]; }
    const float inverse = 1.0f / sqrt(squares / float(p.width) + p.epsilon);

    for (uint i = tid; i < runs; i += tcount) {
        const float4 factor = Scale == 2u ? float4(1.0f)
                            : Scale == 1u ? float4(w4[i]) : 1.0f + float4(w4[i]);
        y4[i] = packed_float4(float4(x4[i]) * inverse * factor);
    }
    if (tail) {
        const float factor = Scale == 2u ? 1.0f : Scale == 1u ? w[last] : 1.0f + w[last];
        y[last] = x[last] * inverse * factor;
    }
}

template [[host_name("group_norm")]] kernel decltype(norm_rows<0>) norm_rows<0>;
template [[host_name("group_norm_direct")]] kernel decltype(norm_rows<1>) norm_rows<1>;
template [[host_name("group_norm_unit")]] kernel decltype(norm_rows<2>) norm_rows<2>;
