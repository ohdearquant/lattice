// Grouped products with both factors rounded to half precision, for GPUs with matrix units. The
// tensor headers need a library of their own.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct HalfShape {
    uint vectors;
    uint rows;
    uint columns;
};

// A tile covers this many weight rows and columns. The inputs have room for whole tiles.
constant uint SIDE = 64;
constant uint THREADS = 128;

inline uint padded(uint n) { return (n + SIDE - 1) / SIDE * SIDE; }

// One vector per threadgroup, with zeros after its last column. Its largest value moves to
// [2^14, 2^15), so no value overflows and only values 2^28 times smaller lose digits to
// subnormals. The factor is a power of two and scales holds its inverse, so neither rounds.
kernel void gemm_half_inputs(
    device const packed_float4* x      [[buffer(0)]],
    device half4*               dst    [[buffer(1)]],
    device float*               scales [[buffer(2)]],
    constant HalfShape&         p      [[buffer(3)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float peaks[THREADS / 32];
    const uint filled = p.columns / 4, width = padded(p.columns) / 4;
    device const packed_float4* src = x + ulong(m) * filled;
    device half4* row = dst + ulong(m) * width;
    float4 peak = 0.0f;
    for (uint i = tid; i < filled; i += THREADS) { peak = max(peak, abs(float4(src[i]))); }
    peaks[sg] = simd_max(max(max(peak.x, peak.y), max(peak.z, peak.w)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float largest = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
    // The bounds keep both powers of two normal. An infinity stays one.
    const uint exponent = clamp(as_type<uint>(largest) >> 23, 15u, 254u);
    const float factor = as_type<float>((268 - exponent) << 23);
    if (tid == 0) { scales[m] = as_type<float>((exponent - 14) << 23); }
    for (uint i = tid; i < width; i += THREADS) {
        row[i] = i < filled ? half4(float4(src[i]) * factor) : half4(0.0h);
    }
}

// Keep the dequantization in FP32 as in gemv_q4, and round once.
inline void half_weights(threadgroup half* dst, device const uchar* block)
{
    const float4 scale = float(*(device const half*)block);
    const float4 offset = float(*(device const half*)(block + 2));
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uchar4 codes = uchar4(*(device const packed_uchar4*)(block + 4 + 4 * i));
        const half4 lo = half4(fma(float4(codes & 0xF), scale, offset));
        const half4 hi = half4(fma(float4(codes >> 4), scale, offset));
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            dst[8 * i + 2 * j] = lo[j];
            dst[8 * i + 2 * j + 1] = hi[j];
        }
    }
}

// Y[vectors, rows] = X[vectors, columns] * transpose(W[rows, columns]).
// Groups=(ceil(rows / SIDE), ceil(vectors / M), 1), threads=(THREADS, 1, 1).
// The vectors after the last one in a tile hold anything: their products are not stored.
template <int M>
kernel void gemm_half_q4(
    device half*        x       [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float*       y       [[buffer(2)]],
    constant HalfShape& p       [[buffer(3)]],
    device const float* scales  [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]])
{
    constexpr int S = int(SIDE);
    static_assert(S * S == int(THREADS) * 32, "every thread unpacks one block of a tile");
    using Input = tensor<device half, extents<int, S, M>, tensor_inline>;
    using Weights = tensor<threadgroup half, extents<int, S, S>, tensor_inline>;
    constexpr auto product = matmul2d_descriptor(
        M, S, S, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<product, execution_simdgroups<4>> op;

    const uint m0 = group.y * uint(M), n0 = group.x * SIDE;
    const uint row = n0 + tid / 2, blocks = p.columns / 32;
    const int width = int(padded(p.columns));
    auto inputs = tensor(
        x, dextents<int, 2>{width, int(padded(p.vectors))}, array<int, 2>{1, width});
    auto sums = op.template get_destination_cooperative_tensor<Input, Weights, float>();
#pragma clang loop unroll(full)
    for (ushort i = 0; i < sums.get_capacity(); ++i) {
        if (sums.is_valid_element(i)) { sums[i] = 0.0f; }
    }
    // One tile is unpacked while the other one may still be multiplied. The barrier of a step
    // ends both, so the next step can use the older tile again.
    alignas(16) threadgroup half tiles[2 * S * S];
    for (uint k0 = 0; k0 < p.columns; k0 += SIDE) {
        threadgroup half* tile = tiles + (k0 / SIDE % 2) * uint(S * S);
        const uint block = k0 / 32 + tid % 2;
        if (row < p.rows && block < blocks) {
            half_weights(tile + tid * 32, weights + (ulong(row) * blocks + block) * 20);
        } else {
            threadgroup half4* empty = (threadgroup half4*)(tile + tid * 32);
#pragma unroll
            for (uint i = 0; i < 8; ++i) { empty[i] = 0.0h; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Weights b(tile, extents<int, S, S>(), array<int, 2>{1, S});
        auto a = inputs.template slice<S, M>(int(k0), int(m0));
        op.run(a, b, sums);
    }
#pragma clang loop unroll(full)
    for (ushort i = 0; i < sums.get_capacity(); ++i) {
        if (!sums.is_valid_element(i)) { continue; }
        const auto at = sums.get_multidimensional_index(i);
        const uint n = n0 + uint(at[0]), m = m0 + uint(at[1]);
        if (m < p.vectors && n < p.rows) { y[ulong(m) * p.rows + n] = sums[i] * scales[m]; }
    }
}

template [[host_name("gemm_half_q4_16")]] kernel decltype(gemm_half_q4<16>) gemm_half_q4<16>;
template [[host_name("gemm_half_q4_32")]] kernel decltype(gemm_half_q4<32>) gemm_half_q4<32>;
template [[host_name("gemm_half_q4_64")]] kernel decltype(gemm_half_q4<64>) gemm_half_q4<64>;
