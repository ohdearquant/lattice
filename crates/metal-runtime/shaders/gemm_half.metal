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

// Round the vector at src, with zeros after its last column. Its largest value moves to
// [2^14, 2^15), so no value overflows and only values 2^28 times smaller lose digits to
// subnormals. The factor is a power of two and scale holds its inverse, so neither rounds.
inline void half_vector(device const packed_float4* src,
                        device half4*               dst,
                        device float*               scale,
                        uint                        columns,
                        threadgroup float*          peaks,
                        uint                        tid,
                        uint                        sg)
{
    const uint filled = columns / 4, width = padded(columns) / 4;
    float4 peak = 0.0f;
    for (uint i = tid; i < filled; i += THREADS) { peak = max(peak, abs(float4(src[i]))); }
    peaks[sg] = simd_max(max(max(peak.x, peak.y), max(peak.z, peak.w)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float largest = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
    // The bounds keep both powers of two normal. An infinity stays one.
    const uint exponent = clamp(as_type<uint>(largest) >> 23, 15u, 254u);
    const float factor = as_type<float>((268 - exponent) << 23);
    if (tid == 0) { *scale = as_type<float>((exponent - 14) << 23); }
    for (uint i = tid; i < width; i += THREADS) {
        dst[i] = i < filled ? half4(float4(src[i]) * factor) : half4(0.0h);
    }
}

// One vector per threadgroup.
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
    half_vector(x + ulong(m) * (p.columns / 4), dst + ulong(m) * (padded(p.columns) / 4),
                scales + m, p.columns, peaks, tid, sg);
}

// The fused operation rounds the exact weight once.
inline void half_weights(threadgroup half4* dst, device const uchar* block)
{
    const half2 head = as_type<half2>(*(device const uint*)block);
    const half4 scale = head.x, offset = head.y;
    const uint4 words = uint4(*(device const packed_uint4*)(block + 4));
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uchar4 codes = as_type<uchar4>(words[i]);
        const half4 lo = fma(half4(codes & 0xF), scale, offset);
        const half4 hi = fma(half4(codes >> 4), scale, offset);
        dst[2 * i] = half4(lo.x, hi.x, lo.y, hi.y);
        dst[2 * i + 1] = half4(lo.z, hi.z, lo.w, hi.w);
    }
}

// Multiply M rounded vectors, the first one at x, by SIDE rows of weights from n0 on. Store gets
// each product with its vector and weight row, from one of the THREADS threads that call this
// together. tiles has room for two tiles of weights.
template <int M, typename Store>
inline void half_tile(device half*        x,
                      device const uchar* weights,
                      uint                rows,
                      uint                columns,
                      uint                n0,
                      threadgroup half*   tiles,
                      uint                tid,
                      Store               store)
{
    constexpr int S = int(SIDE);
    static_assert(S * S == int(THREADS) * 32, "every thread unpacks one block of a tile");
    using Input = tensor<device half, extents<int, S, M>, tensor_inline>;
    using Weights = tensor<threadgroup half, extents<int, S, S>, tensor_inline>;
    constexpr auto product = matmul2d_descriptor(
        M, S, S, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<product, execution_simdgroups<4>> op;

    const uint row = n0 + tid / 2, blocks = columns / 32;
    const int width = int(padded(columns));
    auto inputs = tensor(x, dextents<int, 2>{width, M}, array<int, 2>{1, width});
    auto sums = op.template get_destination_cooperative_tensor<Input, Weights, float>();
#pragma clang loop unroll(full)
    for (ushort i = 0; i < sums.get_capacity(); ++i) {
        if (sums.is_valid_element(i)) { sums[i] = 0.0f; }
    }
    // One tile is unpacked while the other one may still be multiplied. The barrier of a step
    // ends both, so the next step can use the older tile again.
    for (uint k0 = 0; k0 < columns; k0 += SIDE) {
        threadgroup half* tile = tiles + (k0 / SIDE % 2) * uint(S * S);
        threadgroup half4* part = (threadgroup half4*)(tile + tid * 32);
        const uint block = k0 / 32 + tid % 2;
        if (row < rows && block < blocks) {
            half_weights(part, weights + (ulong(row) * blocks + block) * 20);
        } else {
#pragma unroll
            for (uint i = 0; i < 8; ++i) { part[i] = 0.0h; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Weights b(tile, extents<int, S, S>(), array<int, 2>{1, S});
        auto a = inputs.template slice<S, M>(int(k0), 0);
        op.run(a, b, sums);
    }
#pragma clang loop unroll(full)
    for (ushort i = 0; i < sums.get_capacity(); ++i) {
        if (!sums.is_valid_element(i)) { continue; }
        const auto at = sums.get_multidimensional_index(i);
        const uint n = n0 + uint(at[0]);
        if (n < rows) { store(uint(at[1]), n, sums[i]); }
    }
}

// The vectors after the last one in a tile hold anything: their products are not stored.
struct HalfProducts {
    device float*       y;
    device const float* scales;
    uint                vectors;
    uint                rows;

    void operator()(uint m, uint n, float sum) const
    {
        if (m < vectors) { y[ulong(m) * rows + n] = sum * scales[m]; }
    }
};

// Y[vectors, rows] = X[vectors, columns] * transpose(W[rows, columns]).
// Groups=(ceil(rows / SIDE), ceil(vectors / M), 1), threads=(THREADS, 1, 1).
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
    alignas(16) threadgroup half tiles[2 * SIDE * SIDE];
    const uint m0 = group.y * uint(M);
    const HalfProducts store{y + ulong(m0) * p.rows, scales + m0, p.vectors - m0, p.rows};
    half_tile<M>(x + ulong(m0) * padded(p.columns), weights, p.rows, p.columns, group.x * SIDE,
                 tiles, tid, store);
}

template [[host_name("gemm_half_q4_16")]] kernel decltype(gemm_half_q4<16>) gemm_half_q4<16>;
template [[host_name("gemm_half_q4_32")]] kernel decltype(gemm_half_q4<32>) gemm_half_q4<32>;
template [[host_name("gemm_half_q4_64")]] kernel decltype(gemm_half_q4<64>) gemm_half_q4<64>;
