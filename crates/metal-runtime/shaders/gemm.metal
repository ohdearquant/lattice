#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 300)
#include <metal_simdgroup_matrix>
using namespace metal;

struct GemmShape {
    uint vectors;
    uint rows;
    uint columns;
};

// Four threads share a block, each taking eight adjacent weights. The upper
// nibble follows the lower one. Keep the dequantization in FP32 as in gemv_q4.
template <typename T>
inline void gemm_weights(threadgroup T* dst, device const uchar* weights,
                         uint row, uint k, uint columns)
{
    const ulong index = ulong(row) * (columns / 32u) + k / 32u;
    device const uchar* block = weights + index * 20u;
    const float4 scale = float(*(device const half*)block);
    const float4 offset = float(*(device const half*)(block + 2));
    const uchar4 codes = uchar4(*(device const packed_uchar4*)(block + 4 + (k % 32u) / 2u));
    const float4 lo = fma(float4(codes & 0xF), scale, offset);
    const float4 hi = fma(float4(codes >> 4), scale, offset);
    [[unroll]]
    for (uint j = 0; j < 4; ++j) {
        dst[j * 2] = T(lo[j]);
        dst[j * 2 + 1] = T(hi[j]);
    }
}

template <typename T>
inline void gemm_weights(threadgroup T* dst, device const ushort* weights,
                         uint row, uint k, uint columns)
{
    device const ushort* values = weights + ulong(row) * columns;
    [[unroll]]
    for (uint j = 0; j < 8; ++j) {
        const uint bits = k + j < columns ? uint(values[k + j]) << 16u : 0u;
        dst[j] = T(as_type<float>(bits));
    }
}

// Y[vectors, rows] = X[vectors, columns] * transpose(W[rows, columns]).
// Groups=(ceil(rows / 32), ceil(vectors / B), 1), threads=(128, 1, 1).
// Keep the vector count in a constant buffer so a later kernel can provide it.
template <typename Weight, uint B, typename Stage>
kernel void gemm_products(
    device const float*  x       [[buffer(0)]],
    device const Weight* weights [[buffer(1)]],
    device float*        y       [[buffer(2)]],
    constant GemmShape&  p       [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]])
{
    constexpr uint fragments = B / 8;
    constexpr uint stride = 40;
    const uint m0 = group.y * B;
    const uint n0 = group.x * 32;
    const uint column = sg * 8;
    const uint row = tid / 4, part = (tid % 4) * 8;

    // The last barrier frees the input tile for a coalesced, bounds-checked FP32 store.
    threadgroup float tile[B * 32];
    static_assert(sizeof(Stage) <= sizeof(float), "staging must fit the output tile");
    threadgroup Stage* inputs = (threadgroup Stage*)tile;
    threadgroup Stage w[32 * stride];

    simdgroup_float8x8 sums[fragments];
    [[unroll]]
    for (uint r = 0; r < fragments; ++r) {
        sums[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint k0 = 0; k0 < p.columns; k0 += 32) {
        for (uint i = tid; i < B * 8; i += 128) {
            const uint m = m0 + i / 8;
            const uint k = k0 + (i % 8) * 4;
            float4 v = 0.0f;
            if (m < p.vectors) {
                device const float* src = x + m * p.columns;
                if (k + 3 < p.columns) {
                    v = float4(*(device const packed_float4*)(src + k));
                } else {
                    [[unroll]]
                    for (uint j = 0; j < 4; ++j) {
                        if (k + j < p.columns) { v[j] = src[k + j]; }
                    }
                }
            }
            [[unroll]]
            for (uint j = 0; j < 4; ++j) { inputs[i * 4 + j] = Stage(v[j]); }
        }
        threadgroup Stage* dst = w + row * stride + part;
        if (n0 + row < p.rows) {
            gemm_weights(dst, weights, n0 + row, k0 + part, p.columns);
        } else {
            [[unroll]]
            for (uint j = 0; j < 8; ++j) { dst[j] = Stage(0); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        [[unroll]]
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_matrix<Stage, 8, 8> b;
            simdgroup_load(b, w + column * stride + k, stride, ulong2(0, 0), true);
            [[unroll]]
            for (uint r = 0; r < fragments; ++r) {
                simdgroup_matrix<Stage, 8, 8> a;
                simdgroup_load(a, inputs + r * 8 * 32 + k, 32);
                simdgroup_multiply_accumulate(sums[r], a, b, sums[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    [[unroll]]
    for (uint r = 0; r < fragments; ++r) {
        simdgroup_store(sums[r], tile + r * 8 * 32 + column, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < B * 32; i += 128) {
        const uint m = m0 + i / 32, n = n0 + i % 32;
        if (m < p.vectors && n < p.rows) { y[m * p.rows + n] = tile[i]; }
    }
}

template [[host_name("gemm_q4_8")]] kernel
    decltype(gemm_products<uchar, 8, float>) gemm_products<uchar, 8, float>;
template [[host_name("gemm_q4_32")]] kernel
    decltype(gemm_products<uchar, 32, float>) gemm_products<uchar, 32, float>;
template [[host_name("gemm_bf16_8")]] kernel
    decltype(gemm_products<ushort, 8, float>) gemm_products<ushort, 8, float>;
template [[host_name("gemm_bf16_32")]] kernel
    decltype(gemm_products<ushort, 32, float>) gemm_products<ushort, 32, float>;
#endif
