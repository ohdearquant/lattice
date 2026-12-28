// Grouped products of 8-bit matrices. Compile after gemm.metal.
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 300)

// 32 weights of one row. weight = code * scale + offset, as in gemv_u8.
struct GemmU8Block {
    half scale;
    half offset;
    packed_uchar4 codes[8];
};
static_assert(sizeof(GemmU8Block) == 36, "blocks follow each other without padding");

template <typename T>
inline void gemm_weights(threadgroup T* dst, device const GemmU8Block* weights,
                         uint row, uint k, uint columns)
{
    device const GemmU8Block& block = weights[ulong(row) * (columns / 32u) + k / 32u];
    const float4 scale = float(block.scale);
    const float4 offset = float(block.offset);
    const uint at = k % 32u / 4u;
    const float4 first = fma(float4(uchar4(block.codes[at])), scale, offset);
    const float4 second = fma(float4(uchar4(block.codes[at + 1u])), scale, offset);
    [[unroll]]
    for (uint j = 0; j < 4; ++j) {
        dst[j] = T(first[j]);
        dst[j + 4] = T(second[j]);
    }
}

template [[host_name("gemm_u8_8")]] kernel
    decltype(gemm_products<GemmU8Block, 8, float>) gemm_products<GemmU8Block, 8, float>;
template [[host_name("gemm_u8_32")]] kernel
    decltype(gemm_products<GemmU8Block, 32, float>) gemm_products<GemmU8Block, 32, float>;
#endif
