// ===== Products of 8-bit matrices with one vector =====
// Compile after gemv_q4.metal. A block holds 32 weights of one row in 36 bytes: a half scale, a half
// offset and 32 bytes. weight = byte * scale + offset. The scale may be negative.

struct U8Blocks {
    static constant constexpr uint BYTES = 36u;

    struct Input {
        float4 first;
        float4 second;
    };

    static Input read(device const float* x)
    {
        Input input;
        input.first = float4(*(device const packed_float4*)x);
        input.second = float4(*(device const packed_float4*)(x + 4));
        return input;
    }

    // As in q4_dot, the offset is added to the weights and not to the product.
    static float product(device const uchar* block, uint part, Input input)
    {
        const float4 scale = float(*(device const half*)block);
        const float4 offset = float(*(device const half*)(block + 2));
        device const packed_uchar4* codes = (device const packed_uchar4*)(block + 4 + part * 8);
        const float4 first = fma(float4(uchar4(codes[0])), scale, offset);
        const float4 second = fma(float4(uchar4(codes[1])), scale, offset);
        return dot(first, input.first) + dot(second, input.second);
    }
};

template [[host_name("gemv_u8")]] kernel decltype(gemv_blocks<U8Blocks>) gemv_blocks<U8Blocks>;
template [[host_name("gemv_u8_narrow")]] kernel
    decltype(gemv_blocks_narrow<U8Blocks>) gemv_blocks_narrow<U8Blocks>;
