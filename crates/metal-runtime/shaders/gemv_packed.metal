#include <metal_stdlib>
using namespace metal;

struct PackedProduct {
    ulong codes;
    ulong scales;
    uint columns;
    uint nvfp4;
    float multiplier;
    uint add;
};

// Form the bits even for values that a floating-point multiply can flush to zero.
// E4M3 supplies the block scale for NVFP4 and the signed element for MXFP8.
inline uint packed_weight_bits(device const uchar* codes, device const uchar* scales,
                               uint i, bool nvfp4) {
    const uint byte = codes[nvfp4 ? i >> 1u : i];
    const uint scale = scales[nvfp4 ? i >> 4u : i >> 5u];
    const uint e4 = nvfp4 ? scale : (byte & 127u);
    const uint exponent = e4 >> 3u;
    uint f = (e4 & 7u) | (exponent == 0u ? 0u : 8u);
    int e = max(1, int(exponent)) - 10;
    uint sign;
    if (nvfp4) {
        const uint code = byte >> ((i & 1u) * 4u);
        sign = (code & 8u) << 28u;
        // Twice each unsigned E2M1 magnitude, from the low nibble up.
        f *= (0xc8643210u >> (4u * (code & 7u))) & 15u;
        e -= 1;
    } else {
        sign = (byte & 128u) << 24u;
        e += int(scale) - 127;
    }
    if (f == 0u) return sign;
    const uint high = 31u - clz(f);
    const int biased = e + int(high) + 127;
    if (biased >= 255) return sign | 0x7f800000u;
    if (biased <= 0) return sign | (f << uint(e + 149));
    return sign | (uint(biased) << 23u) | ((f << (23u - high)) & 0x7fffffu);
}

kernel void gemv_packed(
    device const uchar* codes    [[buffer(0)]],
    device const uchar* scales   [[buffer(1)]],
    device const float* x        [[buffer(2)]],
    device float* y              [[buffer(3)]],
    constant PackedProduct& p    [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]])
{
    const uint start = row * p.columns;
    float sum = 0.0f;
    for (uint col = lane; col < p.columns; col += lanes) {
        const uint bits = packed_weight_bits(codes + p.codes, scales + p.scales,
                                             start + col, p.nvfp4 != 0u);
        sum = fma(as_type<float>(bits), x[col], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        const float value = sum * p.multiplier;
        y[row] = p.add != 0u ? y[row] + value : value;
    }
}
