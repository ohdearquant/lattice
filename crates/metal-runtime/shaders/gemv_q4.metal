#include <metal_stdlib>
using namespace metal;

// ===== Products of 4-bit matrices with one vector =====
// A block holds 32 weights of one row in 20 bytes: a half scale, a half offset and 32 nibbles,
// low nibble first. weight = nibble * scale + offset. The scale may be negative.
//
// Kernels here run threadgroups of four simdgroups with 32 lanes. Four lanes share a block, 8
// weights each, so a threadgroup covers 32 blocks at a time.

constant constexpr uint Q4_BLOCK_WEIGHTS = 32u;
constant constexpr uint Q4_BLOCK_BYTES = 20u;
constant constexpr uint Q4_SIMDGROUPS = 4u;
constant constexpr uint Q4_BLOCKS_PER_SIMDGROUP = 8u;
constant constexpr uint Q4_BLOCKS_PER_PASS = Q4_SIMDGROUPS * Q4_BLOCKS_PER_SIMDGROUP;

// The 8 input values of one lane, split the way the nibbles are packed.
struct Q4Input {
    float4 low;
    float4 high;
};

inline Q4Input q4_input(device const float* x)
{
    const float4 a = float4(*(device const packed_float4*)x);
    const float4 b = float4(*(device const packed_float4*)(x + 4));
    Q4Input input;
    input.low = float4(a.xz, b.xz);
    input.high = float4(a.yw, b.yw);
    return input;
}

// The 8 weights of `part` (0 to 3) of a block, times the input. The offset is added to the weights
// and not to the product, so that a weight of zero adds exactly nothing.
inline float q4_dot(device const uchar* block, uint part, Q4Input input)
{
    const float4 scale = float(*(device const half*)block);
    const float4 offset = float(*(device const half*)(block + 2));
    const uchar4 nibbles = uchar4(*(device const packed_uchar4*)(block + 4 + part * 4));
    const float4 low = fma(float4(nibbles & 0xF), scale, offset);
    const float4 high = fma(float4(nibbles >> 4), scale, offset);
    return dot(low, input.low) + dot(high, input.high);
}

// What the kernels below know about 4-bit blocks. Another format has the same members.
struct Q4Blocks {
    static constant constexpr uint BYTES = Q4_BLOCK_BYTES;
    using Input = Q4Input;
    static Input read(device const float* x) { return q4_input(x); }
    static float product(device const uchar* block, uint part, Input input)
    {
        return q4_dot(block, part, input);
    }
};

struct GemvParams {
    uint rows;
    uint columns;
};

// y = weights * x, two rows per threadgroup.
// Dispatch: threadgroups=(ceil(rows / 2), 1, 1), threads=(128, 1, 1).
template <typename Blocks>
kernel void gemv_blocks(
    device const float*     x        [[buffer(0)]],
    device const uchar*     weights  [[buffer(1)]],
    device float*           y        [[buffer(2)]],
    constant GemvParams&    p        [[buffer(3)]],
    uint group     [[threadgroup_position_in_grid]],
    uint lane      [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 partial[Q4_SIMDGROUPS];
    const uint blocks = p.columns / Q4_BLOCK_WEIGHTS;
    const uint row_bytes = blocks * Blocks::BYTES;
    const uint row = group * 2u;
    const bool pair = row + 1u < p.rows;
    const uint part = lane % 4u;
    device const uchar* first = weights + ulong(row) * row_bytes;
    float2 sum = 0.0f;
    for (uint b = simdgroup * Q4_BLOCKS_PER_SIMDGROUP + lane / 4u; b < blocks; b += Q4_BLOCKS_PER_PASS) {
        const typename Blocks::Input input = Blocks::read(x + b * Q4_BLOCK_WEIGHTS + part * 8u);
        device const uchar* block = first + b * Blocks::BYTES;
        sum.x += Blocks::product(block, part, input);
        if (pair) { sum.y += Blocks::product(block + row_bytes, part, input); }
    }
    sum = simd_sum(sum);
    if (lane == 0u) { partial[simdgroup] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0u || simdgroup != 0u) { return; }
    sum = partial[0] + partial[1] + partial[2] + partial[3];
    y[row] = sum.x;
    if (pair) { y[row + 1u] = sum.y; }
}

// y = weights * x for rows of at most Q4_BLOCKS_PER_SIMDGROUP blocks. One simdgroup covers such a
// row, so each of the four computes two rows of its own.
// Dispatch: threadgroups=(ceil(rows / 8), 1, 1), threads=(128, 1, 1).
template <typename Blocks>
kernel void gemv_blocks_narrow(
    device const float*     x        [[buffer(0)]],
    device const uchar*     weights  [[buffer(1)]],
    device float*           y        [[buffer(2)]],
    constant GemvParams&    p        [[buffer(3)]],
    uint group     [[threadgroup_position_in_grid]],
    uint lane      [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    const uint row = (group * Q4_SIMDGROUPS + simdgroup) * 2u;
    if (row >= p.rows) { return; }
    const bool pair = row + 1u < p.rows;
    const uint blocks = p.columns / Q4_BLOCK_WEIGHTS;
    const uint row_bytes = blocks * Blocks::BYTES;
    const uint part = lane % 4u;
    const uint b = lane / 4u;
    float2 sum = 0.0f;
    if (b < blocks) {
        const typename Blocks::Input input = Blocks::read(x + b * Q4_BLOCK_WEIGHTS + part * 8u);
        device const uchar* block = weights + ulong(row) * row_bytes + b * Blocks::BYTES;
        sum.x += Blocks::product(block, part, input);
        if (pair) { sum.y += Blocks::product(block + row_bytes, part, input); }
    }
    sum = simd_sum(sum);
    if (lane != 0u) { return; }
    y[row] = sum.x;
    if (pair) { y[row + 1u] = sum.y; }
}

template [[host_name("gemv_q4")]] kernel decltype(gemv_blocks<Q4Blocks>) gemv_blocks<Q4Blocks>;
template [[host_name("gemv_q4_narrow")]] kernel
    decltype(gemv_blocks_narrow<Q4Blocks>) gemv_blocks_narrow<Q4Blocks>;
