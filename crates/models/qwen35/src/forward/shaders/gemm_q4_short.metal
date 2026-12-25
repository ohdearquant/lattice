#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 300)
#include <metal_simdgroup_matrix>
using namespace metal;

// All lanes in the SIMD group take the same path. Only an incomplete
// matrix or an irregular stride needs staging. Each group owns 64 floats.
// The barriers are SIMD-group barriers, so a group whose tile lies outside
// the output may return while its neighbours still stage theirs.
inline void q4_store_tile(simdgroup_float8x8 tile, device float* out,
                          threadgroup float* edge, uint lane,
                          uint row, uint col, uint rows, uint cols) {
    if (row >= rows || col >= cols) return;
    const uint height = rows - row, width = cols - col;
    device float* dst = out + ulong(row) * cols + col;
    if (height >= 8 && width >= 8 && cols % 8 == 0) {
        simdgroup_store(tile, dst, cols);
        return;
    }
    simdgroup_store(tile, edge, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64; i += 32) {
        const uint r = i / 8, c = i % 8;
        if (r < height && c < width) dst[ulong(r) * cols + c] = edge[i];
    }
    // A second boundary tile can reuse this group's scratch immediately.
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint BM>
kernel void gemm_q4_short(
    device const packed_uchar4* QW [[buffer(0)]],
    device const float* X  [[buffer(1)]],
    device float* Y        [[buffer(2)]],
    constant uint& M       [[buffer(3)]],
    constant uint& N       [[buffer(4)]],
    constant uint& K       [[buffer(5)]],
    uint3 tg               [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]])
{
    static_assert(BM == 8 || BM == 16 || BM == 32, "unexpected Q4 row tile");
    constexpr uint FRAGMENTS = BM / 8;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 40;
    constexpr uint THREADS = 128;
    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint nb = K / 32;
    const uint ni = tid / 4, part = tid % 4;
    const uint weight_row = n0 + ni;
    threadgroup half Xtg[BM][BK];
    threadgroup half Wtg[BN][BK_PAD];
    threadgroup float edges[4][64];
    threadgroup float zero[8][8];
    if (tid < 64) zero[tid / 8][tid % 8] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One SIMD group owns eight output columns across all row fragments.
    const uint column = sg * 8;
    simdgroup_float8x8 sums[FRAGMENTS];
    [[unroll]]
    for (uint r = 0; r < FRAGMENTS; ++r) {
        simdgroup_load(sums[r], &zero[0][0], 8);
    }

    for (uint k0 = 0; k0 < K; k0 += BK) {
        const uint kb = k0 / 32;
        for (uint j = tid; j < BM * (BK / 4); j += THREADS) {
            const uint row = j / (BK / 4);
            const uint x = (j % (BK / 4)) * 4;
            const uint gm = m0 + row;
            const float4 v = gm < M
                ? *((device const float4*)(X + ulong(gm) * K + k0 + x))
                : float4(0.0f);
            Xtg[row][x] = half(v.x);
            Xtg[row][x + 1] = half(v.y);
            Xtg[row][x + 2] = half(v.z);
            Xtg[row][x + 3] = half(v.w);
        }
        // A packed block is five uchar4: the scale and bias as two halves, then
        // 32 four-bit codes, low half first. Four lanes share a block and decode
        // one uchar4 of codes, eight weights, each. Keep those weights contiguous
        // and transpose only when loading the matrix operand.
        const uint block = (weight_row * nb + kb) * 5;
        const uchar4 h = weight_row < N ? uchar4(QW[block]) : uchar4(0);
        const uchar4 codes = weight_row < N ? uchar4(QW[block + 1 + part]) : uchar4(0);
        const ushort sb = ushort(h.x) | (ushort(h.y) << 8);
        const ushort bb = ushort(h.z) | (ushort(h.w) << 8);
        const float d = float(as_type<half>(sb)), b = float(as_type<half>(bb));
        [[unroll]]
        for (uint j = 0; j < 4; ++j) {
            const uint k = part * 8 + 2 * j;
            Wtg[ni][k] = half(float(codes[j] & 0x0f) * d + b);
            Wtg[ni][k + 1] = half(float(codes[j] >> 4) * d + b);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        [[unroll]]
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 b;
            simdgroup_load(b, &Wtg[column][kk], BK_PAD, ulong2(0, 0), true);
            [[unroll]]
            for (uint r = 0; r < FRAGMENTS; ++r) {
                simdgroup_half8x8 a;
                simdgroup_load(a, &Xtg[r * 8][kk], BK);
                simdgroup_multiply_accumulate(sums[r], a, b, sums[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    [[unroll]]
    for (uint r = 0; r < FRAGMENTS; ++r) {
        q4_store_tile(sums[r], Y, edges[sg], lane, m0 + r * 8, n0 + column, M, N);
    }
}

template [[host_name("gemm_q4_short_8")]] kernel void gemm_q4_short<8>(
    device const packed_uchar4*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, uint3, uint, uint, uint);
template [[host_name("gemm_q4_short_16")]] kernel void gemm_q4_short<16>(
    device const packed_uchar4*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, uint3, uint, uint, uint);
template [[host_name("gemm_q4_short_32")]] kernel void gemm_q4_short<32>(
    device const packed_uchar4*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, uint3, uint, uint, uint);
#endif
