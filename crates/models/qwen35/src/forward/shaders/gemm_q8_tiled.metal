#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 300)
#include <metal_simdgroup_matrix>
using namespace metal;

struct Q8Block {
    half scale;
    packed_char4 codes[8];
};
static_assert(sizeof(Q8Block) == 34, "Q8_0 block stride changed");

template <uint BM>
kernel void gemm_q8_tile(
    device const Q8Block* QW [[buffer(0)]],
    device const float* X    [[buffer(1)]],
    device float* Y          [[buffer(2)]],
    constant uint& M         [[buffer(3)]],
    constant uint& N         [[buffer(4)]],
    constant uint& K         [[buffer(5)]],
    uint3 tg                 [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]],
    uint sg                  [[simdgroup_index_in_threadgroup]])
{
    static_assert(BM == 8 || BM == 16 || BM == 32 || BM == 64, "unexpected Q8 row tile");
    constexpr uint FRAGMENTS = BM / 8, BN = 32, BK = 32, STRIDE = 40;
    const uint m0 = tg.y * BM, n0 = tg.x * BN, col = n0 + sg * 8;
    const uint ni = tid / 4, part = tid % 4;
    threadgroup float xs[BM][BK];
    threadgroup float weights[BN * STRIDE];
    threadgroup float zero[64];
    if (tid < 64) zero[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each SIMD group owns eight columns. Keep the same f32 operands and
    // increasing sequence of K fragments for every row tile.
    simdgroup_float8x8 sums[FRAGMENTS];
    [[unroll]]
    for (uint r = 0; r < FRAGMENTS; ++r) simdgroup_load(sums[r], zero, 8);
    for (uint k0 = 0; k0 < K; k0 += BK) {
        for (uint i = tid; i < BM * (BK / 4); i += 128) {
            const uint row = i / (BK / 4), x = (i % (BK / 4)) * 4;
            const float4 v = m0 + row < M
                ? *((device const float4*)(X + ulong(m0 + row) * K + k0 + x))
                : float4(0.0f);
            [[unroll]]
            for (uint j = 0; j < 4; ++j) xs[row][x + j] = v[j];
        }

        const ulong block = ulong(n0 + ni) * (K / BK) + k0 / BK;
        const float scale = n0 + ni < N ? float(QW[block].scale) : 0.0f;
        [[unroll]]
        for (uint pair = 0; pair < 2; ++pair) {
            const uint i = 2 * part + pair;
            const char4 q = n0 + ni < N ? char4(QW[block].codes[i]) : char4(0);
            [[unroll]]
            for (uint j = 0; j < 4; ++j)
                weights[ni * STRIDE + i * 4 + j] = float(q[j]) * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        [[unroll]]
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 b;
            simdgroup_load(b, weights + sg * 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            [[unroll]]
            for (uint r = 0; r < FRAGMENTS; ++r) {
                simdgroup_float8x8 a;
                simdgroup_load(a, &xs[r * 8][kk], BK);
                simdgroup_multiply_accumulate(sums[r], a, b, sums[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The last barrier retires weights. Reuse 64 floats per SIMD group
    // for partial stores. No threadgroup barrier follows this return.
    if (col >= N) return;
    threadgroup float* edge = weights + sg * 64;
    [[unroll]]
    for (uint r = 0; r < FRAGMENTS; ++r) {
        const uint row = m0 + r * 8;
        if (row + 8 <= M && N % 8 == 0) {
            simdgroup_store(sums[r], Y + ulong(row) * N + col, N);
        } else {
            simdgroup_store(sums[r], edge, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lane; i < 64; i += 32) {
                const uint y = row + i / 8, x = col + i % 8;
                if (y < M && x < N) Y[ulong(y) * N + x] = edge[i];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("gemm_q8_short_8")]] kernel void gemm_q8_tile<8>(
    device const Q8Block*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, uint3, uint, uint, uint);
template [[host_name("gemm_q8_short_16")]] kernel void gemm_q8_tile<16>(
    device const Q8Block*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, uint3, uint, uint, uint);
template [[host_name("gemm_q8_short_32")]] kernel void gemm_q8_tile<32>(
    device const Q8Block*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, uint3, uint, uint, uint);
template [[host_name("gemm_q8_tiled")]] kernel void gemm_q8_tile<64>(
    device const Q8Block*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, uint3, uint, uint, uint);
#endif
