#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 300)
#include <metal_simdgroup_matrix>
using namespace metal;
inline void load_q8_x(thread simdgroup_float8x8& dst, device const float* x,
                      const threadgroup float* tail, uint row, uint k, uint M, uint K) {
    if (row / 8 < M / 8) simdgroup_load(dst, x + ulong(row) * K + k, K);
    else if (row < M) simdgroup_load(dst, tail + k % 32, 32);
    else dst = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
}

kernel void gemm_q8_tiled(
    device const char* QW  [[buffer(0)]],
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
    constexpr uint BM = 64;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    const uint m0 = tg.y * BM, n0 = tg.x * BN;
    const uint start = m0 + sg * 16;
    threadgroup float Xtail[8][32];
    threadgroup float tile[BN * BK];
    const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 top[4], bottom[4];
    [[unroll]]
    for (uint j = 0; j < 4; ++j) {
        top[j] = zero;
        bottom[j] = zero;
    }
    for (uint k0 = 0; k0 < K; k0 += BK) {
        if (M % 8 != 0 && tg.y == M / BM && tid < 64) {
            uint r = tid / 8, c = (tid % 8) * 4, gm = M / 8 * 8 + r;
            float4 v = gm < M ? *((device const float4*)(X + ulong(gm)*K + k0 + c)) : float4(0.0f);
            Xtail[r][c] = v.x; Xtail[r][c+1] = v.y;
            Xtail[r][c+2] = v.z; Xtail[r][c+3] = v.w;
        }
        // Four lanes share a block. Its 34-byte stride need not align to char4.
        const uint gn = n0 + tid / 4;
        float4 lo = float4(0.0f), hi = float4(0.0f);
        if (gn < N) {
            const ulong index = ulong(gn) * (K / BK) + k0 / BK;
            device const char* block = QW + index * 34;
            ushort sb = ushort(block[0] & 0xff) | (ushort(block[1] & 0xff) << 8);
            float d = float(as_type<half>(sb));
            device const packed_char4* q = (device const packed_char4*)(block + 2 + (tid % 4) * 8);
            lo = float4(char4(q[0])) * d;
            hi = float4(char4(q[1])) * d;
        }
        threadgroup packed_float4* dst = (threadgroup packed_float4*)(tile + tid * 8);
        dst[0] = packed_float4(lo);
        dst[1] = packed_float4(hi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each group owns all 32 columns, so no other group reloads its X rows.
        [[unroll]]
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a, b;
            load_q8_x(a, X, &Xtail[0][0], start,     k0 + kk, M, K);
            load_q8_x(b, X, &Xtail[0][0], start + 8, k0 + kk, M, K);
            [[unroll]]
            for (uint j = 0; j < 4; ++j) {
                simdgroup_float8x8 w;
                simdgroup_load(w, tile + 8 * j * BK + kk, BK, ulong2(0), true);
                simdgroup_multiply_accumulate(top[j], a, w, top[j]);
                simdgroup_multiply_accumulate(bottom[j], b, w, bottom[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The last K barrier frees the weight tile for two 16x32 results at a time.
    for (uint pair = 0; pair < 2; ++pair) {
        if (sg / 2 == pair) {
            threadgroup float* out = tile + (sg % 2) * 16 * BN;
            [[unroll]]
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(top[j], out + j * 8, BN);
                simdgroup_store(bottom[j], out + 8 * BN + j * 8, BN);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 32 * BN; i += 128) {
            uint r = m0 + pair * 32 + i / BN, c = n0 + i % BN;
            if (r < M && c < N) Y[ulong(r) * N + c] = tile[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif
