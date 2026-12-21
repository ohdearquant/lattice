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
    constexpr uint BN_PAD = 40;
    constexpr uint THREADS = 128;
    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint nb = K / 32;
    const uint row_bytes = nb * 34;
    // Complete X fragments load directly. Only the last partial group of eight needs padding.
    threadgroup float Xtail[8][32];
    threadgroup float Wtg[32][40];
    threadgroup float Ytg[32][16];
    const uint sg_m_base = (sg / 2) * 32;
    const uint sg_n_base = (sg % 2) * 16;
    const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc00 = zero, acc01 = zero, acc10 = zero, acc11 = zero;
    simdgroup_float8x8 acc20 = zero, acc21 = zero, acc30 = zero, acc31 = zero;
    for (uint k0 = 0; k0 < K; k0 += BK) {
        const uint kb = k0 / 32;
        if (M % 8 != 0 && tg.y == M / BM && tid < 64) {
            uint r = tid / 8, c = (tid % 8) * 4, gm = M / 8 * 8 + r;
            float4 v = gm < M ? *((device const float4*)(X + ulong(gm)*K + k0 + c)) : float4(0.0f);
            Xtail[r][c] = v.x; Xtail[r][c+1] = v.y;
            Xtail[r][c+2] = v.z; Xtail[r][c+3] = v.w;
        }
        for (uint i = tid; i < BN * BK; i += THREADS) {
            uint ni = i / BK, ki = i % BK, gn = n0 + ni;
            float w = 0.0f;
            if (gn < N) {
                device const char* block = QW + ulong(gn) * row_bytes + kb * 34;
                ushort sb = ushort(block[0] & 0xff) | (ushort(block[1] & 0xff) << 8);
                w = float(block[2 + ki]) * float(as_type<half>(sb));
            }
            Wtg[ki][ni] = w;
        }
        for (uint i = tid; i < BK*8; i += THREADS) {
            uint kk=i/8; uint pn=BN+(i%8); Wtg[kk][pn]=0.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        [[unroll]]
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0,a1,a2,a3,b0,b1;
            const uint start = m0 + sg_m_base;
            load_q8_x(a0, X, &Xtail[0][0], start,      k0+kk, M, K);
            load_q8_x(a1, X, &Xtail[0][0], start + 8,  k0+kk, M, K);
            load_q8_x(a2, X, &Xtail[0][0], start + 16, k0+kk, M, K);
            load_q8_x(a3, X, &Xtail[0][0], start + 24, k0+kk, M, K);
            simdgroup_load(b0,&Wtg[kk][sg_n_base+0],BN_PAD);
            simdgroup_load(b1,&Wtg[kk][sg_n_base+8],BN_PAD);
            simdgroup_multiply_accumulate(acc00,a0,b0,acc00);
            simdgroup_multiply_accumulate(acc01,a0,b1,acc01);
            simdgroup_multiply_accumulate(acc10,a1,b0,acc10);
            simdgroup_multiply_accumulate(acc11,a1,b1,acc11);
            simdgroup_multiply_accumulate(acc20,a2,b0,acc20);
            simdgroup_multiply_accumulate(acc21,a2,b1,acc21);
            simdgroup_multiply_accumulate(acc30,a3,b0,acc30);
            simdgroup_multiply_accumulate(acc31,a3,b1,acc31); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint ssg = 0; ssg < 4; ssg++) {
        if (sg == ssg) {
            simdgroup_store(acc00,&Ytg[ 0][0],16); simdgroup_store(acc01,&Ytg[ 0][8],16);
            simdgroup_store(acc10,&Ytg[ 8][0],16); simdgroup_store(acc11,&Ytg[ 8][8],16);
            simdgroup_store(acc20,&Ytg[16][0],16); simdgroup_store(acc21,&Ytg[16][8],16);
            simdgroup_store(acc30,&Ytg[24][0],16); simdgroup_store(acc31,&Ytg[24][8],16); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint smb=(ssg/2)*32; uint snb=(ssg%2)*16;
        for (uint i = tid; i < 512; i += THREADS) {
            uint lm=i/16; uint ln=i%16;
            uint gm=m0+smb+lm; uint gn=n0+snb+ln;
            if(gm<M&&gn<N){Y[gm*N+gn]=Ytg[lm][ln];} }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif
