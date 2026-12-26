// ===== Batch scatter Q and gate from interleaved q_proj output (Win 1) =====
// Processes num_tokens rows in one dispatch.
// Source: q[num_tokens, num_heads * 2 * head_dim] with (Q_h, gate_h) per head.
// Output: q_out[num_tokens, num_heads * head_dim], gate_out same shape.
kernel void scatter_q_gate_batch(
    device const float* qg_interleaved [[buffer(0)]],
    device float* q_out                [[buffer(1)]],
    device float* gate_out             [[buffer(2)]],
    constant uint& num_tokens          [[buffer(3)]],
    constant uint& num_heads           [[buffer(4)]],
    constant uint& head_dim            [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint q_dim = num_heads * head_dim;
    uint total = num_tokens * q_dim;
    if (gid >= total) return;

    uint t    = gid / q_dim;
    uint rem  = gid % q_dim;
    uint head = rem / head_dim;
    uint d    = rem % head_dim;

    // Source row: token t, head layout (Q_h, gate_h) per head in q_proj output.
    uint src_base = t * (2u * q_dim) + head * (2u * head_dim);
    q_out[gid]    = qg_interleaved[src_base + d];
    gate_out[gid] = qg_interleaved[src_base + head_dim + d];
}

// ===== Batch per-head RMS norm (Win 1) =====
// One threadgroup per (token, head) pair; same math as per_head_rms_norm.
kernel void per_head_rms_norm_batch(
    device float* x              [[buffer(0)]],
    device const float* gamma    [[buffer(1)]],
    constant uint& num_tokens    [[buffer(2)]],
    constant uint& num_heads     [[buffer(3)]],
    constant uint& head_dim      [[buffer(4)]],
    constant float& eps          [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]])
{
    if (gid >= num_tokens * num_heads) return;

    uint t    = gid / num_heads;
    uint head = gid % num_heads;
    uint base = t * (num_heads * head_dim) + head * head_dim;

    constexpr uint NORM_WG = 256;
    threadgroup float shared[NORM_WG];

    float local_sum = 0.0f;
    for (uint i = lid; i < head_dim; i += tgs) {
        float v = x[base + i];
        local_sum += v * v;
    }
    float rms = rms_inv_from_local_sum(shared, local_sum, lid, tgs, head_dim, eps);

    // Qwen3.5 shifted RMSNorm: same (1 + gamma) convention as per_head_rms_norm.
    for (uint i = lid; i < head_dim; i += tgs) {
        x[base + i] = x[base + i] * rms * (1.0f + gamma[i]);
    }
}

// ===== Batch stride-half partial RoPE (Win 1) =====
// Extends partial_rope_interleaved to num_tokens rows.
// RoPE absolute position for token t is base_pos + t, not chunk-local t.
kernel void partial_rope_batch(
    device float* x                 [[buffer(0)]],
    device const float* cos_tab     [[buffer(1)]],
    device const float* sin_tab     [[buffer(2)]],
    constant uint& num_tokens       [[buffer(3)]],
    constant uint& num_heads        [[buffer(4)]],
    constant uint& head_dim         [[buffer(5)]],
    constant uint& half_rope_dim    [[buffer(6)]],
    constant uint& base_pos         [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    uint total_pairs = num_tokens * num_heads * half_rope_dim;
    if (gid >= total_pairs) return;

    uint pair = gid % half_rope_dim;
    uint head = (gid / half_rope_dim) % num_heads;
    uint t    = gid / (num_heads * half_rope_dim);

    uint base    = t * (num_heads * head_dim) + head * head_dim;
    // Absolute position keeps RoPE consistent across chunk boundaries.
    uint cs_base = (base_pos + t) * half_rope_dim;

    float cos_val = cos_tab[cs_base + pair];
    float sin_val = sin_tab[cs_base + pair];

    // Stride-half pairing: (pair, half_rope_dim + pair), matching HF rotate_half.
    uint idx0 = base + pair;
    uint idx1 = base + half_rope_dim + pair;
    float x0 = x[idx0];
    float x1 = x[idx1];
    x[idx0] = x0 * cos_val - x1 * sin_val;
    x[idx1] = x0 * sin_val + x1 * cos_val;
}

// ===== Batch K/V cache store (Win 1) =====
// Copies num_tokens rows of K and V into cache buffers in one dispatch.
// Cache layout is token-major: cache[row * kv_dim + d] where row = base_pos + t.
kernel void copy_kv_cache_batch(
    device const float* k_src   [[buffer(0)]],
    device const float* v_src   [[buffer(1)]],
    device float* k_cache       [[buffer(2)]],
    device float* v_cache       [[buffer(3)]],
    constant uint& num_tokens   [[buffer(4)]],
    constant uint& kv_dim       [[buffer(5)]],
    constant uint& base_pos     [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = num_tokens * kv_dim;
    if (gid >= total) return;

    uint t = gid / kv_dim;
    uint d = gid % kv_dim;
    uint src = t * kv_dim + d;
    uint dst = (base_pos + t) * kv_dim + d;
    k_cache[dst] = k_src[src];
    v_cache[dst] = v_src[src];
}

// Variant that narrows f32 src → half dst for the f16 KV cache batch-write path.
kernel void copy_kv_cache_batch_f16(
    device const float* k_src   [[buffer(0)]],
    device const float* v_src   [[buffer(1)]],
    device half* k_cache        [[buffer(2)]],
    device half* v_cache        [[buffer(3)]],
    constant uint& num_tokens   [[buffer(4)]],
    constant uint& kv_dim       [[buffer(5)]],
    constant uint& base_pos     [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = num_tokens * kv_dim;
    if (gid >= total) return;

    uint t = gid / kv_dim;
    uint d = gid % kv_dim;
    uint src = t * kv_dim + d;
    uint dst = (base_pos + t) * kv_dim + d;
    k_cache[dst] = half(k_src[src]);
    v_cache[dst] = half(v_src[src]);
}

// ===== Batched causal prefill attention (Win 2) =====
// Replaces the per-token decode_attention loop for full-attention prefill chunks.
// Grid: [num_kv_heads, num_tokens, 1]. Threads: [256, 1, 1], eight SIMD groups of 32.
// One threadgroup per (kv_head, query_token) processes all Q heads in the GQA group, with the
// passes of DEFINE_DECODE_ATTENTION in qwen35.metal: a SIMD group scores one cache token at a
// time, its lanes reading consecutive elements of the key; the softmax holds one token per thread
// and reduces with SIMD max/sum; the value pass gives each SIMD group a share of the tile's tokens
// and a slice of the output dimensions, and the groups' partial sums are added once at the end.
// `build_pipelines` refuses a device whose SIMD groups are not 32 wide.
//
// KVT is the KV cache element type (float for f32 path, half for f16 path).
// GRP is the compile-time MAX_GRP specialization (4/6/8) — see the Rust-side
// `prefill_maxgrp_suffix` helper for how a loaded model's group_size selects
// among the g4/g6/g8 instantiations below.
// HD is the head size (256 or 64); at 256 the `HEAD_DIM < TILE_TOKENS` guards fold away.
#define DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(NAME, KVT, GRP, HD) \
kernel void NAME( \
    device const float* q          [[buffer(0)]], \
    device const KVT*   k_cache    [[buffer(1)]], \
    device const KVT*   v_cache    [[buffer(2)]], \
    device float* out              [[buffer(3)]], \
    constant uint& base_pos        [[buffer(4)]], \
    constant uint& num_tokens      [[buffer(5)]], \
    constant uint& cache_len_total [[buffer(6)]], \
    constant uint& head_dim        [[buffer(7)]], \
    constant uint& num_q_heads     [[buffer(8)]], \
    constant uint& num_kv_heads    [[buffer(9)]], \
    constant uint& q_dim           [[buffer(10)]], \
    constant uint& kv_dim          [[buffer(11)]], \
    constant float& scale          [[buffer(12)]], \
    uint3 gid3 [[threadgroup_position_in_grid]], \
    uint3 tgs3 [[threads_per_threadgroup]], \
    uint lane  [[thread_index_in_simdgroup]], \
    uint sg    [[simdgroup_index_in_threadgroup]]) \
{ \
    constexpr uint HEAD_DIM    = HD; \
    constexpr uint MAX_GRP     = GRP; \
    constexpr uint TILE_TOKENS = 256; \
    constexpr uint SIMD_W      = 32; \
    constexpr uint NSG         = TILE_TOKENS / SIMD_W; \
    constexpr uint PER_LANE    = HEAD_DIM / SIMD_W; \
    constexpr uint PV_PER_LANE = PER_LANE < 4 ? PER_LANE : 4; \
    constexpr uint DIM_PARTS   = PER_LANE / PV_PER_LANE; \
    constexpr uint TOK_PARTS   = NSG / DIM_PARTS; \
    static_assert(HEAD_DIM <= TILE_TOKENS, "one thread per output dimension"); \
    static_assert(HEAD_DIM % SIMD_W == 0, "the head size splits evenly across a SIMD group"); \
    static_assert(PER_LANE % PV_PER_LANE == 0 && NSG % DIM_PARTS == 0, "the value pass splits evenly"); \
    static_assert(TOK_PARTS * HEAD_DIM <= MAX_GRP * TILE_TOKENS, "the value partials fit the score buffer"); \
    if (tgs3.x != TILE_TOKENS) return; \
    const uint lid = sg * SIMD_W + lane; \
    if (head_dim != HEAD_DIM || num_kv_heads == 0) return; \
    const uint kvh = gid3.x; \
    const uint qt  = gid3.y; \
    if (kvh >= num_kv_heads || qt >= num_tokens) return; \
    if ((num_q_heads % num_kv_heads) != 0) return; \
    const uint group_size = num_q_heads / num_kv_heads; \
    if (group_size == 0 || group_size > MAX_GRP) return; \
    const uint qh_base = kvh * group_size; \
    const uint causal_len = min(cache_len_total, base_pos + qt + 1u); \
    if (causal_len == 0) { \
        if (HEAD_DIM < TILE_TOKENS && lid >= HEAD_DIM) return; \
        for (uint qi = 0; qi < group_size; qi++) { \
            out[qt * q_dim + (qh_base + qi) * HEAD_DIM + lid] = 0.0f; \
        } \
        return; \
    } \
    threadgroup float score_s[MAX_GRP * TILE_TOKENS]; \
    threadgroup float max_s  [MAX_GRP * NSG]; \
    threadgroup float sum_s  [MAX_GRP * NSG]; \
    const uint pv_dim0 = (sg % DIM_PARTS) * PV_PER_LANE; \
    const uint pv_tok0 = sg / DIM_PARTS; \
    float q_r[MAX_GRP][PER_LANE]; \
    float m_r[MAX_GRP]; \
    float l_r[MAX_GRP]; \
    float acc[MAX_GRP][PV_PER_LANE]; \
    for (uint qi = 0; qi < MAX_GRP; qi++) { \
        for (uint j = 0; j < PER_LANE; j++) { \
            q_r[qi][j] = 0.0f; \
            if (qi < group_size) q_r[qi][j] = q[qt * q_dim + (qh_base + qi) * HEAD_DIM + lane + j * SIMD_W]; \
        } \
        m_r[qi] = -INFINITY; \
        l_r[qi] = 0.0f; \
        for (uint j = 0; j < PV_PER_LANE; j++) acc[qi][j] = 0.0f; \
    } \
    for (uint tile_start = 0; tile_start < causal_len; tile_start += TILE_TOKENS) { \
        const uint tile_count = min(TILE_TOKENS, causal_len - tile_start); \
        for (uint t = sg; t < tile_count; t += NSG) { \
            const uint k_base = (tile_start + t) * kv_dim + kvh * HEAD_DIM + lane; \
            float k_r[PER_LANE]; \
            for (uint j = 0; j < PER_LANE; j++) k_r[j] = float(k_cache[k_base + j * SIMD_W]); \
            for (uint qi = 0; qi < MAX_GRP; qi++) { \
                if (qi < group_size) { \
                    float dot = 0.0f; \
                    for (uint j = 0; j < PER_LANE; j++) dot += q_r[qi][j] * k_r[j]; \
                    dot = simd_sum(dot); \
                    if (lane == 0) score_s[qi * TILE_TOKENS + t] = dot * scale; \
                } \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint qi = 0; qi < group_size; qi++) { \
            const float s = lid < tile_count ? score_s[qi * TILE_TOKENS + lid] : -INFINITY; \
            const float group_max = simd_max(s); \
            if (lane == 0) max_s[qi * NSG + sg] = group_max; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float alpha[MAX_GRP]; \
        for (uint qi = 0; qi < group_size; qi++) { \
            float tile_max = max_s[qi * NSG]; \
            for (uint g = 1; g < NSG; g++) tile_max = max(tile_max, max_s[qi * NSG + g]); \
            const float m_new = max(m_r[qi], tile_max); \
            alpha[qi] = isfinite(m_r[qi]) ? exp(m_r[qi] - m_new) : 0.0f; \
            m_r[qi] = m_new; \
            float e = 0.0f; \
            if (lid < tile_count) { \
                e = exp(score_s[qi * TILE_TOKENS + lid] - m_new); \
                score_s[qi * TILE_TOKENS + lid] = e; \
            } \
            const float group_sum = simd_sum(e); \
            if (lane == 0) sum_s[qi * NSG + sg] = group_sum; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint qi = 0; qi < MAX_GRP; qi++) { \
            if (qi < group_size) { \
                float tile_sum = 0.0f; \
                for (uint g = 0; g < NSG; g++) tile_sum += sum_s[qi * NSG + g]; \
                l_r[qi] = alpha[qi] * l_r[qi] + tile_sum; \
                for (uint j = 0; j < PV_PER_LANE; j++) acc[qi][j] *= alpha[qi]; \
            } \
        } \
        for (uint t = pv_tok0; t < tile_count; t += TOK_PARTS) { \
            const uint v_base = (tile_start + t) * kv_dim + kvh * HEAD_DIM + lane + pv_dim0 * SIMD_W; \
            float v_r[PV_PER_LANE]; \
            for (uint j = 0; j < PV_PER_LANE; j++) v_r[j] = float(v_cache[v_base + j * SIMD_W]); \
            for (uint qi = 0; qi < MAX_GRP; qi++) { \
                if (qi < group_size) { \
                    const float p = score_s[qi * TILE_TOKENS + t]; \
                    for (uint j = 0; j < PV_PER_LANE; j++) acc[qi][j] += p * v_r[j]; \
                } \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    for (uint qi = 0; qi < MAX_GRP; qi++) { \
        if (qi >= group_size) break; \
        for (uint j = 0; j < PV_PER_LANE; j++) score_s[pv_tok0 * HEAD_DIM + lane + (pv_dim0 + j) * SIMD_W] = acc[qi][j]; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (lid < HEAD_DIM) { \
            float sum = 0.0f; \
            for (uint g = 0; g < TOK_PARTS; g++) sum += score_s[g * HEAD_DIM + lid]; \
            const float dn = l_r[qi]; \
            out[qt * q_dim + (qh_base + qi) * HEAD_DIM + lid] = dn > 0.0f ? sum / dn : 0.0f; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
}

// g4/g6/g8: MAX_GRP specializations selected at pipeline-build time by the
// Rust-side `prefill_maxgrp_suffix(group_size)` helper. They differ only in the
// threadgroup memory they hold: g4/g6 leave out the rows that a smaller group
// never reaches.
DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(prefill_attention_batched_causal_g4,          float, 4, 256)
DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(prefill_attention_batched_causal_g4_f16,      half,  4, 256)
DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(prefill_attention_batched_causal_g6,          float, 6, 256)
DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(prefill_attention_batched_causal_g6_f16,      half,  6, 256)
DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(prefill_attention_batched_causal_g8,          float, 8, 256)
DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(prefill_attention_batched_causal_g8_f16,      half,  8, 256)
DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(prefill_attention_batched_causal_g4_hd64,     float, 4, 64)
DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(prefill_attention_batched_causal_g4_f16_hd64, half,  4, 64)
DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(prefill_attention_batched_causal_g6_hd64,     float, 6, 64)
DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(prefill_attention_batched_causal_g6_f16_hd64, half,  6, 64)
DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(prefill_attention_batched_causal_g8_hd64,     float, 8, 64)
DEFINE_PREFILL_ATTENTION_BATCHED_CAUSAL(prefill_attention_batched_causal_g8_f16_hd64, half,  8, 64)

// ===== GDN Chunked Prefill Scan (C=32 specialized) =====
// Implements chunked-parallel WY/UT scan for GatedDeltaNet prefill.
// Default path for 0.8B shape (kd=vd=128, 16 heads, ratio=1); opt-out via LATTICE_GDN_CHUNKED=0.
// Serial path (gdn_recurrence_fused) is the fallback for unsupported shapes or when opted out.

struct GdnChunkParams {
    uint  key_dim;         // 128
    uint  value_dim;       // 128
    uint  num_key_heads;   // 16
    uint  num_value_heads; // 16
    uint  hidden_size;     // 1024
    uint  q_total;         // num_key_heads * key_dim = 2048
    uint  v_offset;        // q_total * 2 = 4096
    uint  qkv_dim;         // 6144
    uint  output_dim;      // 2048
    uint  chunk_size;      // 32
    uint  n_tokens;
    uint  num_chunks;
    uint  active_chunk;
    float scale;           // 1/sqrt(128)
    float eps;             // rms_norm_eps
};

// Kernel 1: Conv1d+SiLU, Q/K L2-norm, beta, log_alpha, V for each (chunk, value_head).
// Grid: (num_chunks, num_value_heads, 1). Threads: (32, 4, 1) = 128 per TG.
// Each thread `tid` handles dim `tid` of Q, K, V (tid in [0,127]).
// kh = h / ratio for Q/K channel offsets; decay params (beta, a_log, dt_bias, in_proj_b/a) indexed by h.
kernel void gdn_chunk_materialize_c32(
    device float*       conv_buf    [[buffer(0)]],  // [qkv_dim, buf_len] rolling shift register
    device const float* gdn_qkv     [[buffer(1)]],  // [n_tokens, qkv_dim]
    device const float* conv_weight [[buffer(2)]],  // [qkv_dim, kernel_size]
    device const float* hidden_in   [[buffer(3)]],  // [n_tokens, hidden_size]
    device const half*  in_proj_b   [[buffer(4)]],  // [num_value_heads, hidden_size]
    device const half*  in_proj_a   [[buffer(5)]],  // [num_value_heads, hidden_size]
    device const float* a_log       [[buffer(6)]],  // [num_value_heads]
    device const float* dt_bias     [[buffer(7)]],  // [num_value_heads]
    device float*       out_q       [[buffer(8)]],  // [num_chunks, num_value_heads, C, key_dim]
    device float*       out_k       [[buffer(9)]],  // [num_chunks, num_value_heads, C, key_dim]
    device float*       out_v       [[buffer(10)]], // [num_chunks, num_value_heads, C, value_dim]
    device float*       out_bla     [[buffer(11)]], // [num_chunks, num_value_heads, C, 2]
    constant GdnChunkParams& p      [[buffer(12)]],
    uint3 tgpig    [[threadgroup_position_in_grid]],
    uint  simd_lane [[thread_index_in_simdgroup]],
    uint  sgitg    [[simdgroup_index_in_threadgroup]])
{
    uint chunk_idx = tgpig.x;
    uint h         = tgpig.y;
    if (chunk_idx >= p.num_chunks || h >= p.num_value_heads) return;

    uint tid = sgitg * 32u + simd_lane;
    uint kd  = p.key_dim;
    uint vd  = p.value_dim;
    uint hd  = p.hidden_size;
    constexpr uint ks      = 4u;
    constexpr uint buf_len = ks - 1u;  // 3

    uint ratio      = p.num_value_heads / p.num_key_heads;
    uint kh         = h / ratio;  // Q/K use key-head index; decay params use h
    uint chunk_base = chunk_idx * p.chunk_size;
    uint ci         = min(p.chunk_size, p.n_tokens - chunk_base);
    uint chunk_head = chunk_idx * p.num_value_heads + h;

    // Channel offset for this thread in the QKV buffer layout
    uint q_ch = kh * kd + tid;
    uint k_ch = p.q_total + kh * kd + tid;
    uint v_ch = p.v_offset + h * vd + tid;

    device const half* wb = in_proj_b + h * hd;
    device const half* wa = in_proj_a + h * hd;

    // Per row and SIMD group: |Q|^2, |K|^2, and the two gate projections.
    threadgroup float4 partials[4][32];
    float q_rows[32];
    float k_rows[32];

    for (uint j = 0u; j < ci; j++) {
        uint global_row = chunk_base + j;
        uint head_row   = chunk_head * p.chunk_size + j;

        // Depthwise conv1d+SiLU for Q, K, V channels of this thread
        float q_raw = 0.0f, k_raw = 0.0f, v_raw = 0.0f;
        for (uint tap = 0u; tap < ks; tap++) {
            int src = (int)(global_row + tap) - (int)buf_len;
            float xq, xk, xv;
            if (src < 0) {
                uint bi = global_row + tap;
                xq = conv_buf[q_ch * buf_len + bi];
                xk = conv_buf[k_ch * buf_len + bi];
                xv = conv_buf[v_ch * buf_len + bi];
            } else {
                uint sr = (uint)src;
                xq = gdn_qkv[sr * p.qkv_dim + q_ch];
                xk = gdn_qkv[sr * p.qkv_dim + k_ch];
                xv = gdn_qkv[sr * p.qkv_dim + v_ch];
            }
            q_raw += xq * conv_weight[q_ch * ks + tap];
            k_raw += xk * conv_weight[k_ch * ks + tap];
            v_raw += xv * conv_weight[v_ch * ks + tap];
        }
        // SiLU: x / (1 + exp(-x))
        float q_silu = q_raw / (1.0f + exp(-q_raw));
        float k_silu = k_raw / (1.0f + exp(-k_raw));
        float v_silu = v_raw / (1.0f + exp(-v_raw));
        q_rows[j] = q_silu;
        k_rows[j] = k_silu;
        out_v[head_row * vd + tid] = v_silu;

        // hidden[j] @ in_proj_b[h] and hidden[j] @ in_proj_a[h]
        device const float* hr = hidden_in + global_row * hd;
        float bp = 0.0f, ap = 0.0f;
        for (uint i = tid; i < hd; i += 128u) {
            bp += float(wb[i]) * hr[i];
            ap += float(wa[i]) * hr[i];
        }
        float4 row = simd_sum(float4(q_silu * q_silu, k_silu * k_silu, bp, ap));
        if (simd_lane == 0) partials[sgitg][j] = row;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < ci; j++) {
        uint head_row = chunk_head * p.chunk_size + j;
        float4 s = 0.0f;
        for (uint si = 0u; si < 4u; si++) s += partials[si][j];

        // L2 normalize Q and K.
        // ADR-080 C1 fail-closed (#850): assign 0.0f to the whole vector directly on an
        // invalid (non-finite) norm, never `value * guarded_zero_reciprocal`
        // (NaN * 0.0f == NaN under IEEE-754).
        out_q[head_row * kd + tid] = isfinite(s.x) ? (q_rows[j] * rsqrt(s.x + GDN_QK_NORM_EPS)) : 0.0f;
        out_k[head_row * kd + tid] = isfinite(s.y) ? (k_rows[j] * rsqrt(s.y + GDN_QK_NORM_EPS)) : 0.0f;

        // One thread writes the two gates of a row.
        if (tid == j) {
            // Beta = sigmoid(hidden[j] @ in_proj_b[h])  — per value head
            out_bla[head_row * 2u] = 1.0f / (1.0f + exp(-s.z));

            // Log-alpha = -exp(a_log[h]) * softplus(hidden[j] @ in_proj_a[h] + dt_bias[h])  — per value head
            float a  = exp(a_log[h]);
            float sp = gdn_softplus(s.w + dt_bias[h]);
            // Floor the per-token log-decay so the chunked cumulative-log scan stays
            // closed under saturated decay.  An overflowing decay product drives -a*sp to
            // -inf; the prefix-log differences in gdn_chunk_solve_c32 then form
            // -inf - -inf = NaN and poison all downstream GDN state (gamma_logs, qk_l,
            // k_right, S_all).  The serial recurrence maps the same input to
            // g = exp(-inf) = 0 (a finite full reset).  -88 reproduces that
            // (exp(-88) ~ 6e-39 ~ 0) while keeping the cumsum and its differences
            // finite; it only ever clamps values whose exp is already ~0, so finite
            // inputs are bit-unchanged.  fmax (not max) also sanitises a NaN from
            // exp(a_log)=inf * sp=0.  Mirrored by GDN_LOG_ALPHA_FLOOR in the CPU
            // algebra regression test.
            out_bla[head_row * 2u + 1u] = fmax(-a * sp, -88.0f);
        }
    }

    // Conv-buf update removed from this kernel to eliminate the read/write race
    // (MAJ-2 fix): chunk 0 reads conv_buf while the last chunk was writing it in
    // the same all-chunks dispatch.  The update is now done in a separate
    // gdn_chunk_conv_buf_update_c32 dispatch that runs after this one completes.
}

// Kernel 1b: Update rolling conv buffer after the all-chunks materialize dispatch completes.
// Dispatched with a (1, num_value_heads, 1) grid — single-threadgroup, one dispatch after
// gdn_chunk_materialize_c32.  Reads conv_buf only from the pre-prefill taps (final_src < 0)
// or from gdn_qkv (final_src >= 0); no other threadgroup reads or writes conv_buf at the
// same time, so there is no race.  Thread (32, 4, 1) = 128 per TG, same width as materialize.
kernel void gdn_chunk_conv_buf_update_c32(
    device float*       conv_buf    [[buffer(0)]],  // [qkv_dim, buf_len] rolling shift register
    device const float* gdn_qkv    [[buffer(1)]],  // [n_tokens, qkv_dim]
    constant GdnChunkParams& p     [[buffer(2)]],
    uint3 tgpig    [[threadgroup_position_in_grid]],
    uint3 tpitg    [[thread_position_in_threadgroup]])
{
    // tgpig.x is always 0 (grid is (1, num_value_heads, 1)).
    uint h   = tgpig.y;
    if (h >= p.num_value_heads) return;

    uint tid = tpitg.y * 32u + tpitg.x;
    uint kd  = p.key_dim;
    uint vd  = p.value_dim;
    constexpr uint ks      = 4u;
    constexpr uint buf_len = ks - 1u;  // 3

    uint kh   = h;  // ratio=1 for 0.8B
    uint q_ch = kh * kd + tid;
    uint k_ch = p.q_total + kh * kd + tid;
    uint v_ch = p.v_offset + h * vd + tid;

    // Only write for valid channel lanes (128 total threads; kd=vd=128).
    if (tid >= kd) return;

    for (uint t = 0u; t < buf_len; t++) {
        int final_src = (int)p.n_tokens + (int)t - (int)buf_len;
        float xq, xk, xv;
        if (final_src < 0) {
            // Still within the pre-prefill taps that were snapshotted before materialize ran.
            // Read from the OLD conv_buf positions — no other kernel is modifying these now.
            uint bi = (uint)((int)buf_len + final_src);
            xq = conv_buf[q_ch * buf_len + bi];
            xk = conv_buf[k_ch * buf_len + bi];
            xv = conv_buf[v_ch * buf_len + bi];
        } else {
            uint sr = (uint)final_src;
            xq = gdn_qkv[sr * p.qkv_dim + q_ch];
            xk = gdn_qkv[sr * p.qkv_dim + k_ch];
            xv = gdn_qkv[sr * p.qkv_dim + v_ch];
        }
        conv_buf[q_ch * buf_len + t] = xq;
        conv_buf[k_ch * buf_len + t] = xk;
        conv_buf[v_ch * buf_len + t] = xv;
    }
}

// Kernel 2: Compute log-gamma, KKT, QKT*L, W/U forward substitution, K_right.
// Grid: (num_chunks, num_value_heads, 1). Threads: (32, 4, 1) = 128 per TG.
// The products come first; the forward substitution is sequential over j, parallel over dim `tid`.
kernel void gdn_chunk_solve_c32(
    device const float* q          [[buffer(0)]],  // [chunks, heads, C, key_dim]
    device const float* k          [[buffer(1)]],  // [chunks, heads, C, key_dim]
    device const float* v_in       [[buffer(2)]],  // [chunks, heads, C, value_dim]
    device const float* bla        [[buffer(3)]],  // [chunks, heads, C, 2] beta+log_alpha
    device float*       gamma      [[buffer(4)]],  // [chunks, heads, C] log cumulative gamma
    device float*       gamma_end  [[buffer(5)]],  // [chunks, heads]
    device float*       kkt_out    [[buffer(6)]],  // [chunks, heads, C, C]
    device float*       qk_l       [[buffer(7)]],  // [chunks, heads, C, C]
    device float*       out_w      [[buffer(8)]],  // [chunks, heads, C, key_dim]
    device float*       out_u      [[buffer(9)]],  // [chunks, heads, C, value_dim]
    device float*       k_right    [[buffer(10)]], // [chunks, heads, C, key_dim]
    constant GdnChunkParams& p     [[buffer(11)]],
    uint3 tgpig    [[threadgroup_position_in_grid]],
    uint3 tpitg    [[thread_position_in_threadgroup]],
    uint  simd_lane [[thread_index_in_simdgroup]],
    uint  sgitg    [[simdgroup_index_in_threadgroup]])
{
    uint chunk_idx = tgpig.x;
    uint h         = tgpig.y;
    if (chunk_idx >= p.num_chunks || h >= p.num_value_heads) return;

    uint tid = tpitg.y * 32u + tpitg.x;
    uint kd  = p.key_dim;
    uint vd  = p.value_dim;

    uint chunk_base = chunk_idx * p.chunk_size;
    uint ci         = min(p.chunk_size, p.n_tokens - chunk_base);
    uint chunk_head = chunk_idx * p.num_value_heads + h;

    // The lower triangle of the chunk's K K^T and Q K^T, one partial sum per SIMD group.
    threadgroup float2 partials[4][32 * 33 / 2];
    threadgroup float  kkt[32][32];
    threadgroup float  decay[32][32];

    // Phase 1: Compute log-gamma cumsum (same for all threads; stored log-form)
    float gamma_logs[32];
    float log_g = 0.0f;
    for (uint j = 0u; j < ci; j++) {
        uint hr = chunk_head * p.chunk_size + j;
        log_g += bla[hr * 2u + 1u];
        gamma_logs[j] = log_g;
    }
    float log_ge = (ci > 0u) ? gamma_logs[ci - 1u] : 0.0f;

    if (tid == 0u) {
        for (uint j = 0u; j < ci; j++) {
            gamma[chunk_head * p.chunk_size + j] = gamma_logs[j];
        }
        gamma_end[chunk_head] = log_ge;
    }

    // Phase 2: every K K^T and Q K^T entry on or below the diagonal. None depends on W or U.
    // Each SIMD group sums its 32 dimensions.
    uint row0 = chunk_head * p.chunk_size;
    for (uint j = 0u; j < ci; j++) {
        float k_j_lane = k[(row0 + j) * kd + tid];
        float q_j_lane = q[(row0 + j) * kd + tid];
        uint  tri      = j * (j + 1u) / 2u;
        for (uint kk = 0u; kk <= j; kk++) {
            float k_k     = k[(row0 + kk) * kd + tid];
            float q_k_dot = simd_sum(q_j_lane * k_k);
            float k_k_dot = simd_sum(k_j_lane * k_k);
            if (simd_lane == 0u) partials[sgitg][tri + kk] = float2(k_k_dot, q_k_dot);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One thread per entry adds the four partial sums: column `simd_lane`, every fourth row.
    for (uint j = sgitg; j < ci; j += 4u) {
        uint kk = simd_lane;
        if (kk > j) continue;
        float sk = 0.0f;
        float sq = 0.0f;
        for (uint si = 0u; si < 4u; si++) {
            float2 pair = partials[si][j * (j + 1u) / 2u + kk];
            sk += pair.x;
            sq += pair.y;
        }
        float l_jk = exp(gamma_logs[j] - gamma_logs[kk]);
        kkt[j][kk]   = sk;
        decay[j][kk] = l_jk;
        kkt_out[(row0 + j) * p.chunk_size + kk] = sk;
        qk_l[(row0 + j) * p.chunk_size + kk]    = kk == j ? sq : sq * l_jk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: forward substitution for W and U. A dimension reads only its own earlier rows.
    float w_rows[32];
    float u_rows[32];
    for (uint j = 0u; j < ci; j++) {
        uint  hr_j     = row0 + j;
        float beta_j   = bla[hr_j * 2u];
        float k_j_lane = k[hr_j * kd + tid];
        float w_lane   = beta_j * k_j_lane;
        float u_lane   = beta_j * v_in[hr_j * vd + tid];
        for (uint kk = 0u; kk < j; kk++) {
            float kkt_val = kkt[j][kk];
            w_lane -= beta_j * kkt_val * w_rows[kk];
            u_lane = fma(-((beta_j * kkt_val) * decay[j][kk]), u_rows[kk], u_lane);
        }
        w_rows[j] = w_lane;
        u_rows[j] = u_lane;
        out_w[hr_j * kd + tid]   = w_lane;
        out_u[hr_j * vd + tid]   = u_lane;
        k_right[hr_j * kd + tid] = exp(log_ge - gamma_logs[j]) * k_j_lane;
    }
}

// Kernel 3: Compute R = U - gamma * W @ S0^T, raw_out = (Q@S0^T * gamma + QKL @ R) * scale.
// Dispatched per-chunk in sequential order.
// Grid: (ceil(vd/32), num_value_heads, 1). Threads: (32, 4, 1) = 128 per TG.
// A SIMD group owns eight value dimensions and shares nothing with the others. Its lanes split the
// key dimensions (stride 32) and then the rows of the chunk.
// Written for 128 key dimensions and a value size that is a multiple of eight. The only guard is
// `supports_gdn_chunked_prefill`; do not widen it without changing this kernel.
kernel void gdn_chunk_residual_output_c32(
    device const float* S_all      [[buffer(0)]],  // [num_value_heads, vd, kd] value-major
    device const float* q          [[buffer(1)]],  // [chunks, heads, C, key_dim]
    device const float* w_sc       [[buffer(2)]],  // [chunks, heads, C, key_dim]
    device const float* u_sc       [[buffer(3)]],  // [chunks, heads, C, value_dim]
    device const float* gamma      [[buffer(4)]],  // [chunks, heads, C] log-form
    device const float* qk_l       [[buffer(5)]],  // [chunks, heads, C, C]
    device float*       out_r      [[buffer(6)]],  // [chunks, heads, C, value_dim]
    device float*       raw_out    [[buffer(7)]],  // [n_tokens, output_dim] scaled
    constant GdnChunkParams& p     [[buffer(8)]],
    uint3 tgpig    [[threadgroup_position_in_grid]],
    uint  lane     [[thread_index_in_simdgroup]],
    uint  sgitg    [[simdgroup_index_in_threadgroup]])
{
    uint kd        = p.key_dim;
    uint vd        = p.value_dim;
    uint v0        = tgpig.x * 32u + sgitg * 8u;
    uint h         = tgpig.y;
    uint chunk_idx = p.active_chunk;
    if (v0 >= vd || h >= p.num_value_heads) return;

    uint chunk_base = chunk_idx * p.chunk_size;
    uint ci         = min(p.chunk_size, p.n_tokens - chunk_base);
    uint row0       = (chunk_idx * p.num_value_heads + h) * p.chunk_size;

    // This lane's key dimensions of the eight state rows, one row per component.
    float4 s_lo[4], s_hi[4];
    for (uint part = 0u; part < 4u; part++) {
        device const float* s = S_all + (h * vd + v0) * kd + part * 32u + lane;
        s_lo[part] = float4(s[0], s[kd], s[2u * kd], s[3u * kd]);
        s_hi[part] = float4(s[4u * kd], s[5u * kd], s[6u * kd], s[7u * kd]);
    }

    // Every lane sees the residual of each row, so lane `j` can sum the output of row `j`.
    float  gamma_own = 0.0f;
    float4 q_own_lo = 0.0f, q_own_hi = 0.0f;
    float4 intra_lo = 0.0f, intra_hi = 0.0f;
    for (uint r = 0u; r < ci; r++) {
        uint  head_row = row0 + r;
        float gamma_r  = exp(gamma[head_row]);
        device const float* w_row = w_sc + head_row * kd + lane;
        device const float* q_row = q + head_row * kd + lane;
        float4 w_lo = 0.0f, w_hi = 0.0f;
        float4 q_lo = 0.0f, q_hi = 0.0f;
        for (uint part = 0u; part < 4u; part++) {
            float wk = w_row[part * 32u];
            float qk = q_row[part * 32u];
            w_lo += wk * s_lo[part];
            w_hi += wk * s_hi[part];
            q_lo += qk * s_lo[part];
            q_hi += qk * s_hi[part];
        }
        w_lo = simd_sum(w_lo);
        w_hi = simd_sum(w_hi);
        q_lo = simd_sum(q_lo);
        q_hi = simd_sum(q_hi);

        device const float4* u_row = (device const float4*)(u_sc + head_row * vd + v0);
        float4 r_lo = u_row[0] - gamma_r * w_lo;
        float4 r_hi = u_row[1] - gamma_r * w_hi;
        if (lane == 0u) {
            device float4* r_row = (device float4*)(out_r + head_row * vd + v0);
            r_row[0] = r_lo;
            r_row[1] = r_hi;
        }
        if (lane == r) {
            gamma_own = gamma_r;
            q_own_lo  = q_lo;
            q_own_hi  = q_hi;
        }
        if (lane >= r && lane < ci) {
            float mix = qk_l[(row0 + lane) * p.chunk_size + r];
            intra_lo += mix * r_lo;
            intra_hi += mix * r_hi;
        }
    }
    if (lane < ci) {
        device float4* o = (device float4*)(raw_out + (chunk_base + lane) * p.output_dim + h * vd + v0);
        o[0] = fma(float4(gamma_own), q_own_lo, intra_lo) * p.scale;
        o[1] = fma(float4(gamma_own), q_own_hi, intra_hi) * p.scale;
    }
}

// Kernel 4: S_end = gamma_end * S0 + R^T @ K_right (outer-product state update).
// Dispatched per-chunk in sequential order after gdn_chunk_residual_output_c32.
// Grid: (ceil(vd/8), num_value_heads, 1). Threads: (32, 4, 1) = 128 per TG, one per key dimension.
// Written for 128 key dimensions and a value size that is a multiple of eight. The only guard is
// `supports_gdn_chunked_prefill`; do not widen it without changing this kernel.
kernel void gdn_chunk_state_update_c32(
    device float*       S_all      [[buffer(0)]],  // [num_value_heads, vd, kd] read/write
    device const float* r_sc       [[buffer(1)]],  // [chunks, heads, C, value_dim]
    device const float* k_right    [[buffer(2)]],  // [chunks, heads, C, key_dim]
    device const float* gamma_end  [[buffer(3)]],  // [chunks, heads]
    constant GdnChunkParams& p     [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sgitg [[simdgroup_index_in_threadgroup]])
{
    uint kd        = p.key_dim;
    uint vd        = p.value_dim;
    uint k         = sgitg * 32u + lane;
    uint v0        = tgpig.x * 8u;
    uint h         = tgpig.y;
    uint chunk_idx = p.active_chunk;
    if (h >= p.num_value_heads || k >= kd || v0 >= vd) return;

    uint chunk_base = chunk_idx * p.chunk_size;
    uint ci         = min(p.chunk_size, p.n_tokens - chunk_base);
    uint chunk_head = chunk_idx * p.num_value_heads + h;

    // Eight state rows at key dimension `k`, one row per component.
    device float* s = S_all + (h * vd + v0) * kd + k;
    float  g_end = exp(gamma_end[chunk_head]);
    float4 lo = g_end * float4(s[0], s[kd], s[2u * kd], s[3u * kd]);
    float4 hi = g_end * float4(s[4u * kd], s[5u * kd], s[6u * kd], s[7u * kd]);
    for (uint j = 0u; j < ci; j++) {
        uint  hr  = chunk_head * p.chunk_size + j;
        float krj = k_right[hr * kd + k];
        device const float4* r_row = (device const float4*)(r_sc + hr * vd + v0);
        lo = fma(r_row[0], krj, lo);
        hi = fma(r_row[1], krj, hi);
    }
    s[0]       = lo.x;
    s[kd]      = lo.y;
    s[2u * kd] = lo.z;
    s[3u * kd] = lo.w;
    s[4u * kd] = hi.x;
    s[5u * kd] = hi.y;
    s[6u * kd] = hi.z;
    s[7u * kd] = hi.w;
}

// Kernel 5: Per-token per-head RMS norm + gated SiLU; overwrites gdn_z output.
// Grid: (n_tokens, num_value_heads, 1). Threads: (128, 1, 1).
kernel void gdn_chunk_norm_silu_c32(
    device const float* raw_out    [[buffer(0)]],  // [n_tokens, output_dim]
    device const float* gdn_z_in   [[buffer(1)]],  // [n_tokens, output_dim] Z gate input
    device const float* norm_w     [[buffer(2)]],  // [value_dim]
    device float*       gdn_z_out  [[buffer(3)]],  // [n_tokens, output_dim]
    constant GdnChunkParams& p     [[buffer(4)]],
    uint3 tgpig    [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint  simd_lane [[thread_index_in_simdgroup]],
    uint  sgitg    [[simdgroup_index_in_threadgroup]])
{
    uint row = tgpig.x;
    uint h   = tgpig.y;
    if (row >= p.n_tokens || h >= p.num_value_heads) return;

    uint vd  = p.value_dim;
    uint base = row * p.output_dim + h * vd;
    float x  = (tid < vd) ? raw_out[base + tid] : 0.0f;

    threadgroup float sg_buf[4];

    float sq = simd_sum(x * x);
    if (simd_lane == 0) sg_buf[sgitg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint si = 0u; si < 4u; si++) s += sg_buf[si];
        sg_buf[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt(sg_buf[0] / float(vd) + p.eps);

    if (tid < vd) {
        float normed  = x * inv_rms * norm_w[tid];
        float z       = gdn_z_in[base + tid];
        float silu_z  = z / (1.0f + exp(-z));
        gdn_z_out[base + tid] = normed * silu_z;
    }
}
