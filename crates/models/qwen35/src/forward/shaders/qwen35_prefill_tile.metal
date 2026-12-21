#include <metal_stdlib>
using namespace metal;

// Each SIMD group owns one query row. Its lanes own eight coordinates of all
// four heads. Even a padded row must help load the last group's K and V.
template <typename KV>
inline void prefill_tile(
    device const float* q, device const KV* keys, device const KV* values,
    device float* out, uint base, uint rows, uint cache_len,
    uint q_dim, uint kv_dim, float scale, uint2 group, uint tid,
    uint simd_id, uint lane, threadgroup KV* tile)
{
    const uint first = 8 * group.y;
    const uint row = first + simd_id;
    const uint end = min(cache_len, base + min(rows, first + 8u));
    const uint visible = row < rows ? min(cache_len, base + row + 1u) : 0u;
    const ulong q_offset = ulong(row) * q_dim + group.x * 1024u;
    const uint kv_offset = group.x * 256u;
    float4 query[8], acc[8];
    for (uint i = 0; i < 8; ++i) {
        acc[i] = float4(0.0f);
        if (row < rows) {
            for (uint h = 0; h < 4; ++h)
                query[i][h] = q[q_offset + h * 256 + i * 32 + lane];
        }
    }

    float4 peak = float4(-INFINITY), denom = float4(0.0f);
    for (uint p = 0; p < end; ) {
        const uint loaded = min(16u, end - p);
        const uint count = visible > p ? min(loaded, visible - p) : 0u;
        for (uint k = 0; k < loaded; ++k)
            tile[k * 256 + tid] = keys[ulong(p + k) * kv_dim + kv_offset + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 weights = float4(0.0f);
        if (count > 0) {
            float4 score = float4(-INFINITY);
            for (uint k = 0; k < count; ++k) {
                float4 part = float4(0.0f);
                for (uint i = 0; i < 8; ++i)
                    part += query[i] * float(tile[k * 256 + i * 32 + lane]);
                for (uint h = 0; h < 4; ++h) {
                    const float sum = simd_sum(part[h]);
                    if (lane == k) score[h] = sum * scale;
                }
            }
            float4 next;
            for (uint h = 0; h < 4; ++h)
                next[h] = max(peak[h], simd_max(score[h]));
            const float4 alpha = p == 0 ? float4(0.0f) : exp(peak - next);
            peak = next;
            if (lane < count) weights = exp(score - peak);
            for (uint h = 0; h < 4; ++h)
                denom[h] = alpha[h] * denom[h] + simd_sum(weights[h]);
            for (uint i = 0; i < 8; ++i) acc[i] *= alpha;
        }

        // K and V alias the same storage. Fence before each overwrite as well
        // as after each load, outside the row-local causal mask.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < loaded; ++k)
            tile[k * 256 + tid] = values[ulong(p + k) * kv_dim + kv_offset + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < count; ++k) {
            float4 w;
            for (uint h = 0; h < 4; ++h) w[h] = simd_broadcast(weights[h], k);
            for (uint i = 0; i < 8; ++i)
                acc[i] += w * float(tile[k * 256 + i * 32 + lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p += loaded;
    }

    if (row >= rows) return;
    for (uint i = 0; i < 8; ++i)
        for (uint h = 0; h < 4; ++h)
            out[q_offset + h * 256 + i * 32 + lane] =
                denom[h] > 0.0f ? acc[i][h] / denom[h] : 0.0f;
}

#define PREFILL_TILE(NAME, KV) \
kernel void NAME( \
    device const float* q [[buffer(0)]], device const KV* keys [[buffer(1)]], \
    device const KV* values [[buffer(2)]], device float* out [[buffer(3)]], \
    constant uint& base [[buffer(4)]], constant uint& rows [[buffer(5)]], \
    constant uint& cache_len [[buffer(6)]], constant uint& hd [[buffer(7)]], \
    constant uint& heads [[buffer(8)]], constant uint& kv_heads [[buffer(9)]], \
    constant uint& q_dim [[buffer(10)]], constant uint& kv_dim [[buffer(11)]], \
    constant float& scale [[buffer(12)]], uint2 group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) \
{ \
    if (hd != 256 || heads != 4 * kv_heads || group.x >= kv_heads) return; \
    threadgroup KV tile[16 * 256]; \
    prefill_tile(q, keys, values, out, base, rows, cache_len, q_dim, kv_dim, \
                 scale, group, tid, simd_id, lane, tile); \
}

PREFILL_TILE(prefill_attention_tile_g4, float)
PREFILL_TILE(prefill_attention_tile_g4_f16, half)
