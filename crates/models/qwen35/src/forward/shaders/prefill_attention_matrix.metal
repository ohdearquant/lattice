#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Causal prefill attention as products of 8x8 matrices, for head size 256.
// Grid: [num_q_heads, ceil(num_tokens / 8), 1]. Threads: [128, 1, 1], four SIMD groups of 32.
// The bindings are those of `prefill_attention_batched_causal_*` in qwen35_prefill.metal, except
// that the number of visible keys is base_pos + num_tokens and binding 6 is not read.
//
// A threadgroup computes one query head for eight consecutive rows, and each SIMD group holds 64
// of the 256 dimensions. All eight rows see the keys before `full`: these go through in tiles of
// 32, scores as Q K^T and outputs as P V, with an online softmax over the tiles. The keys from
// `full` on, at most 39, are taken first and one at a time, because each row sees a different
// number of them.
//
// When num_tokens is not a multiple of eight, the last block starts at num_tokens - 8 and leaves
// the rows that the block before it writes. The caller gives at least eight rows and refuses a
// device whose SIMD groups are not 32 wide.
template <typename KVT>
kernel void prefill_attention_matrix(
    device const float* q        [[buffer(0)]],
    device const KVT* k_cache    [[buffer(1)]],
    device const KVT* v_cache    [[buffer(2)]],
    device float* out            [[buffer(3)]],
    constant uint& base_pos      [[buffer(4)]],
    constant uint& num_tokens    [[buffer(5)]],
    constant uint& head_dim      [[buffer(7)]],
    constant uint& num_q_heads   [[buffer(8)]],
    constant uint& num_kv_heads  [[buffer(9)]],
    constant uint& q_dim         [[buffer(10)]],
    constant uint& kv_dim        [[buffer(11)]],
    constant float& scale        [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint HEAD_DIM = 256;
    constexpr uint ROWS     = 8;
    constexpr uint TILE     = 32;                 // keys in a tile
    constexpr uint SIMD_W   = 32;
    constexpr uint NSG      = 4;
    constexpr uint SG_DIM   = HEAD_DIM / NSG;     // dimensions a SIMD group holds
    constexpr uint DIM_MATS = SG_DIM / 8;
    constexpr uint PER_LANE = SG_DIM / SIMD_W;
    constexpr uint KEY_MATS = TILE / 8;
    constexpr uint BATCH    = 4;                  // dimension matrices loaded before their use
    constexpr uint TAIL     = TILE + ROWS;        // room for the keys from `full` on
    if (head_dim != HEAD_DIM || num_tokens < ROWS || num_kv_heads == 0) return;

    const uint kv_head = gid.x / (num_q_heads / num_kv_heads);
    const uint own_row = gid.y * ROWS;
    const uint first   = min(own_row, num_tokens - ROWS);
    const uint full    = (base_pos + first) / TILE * TILE;
    const uint tail    = base_pos + first + ROWS - full;
    device const float* q_sg = q + first * q_dim + gid.x * HEAD_DIM + sg * SG_DIM;
    device const KVT* k_sg = k_cache + kv_head * HEAD_DIM + sg * SG_DIM;
    device const KVT* v_sg = v_cache + kv_head * HEAD_DIM + sg * SG_DIM;

    // Each SIMD group's share of the scores. The tiles alternate between two banks, so a group may
    // still read one tile while another writes the next, and a tile needs one threadgroup barrier.
    threadgroup float part[2 * NSG * ROWS * TILE];
    threadgroup float prob_sg[NSG][ROWS][TAIL];
    threadgroup float diag_sg[NSG][ROWS][ROWS];
    threadgroup float (&prob)[ROWS][TAIL] = prob_sg[sg];
    threadgroup float (&diag)[ROWS][ROWS] = diag_sg[sg];

    // In the tiles four lanes share a row of the block, each with eight of its 32 keys.
    const uint row = lane / 4;
    const uint key0 = (lane % 4) * 8;
    float row_max = -INFINITY;
    float row_sum = 0.0f;
    simdgroup_float8x8 acc[DIM_MATS];
    const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    {
        float q_r[ROWS][PER_LANE];
        float out_r[ROWS][PER_LANE];
        for (uint r = 0; r < ROWS; r++) {
            for (uint j = 0; j < PER_LANE; j++) {
                q_r[r][j] = q_sg[r * q_dim + lane + j * SIMD_W];
                out_r[r][j] = 0.0f;
            }
        }
        for (uint t = 0; t < tail; t++) {
            float k_r[PER_LANE];
            for (uint j = 0; j < PER_LANE; j++) k_r[j] = float(k_sg[(full + t) * kv_dim + lane + j * SIMD_W]);
            for (uint r = 0; r < ROWS; r++) {
                float dot = 0.0f;
                for (uint j = 0; j < PER_LANE; j++) dot += q_r[r][j] * k_r[j];
                dot = simd_sum(dot);
                if (lane == 0) part[(sg * ROWS + r) * TAIL + t] = dot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < ROWS; r++) {
            const uint visible = base_pos + first + r + 1 - full;
            float s[2] = {-INFINITY, -INFINITY};
            for (uint i = 0; i < 2; i++) {
                const uint t = lane + i * SIMD_W;
                if (t < visible) {
                    s[i] = 0.0f;
                    for (uint g = 0; g < NSG; g++) s[i] += part[(g * ROWS + r) * TAIL + t];
                    s[i] *= scale;
                }
            }
            const float tail_max = simd_max(max(s[0], s[1]));
            float sum = 0.0f;
            for (uint i = 0; i < 2; i++) {
                const uint t = lane + i * SIMD_W;
                if (t < visible) {
                    const float e = exp(s[i] - tail_max);
                    prob[r][t] = e;
                    sum += e;
                }
            }
            sum = simd_sum(sum);
            if (r == row) {
                row_max = tail_max;
                row_sum = sum;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < tail; t++) {
            float v_r[PER_LANE];
            for (uint j = 0; j < PER_LANE; j++) v_r[j] = float(v_sg[(full + t) * kv_dim + lane + j * SIMD_W]);
            for (uint r = 0; r < ROWS; r++) {
                if (full + t <= base_pos + first + r) {
                    const float p = prob[r][t];
                    for (uint j = 0; j < PER_LANE; j++) out_r[r][j] += p * v_r[j];
                }
            }
        }
        // From one value per lane to matrices, 32 dimensions at a time.
        #pragma clang loop unroll(full)
        for (uint j = 0; j < PER_LANE; j++) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < ROWS; r++) prob[r][lane] = out_r[r][j];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 4; d++) simdgroup_load(acc[j * 4 + d], &prob[0][d * 8], TAIL);
        }
        // The other SIMD groups may still read `part`.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 q_m[DIM_MATS];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < DIM_MATS; d++) simdgroup_load(q_m[d], q_sg + d * 8, q_dim);
    uint bank = 0;
    for (uint tile = 0; tile < full; tile += TILE) {
        device const KVT* k_t = k_sg + tile * kv_dim;
        device const KVT* v_t = v_sg + tile * kv_dim;
        {
            simdgroup_float8x8 s_m[KEY_MATS];
            #pragma clang loop unroll(full)
            for (uint n = 0; n < KEY_MATS; n++) s_m[n] = zero;
            #pragma clang loop unroll(full)
            for (uint d = 0; d < DIM_MATS; d += BATCH) {
                simdgroup_matrix<KVT, 8, 8> k_m[BATCH][KEY_MATS];
                #pragma clang loop unroll(full)
                for (uint b = 0; b < BATCH; b++) {
                    #pragma clang loop unroll(full)
                    for (uint n = 0; n < KEY_MATS; n++) {
                        simdgroup_load(k_m[b][n], k_t + n * 8 * kv_dim + (d + b) * 8, kv_dim, ulong2(0, 0), true);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint b = 0; b < BATCH; b++) {
                    #pragma clang loop unroll(full)
                    for (uint n = 0; n < KEY_MATS; n++) {
                        simdgroup_multiply_accumulate(s_m[n], q_m[d + b], k_m[b][n], s_m[n]);
                    }
                }
            }
            threadgroup float* mine = part + (bank * NSG + sg) * ROWS * TILE;
            #pragma clang loop unroll(full)
            for (uint n = 0; n < KEY_MATS; n++) simdgroup_store(s_m[n], mine + n * 8, TILE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const float* scores = part + (bank * NSG * ROWS + row) * TILE + key0;
        float s[8];
        float tile_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; i++) {
            s[i] = 0.0f;
            #pragma clang loop unroll(full)
            for (uint g = 0; g < NSG; g++) s[i] += scores[g * ROWS * TILE + i];
            s[i] *= scale;
            tile_max = max(tile_max, s[i]);
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        const float new_max = max(row_max, tile_max);
        const float alpha = exp(row_max - new_max);
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; i++) {
            const float e = exp(s[i] - new_max);
            prob[row][key0 + i] = e;
            sum += e;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        row_sum = row_sum * alpha + sum;
        row_max = new_max;
        if (lane % 4 == 0) {
            for (uint c = 0; c < ROWS; c++) diag[row][c] = c == row ? alpha : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_float8x8 alpha_m;
            simdgroup_load(alpha_m, &diag[0][0], ROWS);
            simdgroup_float8x8 p_m[KEY_MATS];
            #pragma clang loop unroll(full)
            for (uint n = 0; n < KEY_MATS; n++) simdgroup_load(p_m[n], &prob[0][n * 8], TAIL);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < DIM_MATS; d += BATCH) {
                simdgroup_matrix<KVT, 8, 8> v_m[BATCH][KEY_MATS];
                #pragma clang loop unroll(full)
                for (uint b = 0; b < BATCH; b++) {
                    #pragma clang loop unroll(full)
                    for (uint n = 0; n < KEY_MATS; n++) {
                        simdgroup_load(v_m[b][n], v_t + n * 8 * kv_dim + (d + b) * 8, kv_dim);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint b = 0; b < BATCH; b++) {
                    // The tile is summed on its own, so the running output rounds once a tile.
                    simdgroup_float8x8 tile_out = zero;
                    #pragma clang loop unroll(full)
                    for (uint n = 0; n < KEY_MATS; n++) {
                        simdgroup_multiply_accumulate(tile_out, p_m[n], v_m[b][n], tile_out);
                    }
                    simdgroup_multiply_accumulate(acc[d + b], alpha_m, acc[d + b], tile_out);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        bank ^= 1;
    }

    #pragma clang loop unroll(full)
    for (uint j = 0; j < PER_LANE; j++) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; d++) simdgroup_store(acc[j * 4 + d], &prob[0][d * 8], TAIL);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < ROWS; r++) {
            const float sum = simd_shuffle(row_sum, ushort(r * 4));
            if (first + r >= own_row) {
                out[(first + r) * q_dim + gid.x * HEAD_DIM + sg * SG_DIM + lane + j * SIMD_W] =
                    sum > 0.0f ? prob[r][lane] / sum : 0.0f;
            }
        }
    }
}

#define PREFILL_ATTENTION_MATRIX(NAME, KVT) \
    template [[host_name(NAME)]] kernel void prefill_attention_matrix<KVT>( \
        device const float*, device const KVT*, device const KVT*, device float*, constant uint&, \
        constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, \
        constant uint&, constant float&, uint3, uint, uint);
PREFILL_ATTENTION_MATRIX("prefill_attention_matrix_f32", float)
PREFILL_ATTENTION_MATRIX("prefill_attention_matrix_f16", half)
