#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Causal prefill attention as products of 8x8 matrices, for head size 256 and four query heads per
// key/value head. T is the cache type, and ROWS (2 or 4) is the number of rows of a threadgroup.
// Grid: [num_kv_heads, ceil(num_tokens / ROWS), 1]. Threads: [128, 1, 1], four SIMD groups of 32.
// The bindings are those of `prefill_attention_batched_causal_*` in qwen35_prefill.metal, except that
// the number of visible keys is base_pos + num_tokens and binding 6 is not read.
//
// A threadgroup computes the four query heads of one key/value head for ROWS consecutive rows, so one
// read of the keys and values serves 4 * ROWS query slots. Each SIMD group holds 64 of the 256
// dimensions. All rows see the keys before `full`: these go through in tiles of 32, scores as Q K^T
// and outputs as P V, with an online softmax over the tiles. The keys from `full` on, at most
// 31 + ROWS, are taken first and one at a time, because each row sees a different number of them.
//
// When num_tokens is not a multiple of ROWS, the last block starts at num_tokens - ROWS and leaves
// the rows that the block before it writes. The caller gives at least ROWS rows and refuses a device
// whose SIMD groups are not 32 wide.
template <typename T, uint ROWS>
kernel void prefill_attention_matrix(
    device const float* q        [[buffer(0)]],
    device const T* k_cache      [[buffer(1)]],
    device const T* v_cache      [[buffer(2)]],
    device float* out            [[buffer(3)]],
    constant uint& base_pos      [[buffer(4)]],
    constant uint& num_tokens    [[buffer(5)]],
#ifdef LATTICE_SPLIT_PREFILL
    constant uint& parts         [[buffer(6)]],
#endif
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
    constexpr uint HEADS    = 4;                  // query heads of a key/value head
    constexpr uint SLOTS    = ROWS * HEADS;
    constexpr uint SLOT_MATS = SLOTS / 8;
    constexpr uint TILE     = 32;                 // keys in a tile
    constexpr uint SIMD_W   = 32;
    constexpr uint NSG      = 4;
    constexpr uint SG_DIM   = HEAD_DIM / NSG;     // dimensions a SIMD group holds
    constexpr uint DIM_MATS = SG_DIM / 8;
    constexpr uint PER_LANE = SG_DIM / SIMD_W;
    constexpr uint KEY_MATS = TILE / 8;
    constexpr uint BATCH    = 4;                  // dimension matrices loaded before their use
    constexpr uint TAIL     = TILE + 8;           // room for the keys from `full` on
    constexpr uint OWN      = SLOTS / NSG;        // slots whose softmax a SIMD group computes
    constexpr uint LANES    = SIMD_W / OWN;       // lanes that share a slot
    constexpr uint KEYS     = TILE / LANES;       // keys of a lane
    if (head_dim != HEAD_DIM || num_tokens < ROWS || num_q_heads != num_kv_heads * HEADS) return;

    const uint own_row = gid.y * ROWS;
    const uint first   = min(own_row, num_tokens - ROWS);
    const uint full    = (base_pos + first) / TILE * TILE;
#ifdef LATTICE_SPLIT_PREFILL
    // Only the last partition owns the ragged causal tail. All earlier ranges
    // consist of complete tiles common to every row, including a shifted block.
    const uint tiles = full / TILE;
    const uint begin = (tiles * gid.z / parts) * TILE;
    const uint end = (tiles * (gid.z + 1) / parts) * TILE;
    const bool last = gid.z + 1 == parts;
    const uint tail = last ? base_pos + first + ROWS - full : 0;
    const uint stride = HEAD_DIM + 2;
    const uint head0 = gid.x * HEADS;
    const uint plane = gid.z * num_tokens;
#else
    const uint tail    = base_pos + first + ROWS - full;
#endif
    device const float* q_sg = q + first * q_dim + gid.x * HEADS * HEAD_DIM + sg * SG_DIM;
    device const T* k_sg = k_cache + gid.x * HEAD_DIM + sg * SG_DIM;
    device const T* v_sg = v_cache + gid.x * HEAD_DIM + sg * SG_DIM;

    // Each SIMD group's share of the scores, then the weights that all four of them read.
    threadgroup float part[NSG][SLOTS][TAIL];
    threadgroup float prob[SLOTS][TAIL];
    threadgroup float diag[SLOT_MATS][8][8];
#ifndef LATTICE_SPLIT_PREFILL
    threadgroup float total[SLOTS];
#endif
    threadgroup float (&stage)[SLOTS][TAIL] = part[sg];

    // In the tiles LANES lanes share a slot, each with KEYS of the 32 keys.
    const uint own = lane / LANES;
    const uint slot = sg * OWN + own;
    const uint key0 = (lane % LANES) * KEYS;
    float row_max = -INFINITY;
    float row_sum = 0.0f;
    simdgroup_float8x8 acc[SLOT_MATS][DIM_MATS];
    simdgroup_float8x8 q_m[SLOT_MATS][DIM_MATS];
    const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    {
        float q_r[SLOTS][PER_LANE];
        float out_r[SLOTS][PER_LANE];
        for (uint s = 0; s < SLOTS; s++) {
            for (uint j = 0; j < PER_LANE; j++) {
                q_r[s][j] = q_sg[(s / HEADS) * q_dim + (s % HEADS) * HEAD_DIM + lane + j * SIMD_W];
                out_r[s][j] = 0.0f;
            }
        }
        for (uint t = 0; t < tail; t++) {
            float k_r[PER_LANE];
            for (uint j = 0; j < PER_LANE; j++) k_r[j] = float(k_sg[(full + t) * kv_dim + lane + j * SIMD_W]);
            for (uint s = 0; s < SLOTS; s++) {
                float dot = 0.0f;
                for (uint j = 0; j < PER_LANE; j++) dot += q_r[s][j] * k_r[j];
                dot = simd_sum(dot);
                if (lane == 0) stage[s][t] = dot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint o = 0; o < OWN; o++) {
            const uint at = sg * OWN + o;
#ifdef LATTICE_SPLIT_PREFILL
            const uint visible = last ? base_pos + first + at / HEADS + 1 - full : 0;
#else
            const uint visible = base_pos + first + at / HEADS + 1 - full;
#endif
            float s[2] = {-INFINITY, -INFINITY};
            for (uint i = 0; i < 2; i++) {
                const uint t = lane + i * SIMD_W;
                if (t < visible) {
                    s[i] = 0.0f;
                    for (uint g = 0; g < NSG; g++) s[i] += part[g][at][t];
                    s[i] *= scale;
                }
            }
            const float tail_max = simd_max(max(s[0], s[1]));
            float sum = 0.0f;
            for (uint i = 0; i < 2; i++) {
                const uint t = lane + i * SIMD_W;
                if (t < visible) {
                    const float e = exp(s[i] - tail_max);
                    prob[at][t] = e;
                    sum += e;
                }
            }
            sum = simd_sum(sum);
            if (o == own) {
                row_max = tail_max;
                row_sum = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < tail; t++) {
            float v_r[PER_LANE];
            for (uint j = 0; j < PER_LANE; j++) v_r[j] = float(v_sg[(full + t) * kv_dim + lane + j * SIMD_W]);
            for (uint s = 0; s < SLOTS; s++) {
                if (full + t <= base_pos + first + s / HEADS) {
                    const float p = prob[s][t];
                    for (uint j = 0; j < PER_LANE; j++) out_r[s][j] += p * v_r[j];
                }
            }
        }
        // From one value per lane to matrices, 32 dimensions at a time.
        #pragma clang loop unroll(full)
        for (uint j = 0; j < PER_LANE; j++) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0; s < SLOTS; s++) stage[s][lane] = out_r[s][j];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < SLOT_MATS; m++) {
                #pragma clang loop unroll(full)
                for (uint d = 0; d < 4; d++) simdgroup_load(acc[m][j * 4 + d], &stage[m * 8][d * 8], TAIL);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0; s < SLOTS; s++) stage[s][lane] = q_r[s][j];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < SLOT_MATS; m++) {
                #pragma clang loop unroll(full)
                for (uint d = 0; d < 4; d++) simdgroup_load(q_m[m][j * 4 + d], &stage[m * 8][d * 8], TAIL);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

#ifdef LATTICE_SPLIT_PREFILL
    for (uint tile = begin; tile < end; tile += TILE) {
#else
    for (uint tile = 0; tile < full; tile += TILE) {
#endif
        device const T* k_t = k_sg + tile * kv_dim;
        device const T* v_t = v_sg + tile * kv_dim;
        {
            simdgroup_float8x8 s_m[SLOT_MATS][KEY_MATS];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < SLOT_MATS; m++) {
                #pragma clang loop unroll(full)
                for (uint n = 0; n < KEY_MATS; n++) s_m[m][n] = zero;
            }
            #pragma clang loop unroll(full)
            for (uint d = 0; d < DIM_MATS; d += BATCH) {
                simdgroup_matrix<T, 8, 8> k_m[BATCH][KEY_MATS];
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
                    for (uint m = 0; m < SLOT_MATS; m++) {
                        #pragma clang loop unroll(full)
                        for (uint n = 0; n < KEY_MATS; n++) {
                            simdgroup_multiply_accumulate(s_m[m][n], q_m[m][d + b], k_m[b][n], s_m[m][n]);
                        }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint m = 0; m < SLOT_MATS; m++) {
                #pragma clang loop unroll(full)
                for (uint n = 0; n < KEY_MATS; n++) simdgroup_store(s_m[m][n], &stage[m * 8][n * 8], TAIL);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float s[KEYS];
            float tile_max = -INFINITY;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < KEYS; i++) {
                s[i] = 0.0f;
                #pragma clang loop unroll(full)
                for (uint g = 0; g < NSG; g++) s[i] += part[g][slot][key0 + i];
                s[i] *= scale;
                tile_max = max(tile_max, s[i]);
            }
            #pragma clang loop unroll(full)
            for (uint w = 1; w < LANES; w *= 2) tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(w)));
            const float new_max = max(row_max, tile_max);
            const float alpha = exp(row_max - new_max);
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < KEYS; i++) {
                const float e = exp(s[i] - new_max);
                prob[slot][key0 + i] = e;
                sum += e;
            }
            #pragma clang loop unroll(full)
            for (uint w = 1; w < LANES; w *= 2) sum += simd_shuffle_xor(sum, ushort(w));
            row_sum = row_sum * alpha + sum;
            row_max = new_max;
            const uint c = lane % LANES;
            if (c < 8) diag[slot / 8][slot % 8][c] = c == slot % 8 ? alpha : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_float8x8 alpha_m[SLOT_MATS];
            simdgroup_float8x8 p_m[SLOT_MATS][KEY_MATS];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < SLOT_MATS; m++) {
                simdgroup_load(alpha_m[m], &diag[m][0][0], 8);
                #pragma clang loop unroll(full)
                for (uint n = 0; n < KEY_MATS; n++) simdgroup_load(p_m[m][n], &prob[m * 8][n * 8], TAIL);
            }
            #pragma clang loop unroll(full)
            for (uint d = 0; d < DIM_MATS; d += BATCH) {
                simdgroup_matrix<T, 8, 8> v_m[BATCH][KEY_MATS];
                #pragma clang loop unroll(full)
                for (uint b = 0; b < BATCH; b++) {
                    #pragma clang loop unroll(full)
                    for (uint n = 0; n < KEY_MATS; n++) {
                        simdgroup_load(v_m[b][n], v_t + n * 8 * kv_dim + (d + b) * 8, kv_dim);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint b = 0; b < BATCH; b++) {
                    #pragma clang loop unroll(full)
                    for (uint m = 0; m < SLOT_MATS; m++) {
                        simdgroup_float8x8 tile_out = zero;
                        #pragma clang loop unroll(full)
                        for (uint n = 0; n < KEY_MATS; n++) {
                            simdgroup_multiply_accumulate(tile_out, p_m[m][n], v_m[b][n], tile_out);
                        }
                        simdgroup_multiply_accumulate(acc[m][d + b], alpha_m[m], acc[m][d + b], tile_out);
                    }
                }
            }
        }
    }

#ifdef LATTICE_SPLIT_PREFILL
    // Decode's [partition][flattened query head][maximum, denominator, numerator].
    const uint row = first + slot / HEADS;
    if (lane % LANES == 0 && row >= own_row) {
        const uint offset = ((plane + row) * num_q_heads + head0 + slot % HEADS) * stride;
        out[offset] = row_max;
        out[offset + 1] = row_sum;
    }
#else
    if (lane % LANES == 0) total[slot] = row_sum;
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint j = 0; j < PER_LANE; j++) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < SLOT_MATS; m++) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 4; d++) simdgroup_store(acc[m][j * 4 + d], &stage[m * 8][d * 8], TAIL);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0; s < SLOTS; s++) {
            const uint r = first + s / HEADS;
            if (r >= own_row) {
                const uint head = gid.x * HEADS + s % HEADS;
#ifdef LATTICE_SPLIT_PREFILL
                const uint offset = ((plane + r) * num_q_heads + head) * stride;
                // Poison the undefined numerator of an empty partition in this experiment.
                out[offset + 2 + sg * SG_DIM + lane + j * SIMD_W] =
                    begin == end && !last ? as_type<float>(0x7fc00000u) : stage[s][lane];
#else
                const uint at = r * q_dim + head * HEAD_DIM + sg * SG_DIM + lane + j * SIMD_W;
                out[at] = total[s] > 0.0f ? stage[s][lane] / total[s] : 0.0f;
#endif
            }
        }
    }
}

#ifdef LATTICE_SPLIT_PREFILL
#define PREFILL_ATTENTION_SPLIT(NAME, T) \
    template [[host_name(NAME)]] kernel void prefill_attention_matrix<T, 4>( \
        device const float*, device const T*, device const T*, device float*, constant uint&, constant uint&, \
        constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant float&, \
        uint3, uint, uint);
PREFILL_ATTENTION_SPLIT("prefill_attention_split_4", float)
PREFILL_ATTENTION_SPLIT("prefill_attention_split_4_f16", half)

// One output dimension per thread. As in flash decode, rescale both the
// numerator and denominator whenever the running maximum changes.
kernel void prefill_attention_split_merge(
    device const float* partials [[buffer(0)]],
    device float* out            [[buffer(1)]],
    constant uint& heads         [[buffer(2)]],
    constant uint& parts         [[buffer(3)]],
    uint head [[threadgroup_position_in_grid]],
    uint d    [[thread_position_in_threadgroup]])
{
    constexpr uint DIM = 256;
    float m = -INFINITY, den = 0.0f, acc = 0.0f;
    for (uint p = 0; p < parts; p++) {
        const uint offset = (p * heads + head) * (DIM + 2);
        const float sum = partials[offset + 1];
        // An empty partition has no meaningful maximum or accumulator.
        if (!(sum > 0.0f)) continue;
        const float local_max = partials[offset];
        const float next_max = max(m, local_max);
        const float keep = den > 0.0f ? exp(m - next_max) : 0.0f;
        const float add = exp(local_max - next_max);
        den = keep * den + add * sum;
        acc = keep * acc + add * partials[offset + 2 + d];
        m = next_max;
    }
    out[head * DIM + d] = den > 0.0f ? acc / den : 0.0f;
}
#else
#define PREFILL_ATTENTION_MATRIX(NAME, T, ROWS) \
    template [[host_name(NAME)]] kernel void prefill_attention_matrix<T, ROWS>( \
        device const float*, device const T*, device const T*, device float*, constant uint&, constant uint&, \
        constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant float&, \
        uint3, uint, uint);
PREFILL_ATTENTION_MATRIX("prefill_attention_matrix_2", float, 2)
PREFILL_ATTENTION_MATRIX("prefill_attention_matrix_4", float, 4)
PREFILL_ATTENTION_MATRIX("prefill_attention_matrix_2_f16", half, 2)
PREFILL_ATTENTION_MATRIX("prefill_attention_matrix_4_f16", half, 4)
#endif
