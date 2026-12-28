// Requires gemv_q4.metal, experts.metal and gemm.metal.
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 300)
// The first 112 bytes also supply the six indirect dispatches. Scalar arrays
// keep the job table directly after the 257 offsets, with no alignment gap.
struct ExpertWork {
    uint counts[3];
    uint invalid;
    uint grid[6][4];
    uint offsets[257];
    uint jobs[512 + 512 + 496];
};
static_assert(sizeof(ExpertWork) == 7220, "expert work layout");

struct ExpertBatch {
    uint vectors;
    uint experts;
    uint chosen;
    uint width;
    uint stripe;
};

static_assert(sizeof(ExpertBatch) == 20, "expert batch layout");

inline uint expert_job_start(uint tier) {
    return tier * 512u;
}

// One group owns the ballots of up to 32 input rows. Equal expert ids in
// one input would lose a bit here and are rejected by the population check.
kernel void expert_ballots(
    device const uint*    routes [[buffer(0)]],
    device uint*          masks  [[buffer(1)]],
    constant ExpertBatch& p      [[buffer(2)]],
    uint word [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint votes[256];
    atomic_store_explicit(&votes[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bit = tid / 8u, rank = tid % 8u;
    const uint row = word * 32u + bit;
    if (row < p.vectors && rank < p.chosen) {
        const uint id = routes[row * (3u * p.chosen + 1u) + rank];
        if (id < p.experts) {
            atomic_fetch_or_explicit(&votes[id], 1u << bit, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.experts) {
        masks[tid * ((p.vectors + 31u) / 32u) + word] =
            atomic_load_explicit(&votes[tid], memory_order_relaxed);
    }
}

// Up to most[0] rows of an expert make tasks of the first tier, up to most[1]
// of the second. A task takes up to rows[tier] of them. grid has the groups of
// a task: the first products of the three tiers, then the down products.
struct ExpertTiles {
    uint most[2];
    uint rows[3];
    uint grid[6];
};

static_assert(sizeof(ExpertTiles) == 44, "expert tile layout");

// One group of 8 SIMD groups scans the row count and all three job counts.
// With FP32 tiles, at most 2 single rows or 2 small tiles per expert. Each
// large tile costs at least 33/2 choices on average within its expert, so at
// most 496 fit. Half-precision tiles are larger, so they need fewer tasks.
kernel void expert_jobs(
    device const uint*    masks [[buffer(0)]],
    device ExpertWork*    work  [[buffer(1)]],
    constant ExpertBatch& p     [[buffer(2)]],
    constant ExpertTiles& t     [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    const uint e = sg * 32u + lane;
    const uint words = (p.vectors + 31u) / 32u;
    uint n = 0;
    if (e < p.experts) {
        for (uint w = 0; w < words; ++w) { n += popcount(masks[e * words + w]); }
    }
    const uint tier = n <= t.most[0] ? 0u : n <= t.most[1] ? 1u : 2u;
    const uint tile = t.rows[tier];
    const uint jobs = (n + tile - 1u) / tile;
    uint4 size(n, 0u, 0u, 0u);
    size[1u + tier] = jobs;
    threadgroup uint4 parts[8];
    uint4 before;
    [[unroll]]
    for (uint i = 0; i < 4; ++i) { before[i] = simd_prefix_exclusive_sum(size[i]); }
    if (lane == 31u) { parts[sg] = before + size; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 total = 0u;
    for (uint i = 0; i < 8; ++i) {
        if (i == sg) { before += total; }
        total += parts[i];
    }
    const bool valid = total.x == p.vectors * p.chosen &&
        total.y <= 512u && total.z <= 512u && total.w <= 496u;
    if (e == 0u) {
        work->invalid = uint(!valid);
        work->offsets[256] = total.x;
    }
    // An empty tier runs a single group that returns before reading a job.
    if (e < 3u) {
        const uint count = valid ? total[1u + e] : 0u;
        work->counts[e] = count;
        for (uint pass = 0; pass < 2; ++pass) {
            const uint i = 3u * pass + e;
            device uint* args = work->grid[i];
            args[0] = count == 0u ? 1u : t.grid[i];
            args[1] = max(count, 1u);
            args[2] = 1u;
            args[3] = 0u;
        }
    }
    if (!valid) { return; }
    work->offsets[e] = before.x;
    const uint start = expert_job_start(tier) + before[1u + tier];
    for (uint j = 0; j < jobs; ++j) {
        const uint first = j * tile;
        const uint last = min(n - first, tile) - 1u;
        work->jobs[start + j] = e | (first << 10u) | (last << 20u);
    }
}

// One SIMD group per expert, one lane per 32-token word. Scatter to the
// exclusive prefix, in input order. Retain the rank for the final reduction.
kernel void expert_indices(
    device const uint*       routes [[buffer(0)]],
    device const uint*       masks  [[buffer(1)]],
    device const ExpertWork* work   [[buffer(2)]],
    device ushort*           index  [[buffer(3)]],
    constant ExpertBatch&    p      [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    const uint e = group * 8u + sg;
    if (e >= p.experts || work->invalid) { return; }
    const uint words = (p.vectors + 31u) / 32u;
    uint mask = lane < words ? masks[e * words + lane] : 0u;
    uint position = work->offsets[e] + simd_prefix_exclusive_sum(popcount(mask));
    for (; mask != 0u; mask &= mask - 1u) {
        const uint row = lane * 32u + ctz(mask);
        device const uint* ids = routes + row * (3u * p.chosen + 1u);
        for (uint k = 0; k < p.chosen; ++k) {
            if (ids[k] == e) {
                index[position++] = ushort(row * p.chosen + k);
                break;
            }
        }
    }
}

struct ExpertSlice {
    ExpertParams p;
    uint stripe;
    uint start;
};

static_assert(sizeof(ExpertSlice) == 48, "expert product layout");

// The two products under the gate, the single one of an expert without a gate,
// or the projection back to the hidden size.
enum ExpertStage : uint { EXPERT_GATED, EXPERT_SQUARED, EXPERT_DOWN };

// Each task owns one expert and 1, 8, or 32 input ranks. The first pass
// gathers original tokens. Both passes write directly in original rank order.
// An expert without a gate has its up matrix in both weight buffers.
template <uint B, ExpertStage S>
kernel void expert_product(
    device const float*      x       [[buffer(0)]],
    device const uchar*      weights [[buffer(1)]],
    device const uchar*      up      [[buffer(2)]],
    device const uint*       slots   [[buffer(3)]],
    device const ExpertWork*  work   [[buffer(4)]],
    device const ushort*     index   [[buffer(5)]],
    device float*            y       [[buffer(6)]],
    constant ExpertSlice&    slice   [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]])
{
    constexpr bool First = S != EXPERT_DOWN;
    constexpr uint tier = B == 1 ? 0 : B == 8 ? 1 : 2;
    constexpr uint rows = B > 1 ? 32 : S == EXPERT_GATED ? 1 : S == EXPERT_SQUARED ? 2 : 8;
    const uint row = group.x * rows;
    constant ExpertParams& p = slice.p;
    if (group.y >= work->counts[tier] || (!First && slice.start + row >= p.hidden)) { return; }

    const uint job = work->jobs[expert_job_start(tier) + group.y];
    const uint e = job & 1023u;
    const uint slot = slots[e];
    if (slot == EXPERT_NO_SLOT) { return; }
    const uint first = (job >> 10u) & 1023u;
    const uint count = (job >> 20u) + 1u;
    device const ushort* ranks = index + work->offsets[e] + first;

    threadgroup float2 partial[Q4_SIMDGROUPS];
    if (B == 1) {
        const uint id = ranks[0];
        if (S == EXPERT_GATED) {
            expert_first_row(x + (id / p.chosen) * p.hidden, weights, up,
                             y + id * p.width, p, partial, slot, row, lane, sg);
        } else if (S == EXPERT_SQUARED) {
            expert_squared_pair(x + (id / p.chosen) * p.hidden, weights,
                                y + id * p.width, p, partial, slot, row, lane, sg);
        } else {
            const uint r = row + 2u * sg;
            const float2 value = expert_down_pair(x + id * p.width, weights, p,
                                                  slot, slice.start + r, lane);
            if (lane == 0u) {
                device float* dst = y + id * slice.stripe + r;
                dst[0] = value.x;
                dst[1] = value.y;
            }
        }
        return;
    }

    constexpr uint products = S == EXPERT_GATED ? 2 : 1;
    constexpr uint fragments = (B + 7) / 8;
    constexpr uint stride = 40;
    const uint columns = First ? p.hidden : p.width;
    const uint n = (First ? 0u : slice.start) + row + tid / 4u;
    const uint part = (tid % 4u) * 8u;
    device const uchar* w = weights + slot *
        (S == EXPERT_GATED ? p.gate_stride : S == EXPERT_SQUARED ? p.up_stride : p.down_stride);
    threadgroup float input_tile[fragments * 8 * 32];
    threadgroup float tile[products][32 * stride];
    simdgroup_float8x8 sums[products][fragments];
    [[unroll]]
    for (uint h = 0; h < products; ++h) {
        [[unroll]]
        for (uint r = 0; r < fragments; ++r) {
            sums[h][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint k0 = 0; k0 < columns; k0 += 32) {
        for (uint i = tid; i < B * 8; i += 128) {
            const uint pos = i / 8u;
            float4 v = 0.0f;
            if (pos < count) {
                const uint id = ranks[pos];
                const uint source = First ? id / p.chosen : id;
                const uint k = k0 + (i % 8u) * 4u;
                v = float4(*(device const packed_float4*)(x + source * columns + k));
            }
            *(threadgroup packed_float4*)(input_tile + i * 4u) = packed_float4(v);
        }
        [[unroll]]
        for (uint h = 0; h < products; ++h) {
            device const uchar* src = h == 0u ? w : up + slot * p.up_stride;
            gemm_weights(tile[h] + (tid / 4u) * stride + part, src, n, k0 + part, columns);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        [[unroll]]
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_float8x8 rhs[products];
            [[unroll]]
            for (uint h = 0; h < products; ++h) {
                simdgroup_load(rhs[h], tile[h] + sg * 8 * stride + k, stride, ulong2(0, 0), true);
            }
            [[unroll]]
            for (uint r = 0; r < fragments; ++r) {
                simdgroup_float8x8 lhs;
                simdgroup_load(lhs, input_tile + r * 8 * 32 + k, 32);
                [[unroll]]
                for (uint h = 0; h < products; ++h) {
                    simdgroup_multiply_accumulate(sums[h][r], lhs, rhs[h], sums[h][r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Each 32x40 weight tile has room for Bx32 products after the final barrier.
    [[unroll]]
    for (uint h = 0; h < products; ++h) {
        [[unroll]]
        for (uint r = 0; r < fragments; ++r) {
            simdgroup_store(sums[h][r], tile[h] + r * 8 * 32 + sg * 8, 32);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < count * 32u; i += 128u) {
        const uint id = ranks[i / 32u];
        float result = tile[0][i];
        if (S == EXPERT_GATED) {
            result = result / (1.0f + exp(-result)) * tile[products - 1][i];
        } else if (S == EXPERT_SQUARED) {
            result = expert_squared_relu(result);
        }
        y[id * (First ? p.width : slice.stripe) + row + i % 32u] = result;
    }
}

template [[host_name("expert_first_1")]] kernel
    decltype(expert_product<1, EXPERT_GATED>) expert_product<1, EXPERT_GATED>;
template [[host_name("expert_first_8")]] kernel
    decltype(expert_product<8, EXPERT_GATED>) expert_product<8, EXPERT_GATED>;
template [[host_name("expert_first_32")]] kernel
    decltype(expert_product<32, EXPERT_GATED>) expert_product<32, EXPERT_GATED>;
template [[host_name("expert_squared_1")]] kernel
    decltype(expert_product<1, EXPERT_SQUARED>) expert_product<1, EXPERT_SQUARED>;
template [[host_name("expert_squared_8")]] kernel
    decltype(expert_product<8, EXPERT_SQUARED>) expert_product<8, EXPERT_SQUARED>;
template [[host_name("expert_squared_32")]] kernel
    decltype(expert_product<32, EXPERT_SQUARED>) expert_product<32, EXPERT_SQUARED>;
template [[host_name("expert_down_1")]] kernel
    decltype(expert_product<1, EXPERT_DOWN>) expert_product<1, EXPERT_DOWN>;
template [[host_name("expert_down_8")]] kernel
    decltype(expert_product<8, EXPERT_DOWN>) expert_product<8, EXPERT_DOWN>;
template [[host_name("expert_down_32")]] kernel
    decltype(expert_product<32, EXPERT_DOWN>) expert_product<32, EXPERT_DOWN>;

// Never consume the scratch of an absent expert. As in the single-vector
// product, add in increasing rank starting with the optional shared result.
kernel void expert_reduce(
    device const float*       values [[buffer(0)]],
    device const uint*        routes [[buffer(1)]],
    device const ExpertWork*  work   [[buffer(2)]],
    device float*             out    [[buffer(3)]],
    constant ExpertSlice&     slice  [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint j = 2u * tid;
    constant ExpertParams& p = slice.p;
    if (j >= slice.stripe || slice.start + j >= p.hidden) { return; }
    device const uint* route = routes + row * (3u * p.chosen + 1u);
    device float* dst = out + row * p.hidden + slice.start + j;
    float2 sum = NAN;
    if (!work->invalid && route[3u * p.chosen] == 0u) {
        sum = p.add != 0u ? float2(dst[0], dst[1]) : float2(0.0f);
        for (uint r = 0; r < p.chosen; ++r) {
            device const float* src = values + (row * p.chosen + r) * slice.stripe + j;
            sum += as_type<float>(route[p.chosen + r]) * float2(src[0], src[1]);
        }
    }
    dst[0] = sum.x;
    dst[1] = sum.y;
}
#endif
