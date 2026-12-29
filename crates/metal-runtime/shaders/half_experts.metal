// Grouped expert products on half-precision factors. Requires gemm_half.metal.
// The tasks come from expert_jobs and expert_indices in grouped_experts.metal. The host binds the
// parts of their ExpertWork one by one.

struct HalfExpertInputs {
    uint columns;
    // Consecutive ranks that read the same vector.
    uint share;
};

// Round one input per rank and threadgroup, in the order of index, so that the inputs of an expert
// lie together.
kernel void expert_half_inputs(
    device const packed_float4* x       [[buffer(0)]],
    device half4*               dst     [[buffer(1)]],
    device float*               scales  [[buffer(2)]],
    constant HalfExpertInputs&  p       [[buffer(3)]],
    device const ushort*        index   [[buffer(4)]],
    device const uint&          invalid [[buffer(5)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
    if (invalid) { return; }
    threadgroup float peaks[THREADS / 32];
    half_vector(x + ulong(index[m] / p.share) * (p.columns / 4),
                dst + ulong(m) * (padded(p.columns) / 4),
                scales + m, p.columns, peaks, tid, sg);
}

struct HalfExpert {
    // Bytes from the matrix of one slot to the next.
    ulong stride;
    uint rows;
    uint columns;
    // The first weight row, and the values that each rank keeps from there on.
    uint start;
    uint span;
    // 0 for the gate, 1 for the values it multiplies, 2 for the projection of their product.
    uint stage;
    uint reserved;
};

// The vectors after the last one of a task belong to other experts. An expert without a gate has
// SQUARED for its values, which keeps the square of the positive ones. It is a parameter because a
// further case below costs the other experts time in every value.
template <bool SQUARED>
struct HalfExpertValues {
    device float*        y;
    device const ushort* ranks;
    device const float*  scales;
    uint                 vectors;
    constant HalfExpert* p;

    void operator()(uint m, uint n, float sum) const
    {
        if (m >= vectors) { return; }
        const float value = sum * scales[m];
        device float& at = y[ulong(ranks[m]) * p->span + n - p->start];
        if (SQUARED) {
            at = value < 0.0f ? 0.0f : value * value;
            return;
        }
        switch (p->stage) {
        case 0: at = value / (1.0f + exp(-value)); break;
        case 1: at *= value; break;
        default: at = value;
        }
    }
};

// Each task owns one expert and up to M of its inputs.
template <int M, bool SQUARED>
kernel void expert_half(
    device half*         x       [[buffer(0)]],
    device const uchar*  weights [[buffer(1)]],
    device float*        y       [[buffer(2)]],
    constant HalfExpert& p       [[buffer(3)]],
    device const float*  scales  [[buffer(4)]],
    device const ushort* index   [[buffer(5)]],
    device const uint*   slots   [[buffer(6)]],
    device const uint&   count   [[buffer(7)]],
    device const uint*   offsets [[buffer(8)]],
    device const uint*   jobs    [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]])
{
    if (group.y >= count) { return; }
    const uint job = jobs[group.y];
    const uint e = job & 1023u;
    const uint slot = slots[e];
    // An expert that is not in memory.
    if (slot == ~0u) { return; }
    alignas(16) threadgroup half tiles[2 * SIDE * SIDE];
    const uint m0 = offsets[e] + ((job >> 10u) & 1023u);
    const HalfExpertValues<SQUARED> store{y, index + m0, scales + m0, (job >> 20u) + 1u, &p};
    half_tile<M>(x + ulong(m0) * padded(p.columns), weights + slot * p.stride, p.rows, p.columns,
                 p.start + group.x * SIDE, tiles, tid, store);
}

#define EXPERT_HALF(NAME, M, SQUARED)                                                              \
    template [[host_name(NAME)]] kernel decltype(expert_half<M, SQUARED>) expert_half<M, SQUARED>;
EXPERT_HALF("expert_half_32", 32, false)
EXPERT_HALF("expert_half_64", 64, false)
EXPERT_HALF("expert_half_128", 128, false)
EXPERT_HALF("expert_half_squared_32", 32, true)
EXPERT_HALF("expert_half_squared_64", 64, true)
EXPERT_HALF("expert_half_squared_128", 128, true)
#undef EXPERT_HALF
