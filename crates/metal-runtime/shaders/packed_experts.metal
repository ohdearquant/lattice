// Compile after experts.metal and gemv_packed.metal with fast math off.
// Keep each record three scalar floats, not a float3 (which needs 16 bytes).
struct ExpertFactors {
    float bias;
    float first;
    float second;
};

// Same range reduction and rounding as lattice_inference_core::routing_sigmoid.
inline float expert_sigmoid(float x) {
    if (expert_is_nan(x)) return x;
    const float a = min(abs(x), 80.0f);
    const float k = rint(a * as_type<float>(0x3fb8aa3bu));
    float r = fma(k, as_type<float>(0x3f317200u), -a);
    r = fma(k, as_type<float>(0x35bfbe8eu), r);
    float p = fma(1.0f / 5040.0f, r, 1.0f / 720.0f);
    p = fma(p, r, 1.0f / 120.0f);
    p = fma(p, r, 1.0f / 24.0f);
    p = fma(p, r, 1.0f / 6.0f);
    p = fma(p, r, 0.5f);
    p = fma(p, r, 1.0f);
    p = fma(p, r, 1.0f);
    const float e = p * as_type<float>((127u - uint(k)) << 23u);
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

// One threadgroup per token. Only the ranking sees the bias.
kernel void expert_biased_route(
    device const float* scores          [[buffer(0)]],
    device const uint* slots            [[buffer(1)]],
    device uint* routes                 [[buffer(2)]],
    constant ExpertRouteParams& p       [[buffer(3)]],
    device const ExpertFactors* factors [[buffer(4)]],
    constant float& scale               [[buffer(5)]],
    uint token  [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint stride [[threads_per_threadgroup]])
{
    threadgroup float raw[1024];
    threadgroup float key[1024];
    threadgroup uint ranked[EXPERT_MAX_CHOSEN];
    for (uint e = tid; e < p.experts; e += stride) {
        const float v = expert_sigmoid(scores[token * p.experts + e]);
        raw[e] = v;
        key[e] = v + factors[e].bias;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < p.experts; e += stride) {
        uint rank = 0u;
        for (uint j = 0u; j < p.experts; j++) {
            rank += uint(expert_ranks_above(key[j], j, key[e], e));
        }
        if (rank < p.chosen) ranked[rank] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    device uint* route = routes + token * (3u * p.chosen + 1u);
    float total = 0.0f;
    for (uint k = 0u; k < p.chosen; k++) total += raw[ranked[k]];
    uint missing = 0u;
    for (uint k = 0u; k < p.chosen; k++) {
        const uint id = ranked[k];
        const uint slot = slots[id];
        missing += uint(slot == EXPERT_NO_SLOT);
        route[k] = id;
        route[p.chosen + k] = as_type<uint>(raw[id] / (total + 1e-20f) * scale);
        route[2u * p.chosen + k] = slot;
    }
    route[3u * p.chosen] = missing;
}

inline float expert_softcap(float x, float cap) {
    if (expert_is_nan(x)) return x;
    // tanh(10) rounds to one. Avoid passing huge arguments or infinities to tanh.
    const float t = clamp(x / cap, -10.0f, 10.0f);
    if (abs(t) < 0.000244140625f) return x;
    return abs(t) == 10.0f ? copysign(cap, t) : cap * tanh(t);
}

inline float expert_capped(float gate, float up, float gate_cap, float up_cap) {
    // exp(-104) rounds to zero. The gate in the sigmoid is the raw product.
    const float e = exp(-min(abs(gate), 104.0f));
    const float sigmoid = (gate < 0.0f ? e : 1.0f) / (1.0f + e);
    return expert_softcap(gate, gate_cap) * sigmoid * expert_softcap(up, up_cap);
}

struct PackedSlotLayout {
    ulong codes;
    ulong scales;
    ulong code_stride;
    ulong scale_stride;
};

struct CappedParams {
    uint hidden;
    uint width;
    uint chosen;
    uint add;
    float gate_cap;
    float up_cap;
};

// One simdgroup reads both adjacent rows with the same activation.
template <bool NV>
inline float2 expert_packed_pair(
    device const float* x, device const uchar* codes, device const uchar* scales,
    constant PackedSlotLayout& layout, uint slot, uint pair, uint columns,
    uint lane, uint lanes)
{
    device const uchar* data = codes + layout.codes + slot * layout.code_stride;
    device const uchar* local_scales = scales + layout.scales + slot * layout.scale_stride;
    const uint first = 2u * pair * columns;
    float2 sum = 0.0f;
    for (uint col = lane; col < columns; col += lanes) {
        const uint i = first + col;
        const uint a = packed_weight_bits(data, local_scales, i, NV);
        const uint b = packed_weight_bits(data, local_scales, i + columns, NV);
        sum.x = fma(as_type<float>(a), x[col], sum.x);
        sum.y = fma(as_type<float>(b), x[col], sum.y);
    }
    return simd_sum(sum);
}

// One simdgroup per (gate, up) pair per rank.
template <bool NV>
kernel void expert_packed_first(
    device const float* x               [[buffer(0)]],
    device const uchar* codes           [[buffer(1)]],
    device const uchar* scales          [[buffer(2)]],
    device const ExpertFactors* factors [[buffer(3)]],
    device const uint* route            [[buffer(4)]],
    device float* inner                [[buffer(5)]],
    constant PackedSlotLayout& layout   [[buffer(6)]],
    constant CappedParams& p            [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]],
    uint lanes  [[threads_per_simdgroup]])
{
    const uint rank = group.y;
    const uint slot = route[2u * p.chosen + rank];
    if (slot == EXPERT_NO_SLOT) return;
    float2 pair = expert_packed_pair<NV>(x, codes, scales, layout, slot, group.x, p.hidden, lane, lanes);
    if (lane == 0u) {
        if (NV) pair *= factors[route[rank]].first;
        inner[rank * p.width + group.x] = expert_capped(pair.x, pair.y, p.gate_cap, p.up_cap);
    }
}

// Four simdgroups compute pairs of output rows. Only the final addition crosses ranks.
template <bool NV>
kernel void expert_packed_second(
    device const float* inner           [[buffer(0)]],
    device const uchar* codes           [[buffer(1)]],
    device const uchar* scales          [[buffer(2)]],
    device const ExpertFactors* factors [[buffer(3)]],
    device const uint* route            [[buffer(4)]],
    device float* out                  [[buffer(5)]],
    constant PackedSlotLayout& layout   [[buffer(6)]],
    constant CappedParams& p            [[buffer(7)]],
    uint group     [[threadgroup_position_in_grid]],
    uint lane      [[thread_index_in_simdgroup]],
    uint lanes     [[threads_per_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads   [[threads_per_threadgroup]])
{
    threadgroup float2 products[EXPERT_MAX_CHOSEN];
    const uint row = 2u * group;
    if (route[3u * p.chosen] != 0u) {
        if (lane == 0u && simdgroup == 0u) {
            out[row] = NAN;
            out[row + 1u] = NAN;
        }
        return;
    }
    for (uint rank = simdgroup; rank < p.chosen; rank += threads / lanes) {
        const uint slot = route[2u * p.chosen + rank];
        float2 product = expert_packed_pair<NV>(inner + rank * p.width, codes, scales,
                                                layout, slot, group, p.width, lane, lanes);
        if (lane == 0u) {
            if (NV) product *= factors[route[rank]].second;
            products[rank] = product;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0u || simdgroup != 0u) return;
    float2 sum = p.add != 0u ? float2(out[row], out[row + 1u]) : float2(0.0f);
    for (uint rank = 0u; rank < p.chosen; rank++) {
        sum += as_type<float>(route[p.chosen + rank]) * products[rank];
    }
    out[row] = sum.x;
    out[row + 1u] = sum.y;
}

template [[host_name("expert_first_nvfp4")]] kernel
    decltype(expert_packed_first<true>) expert_packed_first<true>;
template [[host_name("expert_first_mxfp8")]] kernel
    decltype(expert_packed_first<false>) expert_packed_first<false>;
template [[host_name("expert_second_nvfp4")]] kernel
    decltype(expert_packed_second<true>) expert_packed_second<true>;
template [[host_name("expert_second_mxfp8")]] kernel
    decltype(expert_packed_second<false>) expert_packed_second<false>;
