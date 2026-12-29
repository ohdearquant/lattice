// Experts chosen by a sigmoid score plus a bias. Compile after experts.metal with fast math off.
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
