// Experts without a gate. Compile after experts.metal with fast math off, so that a NaN stays one.

// inner[rank][n] = max(up[n] . x, 0)^2 for every chosen expert, two rows per threadgroup.
// `expert_second_q4` multiplies them by the down matrices and adds the experts.
// Dispatch: threadgroups=(width / 2, chosen, 1), threads=(128, 1, 1).
kernel void expert_squared_first_q4(
    device const float*     x      [[buffer(0)]],
    device const uchar*     up     [[buffer(1)]],
    device const uint*      route  [[buffer(2)]],
    device float*           inner  [[buffer(3)]],
    constant ExpertParams&  p      [[buffer(4)]],
    uint2 group    [[threadgroup_position_in_grid]],
    uint lane      [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 partial[Q4_SIMDGROUPS];
    const uint rank = group.y;
    const uint slot = route[2u * p.chosen + rank];
    if (slot == EXPERT_NO_SLOT) { return; }
    expert_squared_pair(x, up, inner + ulong(rank) * p.width, p, partial, slot, 2u * group.x, lane,
                        simdgroup);
}

// The same activation in place, for products that are already there.
// Dispatch: at least one thread per value.
kernel void expert_square(
    device float*   values [[buffer(0)]],
    constant uint&  count  [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    if (i < count) { values[i] = expert_squared_relu(values[i]); }
}
