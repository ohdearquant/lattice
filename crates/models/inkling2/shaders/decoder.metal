// Compile after packed_experts.metal with fast math off.

struct Inkling2ClipParams {
    uint width;
    float threshold;
    float scale;
};

// One SIMD group per head. The head is multiplied by the learned weights if there are any,
// shortened to the L2 norm `threshold` if it is longer, and then multiplied by `scale`.
template <bool SCALED>
kernel void inkling2_clip(
    device float* values           [[buffer(0)]],
    device const float* weights    [[buffer(1)]],
    constant Inkling2ClipParams& p [[buffer(2)]],
    uint head  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]])
{
    device float* x = values + head * p.width;
    device const float* w = weights + head * p.width;
    float squares = 0.0f;
    for (uint i = lane; i < p.width; i += lanes) {
        const float v = SCALED ? x[i] * w[i] : x[i];
        x[i] = v;
        squares = fma(v, v, squares);
    }
    const float norm = sqrt(simd_sum(squares));
    const float factor = fmin(p.threshold / (norm + 1e-6f), 1.0f) * p.scale;
    for (uint i = lane; i < p.width; i += lanes) x[i] *= factor;
}

template [[host_name("inkling2_clip")]] kernel
    decltype(inkling2_clip<false>) inkling2_clip<false>;
template [[host_name("inkling2_scaled_clip")]] kernel
    decltype(inkling2_clip<true>) inkling2_clip<true>;

struct Inkling2BiasParams {
    uint heads;
    uint depth;
    uint extent;
    uint distances;
};

// bias[head][d] = sum over j of relative[head][j] * profiles[j][d], for the nearest `distances` of
// the `extent` distances that a profile has.
kernel void inkling2_distance_bias(
    device const float* relative   [[buffer(0)]],
    device const float* profiles   [[buffer(1)]],
    device float* bias             [[buffer(2)]],
    constant Inkling2BiasParams& p [[buffer(3)]],
    uint n [[thread_position_in_grid]])
{
    if (n >= p.heads * p.distances) return;
    const uint head = n / p.distances;
    const uint distance = n % p.distances;
    float sum = 0.0f;
    for (uint j = 0u; j < p.depth; j++) {
        sum = fma(relative[head * p.depth + j], profiles[j * p.extent + distance], sum);
    }
    bias[n] = sum;
}

// A softcap at one is tanh.
kernel void inkling2_message_gate(
    device const float* state   [[buffer(0)]],
    device const float* message [[buffer(1)]],
    device const float* forget  [[buffer(2)]],
    device const float* gain    [[buffer(3)]],
    device float* output        [[buffer(4)]],
    constant uint& count        [[buffer(5)]],
    uint n [[thread_position_in_grid]])
{
    if (n >= count) return;
    output[n] = (1.0f - expert_softcap(forget[n], 1.0f)) * state[n]
        + expert_softcap(gain[n], 1.0f) * message[n];
}

kernel void inkling2_output_gate(
    device float* values      [[buffer(0)]],
    device const float* gates [[buffer(1)]],
    constant uint& count      [[buffer(2)]],
    uint n [[thread_position_in_grid]])
{
    if (n < count) values[n] *= expert_sigmoid(gates[n]);
}

kernel void inkling2_add(
    device float* values       [[buffer(0)]],
    device const float* addend [[buffer(1)]],
    constant uint& count       [[buffer(2)]],
    uint n [[thread_position_in_grid]])
{
    if (n < count) values[n] += addend[n];
}

struct Inkling2CapParams {
    uint count;
    float cap;
};

kernel void inkling2_softcap(
    device float* values          [[buffer(0)]],
    constant Inkling2CapParams& p [[buffer(1)]],
    uint n [[thread_position_in_grid]])
{
    if (n < p.count) values[n] = expert_softcap(values[n], p.cap);
}
