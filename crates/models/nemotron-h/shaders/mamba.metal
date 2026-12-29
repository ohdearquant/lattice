#include <metal_stdlib>
using namespace metal;

struct MambaParams {
    uint width;
    uint channels;
    uint heads;
    uint head_width;
    uint groups;
    uint columns;
    uint count;
};

inline float mamba_softplus(float x)
{
    if (x > 20.0f) { return x; }
    const float e = exp(x);
    const float sum = 1.0f + e;
    // Keep the tail when rounding would discard the step completely.
    return sum == 1.0f ? e : log(sum) * e / (sum - 1.0f);
}

// A simdgroup owns a whole row of the state. It visits the tokens in order
// and keeps the same four columns per lane across the entire chunk.
kernel void mamba_scan(
    device const float* xbc     [[buffer(0)]],
    device const float* time    [[buffer(1)]],
    device const float* dt_bias [[buffer(2)]],
    device const float* a       [[buffer(3)]],
    device const float* skip    [[buffer(4)]],
    device float*       state   [[buffer(5)]],
    device float*       gate    [[buffer(6)]],
    constant MambaParams& p     [[buffer(7)]],
    uint row  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint head = row / p.head_width;
    const uint group = head / (p.heads / p.groups);
    const uint base = row * p.columns;
    float cell[4];
    [[unroll]]
    for (uint k = 0; k < 4; ++k) {
        const uint j = lane + k * 32;
        cell[k] = j < p.columns ? state[base + j] : 0.0f;
    }

    const float bias = dt_bias[head], rate = a[head], d = skip[head];
    for (uint t = 0; t < p.count; ++t) {
        const float dt = mamba_softplus(time[t * p.heads + head] + bias);
        const float decay = exp(dt * rate);
        const uint start = t * p.channels;
        const float x = xbc[start + row];
        const uint b = start + p.width + group * p.columns;
        const uint c = b + p.groups * p.columns;
        float dot_product = 0.0f;
        [[unroll]]
        for (uint k = 0; k < 4; ++k) {
            const uint j = lane + k * 32;
            if (j < p.columns) {
                cell[k] = fma(cell[k], decay, dt * xbc[b + j] * x);
                dot_product = fma(cell[k], xbc[c + j], dot_product);
            }
        }
        const float y = simd_sum(dot_product);
        if (lane == 0) {
            const uint at = t * p.width + row;
            const float z = gate[at];
            gate[at] = (y + d * x) * (z / (1.0f + exp(-z)));
        }
    }
    [[unroll]]
    for (uint k = 0; k < 4; ++k) {
        const uint j = lane + k * 32;
        if (j < p.columns) { state[base + j] = cell[k]; }
    }
}
