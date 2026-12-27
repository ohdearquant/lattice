#include <metal_stdlib>
using namespace metal;

inline float qwen4_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

struct Qwen4LinearParams {
    uint  key_width;
    uint  value_width;
    uint  key_heads;
    uint  value_heads;
    float epsilon;
    uint  silu_gate;
    uint  count;
};

// The host refuses heads of more than 256 values.
constant uint QWEN4_LINEAR_WIDTH = 256;
constant uint QWEN4_LANE_KEYS = QWEN4_LINEAR_WIDTH / 32;

// log(1 + exp(x)), which keeps a small exp(x) that 1 + exp(x) rounds away.
inline float qwen4_softplus(float x)
{
    if (x > 20.0f) { return x; }
    const float e = exp(x);
    const float sum = 1.0f + e;
    return sum == 1.0f ? e : log(sum) * e / (sum - 1.0f);
}

// One token of gated linear attention, from the filtered queries, keys and values to the gated heads.
// The memory of a head holds one column of key_width numbers for each of its values.
// Dispatch: threadgroups=(value_heads, 1, 1), threads=(128, 1, 1).
kernel void qwen4_linear_attention(
    device const float*          qkv     [[buffer(0)]],
    device const float*          z       [[buffer(1)]],
    device const float*          alpha   [[buffer(2)]],
    device const float*          beta    [[buffer(3)]],
    device const float*          a_log   [[buffer(4)]],
    device const float*          dt_bias [[buffer(5)]],
    device const float*          scale   [[buffer(6)]],
    device float*                memory  [[buffer(7)]],
    device float*                output  [[buffer(8)]],
    constant Qwen4LinearParams&  p       [[buffer(9)]],
    uint head   [[threadgroup_position_in_grid]],
    uint group  [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint lanes  [[threads_per_simdgroup]])
{
    threadgroup float attended[QWEN4_LINEAR_WIDTH];

    const uint key_head = head / (p.value_heads / p.key_heads);
    const uint keys = p.key_heads * p.key_width;
    device const float* query = qkv + key_head * p.key_width;
    device const float* key = query + keys;
    device const float* value = qkv + 2 * keys + head * p.value_width;

    float q[QWEN4_LANE_KEYS];
    float k[QWEN4_LANE_KEYS];
    float q_squares = 0.0f;
    float k_squares = 0.0f;
    for (uint i = lane, n = 0; i < p.key_width; i += lanes, ++n) {
        q[n] = query[i];
        k[n] = key[i];
        q_squares = fma(q[n], q[n], q_squares);
        k_squares = fma(k[n], k[n], k_squares);
    }
    q_squares = simd_sum(q_squares);
    k_squares = simd_sum(k_squares);
    // A vector with a value that is not finite counts as zero, so that it cannot stay in the memory.
    const bool q_finite = isfinite(q_squares);
    const bool k_finite = isfinite(k_squares);
    const float q_factor = 1.0f / sqrt(q_squares + 1e-6f);
    const float k_factor = 1.0f / sqrt(k_squares + 1e-6f);
    for (uint i = lane, n = 0; i < p.key_width; i += lanes, ++n) {
        q[n] = q_finite ? q[n] * q_factor : 0.0f;
        k[n] = k_finite ? k[n] * k_factor : 0.0f;
    }

    const float rate = min(exp(a_log[head]), FLT_MAX);
    const float decay = exp(-rate * qwen4_softplus(alpha[head] + dt_bias[head]));
    const float write = qwen4_sigmoid(beta[head]);
    const float root = 1.0f / sqrt(float(p.key_width));
    device float* first = memory + ulong(head) * p.value_width * p.key_width;
    for (uint j = group; j < p.value_width; j += groups) {
        device float* column = first + j * p.key_width;
        float old[QWEN4_LANE_KEYS];
        float recalled = 0.0f;
        for (uint i = lane, n = 0; i < p.key_width; i += lanes, ++n) {
            old[n] = column[i] * decay;
            recalled = fma(old[n], k[n], recalled);
        }
        const float change = (value[j] - simd_sum(recalled)) * write;
        float read = 0.0f;
        for (uint i = lane, n = 0; i < p.key_width; i += lanes, ++n) {
            const float next = fma(k[n], change, old[n]);
            column[i] = next;
            read = fma(next, q[n], read);
        }
        read = simd_sum(read);
        if (lane == 0) { attended[j] = read * root; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float squares = 0.0f;
    for (uint j = lane; j < p.value_width; j += lanes) {
        squares = fma(attended[j], attended[j], squares);
    }
    const float inverse = 1.0f / sqrt(simd_sum(squares) / float(p.value_width) + p.epsilon);
    const uint start = head * p.value_width;
    for (uint j = group * lanes + lane; j < p.value_width; j += groups * lanes) {
        const float x = z[start + j];
        const float gate = p.silu_gate != 0 ? x * qwen4_sigmoid(x) : qwen4_sigmoid(x);
        output[start + j] = attended[j] * inverse * scale[j] * gate;
    }
}
