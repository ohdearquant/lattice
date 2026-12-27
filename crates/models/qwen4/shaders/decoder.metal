#include <metal_stdlib>
using namespace metal;

// ===== Qwen4: residual streams, linear attention and the n-gram layer =====

inline float qwen4_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// `count` tokens, each with `rows` rows of `width` values.
struct Qwen4Rows {
    uint width;
    uint rows;
    uint count;
};

// values = silu(values / rows), for each token
// Dispatch: elementwise over count * width.
kernel void qwen4_silu_mean(
    device float*        values [[buffer(0)]],
    constant Qwen4Rows&  p      [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.width * p.count) { return; }
    const float x = values[i] / float(p.rows);
    values[i] = x * qwen4_sigmoid(x);
}

// mixed = mean over the rows of sigmoid(gates) * values
// Dispatch: elementwise over count * width.
kernel void qwen4_mix(
    device const float*  values [[buffer(0)]],
    device const float*  gates  [[buffer(1)]],
    device float*        mixed  [[buffer(2)]],
    constant Qwen4Rows&  p      [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.width * p.count) { return; }
    float sum = 0.0f;
    for (uint row = 0; row < p.rows; ++row) {
        const uint at = (i / p.width * p.rows + row) * p.width + i % p.width;
        sum += qwen4_sigmoid(gates[at]) * values[at] / float(p.rows);
    }
    mixed[i] = sum;
}

// Every row of values += output * 2 * sigmoid(weight of the row / rows)
// Dispatch: elementwise over count * width * rows.
kernel void qwen4_inject(
    device float*        values  [[buffer(0)]],
    device const float*  output  [[buffer(1)]],
    device const float*  weights [[buffer(2)]],
    constant Qwen4Rows&  p       [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.width * p.rows * p.count) { return; }
    const float weight = 2.0f * qwen4_sigmoid(weights[i / p.width] / float(p.rows));
    const uint token = i / (p.width * p.rows);
    values[i] += output[token * p.width + i % p.width] * weight;
}

// attended *= sigmoid(gates). `query` holds the query of each head followed by its gates.
// Dispatch: elementwise over count * width * rows, one row for each head.
kernel void qwen4_head_gate(
    device float*        attended [[buffer(0)]],
    device const float*  query    [[buffer(1)]],
    constant Qwen4Rows&  p        [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.width * p.rows * p.count) { return; }
    const uint head = i / p.width;
    attended[i] *= qwen4_sigmoid(query[(2 * head + 1) * p.width + i % p.width]);
}

// Every row of gated = sigmoid(signed_root(key . query / sqrt(width))) * value
// Dispatch: threadgroups=(count * rows, 1, 1), threads=(32, 1, 1).
kernel void qwen4_ngram_gate(
    device const float*  keys    [[buffer(0)]],
    device const float*  queries [[buffer(1)]],
    device const float*  value   [[buffer(2)]],
    device float*        gated   [[buffer(3)]],
    constant Qwen4Rows&  p       [[buffer(4)]],
    uint row   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]])
{
    const uint start = row * p.width;
    float product = 0.0f;
    for (uint i = lane; i < p.width; i += lanes) {
        product = fma(keys[start + i], queries[start + i], product);
    }
    const float x = simd_sum(product) * (1.0f / sqrt(float(p.width)));
    // The square root of the magnitude, with the sign of x. Zero stays zero.
    const float root = x == 0.0f ? 0.0f : copysign(sqrt(max(fabs(x), 1e-6f)), x);
    const float gate = qwen4_sigmoid(root);
    for (uint i = lane; i < p.width; i += lanes) { gated[start + i] = gate * value[row / p.rows * p.width + i]; }
}

// values += gated + filtered
// Dispatch: elementwise over count * width * rows.
kernel void qwen4_ngram_add(
    device float*        values   [[buffer(0)]],
    device const float*  gated    [[buffer(1)]],
    device const float*  filtered [[buffer(2)]],
    constant Qwen4Rows&  p        [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.width * p.rows * p.count) { return; }
    values[i] += gated[i] + filtered[i];
}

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

// A single SIMD group owns each key head and each pair of update coefficients.
// The projection and the two small products are dead after this dispatch.
kernel void qwen4_linear_prepare(
    device float*               qkv     [[buffer(0)]],
    device float*               alpha   [[buffer(1)]],
    device float*               beta    [[buffer(2)]],
    device const float*         a_log   [[buffer(3)]],
    device const float*         dt_bias [[buffer(4)]],
    constant Qwen4LinearParams& p       [[buffer(5)]],
    uint2 at   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]])
{
    const uint head = at.x, i = at.y * p.value_heads + head;
    if (lane == 0u) {
        const float rate = min(exp(a_log[head]), FLT_MAX);
        alpha[i] = exp(-rate * qwen4_softplus(alpha[i] + dt_bias[head]));
        beta[i] = qwen4_sigmoid(beta[i]);
    }
    if (head >= p.key_heads) { return; }
    const uint keys = p.key_heads * p.key_width;
    const uint stride = 2u * keys + p.value_heads * p.value_width;
    device float* query = qkv + at.y * stride + head * p.key_width;
    device float* key = query + keys;
    float qs = 0.0f, ks = 0.0f;
    for (uint j = lane; j < p.key_width; j += lanes) {
        qs = fma(query[j], query[j], qs);
        ks = fma(key[j], key[j], ks);
    }
    qs = simd_sum(qs);
    ks = simd_sum(ks);
    const float qf = 1.0f / sqrt(qs + 1e-6f);
    const float kf = 1.0f / sqrt(ks + 1e-6f);
    for (uint j = lane; j < p.key_width; j += lanes) {
        query[j] = isfinite(qs) ? query[j] * qf : 0.0f;
        key[j] = isfinite(ks) ? key[j] * kf : 0.0f;
    }
}

// Columns never read one another. Keep the same lanes and the same reduction
// order as one step, but visit every token before returning a column to memory.
kernel void qwen4_linear_scan(
    device const float*         qkv     [[buffer(0)]],
    device const float*         decay   [[buffer(1)]],
    device const float*         write   [[buffer(2)]],
    device float*               memory  [[buffer(3)]],
    device float*               reads   [[buffer(4)]],
    constant Qwen4LinearParams& p       [[buffer(5)]],
    uint2 at   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]])
{
    const uint head = at.y;
    const uint first = at.x * QWEN4_COLUMNS;
    const uint key_head = head / (p.value_heads / p.key_heads);
    const uint keys = p.key_heads * p.key_width;
    const uint values = p.value_heads * p.value_width;
    const uint start = head * p.value_width + first;
    device float* base = memory + ulong(start) * p.key_width;
    // Both subscripts have static bounds, including for narrow or odd-sized heads.
    float state[QWEN4_COLUMNS][QWEN4_LANE_KEYS];
    #pragma unroll
    for (uint c = 0u; c < QWEN4_COLUMNS; ++c) {
        if (first + c < p.value_width) {
            #pragma unroll
            for (uint n = 0u; n < QWEN4_LANE_KEYS; ++n) {
                const uint i = n * lanes + lane;
                if (i >= p.key_width) { continue; }
                state[c][n] = base[c * p.key_width + i];
            }
        }
    }
    const float root = 1.0f / sqrt(float(p.key_width));
    for (uint row = 0u; row < p.count; ++row) {
        device const float* x = qkv + row * (2u * keys + values);
        device const float* q = x + key_head * p.key_width;
        device const float* k = q + keys;
        const uint coeff = row * p.value_heads + head;
        #pragma unroll
        for (uint c = 0u; c < QWEN4_COLUMNS; ++c) {
            if (first + c < p.value_width) {
                float recalled = 0.0f;
                #pragma unroll
                for (uint n = 0u; n < QWEN4_LANE_KEYS; ++n) {
                    const uint i = n * lanes + lane;
                    if (i >= p.key_width) { continue; }
                    state[c][n] *= decay[coeff];
                    recalled = fma(state[c][n], k[i], recalled);
                }
                const float change = (x[2u * keys + start + c] - simd_sum(recalled)) * write[coeff];
                float read = 0.0f;
                #pragma unroll
                for (uint n = 0u; n < QWEN4_LANE_KEYS; ++n) {
                    const uint i = n * lanes + lane;
                    if (i >= p.key_width) { continue; }
                    const float next = fma(k[i], change, state[c][n]);
                    state[c][n] = next;
                    read = fma(next, q[i], read);
                }
                read = simd_sum(read);
                if (lane == 0u) { reads[row * values + start + c] = read * root; }
            }
        }
    }
    #pragma unroll
    for (uint c = 0u; c < QWEN4_COLUMNS; ++c) {
        if (first + c < p.value_width) {
            #pragma unroll
            for (uint n = 0u; n < QWEN4_LANE_KEYS; ++n) {
                const uint i = n * lanes + lane;
                if (i >= p.key_width) { continue; }
                base[c * p.key_width + i] = state[c][n];
            }
        }
    }
}

// One SIMD group per token and value head.
kernel void qwen4_linear_finish(
    device float*               reads [[buffer(0)]],
    device const float*         z     [[buffer(1)]],
    device const float*         scale [[buffer(2)]],
    constant Qwen4LinearParams& p     [[buffer(3)]],
    uint2 at   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]])
{
    const uint start = (at.y * p.value_heads + at.x) * p.value_width;
    float squares = 0.0f;
    for (uint j = lane; j < p.value_width; j += lanes) {
        float read = reads[start + j];
        squares = fma(read, read, squares);
    }
    const float inverse = 1.0f / sqrt(simd_sum(squares) / float(p.value_width) + p.epsilon);
    for (uint j = lane; j < p.value_width; j += lanes) {
        const float x = z[start + j];
        const float gate = p.silu_gate != 0 ? x * qwen4_sigmoid(x) : qwen4_sigmoid(x);
        reads[start + j] = reads[start + j] * inverse * scale[j] * gate;
    }
}
