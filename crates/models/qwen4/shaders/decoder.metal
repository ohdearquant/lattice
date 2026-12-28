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
    float epsilon;
    uint  silu_gate;
    uint  count;
};

constant uint QWEN4_LANE_KEYS = (QWEN4_KEY_WIDTH + QWEN4_LANES - 1u) / QWEN4_LANES;

// The last partial round belongs to the first lanes. They must all take part
// in the two reductions, including lanes with no key.
template<uint Width>
inline uint qwen4_lane_elements(uint lane)
{
    return Width / QWEN4_LANES + uint(lane < Width % QWEN4_LANES);
}

// log(1 + exp(x)), which keeps a small exp(x) that 1 + exp(x) rounds away.
inline float qwen4_softplus(float x)
{
    if (x > 20.0f) { return x; }
    const float e = exp(x);
    const float sum = 1.0f + e;
    return sum == 1.0f ? e : log(sum) * e / (sum - 1.0f);
}

// A single SIMD group owns each key head and each pair of update coefficients.
// The projection and the two small products are dead after this dispatch.
kernel void qwen4_linear_prepare(
    device float*               qkv     [[buffer(0)]],
    device float*               alpha   [[buffer(1)]],
    device float*               beta    [[buffer(2)]],
    device const float*         a_log   [[buffer(3)]],
    device const float*         dt_bias [[buffer(4)]],
    uint2 at   [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint head = at.x;
    const ulong i = ulong(at.y) * QWEN4_VALUE_HEADS + head;
    if (lane == 0u) {
        const float rate = min(exp(a_log[head]), FLT_MAX);
        alpha[i] = exp(-rate * qwen4_softplus(alpha[i] + dt_bias[head]));
        beta[i] = qwen4_sigmoid(beta[i]);
    }
    if (head >= QWEN4_KEY_HEADS) { return; }
    const uint keys = QWEN4_KEY_HEADS * QWEN4_KEY_WIDTH;
    const uint stride = 2u * keys + QWEN4_VALUE_HEADS * QWEN4_VALUE_WIDTH;
    device float* query = qkv + ulong(at.y) * stride + head * QWEN4_KEY_WIDTH;
    device float* key = query + keys;
    const uint slots = qwen4_lane_elements<QWEN4_KEY_WIDTH>(lane);
    float qs = 0.0f, ks = 0.0f;
    #pragma unroll
    for (uint n = 0u; n < slots; ++n) {
        const uint j = n * QWEN4_LANES + lane;
        qs = fma(query[j], query[j], qs);
        ks = fma(key[j], key[j], ks);
    }
    qs = simd_sum(qs);
    ks = simd_sum(ks);
    const float qf = 1.0f / sqrt(qs + 1e-6f);
    const float kf = 1.0f / sqrt(ks + 1e-6f);
    #pragma unroll
    for (uint n = 0u; n < slots; ++n) {
        const uint j = n * QWEN4_LANES + lane;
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
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint head = at.y;
    const uint first = at.x * QWEN4_COLUMNS;
    const uint key_head = head / (QWEN4_VALUE_HEADS / QWEN4_KEY_HEADS);
    const uint keys = QWEN4_KEY_HEADS * QWEN4_KEY_WIDTH;
    const uint values = QWEN4_VALUE_HEADS * QWEN4_VALUE_WIDTH;
    const uint start = head * QWEN4_VALUE_WIDTH + first;
    const uint slots = qwen4_lane_elements<QWEN4_KEY_WIDTH>(lane);
#if QWEN4_VALUE_WIDTH % QWEN4_COLUMNS
    const uint columns = min(QWEN4_COLUMNS, QWEN4_VALUE_WIDTH - first);
#else
    constexpr uint columns = QWEN4_COLUMNS;
#endif
    device float* base = memory + ulong(start) * QWEN4_KEY_WIDTH;
    float state[QWEN4_COLUMNS][QWEN4_LANE_KEYS];
    #pragma unroll
    for (uint c = 0u; c < columns; ++c) {
        #pragma unroll
        for (uint n = 0u; n < slots; ++n) {
            state[c][n] = base[c * QWEN4_KEY_WIDTH + n * QWEN4_LANES + lane];
        }
    }
    const float root = 1.0f / sqrt(float(QWEN4_KEY_WIDTH));
    for (uint row = 0u; row < p.count; ++row) {
        device const float* x = qkv + ulong(row) * (2u * keys + values);
        device const float* query = x + key_head * QWEN4_KEY_WIDTH;
        device const float* key = query + keys;
        const ulong coeff = ulong(row) * QWEN4_VALUE_HEADS + head;
        // Share key loads across columns without reordering any column's additions.
        float recalled[QWEN4_COLUMNS] = {0.0f};
        #pragma unroll
        for (uint n = 0u; n < slots; ++n) {
            const float k = key[n * QWEN4_LANES + lane];
            #pragma unroll
            for (uint c = 0u; c < columns; ++c) {
                state[c][n] *= decay[coeff];
                recalled[c] = fma(state[c][n], k, recalled[c]);
            }
        }
        float change[QWEN4_COLUMNS];
        #pragma unroll
        for (uint c = 0u; c < columns; ++c) {
            change[c] = (x[2u * keys + start + c] - simd_sum(recalled[c])) * write[coeff];
        }
        float read[QWEN4_COLUMNS] = {0.0f};
        #pragma unroll
        for (uint n = 0u; n < slots; ++n) {
            const float k = key[n * QWEN4_LANES + lane];
            const float q = query[n * QWEN4_LANES + lane];
            #pragma unroll
            for (uint c = 0u; c < columns; ++c) {
                const float next = fma(k, change[c], state[c][n]);
                state[c][n] = next;
                read[c] = fma(next, q, read[c]);
            }
        }
        #pragma unroll
        for (uint c = 0u; c < columns; ++c) {
            const float sum = simd_sum(read[c]);
            if (lane == 0u) { reads[ulong(row) * values + start + c] = sum * root; }
        }
    }
    #pragma unroll
    for (uint c = 0u; c < columns; ++c) {
        #pragma unroll
        for (uint n = 0u; n < slots; ++n) {
            base[c * QWEN4_KEY_WIDTH + n * QWEN4_LANES + lane] = state[c][n];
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
    uint lane  [[thread_index_in_simdgroup]])
{
    const ulong start = (ulong(at.y) * QWEN4_VALUE_HEADS + at.x) * QWEN4_VALUE_WIDTH;
    const uint slots = qwen4_lane_elements<QWEN4_VALUE_WIDTH>(lane);
    float squares = 0.0f;
    #pragma unroll
    for (uint n = 0u; n < slots; ++n) {
        const uint j = n * QWEN4_LANES + lane;
        float read = reads[start + j];
        squares = fma(read, read, squares);
    }
    const float inverse = 1.0f / sqrt(simd_sum(squares) / float(QWEN4_VALUE_WIDTH) + p.epsilon);
    #pragma unroll
    for (uint n = 0u; n < slots; ++n) {
        const uint j = n * QWEN4_LANES + lane;
        const float x = z[start + j];
        const float gate = p.silu_gate != 0 ? x * qwen4_sigmoid(x) : qwen4_sigmoid(x);
        reads[start + j] = reads[start + j] * inverse * scale[j] * gate;
    }
}
