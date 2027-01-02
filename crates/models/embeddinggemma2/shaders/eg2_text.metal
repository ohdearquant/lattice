#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

// The text layers with the bits of the CPU layers in encoder/src/layers: every sum here adds the
// same values in the same order.

#define EG2_LOW(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15)
#define EG2_HIGH(F) F(16) F(17) F(18) F(19) F(20) F(21) F(22) F(23) F(24) F(25) F(26) F(27) F(28) F(29) F(30) F(31)

// The matrix lies in panels of 32 output columns, [column / 32][inner][column % 32]. Thread x owns
// one output column and thread row y four rows. All loads of a step come before its arithmetic.
// p is the first matrix value, the inner size, the output columns and the rows. Columns from
// layout.x on multiply `other` instead of `input`; layout.y is the row pitch of both.
#define EG2_WEIGHTS(q) \
    w[4 * q] = matrix[weight + 32 * (i + 4 * q)]; \
    w[4 * q + 1] = matrix[weight + 32 * (i + 4 * q + 1)]; \
    w[4 * q + 2] = matrix[weight + 32 * (i + 4 * q + 2)]; \
    w[4 * q + 3] = matrix[weight + 32 * (i + 4 * q + 3)];
#define EG2_TERM(q, j) \
    acc = fma(float4(a[j], b[j], c[j], d[j]), float4(as_type<float>(uint(w[4 * q + j]) << 16)), acc);
#define EG2_TERMS(q) { \
    float4 a = i0[i / 4 + q], b = i1[i / 4 + q], c = i2[i / 4 + q], d = i3[i / 4 + q]; \
    EG2_TERM(q, 0) EG2_TERM(q, 1) EG2_TERM(q, 2) EG2_TERM(q, 3) }

kernel void project(device const ushort *matrix [[buffer(0)]],
                    device const float *input [[buffer(1)]],
                    device float *output [[buffer(2)]],
                    constant uint4 &p [[buffer(3)]],
                    device const float *other [[buffer(4)]],
                    constant uint2 &layout [[buffer(5)]],
                    uint2 pos [[thread_position_in_grid]]) {
    uint base = p.x, k = p.y, cols = p.z, rows = p.w;
    uint column = pos.x, r = pos.y * 4;
    uint weight = base + (column / 32) * (k * 32) + column % 32;
    uint4 index = min(r + uint4(0, 1, 2, 3), uint4(rows - 1)) * layout.y;
    device const float *source = column < layout.x ? input : other;
    device const float4 *i0 = (device const float4 *)(source + index.x);
    device const float4 *i1 = (device const float4 *)(source + index.y);
    device const float4 *i2 = (device const float4 *)(source + index.z);
    device const float4 *i3 = (device const float4 *)(source + index.w);
    float4 acc(0.0f);
    for (uint i = 0; i < k; i += 64) {
        ushort w[64];
        EG2_LOW(EG2_WEIGHTS)
        EG2_LOW(EG2_TERMS)
    }
    for (uint i = 0; i < 4 && r + i < rows; ++i) output[(r + i) * cols + column] = acc[i];
}

#undef EG2_WEIGHTS
#undef EG2_TERM
#undef EG2_TERMS

// What the CPU refuses becomes NaN here and reaches the output rows, which the host checks.
inline float invalid_number() { return as_type<float>(0x7fc00000u); }

// Positive normal operands only.
inline float inverse(float x) {
    uint e = as_type<uint>(x) >> 23;
    if (!e || e > 252u) return invalid_number();
    return precise::divide(1.0f, x);
}

inline float root(float x) {
    uint e = as_type<uint>(x) >> 23;
    if (!e || e >= 255u) return invalid_number();
    return precise::sqrt(x);
}

inline float exp_weight(float x) {
    if (isnan(x) || x > 0.0f) return invalid_number();
    x = max(x, -87.33f);
    float n = (x * 1.4426950408889634f + 12582912.0f) - 12582912.0f;
    float r = fma(n, -0.69314575f, x);
    r = fma(n, -1.4286068e-6f, r);
    float y = 0.041458607f;
    y = fma(y, r, 0.16790907f);
    y = fma(y, r, 0.5000436f);
    y = fma(y, r, 0.9999634f);
    y = fma(y, r, 0.9999993f);
    return y * as_type<float>(uint(int(n) + 127) << 23);
}

inline float gate(float x) {
    if (!isfinite(x)) return invalid_number();
    float a = min(max(x, 0.0f - x), 5.375f);
    float y = 2.1363002e-8f;
    y = fma(y, a, -6.4751293e-7f);
    y = fma(y, a, 8.156651e-6f);
    y = fma(y, a, -5.4840708e-5f);
    y = fma(y, a, 2.071581e-4f);
    y = fma(y, a, -4.0671782e-4f);
    y = fma(y, a, 3.0957392e-4f);
    y = fma(y, a, -6.6701e-4f);
    y = fma(y, a, 4.226364e-3f);
    y = fma(y, a, 4.6682428e-3f);
    y = fma(y, a, -5.0177306e-2f);
    y = fma(y, a, -1.6773514e-1f);
    y = fma(y, a, 8.408964e-1f);
    float square = y * y;
    return fma(a, 0.0f - square * square, max(x, 0.0f));
}

// The row kernels from here to combine_ple run one SIMD group of 32 lanes per row or head. Lane l
// holds elements l, l + 32, and so on.
#define E8(f, o) f(o) f(o + 1) f(o + 2) f(o + 3) f(o + 4) f(o + 5) f(o + 6) f(o + 7)

// The CPU adds the squares in 16 partial sums. Sum t visits t, t + 16, t + 32 in order, so lanes l
// and l + 16 take turns.
#define TURN(i) { \
    float y = simd_shuffle(v[i], ushort(lane ^ 16u)); \
    sum = fma(v[i], v[i], sum); \
    sum = fma(y, y, sum); }
inline float rms_of(thread const float *v, bool wide, uint lane) {
    float sum = 0.0f;
    E8(TURN, 0)
    if (wide) { E8(TURN, 8) }
    // Only lanes 0 and 2 after these three stages reach the broadcasts.
    sum += simd_shuffle_down(sum, 4);
    sum += simd_shuffle_down(sum, 8);
    sum += simd_shuffle_down(sum, 1);
    float square = simd_broadcast(sum, 0) + simd_broadcast(sum, 2);
    float mean = square * (wide ? 0.001953125f : 0.00390625f);
    return inverse(root(mean + 1e-6f));
}
#undef TURN

#define LOADX(i) v[i] = x[lane + 32 * (i)];

// At gain zero, seed the residual from the input. Later, recover normalized rows
// from the residual when the scores have used the same space.
kernel void first_rows(device const float *input [[buffer(0)]],
                       device const float *gains [[buffer(1)]],
                       device float *hidden [[buffer(2)]],
                       device float *normed [[buffer(3)]],
                       constant uint &gain [[buffer(4)]],
                       uint r [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    device const float *x = gain ? hidden + r * 512 : input + r * 512;
    float v[16];
    E8(LOADX, 0) E8(LOADX, 8)
    float inv = rms_of(v, true, lane);
    if (!gain) {
#define SEED(i) hidden[r * 512 + lane + 32 * (i)] = v[i];
        E8(SEED, 0) E8(SEED, 8)
#undef SEED
    }
    device const float *g = gains + (gain ? gain : 512u) + lane;
#define PUT(i) normed[r * 512 + lane + 32 * (i)] = (v[i] * inv) * g[32 * (i)];
    E8(PUT, 0) E8(PUT, 8)
#undef PUT
}

// One group per head. Each row holds QKV (p.w = 0), Q alone (1) or KV alone (2).
// p.z starts at the position of the first row in this batch.
kernel void prepare_heads(device float *qkv [[buffer(0)]],
                          device const float *gains [[buffer(1)]],
                          device const float *angles [[buffer(2)]],
                          constant uint4 &p [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    uint d = p.x, heads = p.w == 0 ? 4 + 1024 / d : (p.w == 1 ? 4 : 1024 / d);
    uint head = group % heads + (p.w == 2 ? 4 : 0), token = group / heads;
    bool wide = d == 512;
    device float *x = qkv + group * d;
    float v[16], g[16], t[16];
    E8(LOADX, 0)
    if (wide) { E8(LOADX, 8) }
    bool turn = head < 4 + 512 / d;
    if (turn) {
        device const float *gain = gains + p.y + (head < 4 ? 0 : d) + lane;
        device const float *angle = angles + p.z + token * d + lane;
#define READ(i) g[i] = gain[32 * (i)]; t[i] = angle[32 * (i)];
        E8(READ, 0)
        if (wide) { E8(READ, 8) }
#undef READ
    }
    float inv = rms_of(v, wide, lane);
    if (!turn) {
#define PUT(i) x[lane + 32 * (i)] = v[i] * inv;
        E8(PUT, 0)
        if (wide) { E8(PUT, 8) }
#undef PUT
        return;
    }
#define TURNED(i, n) { \
    float a = (v[i] * inv) * g[i], b = (v[i + n] * inv) * g[i + n]; \
    float c = t[i], s = t[i + n]; \
    x[lane + 32 * (i)] = a * c - b * s; x[lane + 32 * (i + n)] = b * c + a * s; }
    if (wide) {
        TURNED(0, 8) TURNED(1, 8) TURNED(2, 8) TURNED(3, 8) TURNED(4, 8) TURNED(5, 8) TURNED(6, 8) TURNED(7, 8)
    } else {
        TURNED(0, 4) TURNED(1, 4) TURNED(2, 4) TURNED(3, 4)
    }
#undef TURNED
}

// Adds the normalized projection to the hidden row. After attention (p.y 0) and after the
// per-layer block (p.y 2) the group also prepares the next input; after the feed-forward block
// (p.y 1) the per-layer block reads the hidden row itself.
kernel void residual(device float *projection [[buffer(0)]],
                     device float *hidden [[buffer(1)]],
                     device const float *gains [[buffer(2)]],
                     constant uint2 &p [[buffer(3)]],
                     uint r [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    device float *x = projection + r * 512;
    device float *h = hidden + r * 512 + lane;
    device const float *g = gains + p.x + lane;
    float v[16], u[16], a[16], b[16];
#define READ(i) v[i] = x[lane + 32 * (i)]; u[i] = h[32 * (i)]; a[i] = g[32 * (i)];
#define NEXT(i) b[i] = n[32 * (i)];
    float last = 1.0f;
    E8(READ, 0) E8(READ, 8)
    if (p.y != 1) {
        device const float *n = g + (p.y == 2 ? 513 : 512);
        E8(NEXT, 0) E8(NEXT, 8)
        if (p.y == 2) last = gains[p.x + 512];
    }
#undef READ
#undef NEXT
    float inv = rms_of(v, true, lane);
#define ADD(i) v[i] = (u[i] + (v[i] * inv) * a[i]) * last; h[32 * (i)] = v[i];
    E8(ADD, 0) E8(ADD, 8)
#undef ADD
    if (p.y == 1) return;
    inv = rms_of(v, true, lane);
#define PUT(i) x[lane + 32 * (i)] = (v[i] * inv) * b[i];
    E8(PUT, 0) E8(PUT, 8)
#undef PUT
}

// Each packed row is the unscaled per-layer projection, then the gate before its activation.
kernel void combine_ple(device float *packed [[buffer(0)]],
                        device const float *gains [[buffer(1)]],
                        uint r [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    device const float *x = packed + r * 1024;
    float v[16], u[16], a[16];
#define READ(i) v[i] = x[lane + 32 * (i)]; u[i] = x[512 + lane + 32 * (i)]; a[i] = gains[lane + 32 * (i)];
    E8(READ, 0) E8(READ, 8)
#undef READ
#define SCALED(i) v[i] *= 0.04419417382415922f;
    E8(SCALED, 0) E8(SCALED, 8)
#undef SCALED
    float inv = rms_of(v, true, lane);
#define PUT(i) packed[r * 1024 + lane + 32 * (i)] = gate(u[i]) * ((v[i] * inv) * a[i]);
    E8(PUT, 0) E8(PUT, 8)
#undef PUT
}
#undef LOADX
#undef E8

// Each packed row is the gate projection, then the up projection.
kernel void activate(device float *packed [[buffer(0)]],
                     uint i [[thread_position_in_grid]]) {
    device float *row = packed + (i / 2048) * 4096 + i % 2048;
    row[0] = gate(row[0]) * row[2048];
}

#define EG2_QK(i) x[i] = q[j + i]; y[i] = key[j + i];
#define EG2_DOT(i) \
    s = fma(x[i].x, y[i].x, s); s = fma(x[i].y, y[i].y, s); \
    s = fma(x[i].z, y[i].z, s); s = fma(x[i].w, y[i].w, s);

inline float ordered_head_dot(device const float4 *q, device const float4 *key, uint d) {
    float s = 0.0f;
    for (uint j = 0; j < d / 4; j += 16) {
        float4 x[16], y[16];
        EG2_LOW(EG2_QK)
        EG2_LOW(EG2_DOT)
    }
    return s;
}
#undef EG2_QK
#undef EG2_DOT

// Attention over more than 32 keys runs in blocks of query rows: `scores`, then `weigh`, then `mix`.
// A block holds `rows` rows from row `from` on and the keys that one of them sees, `count` from key
// first on. Scores lie in [head][row][key]. q is the offset of the first query of this
// block. K and V occupy the last 1024 values of each KV row, with or without Q before them.
struct Block { uint d, rows, from, first, count, q, q_pitch, kv_pitch; };

// Thread x owns one key and thread row y four query rows.
kernel void scores(device const float *packed [[buffer(0)]],
                   constant Block &b [[buffer(1)]],
                   device float *out [[buffer(2)]],
                   uint3 pos [[thread_position_in_grid]]) {
    uint d = b.d, pitch = b.kv_pitch, r = pos.y * 4, h = pos.z;
    if (pos.x >= b.count) return;
    uint4 index = b.q + min(r + uint4(0, 1, 2, 3), uint4(b.rows - 1)) * b.q_pitch + h * d;
    device const float4 *q0 = (device const float4 *)(packed + index.x);
    device const float4 *q1 = (device const float4 *)(packed + index.y);
    device const float4 *q2 = (device const float4 *)(packed + index.z);
    device const float4 *q3 = (device const float4 *)(packed + index.w);
    device const float4 *key =
        (device const float4 *)(packed + (b.first + pos.x) * pitch + (pitch - 1024) + (h / (4 / (512 / d))) * d);
    float4 acc(0.0f);
#define EG2_READ(q) a[q] = q0[i + q]; c[q] = q1[i + q]; e[q] = q2[i + q]; g[q] = q3[i + q]; k[q] = key[i + q];
#define EG2_TERM(q, j) acc = fma(float4(a[q][j], c[q][j], e[q][j], g[q][j]), float4(k[q][j]), acc);
#define EG2_TERMS(q) EG2_TERM(q, 0) EG2_TERM(q, 1) EG2_TERM(q, 2) EG2_TERM(q, 3)
    for (uint i = 0; i < d / 4; i += 4) {
        float4 a[4], c[4], e[4], g[4], k[4];
        EG2_READ(0) EG2_READ(1) EG2_READ(2) EG2_READ(3)
        EG2_TERMS(0) EG2_TERMS(1) EG2_TERMS(2) EG2_TERMS(3)
    }
#undef EG2_READ
#undef EG2_TERM
#undef EG2_TERMS
    for (uint i = 0; i < 4 && r + i < b.rows; ++i)
        out[(h * b.rows + r + i) * b.count + pos.x] = acc[i];
}

// Lanes 0 to 3 add every fourth weight from the first visible key, across groups of 32.
// Add the last one to three weights only after combining these four sums.
inline float add_weights(float sum, float w, uint lane, uint count) {
    for (uint i = 0; i + 4 <= count; i += 4)
        sum += simd_shuffle(w, ushort(i + (lane & 3u)));
    return sum;
}

inline float weight_scale(float sum, float w, uint count) {
    sum += simd_shuffle_xor(sum, ushort(1));
    sum += simd_shuffle_xor(sum, ushort(2));
    float total = simd_broadcast_first(sum);
    for (uint i = count & ~3u; i < count; ++i) total += simd_shuffle(w, ushort(i));
    return inverse(total);
}

// One SIMD group turns one query head into weights. Layers of 256 wide heads see 512
// tokens on each side. Only the keys in sight enter the softmax, whose total the CPU adds in four
// lanes and then the tail. The other keys of the block get the weight zero.
kernel void weigh(device float *scores [[buffer(0)]],
                  constant Block &b [[buffer(1)]],
                  uint i [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_threadgroup]]) {
    device float *s = scores + i * b.count;
    uint r = b.from + i % b.rows, begin = 0, end = b.count;
    if (b.d == 256) {
        begin = r > b.first + 512 ? r - b.first - 512 : 0;
        end = min(end, r + 513 - b.first);
    }
    float peak = -INFINITY;
    bool valid = true;
    for (uint k = begin + lane; k < end; k += 32) {
        valid = valid && isfinite(s[k]);
        peak = max(peak, s[k]);
    }
    peak = simd_max(peak);
    if (!simd_all(valid)) peak = invalid_number();

    float sum = 0.0f, w = 0.0f;
    for (uint base = begin; base < end; base += 32) {
        uint k = base + lane;
        w = k < end ? exp_weight(s[k] - peak) : 0.0f;
        if (k < end) s[k] = w;
        sum = add_weights(sum, w, lane, min(end - base, 32u));
    }
    float scale = weight_scale(sum, w, (end - begin) % 32);
    for (uint k = lane; k < begin; k += 32) s[k] = 0.0f;
    for (uint k = begin + lane; k < end; k += 32) s[k] *= scale;
    for (uint k = end + lane; k < b.count; k += 32) s[k] = 0.0f;
}

// Replaces the query heads by the weighted sums of the values. Thread x owns one column of a head
// and thread row y four query rows. A weight of zero leaves the bits of a sum as they are.
kernel void mix(device float *packed [[buffer(0)]],
                constant Block &b [[buffer(1)]],
                device const float *weights [[buffer(2)]],
                uint3 pos [[thread_position_in_grid]]) {
    uint d = b.d, pitch = b.kv_pitch, r = pos.y * 4, h = pos.z;
    uint4 index = (h * b.rows + min(r + uint4(0, 1, 2, 3), uint4(b.rows - 1))) * b.count;
    device const float *value =
        packed + b.first * pitch + (pitch - 512) + (h / (4 / (512 / d))) * d + pos.x;
    float4 acc(0.0f);
    for (uint k = 0; k < b.count; ++k)
        acc = fma(float4(weights[index.x + k], weights[index.y + k], weights[index.z + k],
                         weights[index.w + k]), float4(value[k * pitch]), acc);
    for (uint i = 0; i < 4 && r + i < b.rows; ++i)
        packed[b.q + (r + i) * b.q_pitch + h * d + pos.x] = acc[i];
}

// Attention over up to 32 keys: one SIMD group per query head, one lane per key. Every load comes
// before the arithmetic that needs it, and literal indices keep private arrays in registers.
inline float short_weight(float score, uint lane, uint rows) {
    bool valid = simd_all(lane >= rows || isfinite(score));
    float peak = simd_max(score);
    float w = lane < rows ? exp_weight(valid ? score - peak : invalid_number()) : 0.0f;
    return w * weight_scale(add_weights(0.0f, w, lane, rows), w, rows);
}

#define EG2_READ(i) if (i < rows) values[i] = v[i * step + j];
#define EG2_ADD(i) if (i < rows) sum = fma(float2(simd_shuffle(w, ushort(i))), values[i], sum);

kernel void attend_short(device float *packed [[buffer(0)]],
                         constant uint2 &p [[buffer(1)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    uint d = p.x, rows = p.y, r = group / 4, h = group % 4;
    uint pitch = d * 4 + 1024;
    uint kv = 4 * d + (h / (4 / (512 / d))) * d;
    float score = -INFINITY;
    if (lane < rows) {
        device const float4 *q = (device const float4 *)(packed + r * pitch + h * d);
        device const float4 *k = (device const float4 *)(packed + lane * pitch + kv);
        score = ordered_head_dot(q, k, d);
    }
    // All lanes end their reads of this head before it is replaced.
    threadgroup_barrier(mem_flags::mem_device);
    float w = short_weight(score, lane, rows);
    uint width = d / 2, step = pitch / 2;
    device const float2 *v = (device const float2 *)(packed + kv + 512);
    device float2 *out = (device float2 *)(packed + r * pitch + h * d);
    for (uint j = lane; j < width; j += 32) {
        float2 values[32];
        EG2_LOW(EG2_READ)
        EG2_HIGH(EG2_READ)
        float2 sum(0.0f);
        EG2_LOW(EG2_ADD)
        EG2_HIGH(EG2_ADD)
        out[j] = sum;
    }
}
