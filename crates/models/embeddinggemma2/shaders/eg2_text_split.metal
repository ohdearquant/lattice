#if __METAL_VERSION__ < 400
#error "needs Metal 4.0"
#endif
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp;

// The layers for one long text. The matrix hardware multiplies two 16-bit numbers several times as
// fast as a pair with a 32-bit one, so the operands of every product are pairs of halves: the number
// rounded to a half, and what that misses, made larger. Each row of halves holds first the rounded
// numbers and then, `low` values later, the rests. What a product returns, every sum and the
// residual rows are in 32 bits. A number that no half can hold becomes NaN, which reaches the
// output rows, and the host then runs the text through the layers in 32 bits.
constant float REST = 2048.0f;
// Rows go into a product as a quarter of their value, values of attention as 256 times and weights
// as 16,384 times theirs. That uses the range of a half.
constant float VALUES = 256.0f;
constant float WEIGHTS = 16384.0f;

inline void put(device half *out, uint low, float x) {
    half high = half(x);
    out[0] = high;
    out[low] = half((x - float(high)) * REST);
}

inline float quarter(float x) {
    float y = x * 0.25f;
    return fabs(y) <= 65504.0f ? y : invalid_number();
}

// An operand of attention. The product in three parts takes the rest as above. The one in two takes
// high + 64 * rest, see `attention`. It is quicker, and the four layers with heads of 512 use it. In
// the other 20 layers its error can pass the limit.
inline bool in_two_parts(uint d) { return d == 512; }

inline void put_operand(device half *out, uint low, float x, uint d) {
    if (!in_two_parts(d)) return put(out, low, x);
    half high = half(x);
    out[0] = high;
    out[low] = half(fma(x - float(high), 64.0f, float(high)));
}

// Writes a row of 512 numbers over one that every lane has read.
inline void put_row(device float *row, thread const float *v, uint lane) {
    threadgroup_barrier(mem_flags::mem_device);
    device half *out = (device half *)row + lane;
    for (uint j = 0; j < 16; ++j) put(out + 32 * j, 512, quarter(v[j]));
}

#define LOADX(i) v[i] = x[lane + 32 * (i)];
#define SCALE(i) v[i] = (v[i] * inv) * g[32 * (i)];

// `first_rows` of eg2_text.metal. With gain 0 it starts the residual rows from the input, which the
// per-layer products read later.
kernel void split_rows(device float *input [[buffer(0)]],
                       device const float *gains [[buffer(1)]],
                       device float *hidden [[buffer(2)]],
                       device float *normed [[buffer(3)]],
                       constant uint &gain [[buffer(4)]],
                       uint r [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    device const float *x = (gain ? hidden : input) + r * 512;
    float v[16];
    E8(LOADX, 0) E8(LOADX, 8)
    if (!gain) {
        for (uint j = 0; j < 16; ++j) hidden[r * 512 + lane + 32 * j] = v[j];
        put_row(input + r * 512, v, lane);
    }
    float inv = rms_of(v, true, lane);
    device const float *g = gains + (gain ? gain : 512u) + lane;
    E8(SCALE, 0) E8(SCALE, 8)
    put_row(normed + r * 512, v, lane);
}

// `residual` of eg2_text.metal: adds the normalized projection to the residual row. Then it leaves
// the input of the next product in place of the projection: the row itself (kind 1) or the
// normalized row (kinds 0 and 2). Kind 3 leaves nothing there.
kernel void split_residual(device float *projection [[buffer(0)]],
                           device float *hidden [[buffer(1)]],
                           device const float *gains [[buffer(2)]],
                           constant uint2 &p [[buffer(3)]],
                           uint r [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
    device float *x = projection + r * 512;
    device float *h = hidden + r * 512 + lane;
    device const float *g = gains + p.x + lane;
    float v[16];
    E8(LOADX, 0) E8(LOADX, 8)
    float inv = rms_of(v, true, lane);
    float last = p.y == 2 ? gains[p.x + 512] : 1.0f;
#define ADD(i) v[i] = (h[32 * (i)] + (v[i] * inv) * g[32 * (i)]) * last; h[32 * (i)] = v[i];
    E8(ADD, 0) E8(ADD, 8)
#undef ADD
    if (p.y == 3) return;
    if (p.y != 1) {
        g += p.y == 2 ? 513 : 512;
        inv = rms_of(v, true, lane);
        E8(SCALE, 0) E8(SCALE, 8)
    }
    put_row(x, v, lane);
}

// `combine_ple` of eg2_text.metal.
kernel void split_combine(device float *packed [[buffer(0)]],
                          device const float *gains [[buffer(1)]],
                          uint r [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    device float *x = packed + r * 1024;
    float v[16];
    E8(LOADX, 0) E8(LOADX, 8)
    for (uint j = 0; j < 16; ++j) v[j] *= 0.04419417382415922f;
    float inv = rms_of(v, true, lane);
    for (uint j = 0; j < 16; ++j)
        v[j] = gate(x[512 + lane + 32 * j]) * ((v[j] * inv) * gains[lane + 32 * j]);
    put_row(x, v, lane);
}
#undef SCALE

// The heads of a layer. Heads 0 to 3 are queries, then come the keys and the values. `first` is the
// head in column 0. Queries and keys go into their product `scale` times their value.
struct Heads { uint d, gain, angles, first; float scale[2]; };

// Normalizes one head, scales and turns it unless it is a value, and writes it as an operand.
inline void put_head(device half *out, thread const float *v, device const float *gains,
                     device const float *angles, constant Heads &p, uint head, uint token, uint lane) {
    uint d = p.d, n = d / 64;
    float inv = rms_of(v, d == 512, lane);
    if (head >= 4 + 512 / d) {
        for (uint j = 0; j < 2 * n; ++j)
            put_operand(out + lane + 32 * j, d, (v[j] * inv) * VALUES, d);
        return;
    }
    device const float *g = gains + p.gain + (head < 4 ? 0 : d) + lane;
    device const float *t = angles + p.angles + token * d + lane;
    float scale = p.scale[head < 4 ? 0 : 1];
    for (uint j = 0; j < n; ++j) {
        float a = (v[j] * inv) * g[32 * j], b = (v[j + n] * inv) * g[32 * (j + n)];
        float c = t[32 * j], s = t[32 * (j + n)];
        put_operand(out + lane + 32 * j, d, (a * c - b * s) * scale, d);
        put_operand(out + lane + 32 * (j + n), d, (b * c + a * s) * scale, d);
    }
}

// Heads of 512, in place. Every row has `heads` of them.
kernel void split_heads(device float *packed [[buffer(0)]],
                        device const float *gains [[buffer(1)]],
                        device const float *angles [[buffer(2)]],
                        constant Heads &p [[buffer(3)]],
                        constant uint &heads [[buffer(4)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    device float *x = packed + group * 512;
    float v[16];
    E8(LOADX, 0) E8(LOADX, 8)
    threadgroup_barrier(mem_flags::mem_device);
    put_head((device half *)x, v, gains, angles, p, p.first + group % heads, group / heads, lane);
}
#undef LOADX

#define EACH(t) \
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < t.get_capacity(); ++i) \
        if (t.is_valid_element(i))
#define PRODUCT(rows, columns, turned) tensor_ops::matmul2d_descriptor( \
    rows, columns, static_cast<int>(dynamic_extent), false, turned, false, \
    tensor_ops::matmul2d_descriptor::mode::multiply_accumulate)

// The rows from x on times 32 columns of a matrix, whose panel starts at w: rest / REST + high.
#define WITH_MATRIX(op, sum, x, w, k, live, pitch) { \
    auto high = tensor(x, dextents<int, 2>{k, live}, array<int, 2>{1, pitch}); \
    auto rest = tensor((x) + (k), dextents<int, 2>{k, live}, array<int, 2>{1, pitch}); \
    auto panel = tensor(w, dextents<int, 2>{32, k}, array<int, 2>{1, 32}); \
    EACH(sum) sum[i] = 0.0f; \
    op.run(rest, panel, sum); \
    EACH(sum) sum[i] = sum[i] * (1.0f / REST); \
    op.run(high, panel, sum); }

// `project` of eg2_text.metal. p is the first matrix value, the inner size, the output columns and
// the rows. Columns from layout.x on multiply `other` instead of `input`; layout.y is the pitch of
// both in numbers of 32 bits. The result is `restore` times the product.
kernel void split_project(device bfloat *matrix [[buffer(0)]],
                          device half *input [[buffer(1)]],
                          device float *output [[buffer(2)]],
                          constant uint4 &p [[buffer(3)]],
                          device half *other [[buffer(4)]],
                          constant uint2 &layout [[buffer(5)]],
                          constant float &restore [[buffer(6)]],
                          uint2 group [[threadgroup_position_in_grid]]) {
    constexpr int M = EG2_PROJECT_ROWS;
    int k = int(p.y), width = int(p.z), pitch = 2 * int(layout.y);
    int column = int(group.x) * 32, row = int(group.y) * M, live = min(M, int(p.w) - row);
    device half *x = (uint(column) < layout.x ? input : other) + row * pitch;
    constexpr auto desc = PRODUCT(M, 32, false);
    tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using In = decltype(tensor(x, dextents<int, 2>{k, live}, array<int, 2>{1, pitch}));
    using Matrix = decltype(tensor(matrix, dextents<int, 2>{32, k}, array<int, 2>{1, 32}));
    auto sum = op.template get_destination_cooperative_tensor<In, Matrix, float>();
    WITH_MATRIX(op, sum, x, matrix + int(p.x) + column * k, k, live, pitch)
    EACH(sum) sum[i] = sum[i] * restore;
    auto to = tensor(output + row * width + column, dextents<int, 2>{32, live}, array<int, 2>{1, width});
    sum.store(to);
}

// `split_project` and then the heads of 256. Eight SIMD groups make one head, which they hand to each
// other in threadgroup memory. q is the first matrix value, the rows and the heads of a row.
kernel void split_project_heads(device bfloat *matrix [[buffer(0)]],
                                device half *input [[buffer(1)]],
                                device float *out [[buffer(2)]],
                                constant Heads &p [[buffer(3)]],
                                device const float *gains [[buffer(4)]],
                                device const float *angles [[buffer(5)]],
                                constant uint3 &q [[buffer(6)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr int M = EG2_HEAD_ROWS, D = 256, K = 512;
    threadgroup float tile[M * D];
    int row = int(group.y) * M, live = min(M, int(q.y) - row), pitch = 2 * K;
    device half *x = input + row * pitch;
    constexpr auto desc = PRODUCT(M, 32, false);
    tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using In = decltype(tensor(x, dextents<int, 2>{K, live}, array<int, 2>{1, pitch}));
    using Matrix = decltype(tensor(matrix, dextents<int, 2>{32, K}, array<int, 2>{1, 32}));
    auto sum = op.template get_destination_cooperative_tensor<In, Matrix, float>();
    WITH_MATRIX(op, sum, x, matrix + int(q.x) + (int(group.x) * D + int(sg) * 32) * K, K, live, pitch)
    auto to = tensor(tile + sg * 32, dextents<int, 2>{32, live}, array<int, 2>{1, D});
    sum.store(to);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg; i < uint(live); i += 8) {
        float v[16];
        for (uint j = 0; j < 8; ++j) v[j] = tile[i * D + lane + 32 * j] * 4.0f;
        uint token = uint(row) + i;
        put_head((device half *)(out + (token * q.z + group.x) * D), v, gains, angles, p,
                 p.first + group.x, token, lane);
    }
}

// The gate and the up projection, the activation and the input of the down projection. Column c of
// the up matrix lies 2,048 columns after column c of the gate matrix. p is the first matrix value and
// the rows.
kernel void split_gate(device bfloat *matrix [[buffer(0)]],
                       device half *input [[buffer(1)]],
                       device half *output [[buffer(2)]],
                       constant uint2 &p [[buffer(3)]],
                       uint2 group [[threadgroup_position_in_grid]]) {
    constexpr int M = EG2_PROJECT_ROWS, K = 512, F = 2048;
    int row = int(group.y) * M, column = int(group.x) * 32, live = min(M, int(p.y) - row);
    device half *x = input + row * 2 * K;
    device bfloat *w = matrix + int(p.x) + column * K;
    constexpr auto desc = PRODUCT(M, 32, false);
    tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using In = decltype(tensor(x, dextents<int, 2>{K, live}, array<int, 2>{1, 2 * K}));
    using Matrix = decltype(tensor(w, dextents<int, 2>{32, K}, array<int, 2>{1, 32}));
    auto open = op.template get_destination_cooperative_tensor<In, Matrix, float>();
    auto up = op.template get_destination_cooperative_tensor<In, Matrix, float>();
    WITH_MATRIX(op, open, x, w, K, live, 2 * K)
    WITH_MATRIX(op, up, x, w + F * K, K, live, 2 * K)
    auto high = op.template get_destination_cooperative_tensor<In, Matrix, half>();
    auto rest = op.template get_destination_cooperative_tensor<In, Matrix, half>();
    EACH(open) {
        // Both products are a quarter of their value, and so is what the next one reads.
        float v = gate(open[i] * 4.0f) * up[i];
        half y = half(fabs(v) <= 65504.0f ? v : invalid_number());
        high[i] = y;
        rest[i] = half((v - float(y)) * REST);
    }
    device half *out = output + row * 2 * F + column;
    auto to = tensor(out, dextents<int, 2>{32, live}, array<int, 2>{1, 2 * F});
    auto under = tensor(out + F, dextents<int, 2>{32, live}, array<int, 2>{1, 2 * F});
    high.store(to);
    rest.store(under);
}

// Attention runs in blocks of query rows: scores, weights, sums. A block holds `rows` rows from row
// `from` on and the keys that one of them sees, `count` from key `first` on. Scores lie in
// [head][row][key]. `q` is the offset of the first query row. A row of keys and values holds 1,024
// numbers, the keys first. `undo` takes the scales of queries and keys out of the scores.
struct Block { uint d, rows, from, first, count, q, q_pitch; float undo; };

// The keys that the `m` rows from row `row` of the block on see. Heads of 256 see 512 on each side.
inline int2 in_sight(constant Block &b, int row, int m) {
    int count = int(b.count);
    if (b.d != 256) return int2(0, count);
    int own = int(b.from) + row - int(b.first);
    return int2(max(own - 512, 0), min(own + m + 512, count));
}

// Where the keys (or values) of a query head lie in a row: four query heads share two heads of 256 or
// one of 512.
inline int shared_head(int d, int h) { return d == 256 ? h / 2 * 256 : 0; }

// The product of `m` rows from `left` on with `n` rows (scores) or columns (sums) from `right` on.
// With a = high + rest / REST for both operands, three parts give
//     high * high' + (rest * high' + high * rest') / REST.
// With b = high + 64 * (a - high), two parts give (high * high' + b * b' / 63) * 63 / 64. Then the terms
// with one rest are exact and the one with both is 64 times too large. Where one key repeats, those
// errors have one sign and add up.
template <bool scores, int parts>
inline void attention(device half *left, device half *right, device float *out, int m, int n, int k,
                      int left_low, int right_low, int left_pitch, int right_pitch, int out_pitch,
                      int d, float undo) {
    constexpr int M = scores ? EG2_SCORE_ROWS : EG2_MIX_ROWS, N = 64;
    constexpr auto desc = PRODUCT(M, N, scores);
    tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto shape = dextents<int, 2>{scores ? k : n, scores ? n : k};
    auto a = tensor(left, dextents<int, 2>{k, m}, array<int, 2>{1, left_pitch});
    auto b = tensor(right, shape, array<int, 2>{1, right_pitch});
    auto low_a = tensor(left + left_low, dextents<int, 2>{k, m}, array<int, 2>{1, left_pitch});
    auto low_b = tensor(right + right_low, shape, array<int, 2>{1, right_pitch});
    auto value = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    EACH(value) value[i] = 0.0f;
    if constexpr (parts == 3) {
        op.run(low_a, b, value);
        op.run(a, low_b, value);
    } else {
        op.run(low_a, low_b, value);
    }
    EACH(value) value[i] = value[i] * (parts == 3 ? 1.0f / REST : 1.0f / 63.0f);
    op.run(a, b, value);
    constexpr float whole = parts == 3 ? 1.0f : 63.0f / 64.0f;
    if constexpr (scores) {
        EACH(value) value[i] = value[i] * (whole * undo);
        auto to = tensor(out, dextents<int, 2>{n, m}, array<int, 2>{1, out_pitch});
        value.store(to);
    } else {
        // The sums stay 256 times as large, as the values are, and replace the queries.
        auto high = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), half>();
        auto rest = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), half>();
        EACH(value) {
            float x = value[i] * (whole / WEIGHTS);
            half y = half(x);
            high[i] = y;
            rest[i] = half((x - float(y)) * REST);
        }
        device half *base = (device half *)out;
        auto to = tensor(base, dextents<int, 2>{n, m}, array<int, 2>{1, 2 * out_pitch});
        auto under = tensor(base + 4 * d, dextents<int, 2>{n, m}, array<int, 2>{1, 2 * out_pitch});
        high.store(to);
        rest.store(under);
    }
}

kernel void split_scores(device half *packed [[buffer(0)]],
                         constant Block &b [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         uint3 group [[threadgroup_position_in_grid]]) {
    int d = int(b.d), count = int(b.count), h = int(group.z), pitch = 2 * int(b.q_pitch);
    int row = int(group.y) * EG2_SCORE_ROWS, key = int(group.x) * 64;
    int m = min(EG2_SCORE_ROWS, int(b.rows) - row), n = min(64, count - key);
    // The weights do not read a score out of sight.
    int2 sight = in_sight(b, row, m);
    if (key + n <= sight.x || key >= sight.y) return;
    device half *q = packed + 2 * (int(b.q) + h * d) + row * pitch;
    device half *k = packed + 2 * ((int(b.first) + key) * 1024 + shared_head(d, h));
    out += (h * int(b.rows) + row) * count + key;
    if (in_two_parts(b.d)) {
        attention<true, 2>(q, k, out, m, n, d, d, d, pitch, 2048, count, d, b.undo);
    } else {
        attention<true, 3>(q, k, out, m, n, d, d, d, pitch, 2048, count, d, b.undo);
    }
}

// `weigh` of eg2_text.metal with four SIMD groups for a query head of up to 2,048 keys. They add the
// weights in an order of their own.
kernel void split_weigh(device float *scores [[buffer(0)]],
                        constant Block &b [[buffer(1)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint thread_index [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float shared[4];
    device float *row = scores + group * b.count;
    int2 sight = in_sight(b, int(group % b.rows), 1);
    float v[16], peak = -INFINITY;
    // Each thread has up to 16 keys.
    auto seen = [&](uint key) { return int(key) >= sight.x && int(key) < sight.y; };
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 16; ++j) {
        uint key = thread_index + 128u * j;
        bool live = seen(key);
        v[j] = live ? row[key] : -INFINITY;
        // `max` may drop a NaN, so a score that is not finite counts as infinite.
        peak = max(peak, live && !isfinite(v[j]) ? INFINITY : v[j]);
    }
    peak = simd_max(peak);
    if (lane == 0) shared[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    peak = max(max(shared[0], shared[1]), max(shared[2], shared[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 16; ++j) {
        float score = isfinite(peak) ? v[j] - peak : invalid_number();
        v[j] = seen(thread_index + 128u * j) ? exp_weight(score) : 0.0f;
        sum += v[j];
    }
    sum = simd_sum(sum);
    if (lane == 0) shared[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = inverse((shared[0] + shared[1]) + (shared[2] + shared[3])) * WEIGHTS;
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 16; ++j) {
        uint key = thread_index + 128u * j;
        // Out of sight v is zero.
        if (key < b.count) put_operand((device half *)row + key, b.count, v[j] * scale, b.d);
    }
}

kernel void split_mix(device float *packed [[buffer(0)]],
                      constant Block &b [[buffer(1)]],
                      device half *weights [[buffer(2)]],
                      uint3 group [[threadgroup_position_in_grid]]) {
    int d = int(b.d), count = int(b.count), h = int(group.z), pitch = int(b.q_pitch);
    int row = int(group.y) * EG2_MIX_ROWS, column = int(group.x) * 64;
    int m = min(EG2_MIX_ROWS, int(b.rows) - row);
    int2 sight = in_sight(b, row, m);
    int keys = sight.y - sight.x;
    device half *w = weights + 2 * (h * int(b.rows) + row) * count + sight.x;
    device half *v = (device half *)(packed + (int(b.first) + sight.x) * 1024 + 512 + shared_head(d, h)) + column;
    device float *out = packed + int(b.q) + row * pitch + (h * d + column) / 2;
    if (in_two_parts(b.d)) {
        attention<false, 2>(w, v, out, m, 64, keys, count, d, 2 * count, 2048, pitch, d, 1.0f);
    } else {
        attention<false, 3>(w, v, out, m, 64, keys, count, d, 2 * count, 2048, pitch, d, 1.0f);
    }
}
