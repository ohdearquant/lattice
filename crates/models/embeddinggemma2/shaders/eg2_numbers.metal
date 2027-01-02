#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

// The numbers that every way through the text layers shares.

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

// A row lies in one SIMD group of 32 lanes: lane l holds elements l, l + 32, and so on.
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
