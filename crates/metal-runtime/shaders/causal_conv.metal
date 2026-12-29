#include <metal_stdlib>
using namespace metal;

// ===== Convolution over the latest tokens, each channel on its own =====

struct CausalConvParams {
    uint channels;
    uint taps;
    uint dilation;  // tokens between two taps
    uint rows;      // earlier inputs that are kept: (taps - 1) * dilation
    uint cursor;    // row of the oldest one, which the new input replaces
    uint held;      // rows the sequence has written
    uint silu;
    uint count;
};

// output[n] = start + the sum over the taps of weights[n][tap] * the input
// (taps - 1 - tap) * dilation tokens ago. Inputs from before the sequence count as 0, whatever their row holds.
// Dispatch: elementwise over the channels.
template <bool Skip, bool Dynamic>
inline void conv_channel(
    device const float* input, device const float* weights, device float* kept,
    device float* output, constant CausalConvParams& p, uint n,
    device const float* additions, uint per_head, float divisor, float start)
{
    if (n >= p.channels) { return; }
    device const float* taps = weights + ulong(n) * p.taps;
    const uint last = p.taps - 1u;
    uint cursor = p.cursor, held = p.held;
    // One thread owns this channel of the entire ring, even across a wrap.
    for (uint i = 0u; i < p.count; ++i) {
        const uint at = i * p.channels + n;
        const float newest = input[at];
        const ulong offset = ulong(at / per_head) * p.taps;
        float sum = start;
        if (Dynamic) {
            sum = fma(taps[last] + additions[offset], newest, sum);
        }
        for (uint j = 0u; j < last; j++) {
            // Token taps and their sum run from newest to oldest.
            const uint tap = Dynamic ? last - 1u - j : j;
            const uint back = (last - tap) * p.dilation;
            if (back > held) { continue; }
            const uint row = cursor >= back ? cursor - back : cursor + (p.rows - back);
            float weight = taps[tap];
            if (Dynamic) { weight += additions[offset + (last - tap)]; }
            sum = fma(weight, kept[ulong(row) * p.channels + n], sum);
        }
        if (!Dynamic) { sum = fma(taps[last], newest, sum); }
        if (Skip) { sum = (sum + newest) / divisor; }
        if (p.rows != 0u) {
            kept[ulong(cursor) * p.channels + n] = newest;
            if (++cursor == p.rows) { cursor = 0u; }
            if (held < p.rows) { ++held; }
        }
        output[at] = p.silu != 0u ? sum / (1.0f + exp(-sum)) : sum;
    }
}

kernel void causal_conv(
    device const float*         input    [[buffer(0)]],
    device const float*         weights  [[buffer(1)]],  // [channels, taps]
    device float*               kept     [[buffer(2)]],  // [rows, channels]
    device float*               output   [[buffer(3)]],
    constant CausalConvParams&  p        [[buffer(4)]],
    uint n [[thread_position_in_grid]])
{
    conv_channel<false, false>(input, weights, kept, output, p, n, input, 1u, 1.0f, 0.0f);
}

kernel void causal_conv_bias(
    device const float*         input    [[buffer(0)]],
    device const float*         weights  [[buffer(1)]],  // [channels, taps]
    device float*               kept     [[buffer(2)]],  // [rows, channels]
    device float*               output   [[buffer(3)]],
    constant CausalConvParams&  p        [[buffer(4)]],
    device const float*         bias     [[buffer(5)]],  // [channels]
    uint n [[thread_position_in_grid]])
{
    if (n >= p.channels) { return; }
    conv_channel<false, false>(input, weights, kept, output, p, n, input, 1u, 1.0f, bias[n]);
}

struct ConvExtra {
    uint per_head;
    float divisor;
};

template <bool Skip, bool Dynamic>
kernel void conv_options(
    device const float*         input    [[buffer(0)]],
    device const float*         weights  [[buffer(1)]],  // [channels, taps]
    device float*               kept     [[buffer(2)]],  // [rows, channels]
    device float*               output   [[buffer(3)]],
    constant CausalConvParams&  p        [[buffer(4)]],
    device const float*         additions [[buffer(5)]],
    constant ConvExtra&         extra     [[buffer(6)]],
    uint n [[thread_position_in_grid]])
{
    conv_channel<Skip, Dynamic>(input, weights, kept, output, p, n,
                                additions, extra.per_head, extra.divisor, 0.0f);
}

template [[host_name("causal_conv_skip")]] kernel
    decltype(conv_options<true, false>) conv_options<true, false>;
template [[host_name("causal_conv_token")]] kernel
    decltype(conv_options<false, true>) conv_options<false, true>;
template [[host_name("causal_conv_token_skip")]] kernel
    decltype(conv_options<true, true>) conv_options<true, true>;
