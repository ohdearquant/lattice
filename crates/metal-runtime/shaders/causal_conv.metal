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

// output[n] = sum over the taps of weights[n][tap] * the input (taps - 1 - tap) * dilation tokens
// ago. Inputs from before the sequence count as 0, whatever their row holds.
// Dispatch: elementwise over the channels.
kernel void causal_conv(
    device const float*         input    [[buffer(0)]],
    device const float*         weights  [[buffer(1)]],  // [channels, taps]
    device float*               kept     [[buffer(2)]],  // [rows, channels]
    device float*               output   [[buffer(3)]],
    constant CausalConvParams&  p        [[buffer(4)]],
    uint n [[thread_position_in_grid]])
{
    if (n >= p.channels) { return; }
    device const float* taps = weights + ulong(n) * p.taps;
    const uint last = p.taps - 1u;
    uint cursor = p.cursor, held = p.held;
    // One thread owns this channel of the entire ring, even across a wrap.
    for (uint i = 0u; i < p.count; ++i) {
        float sum = 0.0f;
        for (uint tap = 0u; tap < last; tap++) {
            const uint back = (last - tap) * p.dilation;
            if (back > held) { continue; }
            const uint row = cursor >= back ? cursor - back : cursor + (p.rows - back);
            sum = fma(taps[tap], kept[ulong(row) * p.channels + n], sum);
        }
        const uint at = i * p.channels + n;
        const float newest = input[at];
        sum = fma(taps[last], newest, sum);
        if (p.rows != 0u) {
            kept[ulong(cursor) * p.channels + n] = newest;
            if (++cursor == p.rows) { cursor = 0u; }
            if (held < p.rows) { ++held; }
        }
        output[at] = p.silu != 0u ? sum / (1.0f + exp(-sum)) : sum;
    }
}
