#include <metal_stdlib>
using namespace metal;

// values += addend. Dispatch: 256 threads per threadgroup, enough of them for `count` values.
kernel void vector_add(
    device float* values       [[buffer(0)]],
    device const float* addend [[buffer(1)]],
    constant uint& count       [[buffer(2)]],
    uint n [[thread_position_in_grid]])
{
    if (n < count) values[n] += addend[n];
}
