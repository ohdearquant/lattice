#include <metal_stdlib>
#if __METAL_VERSION__ < 400
#error "needs Metal 4.0"
#endif
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
#pragma METAL fp contract(off)

// The product of `project` in eg2_text.metal, with the same arguments, on the matrix hardware of
// the GPU. One SIMD group owns a tile of COLUMNS columns, which lie in one 32-column panel, and up
// to EG2_TILE_ROWS rows.
template <int COLUMNS>
kernel void tensor_project(device bfloat *matrix [[buffer(0)]],
                           device float *input [[buffer(1)]],
                           device float *output [[buffer(2)]],
                           constant uint4 &p [[buffer(3)]],
                           device float *other [[buffer(4)]],
                           constant uint2 &layout [[buffer(5)]],
                           uint2 group [[threadgroup_position_in_grid]]) {
    int k = int(p.y), stride = int(p.z), column = int(group.x) * COLUMNS;
    int row = int(group.y) * EG2_TILE_ROWS;
    int live = min(EG2_TILE_ROWS, int(p.w) - row);
    int pitch = int(layout.y);
    device float *source = uint(column) < layout.x ? input : other;
    auto a = tensor(source + row * pitch,
                    dextents<int, 2>{k, live}, array<int, 2>{1, pitch});
    int base = int(p.x) + (column / 32) * k * 32 + column % 32;
    auto b = tensor(matrix + base,
                    dextents<int, 2>{COLUMNS, k}, array<int, 2>{1, 32});
    auto c = tensor(output + row * stride + column,
                    dextents<int, 2>{COLUMNS, live}, array<int, 2>{1, stride});
    constexpr auto desc = tensor_ops::matmul2d_descriptor(
        EG2_TILE_ROWS, COLUMNS, static_cast<int>(dynamic_extent), false, false, false,
        tensor_ops::matmul2d_descriptor::mode::multiply);
    tensor_ops::matmul2d<desc, execution_simdgroup> op;
    op.run(a, b, c);
}
typedef decltype(tensor_project<32>) tensor_project_t;
template [[host_name("tensor_project_16")]] kernel tensor_project_t tensor_project<16>;
template [[host_name("tensor_project_32")]] kernel tensor_project_t tensor_project<32>;

// `Block`, `scores` and `mix` of eg2_text.metal. A tile has EG2_BLOCK_ROWS query rows, and
// EG2_BLOCK_COLUMNS keys or columns of a head.
struct Block { uint d, rows, from, first, count, q, q_pitch, kv_pitch; };

kernel void tensor_scores(device float *packed [[buffer(0)]],
                          constant Block &b [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          uint3 group [[threadgroup_position_in_grid]]) {
    int d = int(b.d), pitch = int(b.kv_pitch), count = int(b.count), h = int(group.z);
    int row = int(group.y) * EG2_BLOCK_ROWS, key = int(group.x) * EG2_BLOCK_COLUMNS;
    int live = min(EG2_BLOCK_ROWS, int(b.rows) - row), keys = min(EG2_BLOCK_COLUMNS, count - key);
    auto q = tensor(packed + int(b.q) + row * int(b.q_pitch) + h * d,
                    dextents<int, 2>{d, live}, array<int, 2>{1, int(b.q_pitch)});
    auto k = tensor(packed + (int(b.first) + key) * pitch + (pitch - 1024) + (h / (4 / (512 / d))) * d,
                    dextents<int, 2>{d, keys}, array<int, 2>{1, pitch});
    auto c = tensor(out + (h * int(b.rows) + row) * count + key,
                    dextents<int, 2>{keys, live}, array<int, 2>{1, count});
    constexpr auto desc = tensor_ops::matmul2d_descriptor(
        EG2_BLOCK_ROWS, EG2_BLOCK_COLUMNS, static_cast<int>(dynamic_extent), false, true, false,
        tensor_ops::matmul2d_descriptor::mode::multiply);
    tensor_ops::matmul2d<desc, execution_simdgroup> op;
    op.run(q, k, c);
}

kernel void tensor_mix(device float *packed [[buffer(0)]],
                       constant Block &b [[buffer(1)]],
                       device float *weights [[buffer(2)]],
                       uint3 group [[threadgroup_position_in_grid]]) {
    int d = int(b.d), pitch = int(b.kv_pitch), count = int(b.count), h = int(group.z);
    int row = int(group.y) * EG2_BLOCK_ROWS, column = int(group.x) * EG2_BLOCK_COLUMNS;
    int live = min(EG2_BLOCK_ROWS, int(b.rows) - row);
    auto w = tensor(weights + (h * int(b.rows) + row) * count,
                    dextents<int, 2>{count, live}, array<int, 2>{1, count});
    auto v = tensor(packed + int(b.first) * pitch + (pitch - 512) + (h / (4 / (512 / d))) * d + column,
                    dextents<int, 2>{EG2_BLOCK_COLUMNS, count}, array<int, 2>{1, pitch});
    auto c = tensor(packed + int(b.q) + row * int(b.q_pitch) + h * d + column,
                    dextents<int, 2>{EG2_BLOCK_COLUMNS, live}, array<int, 2>{1, int(b.q_pitch)});
    constexpr auto desc = tensor_ops::matmul2d_descriptor(
        EG2_BLOCK_ROWS, EG2_BLOCK_COLUMNS, static_cast<int>(dynamic_extent), false, false, false,
        tensor_ops::matmul2d_descriptor::mode::multiply);
    tensor_ops::matmul2d<desc, execution_simdgroup> op;
    op.run(w, v, c);
}
