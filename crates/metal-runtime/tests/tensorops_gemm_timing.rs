//! Timing of matrix multiplication kernels on the GPU, at prefill shapes and at
//! the weight-gradient shapes of a training backward pass.
//!
//! Compares the MSL 3.0 simdgroup kernels lattice ships (`gemm_f32_sg`,
//! `gemm_q8_tiled`), the staged Metal 4 Q8 probe, and two Metal 4 `matmul2d`
//! kernels that read f16 or f32 operands straight from device memory and write
//! f32. Each kernel's output is sampled at 64 positions against an f64
//! reference computed on the CPU. A sampled output left unwritten fails the
//! test, and the two f32 kernels are held to the f32 summation error bound.
//! The f16 and Q8 kernels' errors are reported without a bound: the f16
//! kernel's error also includes the rounding of its inputs to f16, and the Q8
//! kernels are compared with the dequantized weights. The timing is the best and the median of
//! three command buffers of ten dispatches each, measured on the CPU clock.
//!
//! Ignored by default. The test takes the shared GPU test lock itself, so it is
//! run directly rather than under `scripts/bench-command.sh`. A kernel that the
//! device or OS cannot compile (Metal 4 needs MSL 4.0) is reported and skipped.
//!
//! ```text
//! cargo test --locked --release -p lattice-metal-runtime --features metal-gpu \
//!     --test tensorops_gemm_timing -- --ignored --nocapture --test-threads=1
//! ```
#![cfg(all(target_os = "macos", feature = "metal-gpu"))]

use lattice_metal_runtime::measurement::gpu_test_lock;
use metal::{
    Buffer, CompileOptions, ComputePipelineState, Device, MTLCommandBufferStatus,
    MTLLanguageVersion, MTLResourceOptions, MTLSize,
};
use std::time::Instant;

const Q8_TILED: &str = include_str!("../../models/qwen35/src/forward/shaders/gemm_q8_tiled.metal");
const Q8_TENSOROPS: &str =
    include_str!("../../models/qwen35/src/forward/metal_qwen35/inner/tests/q8_tensorops.metal");
const F32_SG: &str = include_str!("../shaders/gemm_f32_sg.metal");

const TENSOROPS_DIRECT: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template <typename T>
static inline void direct_gemm(device T* X, device T* W, device float* Y, uint M, uint N, uint K,
                               uint2 tg) {
    auto A = tensor(X, dextents<int, 2>{int(K), int(M)}, array<int, 2>{1, int(K)});
    auto B = tensor(W, dextents<int, 2>{int(K), int(N)}, array<int, 2>{1, int(K)});
    auto C = tensor(Y, dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    constexpr auto desc = matmul2d_descriptor(64, 32, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, int(tg.y) * 64);
    auto mB = B.slice(0, int(tg.x) * 32);
    auto mC = C.slice(int(tg.x) * 32, int(tg.y) * 64);
    op.run(mA, mB, mC);
}

kernel void gemm_f16_tensorops(device half* X [[buffer(0)]], device half* W [[buffer(1)]],
                               device float* Y [[buffer(2)]], constant uint& M [[buffer(3)]],
                               constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
                               device float* marker [[buffer(6)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    direct_gemm<half>(X, W, Y, M, N, K, tg);
    if (tg.x == 0 && tg.y == 0 && tid == 0) { marker[0] = float(__METAL_VERSION__); }
}

kernel void gemm_f32_tensorops(device float* X [[buffer(0)]], device float* W [[buffer(1)]],
                               device float* Y [[buffer(2)]], constant uint& M [[buffer(3)]],
                               constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
                               device float* marker [[buffer(6)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    direct_gemm<float>(X, W, Y, M, N, K, tg);
    if (tg.x == 0 && tg.y == 0 && tid == 0) { marker[0] = float(__METAL_VERSION__); }
}
"#;

fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    let e = exp - 127 + 15;
    if exp == 0 || e <= 0 {
        return sign;
    }
    if e >= 31 {
        return sign | 0x7c00;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

fn f16_value(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    if e == 0 {
        return sign * m * 2f32.powi(-24);
    }
    sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15)
}

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / (1u64 << 24) as f32;
            let v = 2.0 * u - 1.0;
            if v.abs() < 1e-3 { 0.5 } else { v }
        })
        .collect()
}

fn buf<T: Copy>(device: &Device, data: &[T]) -> Buffer {
    device.new_buffer_with_data(
        data.as_ptr() as *const _,
        std::mem::size_of_val(data) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn read(buffer: &Buffer, n: usize) -> Vec<f32> {
    let ptr = buffer.contents() as *const f32;
    // SAFETY: every buffer read here was created in shared storage with at least `n` f32
    // values, and the command buffer that writes it has completed before the read.
    unsafe { std::slice::from_raw_parts(ptr, n).to_vec() }
}

fn fill(buffer: &Buffer, n: usize, value: f32) {
    let ptr = buffer.contents() as *mut f32;
    // SAFETY: the buffer is in shared storage and holds at least `n` f32 values, and no
    // command buffer that uses it is in flight while it is written.
    unsafe { std::slice::from_raw_parts_mut(ptr, n).fill(value) };
}

fn pipeline(
    device: &Device,
    source: &str,
    name: &str,
    msl3: bool,
) -> Result<ComputePipelineState, String> {
    let options = CompileOptions::new();
    options.set_fast_math_enabled(false);
    if msl3 {
        options.set_language_version(MTLLanguageVersion::V3_0);
    }
    let library = device.new_library_with_source(source, &options)?;
    let function = library.get_function(name, None)?;
    device.new_compute_pipeline_state_with_function(&function)
}

struct Case<'a> {
    label: &'a str,
    pipe: &'a ComputePipelineState,
    buffers: Vec<&'a Buffer>,
    rows_per_group: usize,
}

/// Encodes `reps` dispatches of one kernel into one command buffer and returns the
/// wall time from commit to completion, in seconds. The first three buffers bind at
/// indices 0 to 2; the shape constants take 3 to 5; any further buffer binds from 6.
fn timed_dispatch(
    queue: &metal::CommandQueue,
    case: &Case,
    (m, n, k): (usize, usize, usize),
    reps: usize,
) -> f64 {
    let (mu, nu, ku) = (m as u32, n as u32, k as u32);
    let command = queue.new_command_buffer();
    let encoder = command.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(case.pipe);
    for (i, b) in case.buffers.iter().enumerate() {
        let index = if i < 3 { i as u64 } else { i as u64 + 3 };
        encoder.set_buffer(index, Some(b), 0);
    }
    encoder.set_bytes(3, 4, &mu as *const u32 as *const _);
    encoder.set_bytes(4, 4, &nu as *const u32 as *const _);
    encoder.set_bytes(5, 4, &ku as *const u32 as *const _);
    for _ in 0..reps {
        encoder.dispatch_thread_groups(
            MTLSize::new(
                n.div_ceil(32) as u64,
                m.div_ceil(case.rows_per_group) as u64,
                1,
            ),
            MTLSize::new(32, 4, 1),
        );
    }
    encoder.end_encoding();
    let start = Instant::now();
    command.commit();
    command.wait_until_completed();
    let seconds = start.elapsed().as_secs_f64();
    assert_eq!(
        command.status(),
        MTLCommandBufferStatus::Completed,
        "{}",
        case.label
    );
    seconds
}

#[test]
#[ignore = "GPU timing; run on demand with --ignored"]
fn tensorops_gemm_timing() {
    let _gpu = gpu_test_lock();
    let device = Device::system_default().expect("Metal device");
    println!("device name={}", device.name());
    let queue = lattice_metal_runtime::command_queue(&device).expect("command queue");
    let q8_tiled = pipeline(&device, Q8_TILED, "gemm_q8_tiled", true).expect("gemm_q8_tiled");
    let f32_sg = pipeline(&device, F32_SG, "gemm_f32_sg", true).expect("gemm_f32_sg");
    let q8_tops = pipeline(&device, Q8_TENSOROPS, "gemm_q8_tensorops_probe", false);
    let f16_tops = pipeline(&device, TENSOROPS_DIRECT, "gemm_f16_tensorops", false);
    let f32_tops = pipeline(&device, TENSOROPS_DIRECT, "gemm_f32_tensorops", false);
    for (label, p) in [
        ("q8_tensorops_probe", &q8_tops),
        ("f16_tensorops", &f16_tops),
        ("f32_tensorops", &f32_tops),
    ] {
        match p {
            Ok(_) => println!("compile {label} ok"),
            Err(e) => println!("compile {label} failed: {}", e.replace('\n', " | ")),
        }
    }

    let shapes = [
        ("prefill", 256usize, 3584usize, 1024usize),
        ("prefill", 256, 6144, 2048),
        ("prefill", 1024, 3584, 1024),
        ("prefill", 1024, 6144, 2048),
        ("backward_dW", 3584, 1024, 256),
        ("backward_dW", 6144, 2048, 1024),
    ];
    for (kind, m, n, k) in shapes {
        let x = values(0x5eed ^ (m * 31 + k) as u64, m * k);
        let w = values(0xbeef ^ (n * 17 + k) as u64, n * k);
        let nb = k / 32;
        let mut packed = vec![0u8; n * nb * 34];
        let scale_bits = f16_bits(1.0 / 127.0);
        let scale = f16_value(scale_bits);
        let mut w_q8 = vec![0f32; n * k];
        for row in 0..n {
            for b in 0..nb {
                let base = (row * nb + b) * 34;
                packed[base..base + 2].copy_from_slice(&scale_bits.to_le_bytes());
                for j in 0..32 {
                    let q = (w[row * k + b * 32 + j] * 127.0)
                        .round()
                        .clamp(-127.0, 127.0) as i8;
                    packed[base + 2 + j] = q as u8;
                    w_q8[row * k + b * 32 + j] = q as f32 * scale;
                }
            }
        }
        let x16: Vec<u16> = x.iter().map(|&v| f16_bits(v)).collect();
        let w16: Vec<u16> = w.iter().map(|&v| f16_bits(v)).collect();
        let x_f32 = buf(&device, &x);
        let w_f32 = buf(&device, &w);
        let x_f16 = buf(&device, &x16);
        let w_f16 = buf(&device, &w16);
        let qw = buf(&device, &packed);
        let y = buf(&device, &vec![0f32; m * n]);
        let marker_len = 2 * m.div_ceil(32) * n.div_ceil(32) + 2;
        let marker = buf(&device, &vec![0f32; marker_len]);
        let stride = buf(&device, &[n as u32]);
        let flops = 2.0 * (m * n * k) as f64;

        let mut cases: Vec<(Case, &Vec<f32>)> = vec![
            (
                Case {
                    label: "q8_tiled_sg_msl3",
                    pipe: &q8_tiled,
                    buffers: vec![&qw, &x_f32, &y],
                    rows_per_group: 64,
                },
                &w_q8,
            ),
            (
                Case {
                    label: "f32_sg_msl3",
                    pipe: &f32_sg,
                    buffers: vec![&x_f32, &w_f32, &y],
                    rows_per_group: 64,
                },
                &w,
            ),
        ];
        if let Ok(p) = &q8_tops {
            cases.push((
                Case {
                    label: "q8_tensorops_probe",
                    pipe: p,
                    buffers: vec![&qw, &x_f32, &y, &stride, &marker],
                    rows_per_group: 32,
                },
                &w_q8,
            ));
        }
        if let Ok(p) = &f16_tops {
            cases.push((
                Case {
                    label: "f16_tensorops_direct",
                    pipe: p,
                    buffers: vec![&x_f16, &w_f16, &y, &marker],
                    rows_per_group: 64,
                },
                &w,
            ));
        }
        if let Ok(p) = &f32_tops {
            cases.push((
                Case {
                    label: "f32_tensorops_direct",
                    pipe: p,
                    buffers: vec![&x_f32, &w_f32, &y, &marker],
                    rows_per_group: 64,
                },
                &w,
            ));
        }
        for (case, wref) in &cases {
            fill(&y, m * n, f32::NAN);
            fill(&marker, marker_len, 0.0);
            timed_dispatch(&queue, case, (m, n, k), 1);
            let out = read(&y, m * n);
            // Summation of k f32 products in any order is within k * eps * sum|x*w| of the
            // exact value; the f32 kernels read unrounded inputs, so they are held to it.
            let gamma = k as f64 * f32::EPSILON as f64;
            let mut unwritten = 0usize;
            let mut max_err = 0f64;
            let mut max_ref = 0f64;
            let mut max_bound_ratio = 0f64;
            let mut s = 0x1234u64 ^ m as u64;
            for _ in 0..64 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let i = (s >> 33) as usize % m;
                let j = (s >> 13) as usize % n;
                let (r, magnitude) = (0..k).fold((0f64, 0f64), |(sum, abs), t| {
                    let p = x[i * k + t] as f64 * wref[j * k + t] as f64;
                    (sum + p, abs + p.abs())
                });
                let got = out[i * n + j];
                if !got.is_finite() {
                    unwritten += 1;
                    continue;
                }
                let err = (got as f64 - r).abs();
                max_err = max_err.max(err);
                max_ref = max_ref.max(r.abs());
                max_bound_ratio = max_bound_ratio.max(err / (gamma * magnitude));
            }
            assert_eq!(
                unwritten, 0,
                "{}: {unwritten} of 64 sampled outputs were not written",
                case.label
            );
            if case.label.starts_with("f32_") {
                assert!(
                    max_bound_ratio <= 1.0,
                    "{}: sampled error {max_err:.3e} is {max_bound_ratio:.3} times the f32 summation bound",
                    case.label
                );
            }
            let marker_msl = read(&marker, 1)[0];
            let reps = 10;
            let mut times: Vec<f64> = (0..3)
                .map(|_| timed_dispatch(&queue, case, (m, n, k), reps) / reps as f64)
                .collect();
            times.sort_by(f64::total_cmp);
            println!(
                "gemm kind={kind} M={m} N={n} K={k} kernel={} best_ms={:.3} median_ms={:.3} \
                 best_gflops={:.1} median_gflops={:.1} sample_max_abs_err={:.3e} \
                 sample_max_abs_ref={:.3e} sample_bound_ratio={max_bound_ratio:.3e} \
                 marker_msl={marker_msl}",
                case.label,
                times[0] * 1e3,
                times[1] * 1e3,
                flops / times[0] / 1e9,
                flops / times[1] / 1e9,
                max_err,
                max_ref,
            );
        }
    }
}
