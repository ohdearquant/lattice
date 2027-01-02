use lattice_weights::mxfp8::{decode_mxfp8_block, matvec_mxfp8};
use lattice_weights::nvfp4::{decode_nvfp4_block, matvec_nvfp4};
use metal::Buffer;

use super::*;
use crate::measurement::gpu_test_lock;
use crate::testing::{Gpu, Random, bits, floats};
use crate::{ELEMENT_THREADS, element_dispatch, make_pipeline, msl};

const PROBE: &str = r#"
kernel void probe_packed(
    device const uchar* codes   [[buffer(0)]],
    device const uchar* scales  [[buffer(1)]],
    device uint* output         [[buffer(2)]],
    constant uint2& args        [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i < args.x) output[i] = packed_weight_bits(codes, scales, i, args.y != 0u);
}
"#;

#[test]
fn all_signed_codes_and_scales_match_cpu_bits() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(&[msl::GEMV_PACKED, PROBE].join("\n")) else {
        return;
    };
    let probe = make_pipeline(
        &gpu.device,
        &gpu.library,
        "probe_packed",
        ELEMENT_THREADS,
        InferenceError::Inference,
    )
    .unwrap();
    let check = |nv: bool, codes: &[u8], scales: &[u8], reference: &[f32]| {
        let elements = gpu.buffer(codes);
        let blocks = gpu.buffer(scales);
        let result = gpu.buffer(&vec![0xdead_beef_u32; reference.len()]);
        let count = reference.len() as u32;
        gpu.run(|enc| {
            enc.set_compute_pipeline_state(&probe);
            bind(enc, 0, &elements);
            bind(enc, 1, &blocks);
            bind(enc, 2, &result);
            scalar(enc, 3, &[count, u32::from(nv)]);
            element_dispatch(enc, count);
        });
        let decoded = bits(&floats(&result));
        assert_eq!(decoded.len(), reference.len());
        for (i, (got, want)) in decoded.into_iter().zip(bits(reference)).enumerate() {
            assert_eq!(got, want, "nvfp4={nv} at {i}");
        }
    };

    let pairs = [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe];
    let scales: Vec<_> = (0..127).collect();
    let mut expected = Vec::new();
    for &s in &scales {
        let mut block = [0.; 16];
        decode_nvfp4_block(&pairs, s, 1., &mut block).unwrap();
        expected.extend(block);
    }
    check(true, &pairs.repeat(scales.len()), &scales, &expected);

    // Two padding zeros after the 254 finite codes complete the last 32-byte block.
    let codes: Vec<u8> = (0..=126).chain(128..=254).chain([0, 128]).collect();
    let mut scales = Vec::new();
    expected.clear();
    for s in 0..255 {
        for group in codes.chunks_exact(32) {
            let mut block = [0.; 32];
            decode_mxfp8_block(group.try_into().unwrap(), s, &mut block);
            scales.push(s);
            expected.extend(block);
        }
    }
    check(false, &codes.repeat(255), &scales, &expected);
}

fn at(buffer: &Buffer, offset: u64) -> At<'_> {
    At { buffer, offset }
}

fn gemv(gpu: &Gpu) -> GemvPacked {
    GemvPacked::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap()
}

fn product(
    gpu: &Gpu,
    kernel: &GemvPacked,
    format: PackedFormat,
    rows: usize,
    codes: &[u8],
    scales: &[u8],
    x: &[f32],
) {
    let columns = x.len();
    let mut cpu = vec![0.; rows];
    match format {
        PackedFormat::Nvfp4 { multiplier } => {
            matvec_nvfp4(rows, columns, codes, scales, multiplier, x, &mut cpu).unwrap()
        }
        PackedFormat::Mxfp8 => matvec_mxfp8(rows, columns, codes, scales, x, &mut cpu).unwrap(),
    }
    let elements = gpu.buffer(&[&[0_u8; 3][..], codes].concat());
    let blocks = gpu.buffer(&[&[0_u8; 7][..], scales].concat());
    let matrix = PackedMatrix {
        codes: at(&elements, 3),
        scales: at(&blocks, 7),
        shape: [rows, columns],
        format,
    };
    for mode in [ExpertOutput::Replace, ExpertOutput::Add] {
        let mut data = vec![17.25];
        data.extend_from_slice(x);
        let start = data.len();
        data.extend((0..rows).map(|i| (i % 15) as f32 - 6.5));
        data.push(-3.25);
        let vectors = gpu.buffer(&data);
        gpu.run(|enc| {
            kernel
                .encode(
                    enc,
                    matrix,
                    at(&vectors, 4),
                    at(&vectors, 4 * start as u64),
                    mode,
                )
                .unwrap()
        });
        let result = floats(&vectors);
        assert_eq!(bits(&result[..start]), bits(&data[..start]));
        assert_eq!(result[start + rows], data[start + rows]);
        let (mut peak, mut error) = (0_f64, 0_f64);
        for (i, &y) in cpu.iter().enumerate() {
            let expected = if mode == ExpertOutput::Add {
                data[start + i] + y
            } else {
                y
            };
            let actual = result[start + i];
            assert!(
                expected.is_finite() && actual.is_finite(),
                "{format:?} {mode:?} row {i}"
            );
            peak = peak.max(f64::from(y).abs());
            error = error.max((f64::from(actual) - f64::from(expected)).abs());
        }
        assert!(
            error <= 1e-5 * peak,
            "{format:?} {mode:?} {rows}x{columns} error {error} peak {peak}"
        );
    }
}

#[test]
fn both_expert_shapes_match_cpu_products() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::GEMV_PACKED) else {
        return;
    };
    let kernel = gemv(&gpu);
    let mut rng = Random(0x367a_b9ed_50c1_b348);
    let rows = 2304;
    for columns in [2304, 1152] {
        let x = rng.grid(columns, 1. / 128.);
        let n = rows * columns;
        let nv: Vec<_> = (0..n / 2).map(|_| rng.next() as u8).collect();
        let scales: Vec<_> = (0..n / 16).map(|_| (rng.next() % 127) as u8).collect();
        product(
            &gpu,
            &kernel,
            PackedFormat::Nvfp4 { multiplier: 0.0137 },
            rows,
            &nv,
            &scales,
            &x,
        );
        let mx: Vec<_> = (0..n)
            .map(|_| {
                let code = rng.next() as u8;
                if code & 127 == 127 { 0 } else { code }
            })
            .collect();
        let scales: Vec<_> = (0..n / 32).map(|_| 121 + (rng.next() % 13) as u8).collect();
        product(&gpu, &kernel, PackedFormat::Mxfp8, rows, &mx, &scales, &x);
    }
}

#[test]
fn interleaved_rows_cancellation_large_scale_spans_and_zeros() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::GEMV_PACKED) else {
        return;
    };
    let kernel = gemv(&gpu);
    let nv = PackedFormat::Nvfp4 { multiplier: 0.375 };
    let mx = PackedFormat::Mxfp8;
    let check = |format, rows, codes: &[u8], scales: &[u8], x: &[f32]| {
        product(&gpu, &kernel, format, rows, codes, scales, x)
    };

    // Alternating stored rows have different signs, amplitudes and scales.
    let nv_rows: Vec<_> = [0x12, 0xba, 0x34, 0xdc, 0, 0x56]
        .into_iter()
        .flat_map(|v| [v; 8])
        .collect();
    let mx_rows: Vec<_> = [0x38, 0xb8, 0x30, 0xc0, 0, 0x48]
        .into_iter()
        .flat_map(|v| [v; 32])
        .collect();
    let range: Vec<_> = (1..=32).map(|i| i as f32 / 32.).collect();
    check(nv, 6, &nv_rows, &[48, 56, 64, 60, 56, 52], &range[..16]);
    check(mx, 6, &mx_rows, &[125, 126, 127, 128, 127, 129], &range);
    check(nv, 1, &[0x77; 8], &[0], &range[..16]);
    check(mx, 1, &[0x80; 32], &[127], &range);
    check(
        PackedFormat::Nvfp4 { multiplier: 0. },
        1,
        &[0x77; 8],
        &[126],
        &range[..16],
    );

    // Only the last pair fails to cancel. The residual sets the tolerance.
    let mut nv_pairs = [0xa2; 1152];
    nv_pairs[1151] = 0x92;
    check(nv, 1, &nv_pairs, &[56; 144], &[1.; 2304]);
    let mut mx_pairs = [0x38, 0xb8].repeat(1152);
    mx_pairs[2303] = 0xb0;
    check(mx, 1, &mx_pairs, &[127; 72], &[1.; 2304]);

    check(
        nv,
        1,
        &[0x24; 64],
        &[1, 2, 8, 24, 56, 72, 96, 126],
        &[1.; 128],
    );
    check(mx, 1, &[0x38; 128], &[0, 56, 143, 225], &[1.; 128]);
}

#[test]
fn invalid_requests_fail_before_encoding() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::GEMV_PACKED) else {
        return;
    };
    let kernel = gemv(&gpu);
    let weights = gpu.buffer(&[0_u8; 256]);
    let v = gpu.buffer(&[0_u8; 256]);
    let short_x = gpu.buffer(&[0_u8; 127]);
    let short_y = gpu.buffer(&[0_u8; 7]);
    let x = at(&v, 0);
    let y = at(&v, 128);
    let matrix = PackedMatrix {
        codes: at(&weights, 3),
        scales: at(&weights, 75),
        shape: [2, 32],
        format: PackedFormat::Mxfp8,
    };
    let nv = PackedMatrix {
        format: PackedFormat::Nvfp4 { multiplier: 1. },
        ..matrix
    };
    let mode = ExpertOutput::Add;
    matrix.check(x, y, mode).unwrap();
    let queue = crate::command_queue(&gpu.device).unwrap();
    let reject = |m: PackedMatrix<'_>, input: At<'_>, output: At<'_>, reason: &str| {
        let error = m.check(input, output, mode).unwrap_err().to_string();
        assert!(error.contains(reason), "{error} needs {reason}");
        let command = queue.new_command_buffer();
        let before = command.status();
        let encoder = command.new_compute_command_encoder();
        let result = kernel.encode(encoder, m, input, output, mode);
        encoder.end_encoding();
        assert_eq!(command.status(), before);
        assert_eq!(result.unwrap_err().to_string(), error);
    };
    let shape = |shape, reason| reject(PackedMatrix { shape, ..matrix }, x, y, reason);
    shape([0, 32], "nonempty");
    shape([1, 0], "nonempty");
    shape([2, 16], "32-element");
    shape([usize::MAX, 32], "element count overflow");
    shape([1 << 27, 32], "exceeds u32");
    reject(
        PackedMatrix {
            shape: [1, u32::MAX as usize - 15],
            ..nv
        },
        x,
        y,
        "more than",
    );
    reject(
        PackedMatrix {
            shape: [2, 17],
            ..nv
        },
        x,
        y,
        "16-element",
    );
    for multiplier in [-1., -0., f32::NAN, f32::INFINITY] {
        reject(
            PackedMatrix {
                format: PackedFormat::Nvfp4 { multiplier },
                ..matrix
            },
            x,
            y,
            "multiplier",
        );
    }

    for (m, code_bytes, scale_bytes) in [(matrix, 64, 2), (nv, 32, 4)] {
        for offset in [257 - code_bytes, u64::MAX - 1] {
            let codes = at(&weights, offset);
            reject(PackedMatrix { codes, ..m }, x, y, "packed codes");
        }
        for offset in [257 - scale_bytes, u64::MAX] {
            let scales = at(&weights, offset);
            reject(PackedMatrix { scales, ..m }, x, y, "packed scales");
        }
    }
    reject(matrix, at(&short_x, 0), y, "packed input");
    reject(matrix, x, at(&short_y, 0), "packed output");
    reject(matrix, at(&v, u64::MAX - 3), y, "packed input");
    reject(matrix, x, at(&v, u64::MAX - 3), "packed output");
    reject(matrix, at(&v, 1), y, "multiple of 4");
    reject(matrix, x, at(&v, 130), "multiple of 4");
    reject(matrix, x, at(&v, 124), "input and output overlap");
    reject(matrix, x, at(&weights, 64), "codes and output overlap");
    reject(matrix, x, at(&weights, 68), "scales and output overlap");
}
