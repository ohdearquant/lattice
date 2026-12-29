//! The kernel for narrow matrices against the one for all widths.

use super::*;
use crate::measurement::gpu_test_lock;
use crate::q4::Q4;
use crate::testing::{Gpu, Random, bits, both_formats, floats};
use crate::u8_blocks::U8;
use crate::{concat_msl, msl};

const SHADERS: &str = concat_msl!(msl::GEMV_Q4, msl::GEMV_U8);
const SENTINEL: f32 = 12345.0;

/// Blocks of random weights. Scales and offsets have both signs and lie between -2 and 2.
fn blocks<F: BlockFormat>(random: &mut Random, count: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(count * F::BLOCK_BYTES);
    for _ in 0..count {
        for _ in 0..2 {
            // Without bit 14 the exponent of a half is at most 15.
            bytes.extend((random.next() as u16 & 0xBFFF).to_le_bytes());
        }
        for _ in 0..F::BITS / 2 {
            bytes.extend(random.next().to_le_bytes());
        }
    }
    bytes
}

fn narrow_matrices_give_the_bits_of_the_kernel_for_all_widths<F: BlockFormat>() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(SHADERS) else {
        return;
    };
    let gemv = GemvBlocks::<F>::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap();
    let reference = GemvBlocks::<F> {
        wide: gemv.wide.clone(),
        narrow: gemv.wide.clone(),
        format: PhantomData,
    };
    let rows_at = |columns| (gemv.kernel(columns).rows, reference.kernel(columns).rows);
    assert_eq!([32, 256, 288].map(rows_at), [(8, 2), (8, 2), (2, 2)]);

    let random = &mut Random(11);
    for columns in (32..=288).step_by(32) {
        for rows in [1, 2, 3, 7, 8, 9, 14, 17, 640] {
            // What lies around the matrix and the input is not a number.
            let mut file = vec![0xFF; 20];
            file.extend(blocks::<F>(random, rows * columns / BLOCK_WEIGHTS));
            file.extend([0xFF; 20]);
            let matrix = BlockMatrix::<F>::new(&gpu.buffer(&file), 20, rows, columns).unwrap();
            let mut values = vec![f32::NAN; 3];
            values.extend((0..columns).map(|_| {
                let draw = random.next();
                (draw as u16 as f32 - 32768.0) * 2f32.powi((draw >> 60) as i32 - 24)
            }));
            values.extend([f32::NAN; 3]);
            let input = gpu.buffer(&values);
            let outputs = [(); 2].map(|()| gpu.buffer(&vec![SENTINEL; rows + 4]));
            let mut results = Vec::new();
            gpu.run(|enc| {
                for (kernels, output) in [&gemv, &reference].into_iter().zip(&outputs) {
                    let at = |buffer, offset| At { buffer, offset };
                    results.push(kernels.encode(enc, &matrix, at(&input, 12), at(output, 8)));
                }
            });
            assert!(results.iter().all(Result::is_ok), "{results:?}");
            let [output, expected] = outputs.map(|output| floats(&output));
            assert_eq!(bits(&output), bits(&expected), "{rows} by {columns}");
            for end in [&output[..2], &output[rows + 2..]] {
                assert_eq!(end, [SENTINEL; 2], "{rows} by {columns}");
            }
            assert!(output.iter().all(|value| value.is_finite()));
            assert!(output[2..rows + 2].iter().all(|&value| value != SENTINEL));
        }
    }
}

both_formats!(narrow_matrices_give_the_bits_of_the_kernel_for_all_widths);

#[test]
fn the_sizes_of_both_formats() {
    assert_eq!((Q4::BLOCK_BYTES, U8::BLOCK_BYTES), (20, 36));
    assert_eq!(matrix_bytes::<Q4>(3, 64).unwrap(), 120);
    assert_eq!(matrix_bytes::<U8>(3, 64).unwrap(), 216);
    // The bytes of a row take more than 32 bits.
    let columns = (u32::MAX as usize / U8::BLOCK_BYTES + 1) * BLOCK_WEIGHTS;
    for (rows, columns) in [
        (0, 32),
        (3, 0),
        (3, 48),
        (u32::MAX as usize, 32),
        (1, columns),
    ] {
        let error = matrix_bytes::<U8>(rows, columns).unwrap_err().to_string();
        assert!(
            error.contains("8-bit matrix"),
            "{rows} by {columns}: {error}"
        );
    }
}
