//! Every kernel against a plain loop, bit for bit.

use super::*;
use lattice_weights::q8_weights::quantize_matrix;

/// The packed layout without special instructions.
static SCALAR: Kernel = Kernel {
    group: 8,
    pack: pack::<8>,
    quantize: quantize_scalar,
    tile: tile_scalar,
};

fn quantize_scalar(row: &[f32], codes: &mut [i8]) -> f32 {
    let larger = |peak: f32, value: &f32| {
        if value.abs() > peak || value.is_nan() {
            value.abs()
        } else {
            peak
        }
    };
    let (scale, factor) = scale_of(row.iter().fold(0.0, larger));
    for (code, value) in codes.iter_mut().zip(row) {
        *code = (value * factor).round_ties_even() as i8;
    }
    scale
}

fn tile_scalar(rows: usize, inputs: &[i8], weights: &[i8], sums: &mut Sums) {
    for (inputs, weights) in inputs
        .chunks_exact(8 * rows)
        .zip(weights.chunks_exact(8 * TILE))
    {
        for (input, sums) in inputs.chunks_exact(8).zip(sums.iter_mut()) {
            for (weights, sum) in weights.chunks_exact(8).zip(sums) {
                let products = input.iter().zip(weights);
                *sum += products
                    .map(|(&a, &w)| i32::from(a) * i32::from(w))
                    .sum::<i32>();
            }
        }
    }
}

fn kernels() -> Vec<(&'static str, &'static Kernel)> {
    #[cfg_attr(
        not(target_arch = "aarch64"),
        expect(unused_mut, reason = "the scalar loop is the only kernel here")
    )]
    let mut kernels = vec![("scalar", &SCALAR)];
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            kernels.push(("dotprod", &neon::DOT));
        }
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            kernels.push(("i8mm", &neon::MMLA));
        }
    }
    kernels
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    /// Values up to 1 in steps of 2^-20, times `size`.
    fn values(&mut self, count: usize, size: f32) -> Vec<f32> {
        let value = |bits: u64| (bits % (1 << 21)) as f32 / (1 << 20) as f32 - 1.0;
        (0..count).map(|_| value(self.next()) * size).collect()
    }
}

/// The definition, without tiles: rounded rows, an exact sum, two float products.
fn reference(a: &[f32], weights: &Q8Matrix) -> Vec<f32> {
    let mut c = Vec::new();
    for a in a.chunks_exact(weights.cols) {
        let peak = a.iter().fold(0.0f32, |peak, a| peak.max(a.abs()));
        let finite = a.iter().all(|a| a.is_finite());
        for (codes, scale) in weights.data.chunks_exact(weights.cols).zip(&weights.scales) {
            c.push(if !finite {
                f32::NAN
            } else if peak < 2f32.powi(-120) {
                0.0
            } else {
                let step = |a: f32| (a * (127.0 / peak)).round_ties_even() as i64;
                let sum: i64 = a
                    .iter()
                    .zip(codes)
                    .map(|(&a, &w)| step(a) * i64::from(w))
                    .sum();
                sum as f32 * (peak / 127.0 * scale)
            });
        }
    }
    c
}

/// Bits, with one form of NaN.
fn bits(values: &[f32]) -> Vec<u32> {
    let bits = |value: &f32| {
        if value.is_nan() {
            u32::MAX
        } else {
            value.to_bits()
        }
    };
    values.iter().map(bits).collect()
}

fn apply(kernel: &'static Kernel, a: &[f32], weights: &Q8Matrix) -> Vec<f32> {
    let projection = Q8Projection::with_kernel(kernel, weights).unwrap();
    let mut c = vec![f32::NAN; a.len() / weights.cols * weights.rows];
    projection.apply(a, &mut c, &mut Q8ProjectionScratch::default());
    c
}

#[test]
fn every_kernel_gives_the_bits_of_the_plain_loop() {
    let random = &mut Random(3);
    let mut shapes = vec![
        (3, 384, 1536),
        (11, 1536, 384),
        (9, 20, 265),
        (2, 8, 256),
        (5, 5, 257),
    ];
    for rows in 1..=17 {
        shapes.extend((1..=17).map(|columns| (rows, columns, 1 + (rows + columns) % 9)));
        shapes.extend((1..=9).map(|outputs| (rows, 1 + (rows * outputs) % 35, outputs)));
    }
    for (rows, columns, outputs) in shapes {
        let a = random.values(rows * columns, 3.0);
        let weights =
            quantize_matrix(&random.values(outputs * columns, 0.1), outputs, columns).unwrap();
        let expected = reference(&a, &weights);
        for (name, kernel) in kernels() {
            assert_eq!(
                bits(&apply(kernel, &a, &weights)),
                bits(&expected),
                "{name}: {rows} x {columns} x {outputs}"
            );
        }
    }
}

#[test]
fn the_loss_stays_within_half_a_step_of_both_sides() {
    let random = &mut Random(4);
    let (rows, columns, outputs) = (13, 100, 21);
    let (a, w) = (
        random.values(rows * columns, 3.0),
        random.values(outputs * columns, 0.1),
    );
    let weights = quantize_matrix(&w, outputs, columns).unwrap();
    let peak = |row: &[f32]| f64::from(row.iter().fold(0.0f32, |peak, v| peak.max(v.abs())));
    for (name, kernel) in kernels() {
        let c = apply(kernel, &a, &weights);
        for (a, c) in a.chunks_exact(columns).zip(c.chunks_exact(outputs)) {
            for (w, c) in w.chunks_exact(columns).zip(c) {
                let pairs = || a.iter().zip(w).map(|(&a, &w)| (f64::from(a), f64::from(w)));
                let exact: f64 = pairs().map(|(a, w)| a * w).sum();
                let (half_a, half_w) = (peak(a) / 254.0, peak(w) / 254.0);
                // a w - a' w' = a (w - w') + w' (a - a'), and |w'| is at most |w| and half a step.
                let bound: f64 = pairs()
                    .map(|(a, w)| a.abs() * half_w + (w.abs() + half_w) * half_a)
                    .sum();
                let loss = (f64::from(*c) - exact).abs();
                assert!(loss <= bound * 1.0001, "{name}: {loss} > {bound}");
                assert!(loss > 0.0, "{name}: nothing was rounded");
            }
        }
    }
}

/// `outputs[j] = 127 * code[j]` for a row whose largest magnitude is 127.
fn codes(kernel: &'static Kernel, row: &[f32]) -> Vec<f32> {
    let count = row.len();
    let mut weights = vec![0.0; count * count];
    for at in 0..count {
        weights[at * count + at] = 127.0;
    }
    let weights = quantize_matrix(&weights, count, count).unwrap();
    apply(kernel, row, &weights)
        .iter()
        .map(|value| value / 127.0)
        .collect()
}

#[test]
fn halves_round_to_even_and_the_peak_is_127_steps() {
    let row = [
        127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.49, 0.51, 126.5, -126.5, -127.0,
    ];
    // The same values in the part that is read 16 at a time, and in the rest.
    let long = [&[0.0; 5][..], &row, &row].concat();
    let expected = [
        127.0, 0.0, 2.0, 2.0, 0.0, -2.0, -2.0, 0.0, 1.0, 126.0, -126.0, -127.0,
    ];
    for (name, kernel) in kernels() {
        assert_eq!(codes(kernel, &row), expected, "{name}");
        assert_eq!(
            codes(kernel, &long)[5..],
            [expected, expected].concat(),
            "{name}"
        );
    }
}

#[test]
fn a_row_that_is_not_finite_or_tiny_does_not_reach_the_others() {
    let random = &mut Random(5);
    let (columns, outputs) = (19, 11);
    let weights =
        quantize_matrix(&random.values(outputs * columns, 0.1), outputs, columns).unwrap();
    let tiny = 2f32.powi(-120);
    let below = f32::from_bits(tiny.to_bits() - 1);
    // Place 3 is in the part that is read 16 at a time, place 17 in the rest.
    for place in [3, 17] {
        let mut a = random.values(9 * columns, 1.0);
        for (row, value) in [(1, f32::NAN), (2, f32::INFINITY), (4, f32::NEG_INFINITY)] {
            a[row * columns + place] = value;
        }
        for (row, value) in [(5, 0.0), (6, below), (7, tiny)] {
            a[row * columns..][..columns].fill(0.0);
            a[row * columns + place] = value;
        }
        let expected = reference(&a, &weights);
        let nan = |row: usize| {
            expected[row * outputs..][..outputs]
                .iter()
                .all(|c| c.is_nan())
        };
        assert_eq!([0, 1, 2, 3, 4].map(nan), [false, true, true, false, true]);
        let zero = |row: usize| {
            expected[row * outputs..][..outputs]
                .iter()
                .all(|c| *c == 0.0)
        };
        assert_eq!([5, 6, 7].map(zero), [true, true, false]);
        for (name, kernel) in kernels() {
            assert_eq!(
                bits(&apply(kernel, &a, &weights)),
                bits(&expected),
                "{name}, {place}"
            );
        }
    }
}

#[test]
fn the_largest_sum_fits() {
    assert_eq!(MAX_COLUMNS, 133_144);
    let ones = vec![1.0; MAX_COLUMNS];
    let weights = quantize_matrix(&ones, 1, MAX_COLUMNS).unwrap();
    for (name, kernel) in kernels() {
        let c = apply(kernel, &ones, &weights);
        assert!(
            (c[0] / MAX_COLUMNS as f32 - 1.0).abs() < 1e-6,
            "{name}: {}",
            c[0]
        );
        assert_eq!(c, reference(&ones, &weights), "{name}");
    }
}

#[test]
fn scratch_of_a_larger_product_changes_nothing() {
    let random = &mut Random(6);
    for (name, kernel) in kernels() {
        let scratch = &mut Q8ProjectionScratch::default();
        for (rows, columns, outputs) in [(17, 40, 9), (3, 21, 10), (0, 4, 2), (12, 33, 8)] {
            let a = random.values(rows * columns, 1.0);
            let weights = random.values(outputs * columns, 1.0);
            let weights = quantize_matrix(&weights, outputs, columns).unwrap();
            let projection = Q8Projection::with_kernel(kernel, &weights).unwrap();
            assert_eq!(
                (projection.columns(), projection.outputs()),
                (columns, outputs)
            );
            let mut c = vec![0.0; rows * outputs];
            projection.apply(&a, &mut c, scratch);
            assert_eq!(
                bits(&c),
                bits(&reference(&a, &weights)),
                "{name}: {rows} x {columns}"
            );
        }
    }
}

#[test]
fn matrices_that_do_not_fit_are_refused() {
    let matrix = |rows, cols, values: usize, scales: usize| Q8Matrix {
        data: vec![1; values],
        scales: vec![1.0; scales],
        rows,
        cols,
    };
    let accepts = |matrix: &Q8Matrix| Q8Projection::with_kernel(&SCALAR, matrix).is_ok();
    assert!(accepts(&matrix(2, 3, 6, 2)));
    for (rows, columns, values, scales) in [
        (0, 3, 0, 0),
        (2, 0, 0, 2),
        (2, 3, 5, 2),
        (2, 3, 7, 2),
        (2, 3, 6, 1),
        (2, 3, 6, 3),
        (1 << (usize::BITS - 1), 2, 0, 0),
        (1, MAX_COLUMNS + 1, MAX_COLUMNS + 1, 1),
    ] {
        assert!(
            !accepts(&matrix(rows, columns, values, scales)),
            "{rows} x {columns}"
        );
    }
    let (mut lowest, mut endless) = (matrix(2, 3, 6, 2), matrix(2, 3, 6, 2));
    lowest.data[5] = -128;
    endless.scales[1] = f32::INFINITY;
    assert!(!accepts(&lowest) && !accepts(&endless));
}

#[test]
fn the_kernel_of_this_cpu_is_chosen_or_the_error_says_what_is_missing() {
    let weights = quantize_matrix(&[1.0, 2.0], 1, 2).unwrap();
    match (Q8Projection::new(&weights), kernels().last()) {
        (Ok(projection), Some((name, kernel))) => {
            assert!(std::ptr::eq(projection.kernel, *kernel), "not {name}");
            assert_ne!(*name, "scalar");
        }
        (Err(error), last) => {
            assert_eq!(last.map(|(name, _)| *name), Some("scalar"));
            let error = error.to_string();
            assert!(
                error.contains("i8mm") && error.contains("dotprod"),
                "{error}"
            );
        }
        (Ok(_), None) => unreachable!("the scalar loop is always there"),
    }
}
