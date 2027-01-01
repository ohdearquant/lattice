use crate::kernels::{PANEL, Rows, product, weigh, weigh_turned};
use crate::lanes::{Lanes, Plain};

#[cfg(target_arch = "aarch64")]
type Fast = crate::lanes::Neon<false>;
#[cfg(not(target_arch = "aarch64"))]
type Fast = Plain;

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|x| x.to_bits()).collect()
}

/// Values from -1 to 1 that are the same on every machine and exact in half precision.
struct Noise(u32);

impl Noise {
    fn values(&mut self, count: usize) -> Vec<f32> {
        (0..count)
            .map(|_| {
                self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (self.0 >> 21) as f32 / 1024.0 - 1.0
            })
            .collect()
    }
}

#[test]
fn the_crate_has_no_dependency() {
    // The word stands in the heading of a table, or before the equals sign of a line.
    for line in include_str!("../Cargo.toml").lines() {
        let heading = line.trim_start().starts_with('[');
        let key = line.split('=').next().unwrap();
        let name = if heading { line } else { key };
        assert!(!name.contains("dependencies"), "{line}");
    }
}

#[test]
fn only_the_lanes_allow_the_unsafe_lint() {
    let lint = concat!("unsafe", "_code");
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    for entry in std::fs::read_dir(source).unwrap() {
        let path = entry.unwrap().path();
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().filter(|line| line.contains(lint)).collect();
        match path.file_name().and_then(|name| name.to_str()) {
            Some("lib.rs") => assert_eq!(lines, [format!("#![deny({lint})]")]),
            Some("lanes.rs") => assert!(!lines.is_empty()),
            name => assert!(lines.is_empty(), "{name:?}: {lines:?}"),
        }
    }
}

#[test]
fn a_product_is_the_sum_of_its_terms() {
    let mut noise = Noise(1);
    let (inner, columns) = (37, 3 * PANEL);
    for count in 1..=14 {
        let (a_stride, out_stride) = (inner + 3, columns + 5);
        let a = noise.values(count * a_stride);
        let b = noise.values(inner * columns);
        let start = noise.values(columns);
        let mut out = vec![9.0; count * out_stride];
        let rows = Rows {
            data: &a,
            stride: a_stride,
        };
        product::<Fast>(rows, &b, inner, Some(&start), &mut out, out_stride, &mut []);
        for (r, out) in out.chunks(out_stride).enumerate() {
            for (c, x) in out[..columns].iter().enumerate() {
                let terms = (0..inner).map(|k| {
                    let b = b[c / PANEL * PANEL * inner + k * PANEL + c % PANEL];
                    f64::from(a[r * a_stride + k]) * f64::from(b)
                });
                let exact = f64::from(start[c]) + terms.sum::<f64>();
                assert!(
                    (f64::from(*x) - exact).abs() < 1e-5,
                    "{count} rows, {r}, {c}"
                );
            }
            assert!(out[columns..].iter().all(|x| *x == 9.0));
        }
    }
}

#[test]
fn the_score_max_keeps_each_lane_of_the_serial_scan() {
    fn check<L: Lanes>(scores: &[f32]) {
        let (blocks, tail) = scores.as_chunks::<4>();
        let mut last = [f32::NEG_INFINITY; 4];
        last[..tail.len()].copy_from_slice(tail);
        let mut expected = [0.0; 4];
        blocks
            .iter()
            .fold(L::load(&last), |m, x| m.max(L::load(x)))
            .store(&mut expected);
        let got = crate::kernels::score_max::<L>(blocks, &last);
        let bits = |x: f32| if x.is_nan() { u32::MAX } else { x.to_bits() };
        assert_eq!(got.map(bits), expected.map(bits));
    }

    for count in [3, 4, 15, 16, 17, 31, 32, 33, 511, 512] {
        let mut row = vec![-2.0; count];
        for peak in 0..count {
            row[peak] = -1.0;
            check::<Fast>(&row);
            row[peak] = -2.0;
        }
        for (i, x) in row.iter_mut().enumerate() {
            *x = if i % 8 < 4 { -0.0 } else { 0.0 };
        }
        check::<Fast>(&row);
        if count >= 32 {
            row[4] = f32::from_bits(0x7fc0_0001);
            row[16] = f32::from_bits(0x7fc0_0002);
            check::<Plain>(&row);
            check::<Fast>(&row);
        }
    }
}

#[test]
fn softmax_of_turned_rows_gives_the_same_bits() {
    let mut noise = Noise(3);
    for columns in [1, 2, 3, 4, 5, 7, 8, 16, 33, 100] {
        for rows in 1..=PANEL {
            let mut group = vec![0.0; columns * PANEL];
            let mut expected = Vec::new();
            let mut sums = [0.0; PANEL];
            for row in 0..rows {
                let mut scores: Vec<f32> = noise.values(columns).iter().map(|x| x * 40.0).collect();
                for (block, x) in group.chunks_exact_mut(PANEL).zip(&scores) {
                    block[row] = *x;
                }
                let sum = weigh::<Fast>(&mut scores, 0.5);
                expected.push((scores, sum));
            }
            weigh_turned::<Fast>(&mut group, rows, 0.5, &mut sums);
            for (row, (weights, sum)) in expected.iter().enumerate() {
                let got: Vec<f32> = group.iter().skip(row).step_by(PANEL).copied().collect();
                assert_eq!(bits(&got), bits(weights), "row {row} of {rows}, {columns}");
                assert_eq!(
                    sums[row].to_bits(),
                    sum.to_bits(),
                    "row {row} of {rows}, {columns}"
                );
            }
        }
    }
}

#[test]
fn every_normal_power_of_two_has_the_expected_bits() {
    fn check<L: Lanes>() {
        for i in 0..254_u32 {
            let biased = [0, 1, 127, 253].map(|k| 1 + (i + k) % 254);
            let mut out = [0.0; 4];
            L::load(&biased.map(|b| b as f32 - 127.0))
                .power_of_two()
                .store(&mut out);
            assert_eq!(out.map(f32::to_bits), biased.map(|b| b << 23));
        }
    }
    check::<Plain>();
    #[cfg(target_arch = "aarch64")]
    check::<Fast>();
}

#[test]
fn both_kinds_of_lanes_give_the_same_bits() {
    let special = [
        0.0,
        -0.0,
        1.0,
        -1.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        3e38,
        1e-40,
    ];
    fn check<L: Lanes>(a: f32, b: f32) {
        let (min, max) = if a.is_nan() || b.is_nan() {
            (f32::NAN, f32::NAN)
        } else if a.total_cmp(&b).is_lt() {
            (a, b)
        } else {
            (b, a)
        };
        let (x, y) = (L::splat(a), L::splat(b));
        // The bits of a NaN are not part of the contract.
        let bits = |x: f32| if x.is_nan() { u32::MAX } else { x.to_bits() };
        for (value, expected) in [
            (x.add(y), a + b),
            (x.sub(y), a - b),
            (x.mul(y), a * b),
            (x.plus_product(y, y), b.mul_add(b, a)),
            (x.max(y), max),
            (x.min(y), min),
        ] {
            let mut out = [0.0; 4];
            value.store(&mut out);
            assert_eq!(out.map(bits), [bits(expected); 4], "{a} {b}");
        }
    }
    for a in special.into_iter().chain([f32::NAN]) {
        for b in special.into_iter().chain([f32::NAN]) {
            check::<Fast>(a, b);
            check::<Plain>(a, b);
        }
    }
    // Rounded twice, this sum is 0.
    fn product_minus_one<L: Lanes>() -> f32 {
        let (above, below) = (1.0 + f32::EPSILON, 1.0 - f32::EPSILON);
        let sum = L::splat(-1.0).plus_product(L::splat(above), L::splat(below));
        sum.sum()
    }
    let exact = -4.0 * f32::EPSILON * f32::EPSILON;
    assert_eq!(product_minus_one::<Fast>(), exact);
    assert_eq!(product_minus_one::<Plain>(), exact);
}

/// Every size of a product, and every value that rounding, zeros and overflow treat in a special way.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn the_matrix_unit_gives_the_bits_of_the_lanes() {
    use crate::lanes::{Layout, Neon, matrix};

    if !matrix::present() {
        eprintln!("skipped: this processor has no matrix unit");
        return;
    }
    assert!(matrix::free());
    let special = [
        -0.0,
        0.0,
        1e-40,
        -1e-45,
        3e38,
        -3e38,
        f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let bits = |x: &f32| if x.is_nan() { u32::MAX } else { x.to_bits() };
    let mut noise = Noise(11);
    for inner in [1, 2, 3, 4, 5, 15, 16, 17, 37, 64, 384] {
        for columns in [1, 2, 3, 5].map(|panels| panels * PANEL) {
            for count in (1..=35).chain([64, 65]) {
                let (stride, out_stride) = (inner + 3, columns + 5);
                let mut a = noise.values(count * stride);
                let mut b = noise.values(inner * columns);
                let start = noise.values(columns);
                // Thirds use all the bits, so that every sum is rounded.
                a.iter_mut().chain(&mut b).for_each(|x| *x /= 3.0);
                for (i, x) in special.into_iter().enumerate() {
                    if count % 3 == 0 {
                        let at = (i * 31 + count) % a.len();
                        a[at] = x;
                    }
                    if count % 5 == 0 {
                        let at = (i * 47 + count) % b.len();
                        b[at] = x;
                    }
                }
                // The last row of both ends with its last value.
                let a = &a[..a.len() - 3];
                let rows = Rows { data: a, stride };
                let size = count * out_stride - 5;
                for start in [None, Some(&start[..])] {
                    let (mut lanes, mut unit) = (vec![9.0; size], vec![9.0; size]);
                    let mut room = vec![f32::NAN; count.next_multiple_of(PANEL) * inner];
                    let to = &mut lanes;
                    product::<Neon<false>>(rows, &b, inner, start, to, out_stride, &mut []);
                    let to = &mut unit;
                    product::<Neon<true>>(rows, &b, inner, start, to, out_stride, &mut room);
                    assert!(
                        lanes.iter().map(bits).eq(unit.iter().map(bits)),
                        "{count} rows, {inner} terms, {columns} columns, start {}",
                        start.is_some()
                    );
                    let (mut panels, layout) = (vec![9.0; count * columns], Layout::Panels);
                    matrix::multiply(&room, &b, inner, start, &mut panels, layout, count);
                    for (i, row) in lanes.chunks(out_stride).enumerate() {
                        for (panel, row) in
                            panels.chunks(count * PANEL).zip(row.chunks_exact(PANEL))
                        {
                            let got = &panel[i * PANEL..][..PANEL];
                            assert!(
                                got.iter().map(bits).eq(row.iter().map(bits)),
                                "row {i} of {count}, {inner} terms, {columns} columns in panels"
                            );
                        }
                    }
                    for columns in columns - 5..=columns {
                        let group = columns * PANEL;
                        let mut turned = vec![9.0; count.div_ceil(PANEL) * group];
                        let layout = Layout::Turned;
                        matrix::multiply(&room, &b, inner, start, &mut turned, layout, columns);
                        for (i, row) in lanes.chunks(out_stride).enumerate() {
                            let from = i / PANEL * group + i % PANEL;
                            let got = turned[from..].iter().step_by(PANEL);
                            assert!(
                                got.zip(&row[..columns]).all(|(x, y)| bits(x) == bits(y)),
                                "row {i} of {count}, {inner} terms, {columns} columns turned"
                            );
                        }
                    }
                }
            }
        }
    }
}

mod bf16 {
    use crate::kernels::PANEL;
    use crate::lanes::{has_matrix_unit, multiply_bf16};

    fn turn(a: &[f32], rows: usize, inner: usize, packed: &mut [f32]) {
        #[cfg(all(target_arch = "aarch64", target_os = "macos", target_endian = "little"))]
        if has_matrix_unit() {
            crate::lanes::matrix::turn(
                crate::kernels::Rows {
                    data: a,
                    stride: inner,
                },
                rows,
                inner,
                packed,
            );
            return;
        }
        for (i, row) in a.chunks_exact(inner).take(rows).enumerate() {
            for (k, &v) in row.iter().enumerate() {
                packed[(i / PANEL * inner + k) * PANEL + i % PANEL] = v;
            }
        }
    }

    fn product(
        a: &[f32],
        b: &[u16],
        out: &mut [f32],
        rows: usize,
        inner: usize,
        cols: usize,
        stride: usize,
    ) {
        let available = has_matrix_unit();
        assert_eq!(
            multiply_bf16(a, b, out, rows, inner, cols, stride),
            available
        );
        assert_eq!(has_matrix_unit(), available);
    }

    #[test]
    fn checks_the_last_element_before_writing() {
        let mut out = [7.; 129];
        for (left, right, len) in [
            (63, 256, 129),
            (64, 255, 129),
            (64, 257, 129),
            (64, 256, 128),
        ] {
            let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                multiply_bf16(
                    &[0.; 64][..left],
                    &[0; 257][..right],
                    &mut out[..len],
                    2,
                    4,
                    64,
                    65,
                )
            }));
            assert!(refused.is_err());
            assert_eq!(out, [7.; 129]);
        }
        for (rows, inner, cols, stride) in [
            (0, 4, 64, 64),
            (33, 4, 64, 64),
            (2, 0, 64, 64),
            (2, 3, 64, 64),
            (2, 4, 0, 64),
            (2, 4, 63, 64),
            (2, 4, 64, 63),
            (1, 4, 64, 4097),
            (usize::MAX, 4, 64, 64),
            (2, usize::MAX, 64, 64),
            (2, 4, usize::MAX, 64),
        ] {
            let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                multiply_bf16(&[0.; 192], &[0; 256], &mut out, rows, inner, cols, stride)
            }));
            assert!(refused.is_err());
            assert_eq!(out, [7.; 129]);
        }
    }

    const K: usize = 8;
    const N: usize = 128;
    // Keep the fill finite. A skipped store must fail even when the reference is NaN.
    const GUARD: u32 = 0x3f81_2345;

    fn agrees(expected: f32, actual: f32) -> bool {
        expected.to_bits() == actual.to_bits() || (expected.is_nan() && actual.is_nan())
    }

    const WORDS: [u16; 16] = [
        0x7fc1, 0xffc5, 0x7f81, 0xff81, 0x7f80, 0xff80, 0x0001, 0x807f, 0x8000, 0x0000, 0x3f80,
        0xbf80, 0x0080, 0x8080, 0x7f7f, 0xff7f,
    ];

    fn at(j: usize, k: usize) -> usize {
        (j / PANEL * K + k) * PANEL + j % PANEL
    }

    fn mixed_terms(rows: usize, phase: usize) {
        let x = [
            [-1.0078125, f32::from_bits(0x3f80_0001)],
            [-f32::MAX, f32::MAX],
            [f32::MAX, f32::MAX],
            [f32::INFINITY, f32::NEG_INFINITY],
            [f32::INFINITY, 0.],
            [f32::from_bits(3), f32::from_bits(2)],
            [f32::from_bits(0x7f80_0001), 0.],
            [f32::from_bits(0xffc1_2345), -0.],
            [f32::MIN_POSITIVE, -f32::MIN_POSITIVE],
            [-0., 0.],
            [1., -1.],
            [f32::from_bits(0x8000_0001), 0.5],
            [-1., 0.],
            [0., 1.],
            [f32::MIN, 0.],
            [0., -0.],
        ];
        let mut a = vec![0.; rows * K];
        for (i, row) in a.chunks_exact_mut(K).enumerate() {
            row[phase..phase + 2].copy_from_slice(&x[i % PANEL]);
        }
        let mut b = vec![0u16; K * N];
        for j in 0..N {
            let [p, q] = match j % PANEL {
                0 => [0x3f80, 0x3f81],
                1 => [0x3f80, 0x4000],
                2 => [0x3f80, 0x3f80],
                3 => [0, 0x3f80],
                4 => [0x3f00, 0x3e80],
                j => [WORDS[j], WORDS[PANEL - 1 - j]],
            };
            b[at(j, phase)] = p;
            b[at(j, phase + 1)] = q;
        }
        let mut turned = vec![0.; rows * K];
        turn(&a, rows, K, &mut turned);
        let mut actual = vec![f32::from_bits(GUARD); 2 * BORDER + rows * N];
        let mut expected = actual.clone();
        product(
            &turned,
            &b,
            &mut actual[BORDER..][..rows * N],
            rows,
            K,
            N,
            N,
        );
        for (i, row) in a.chunks_exact(K).enumerate() {
            for j in 0..N {
                let mut total = 0.;
                for (k, &value) in row.iter().enumerate() {
                    total = value.mul_add(f32::from_bits(u32::from(b[at(j, k)]) << 16), total);
                }
                assert_ne!(total.to_bits(), GUARD);
                expected[BORDER + i * N + j] = total;
            }
        }
        // A separate multiply would round the first result and overflow the second.
        assert_eq!(expected[BORDER].to_bits(), 0x3401_0000);
        assert_eq!(expected[BORDER + N + 1].to_bits(), f32::MAX.to_bits());
        assert_eq!(
            expected[BORDER + 2 * N + 1].to_bits(),
            f32::INFINITY.to_bits()
        );
        assert!(expected[BORDER + 3 * N + 2].is_nan());
        assert!(expected[BORDER + 4 * N + 3].is_nan());
        assert!(expected[BORDER + 5 * N + 4].is_subnormal());
        compare_all(&expected, &actual);
    }

    const BORDER: usize = 16 * 64;

    fn compare_all(expected: &[f32], actual: &[f32]) {
        assert_eq!(expected.len(), actual.len());
        for (p, (&want, &got)) in expected.iter().zip(actual).enumerate() {
            assert!(
                agrees(want, got),
                "at {p}: expected {:08x}, got {:08x}",
                want.to_bits(),
                got.to_bits()
            );
        }
    }

    // All 16 lanes see every inner position. Trailing negative zeros preserve the
    // sign of a negative product rounded to zero even before the last inner step.
    fn phases(rows: usize, phase: usize, underflow: bool, piece: usize) -> usize {
        const INNER: usize = 64;
        const COLS: usize = 768;
        const STRIDE: usize = 4096;
        let x = if underflow {
            f32::from_bits(0x3300_0000)
        } else {
            1.0
        };
        let left = vec![x; rows * INNER];
        let mut turned = vec![0.; rows.next_multiple_of(PANEL) * INNER];
        turn(&left, rows, INNER, &mut turned);
        let mut b = vec![0u16; COLS * INNER];
        let mut answer = [0.0f32; COLS];
        for (j, want) in answer.iter_mut().enumerate() {
            let hit = (j / PANEL % (INNER / 4)) * 4 + phase;
            let column = |k: usize| (j / PANEL * INNER + k) * PANEL + j % PANEL;
            if underflow {
                let sign = if j.is_multiple_of(2) { 0u16 } else { 0x8000 };
                for k in 0..INNER {
                    b[column(k)] = sign;
                }
                b[column(hit)] = sign | 0x0080;
                *want = f32::from_bits(u32::from(sign) << 16);
            } else {
                let word = WORDS[j % PANEL];
                b[column(hit)] = word;
                *want = 1.0f32.mul_add(f32::from_bits(u32::from(word) << 16), 0.);
            }
            assert_ne!(want.to_bits(), GUARD);
        }
        let start = BORDER + 1;
        let mut out = vec![f32::from_bits(GUARD); start + (rows - 1) * STRIDE + COLS + BORDER];
        let mut expected = out.clone();
        for j in (0..COLS).step_by(piece) {
            let dst = &mut out[start + j..][..(rows - 1) * STRIDE + piece];
            product(
                &turned,
                &b[j * INNER..(j + piece) * INNER],
                dst,
                rows,
                INNER,
                piece,
                STRIDE,
            );
            for i in 0..rows {
                let lo = start + i * STRIDE + j;
                expected[lo..lo + piece].copy_from_slice(&answer[j..j + piece]);
            }
            compare_all(&expected, &out);
        }
        rows * COLS
    }

    #[test]
    fn unavailable_unit_uses_f32_on_turned_rows() {
        let mut got = [f32::from_bits(GUARD); 193];
        let mut a = [0.0; 16 * 4];
        for k in 0..4 {
            a[k * 16] = 1.;
            a[k * 16 + 1] = -2.;
        }
        let mut b = [0u16; 64 * 4];
        for j in 0usize..64 {
            for k in 0..4 {
                b[(j / 16 * 4 + k) * 16 + j % 16] =
                    if j.is_multiple_of(2) { 0x3f00 } else { 0xbf00 };
            }
        }
        assert!(!crate::lanes::bf16_product::<false>(
            (None, &a),
            &b,
            &mut got[..129],
            2,
            4,
            64,
            65
        ));
        for (j, (&x, &y)) in got[..64].iter().zip(&got[65..129]).enumerate() {
            let value: f32 = if j.is_multiple_of(2) { 2. } else { -2. };
            assert_eq!(x.to_bits(), value.to_bits());
            assert_eq!(y.to_bits(), (-2. * value).to_bits());
        }
        assert_eq!(got[64].to_bits(), GUARD);
        assert!(got[129..].iter().all(|x| x.to_bits() == GUARD));
    }

    #[test]
    fn verify_pairs() {
        let nan = f32::from_bits(0xffc1_2345);
        assert!(agrees(nan, f32::NAN));
        for (a, b) in [
            (nan, f32::from_bits(GUARD)),
            (nan, f32::INFINITY),
            (0., -0.),
            (f32::INFINITY, f32::NEG_INFINITY),
            (0., f32::from_bits(1)),
            (1., f32::from_bits(1.0f32.to_bits() + 1)),
        ] {
            assert!(!agrees(a, b) && !agrees(b, a));
        }
        // Only the final term contributes. Each exact product is ±2^-151 and rounds to signed zero.
        let mut checks = 0;
        let mut b = vec![0u16; K * N];
        for j in 0..N {
            b[at(j, K - 1)] = if j.is_multiple_of(2) { 0x0080 } else { 0x8080 };
        }
        for m in [1usize, 16, 17, 32] {
            let a = vec![f32::from_bits(0x3300_0000); m * K];
            let mut turned = vec![0.; m.next_multiple_of(PANEL) * K];
            turn(&a, m, K, &mut turned);
            let mut out = vec![f32::from_bits(GUARD); m * N + 2 * BORDER];
            product(&turned, &b, &mut out[BORDER..BORDER + m * N], m, K, N, N);
            for (j, x) in out[BORDER..BORDER + m * N].iter().enumerate() {
                let expected = if j.is_multiple_of(2) { 0 } else { 0x8000_0000 };
                assert_eq!(x.to_bits(), expected, "zero sign at {m}:{j}");
                checks += 1;
            }
            for edge in out[..BORDER].iter().chain(&out[BORDER + m * N..]) {
                assert_eq!(edge.to_bits(), GUARD);
            }
        }
        assert_eq!(checks, 8448);

        for rows in [16, 32] {
            for phase in 0..4 {
                mixed_terms(rows, phase);
            }
        }
        let mut checked = [0usize; 2];
        for rows in [1usize, 16, 17, 32] {
            for phase in 0..4 {
                for piece in [64, 768] {
                    checked[0] += phases(rows, phase, false, piece);
                    checked[1] += phases(rows, phase, true, piece);
                }
            }
        }
        assert_eq!(checked, [405504, 405504]);
    }

    #[test]
    fn verify_edges() {
        let mut b = vec![0u16; K * N];
        for j in 0..N {
            b[at(j, j / PANEL)] = WORDS[j % PANEL];
        }
        let mut checks = [0usize; 4];
        let mut pad = 0;
        let mut groups = 0;
        for m in 1..=32usize {
            let a: Vec<f32> = (0..m * K)
                .map(|v| {
                    if (v / K + v % K).is_multiple_of(2) {
                        1.
                    } else {
                        -1.
                    }
                })
                .collect();
            let a = std::hint::black_box(a);
            let mut turned = vec![0.; m.next_multiple_of(PANEL) * K];
            turn(&a, m, K, &mut turned);
            for i in 0..m.next_multiple_of(PANEL) {
                for k in 0..K {
                    let t = &mut turned[at(i, k)];
                    if i < m {
                        assert_eq!(t.to_bits(), a[i * K + k].to_bits());
                    } else {
                        *t = f32::from_bits(0x7fc0_78aa);
                        pad += 1;
                    }
                }
            }
            for (stride, piece) in [(N, N), (N + 65, N), (N + 65, 64)] {
                let offset = BORDER + 1;
                let mut y = vec![f32::from_bits(GUARD); offset + m * stride + BORDER];
                let mut expected = y.clone();
                for start in (0..N).step_by(piece) {
                    let dst = &mut y[offset + start..][..(m - 1) * stride + piece];
                    product(
                        &turned,
                        &b[start * K..(start + piece) * K],
                        dst,
                        m,
                        K,
                        piece,
                        stride,
                    );
                    for i in 0..m {
                        for j in start..start + piece {
                            let mut reference = 0.0f32;
                            for k in 0..K {
                                let weight = f32::from_bits(u32::from(b[at(j, k)]) << 16);
                                reference = a[i * K + k].mul_add(weight, reference);
                            }
                            assert_ne!(reference.to_bits(), GUARD);
                            expected[offset + i * stride + j] = reference;
                            let class = if reference.is_nan() {
                                0
                            } else if reference.is_infinite() {
                                1
                            } else if reference.is_subnormal() {
                                2
                            } else {
                                3
                            };
                            checks[class] += 1;
                        }
                    }
                    compare_all(&expected, &y);
                }
                groups += 1;
            }
        }
        assert_eq!(groups, 96);
        assert_eq!(pad, 1920);
        assert_eq!(checks, [50688, 25344, 25344, 101376]);
    }

    #[test]
    #[ignore = "full matrix shapes, run in release mode with SME2"]
    fn verify_direct() {
        if !has_matrix_unit() {
            eprintln!("skipped: this thread has no available matrix unit");
            return;
        }
        struct Numbers(u32);
        impl Numbers {
            fn word(&mut self) -> u16 {
                let mut s = self.0;
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                self.0 = s;
                // Signed, finite normalized BF16 values, with four exponents.
                ((s >> 16) as u16 & 0x8000) | ((118 << 7) + (s as u16 & 511))
            }
        }
        fn wide(word: u16) -> f32 {
            f32::from_bits(u32::from(word) << 16)
        }

        let mut numbers = Numbers(0x8821490c);
        let mut count = 0;
        let original = [
            (4, 64),
            (8, 128),
            (64, 512),
            (256, 128),
            (512, 768),
            (1024, 64),
            (2048, 64),
            (512, 1024),
            (512, 2048),
            (512, 512),
            (1024, 512),
            (2048, 512),
        ];
        let extra = [4, 8, 64, 256, 512, 1024, 2048]
            .into_iter()
            .flat_map(|k| [64, 128, 512, 768, 1024, 2048].map(|n| (k, n)))
            .filter(|shape| !original.contains(shape));
        for (inner, cols) in original.into_iter().chain(extra) {
            let b: Vec<u16> = (0..inner * cols).map(|_| numbers.word()).collect();
            let mut a: Vec<f32> = (0..32 * inner)
                .map(|_| wide(numbers.word()) * 1.031_225)
                .collect();
            let sentinel = f32::from_bits(0x7fa1_2334);
            let sizes: &[usize] = if !original.contains(&(inner, cols)) {
                &[1, 17]
            } else {
                &[
                    1, 2, 3, 4, 7, 8, 11, 12, 13, 15, 16, 17, 18, 21, 23, 24, 25, 26, 31, 32,
                ]
            };
            for &rows in sizes {
                let mut turned = vec![0.; rows.next_multiple_of(PANEL) * inner];
                for x in &mut a[..rows * inner] {
                    *x += wide(numbers.word()) * 0.003_710_011;
                }
                turn(&a[..rows * inner], rows, inner, &mut turned);

                let mut guarded = vec![sentinel; rows * cols + 2 * BORDER];
                let y = &mut guarded[BORDER..BORDER + rows * cols];
                product(&turned, &b, y, rows, inner, cols, cols);
                for edge in guarded[..BORDER]
                    .iter()
                    .chain(&guarded[BORDER + rows * cols..])
                {
                    assert_eq!(edge.to_bits(), sentinel.to_bits());
                }
                let y = &guarded[BORDER..BORDER + rows * cols];
                let stride = cols + 64;
                let start = BORDER + 1;
                let mut sparse = vec![sentinel; start + rows * stride + BORDER];
                let mut expected = sparse.clone();
                for j in (0..cols).step_by(64) {
                    let source = &b[j * inner..(j + 64) * inner];
                    let block = &mut sparse[start + j..][..(rows - 1) * stride + 64];
                    product(&turned, source, block, rows, inner, 64, stride);
                    for i in 0..rows {
                        for col in j..j + 64 {
                            let mut v = 0.0f32;
                            for k in 0..inner {
                                let x = wide(b[(col / PANEL * inner + k) * PANEL + col % PANEL]);
                                v = a[i * inner + k].mul_add(x, v);
                            }
                            assert_eq!(
                                v.to_bits(),
                                y[i * cols + col].to_bits(),
                                "{rows}x{inner}x{cols} row {i} column {col}"
                            );
                            expected[start + i * stride + col] = v;
                        }
                    }
                    for (p, (want, got)) in expected.iter().zip(&sparse).enumerate() {
                        assert_eq!(
                            want.to_bits(),
                            got.to_bits(),
                            "strided {rows}x{inner}x{cols} at {p}"
                        );
                    }
                }
                count += 1;
            }
        }
        assert_eq!(count, 300);
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos", target_endian = "little"))]
pub(super) mod probe_observer {
    use crate::lanes::{Lanes, Pass, Sme2, dispatch, multiply_bf16_probed};
    use std::cell::Cell;

    #[derive(Clone, Copy)]
    enum Deny {
        Nothing,
        Feature,
        Busy,
        Pending,
        Length,
    }

    thread_local! {
        static DENY: Cell<Deny> = const { Cell::new(Deny::Nothing) };
        static QUERIES: Cell<usize> = const { Cell::new(0) };
        static READS: Cell<usize> = const { Cell::new(0) };
    }

    pub(crate) fn absent() -> bool {
        QUERIES.set(QUERIES.get() + 1);
        matches!(DENY.get(), Deny::Feature)
    }

    // Masks can force a refusal but cannot enable the unit.
    pub(crate) fn refusal() -> (u64, u64, usize) {
        READS.set(READS.get() + 1);
        match DENY.get() {
            Deny::Busy => (1, 0, usize::MAX),
            Deny::Pending => (0, 1, usize::MAX),
            Deny::Length => (0, 0, 0),
            _ => (0, 0, usize::MAX),
        }
    }

    fn product(hardware: Option<&Sme2>, matrix: bool) {
        let mut out = [f32::NAN; 64];
        let used = multiply_bf16_probed(
            (hardware, &[1.; 64]),
            &[0x3f00; 256],
            &mut out,
            1,
            4,
            64,
            64,
        );
        assert_eq!(used, matrix);
        assert!(out.iter().all(|v| v.to_bits() == 2.0f32.to_bits()));
    }

    struct Check;
    impl Pass for Check {
        type Out = ();

        #[inline(always)]
        fn run<L: Lanes>(self) {
            assert!(!L::MATRIX && matches!(DENY.get(), Deny::Feature));
            product(None, false);
        }

        #[inline(always)]
        fn run_probed<L: Lanes>(self, hardware: Option<&Sme2>) {
            assert!(L::MATRIX && hardware.is_some());
            for reason in [
                Deny::Nothing,
                Deny::Busy,
                Deny::Pending,
                Deny::Length,
                Deny::Nothing,
            ] {
                DENY.set(reason);
                product(hardware, matches!(reason, Deny::Nothing));
            }
        }
    }

    #[test]
    #[ignore = "requires an available SME2 unit"]
    fn hardware_is_borrowed_but_state_is_live() {
        for (deny, expected) in [(Deny::Feature, (2, 0)), (Deny::Nothing, (1, 6))] {
            QUERIES.set(0);
            READS.set(0);
            DENY.set(deny);
            dispatch(Check);
            DENY.set(Deny::Nothing);
            assert_eq!((QUERIES.get(), READS.get()), expected);
        }
    }
}
