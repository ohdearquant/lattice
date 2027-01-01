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
