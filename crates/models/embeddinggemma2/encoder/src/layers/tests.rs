//! Test-only arithmetic references for the text tower.
use super::*;

struct Check(Which);
enum Which {
    Numeric,
    Short,
    Window,
}

impl Pass for Check {
    type Out = ();
    #[inline(always)]
    fn run<L: Lanes>(self) {
        match self.0 {
            Which::Numeric => activation::<L>(),
            Which::Short => {
                unit_scale::<L>(256);
                unit_scale::<L>(512);
                attention::<L>(12, true);
                attention::<L>(21, false);
                for rows in [12, 13, 16, 17, 32, 33] {
                    matrix::<L>(rows);
                }
            }
            Which::Window => {
                for n in [513, 514, 1025, 2048] {
                    attention::<L>(n, true);
                }
                attention::<L>(514, false);
            }
        }
    }
}

fn check_input<L: Lanes>(x: f32) {
    let mut values = [x, -x, x, -x];
    gated::<L>(&mut values, &[1.; 4]);
    let mut prob = [0.; 4];
    numbers::tail(L::splat(x.min(5.375))).store(&mut prob);
    for (i, &got) in values.iter().enumerate() {
        let t = f64::from(x) * if i % 2 == 0 { 1. } else { -1. };
        let th = ((2. / std::f64::consts::PI).sqrt() * (t + 0.044715 * t * t * t)).tanh();
        let gelu = 0.5 * t * (1. + th);
        let equivalent = 1. - 2. * f64::from(prob[i]);
        assert!((f64::from(got) - gelu).abs() <= 5e-7, "GELU at {t}");
        assert!((equivalent - th.abs()).abs() <= 1e-6, "tanh at {t}");
    }
}

fn activation<L: Lanes>() {
    for i in 0..=65536 {
        check_input::<L>(i as f32 / 8192.);
    }
    for x in [0f32, 1., 4., 5.375, 8.] {
        for b in x.to_bits().saturating_sub(10)..=x.to_bits() + 10 {
            check_input::<L>(f32::from_bits(b));
        }
    }
    for e in 0..255 {
        for m in [0, 1, (1 << 22) - 1, (1 << 23) - 1] {
            check_input::<L>(f32::from_bits(e << 23 | m));
        }
    }
    for invalid in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut a = [invalid; 16];
        assert!(!rms::<L>(&mut a, &[1.; 16]));
        assert_eq!(gate::<L>(&mut a, &[1.; 16]), Err(Error::Number));
    }
}

#[test]
fn gate_bounds() {
    dispatch(Check(Which::Numeric));
}

#[test]
fn positions_match_the_model_angle() {
    const ROWS: usize = 8192;
    let angles = Positions::new(ROWS);
    assert_eq!(angles.full.len(), ROWS * W);
    for (table, d, theta) in [
        (&angles.sliding, 256, 1e4_f64),
        (&angles.full, 512, 1e6_f64),
    ] {
        assert_eq!(table.len(), ROWS * d);
        for i in 0..d / 2 {
            let f = (1. / theta.powf(2. * i as f64 / d as f64)) as f32;
            for t in 0..ROWS {
                let (s, c) = f64::from(t as f32 * f).sin_cos();
                assert!((f64::from(table[t * d + i]) - c).abs() <= 6e-8);
                assert!((f64::from(table[t * d + i + d / 2]) - s).abs() <= 6e-8);
            }
        }
        let mut a = vec![0.; 3 * d * 2];
        for (i, v) in a.iter_mut().enumerate() {
            *v = (i % 31) as f32 - 15.;
        }
        let before = a.clone();
        angles.turn(&mut a[2 * d..], 2 * d, d, 1);
        angles.turn(&mut a[..2 * d], 2 * d, d, 0);
        for t in 0..3 {
            for h in 0..2 {
                for i in 0..d / 2 {
                    let j = (t * 2 + h) * d + i;
                    let (x, y) = (before[j], before[j + d / 2]);
                    let (c, s) = (table[t * d + i], table[t * d + i + d / 2]);
                    assert_eq!((a[j], a[j + d / 2]), (x * c - y * s, y * c + x * s));
                }
            }
        }
    }
}

fn matrix<L: Lanes>(m: usize) {
    let (k, n) = (64, 128);
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i * 53 + 1) % 59) as f32 / 29.2 - 1.)
        .collect();
    let b: Vec<u16> = (0..k * n)
        .map(|i| ((((i * 7) % 53) as f32 / 29. - 1.).to_bits() >> 16) as u16)
        .collect();
    let mut buf = vec![f32::NAN; m.next_multiple_of(PANEL) * k];
    let mut panel = vec![f32::NAN; k * GROUP];
    let mut w = Cursor {
        weights: &b,
        gains: &[],
        rows: m,
        panel: (&mut panel, None),
    };
    let mut out = vec![f32::NAN; m * n];
    w.project::<L>(&a, &mut out, &mut buf);
    assert!(w.weights.is_empty());
    w.weights = &b;
    let mut left = vec![f32::NAN; m * GROUP];
    let mut right = left.clone();
    w.columns::<L>(&a, &mut [&mut left, &mut right], &mut buf);
    for i in 0..m {
        for j in 0..n {
            let expected = (0..k).fold(0f32, |sum, x| {
                a[i * k + x].mul_add(widen(b[(j / 32 * k + x) * 32 + j % 32]), sum)
            });
            assert_eq!(out[i * n + j].to_bits(), expected.to_bits());
            let half = if j < GROUP { &left } else { &right };
            assert_eq!(half[i * GROUP + j % GROUP].to_bits(), expected.to_bits());
        }
    }
    assert!(w.weights.is_empty());
}

// Sparse, asymmetric heads let a plain f64 loop check every component and
// boundary without sharing any of the production packing or window arithmetic.
fn unit_scale<L: Lanes>(dim: usize) {
    let mut q = vec![0.; 2 * H * dim];
    let mut kv = vec![0.; 4 * W];
    let mut room = vec![0.; slots(2, 2, true).attention];
    q[0] = 1.;
    kv[0] = 1.;
    kv[2 * W] = 1.;
    Heads {
        dim,
        queries: H,
        local: dim == 256,
    }
    .apply::<L>(&mut q, (0, 2), &whole(&[&kv]), &mut room)
    .unwrap();
    // The first coordinate selects the first value. Its two raw scores are 1 and 0.
    let expected = (1. + (-1f64).exp()).recip();
    assert!((f64::from(q[0]) - expected).abs() < 2e-5, "dim {dim}");
}

fn whole<'a>(parts: &'a [&'a [f32]]) -> Store<'a> {
    Store {
        parts,
        rows: parts[0].len() / (2 * W),
        first: 0,
    }
}

fn attention<L: Lanes>(n: usize, local: bool) {
    let dim = if local { 256 } else { 512 };
    let width = dim * H;
    let mut q = vec![0.; width * n];
    let mut kv = vec![0.; 2 * n * W];
    for t in 0..n {
        for h in 0..H {
            let i = t * width + h * dim;
            q[i] = ((t * 31 + h * 29) % 127) as f32 / 64. - 1.;
            q[i + dim - 1] = (h + 1) as f32 / 4.;
        }
        for g in 0..W / dim {
            let j = t * W + g * dim;
            kv[j] = ((t * 7 + g * 5) % 61) as f32 / 32. - 1.;
            kv[j + dim - 1] = if t % 513 == 0 { 4. } else { -0.5 };
            kv[n * W + j + 1] = ((t * 13 + g * 7) % 59) as f32 / 32. - 1.;
            kv[n * W + j + dim - 2] = if t % 513 == 0 { 1. } else { 0. };
        }
    }
    let old = q.clone();
    let mut room = vec![f32::NAN; slots(n, n, true).attention];
    Heads {
        dim,
        queries: H,
        local,
    }
    .apply::<L>(&mut q, (0, n), &whole(&[&kv]), &mut room)
    .unwrap();
    for t in 0..n {
        for h in 0..H {
            let i = t * width + h * dim;
            let g = if local { h / 2 } else { 0 };
            let mut total = 0.;
            let mut x = 0.;
            let mut y = 0.;
            for s in 0..n {
                if local && s.abs_diff(t) > 512 {
                    continue;
                }
                let j = s * W + g * dim;
                let factor = (f64::from(old[i]) * f64::from(kv[j])
                    + f64::from(old[i + dim - 1]) * f64::from(kv[j + dim - 1]))
                .exp();
                total += factor;
                x += factor * f64::from(kv[n * W + j + 1]);
                y += factor * f64::from(kv[n * W + j + dim - 2]);
            }
            for (d, &v) in q[i..i + dim].iter().enumerate() {
                let expected = if d == 1 {
                    x / total
                } else if d == dim - 2 {
                    y / total
                } else {
                    0.
                };
                assert!(
                    (f64::from(v) - expected).abs() <= 2e-5,
                    "len {n}, row {t}, head {h}, col {d}"
                );
            }
        }
    }
}

#[test]
fn short_groups_and_bf16_panels() {
    dispatch(Check(Which::Short));
}

#[test]
#[ignore = "all real head widths and windows, run in release mode"]
fn local_and_global_edges() {
    dispatch(Check(Which::Window));
}

fn empty_tower() -> Tower {
    Tower {
        matrices: Box::new(Vec::new()),
        gains: vec![1.; W],
        positions: OnceLock::new(),
        short: OnceLock::new(),
    }
}

#[test]
fn short_positions_match_the_full_table() {
    let tower = &empty_tower();
    std::thread::scope(|s| {
        for m in [1, 12, 108, SHORT_ROWS] {
            s.spawn(move || {
                let mut longer = None;
                let early = tower.positions_for(m, &mut longer);
                assert!(std::ptr::eq(early, tower.short.get().unwrap()));
                assert!(longer.is_none());
            });
        }
    });
    assert!(tower.positions.get().is_none());
    let early = tower.short.get().unwrap();
    let mut buffer = None;
    let full = tower.positions_for(SHORT_ROWS + 1, &mut buffer);
    for (a, b, d) in [
        (&early.sliding, &full.sliding, 256),
        (&early.full, &full.full, W),
    ] {
        assert_eq!(a.len(), SHORT_ROWS * d);
        assert_eq!(b.len(), MAX_TOKENS * d);
        assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    assert!(std::ptr::eq(full, tower.positions_for(12, &mut None)));
    let file = empty_tower();
    assert!(std::ptr::eq(
        file.positions(),
        file.positions_for(12, &mut None)
    ));
    assert!(file.short.get().is_none());
}

#[test]
fn refuses_invalid_shapes_and_checks_stop() {
    assert!(matches!(Tower::new(Vec::new(), &[]), Err(Error::Shape)));
    let tiny = empty_tower();
    let mut work = Workspace::default();
    for rows in [&[][..], &[0.; 3], &[0.; W + 1]] {
        assert_eq!(
            tiny.sum(rows, W, &mut work, &mut || false),
            Err(Error::Shape)
        );
    }
    assert_eq!(
        tiny.sum(&[f32::NAN; 2 * W], W, &mut work, &mut || false),
        Err(Error::Number)
    );
    let mut polls = 0;
    assert_eq!(
        tiny.sum(&[0.; 2 * W], W, &mut work, &mut || {
            polls += 1;
            true
        }),
        Err(Error::Stopped)
    );
    assert_eq!(polls, 1);
    assert!(tiny.short.get().is_some() && tiny.positions.get().is_none());
}

/// Small values of both signs and of several exponents.
pub(super) fn tower() -> Tower {
    let weight = |i: usize| {
        let mixed = i.wrapping_mul(0x9e37_79b9) >> 7;
        (mixed & 0x8000) as u16 | (0x3c00 + (mixed & 0x01ff) as u16)
    };
    let matrices: Vec<u16> = (0..MATRICES).map(weight).collect();
    Tower::new(matrices, &[0x3f80; GAINS]).unwrap()
}

pub(super) fn rows(m: usize) -> Vec<f32> {
    (0..m * W)
        .map(|i| ((i * 37) % 101) as f32 / 50. - 1.)
        .collect()
}

#[test]
fn every_width_adds_up_the_same_output_rows() {
    let (tower, rows) = (tower(), rows(5));
    let mut work = Workspace::default();
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let narrow = tower.sum(&rows, W, &mut work, &mut || false).unwrap();
    let wide = tower.sum(&rows, OUT, &mut work, &mut || false).unwrap();
    let states = tower.states(&rows, &mut work, &mut || false).unwrap();
    assert_eq!(states.len(), 5 * OUT);
    assert_ne!(states[..OUT], states[OUT..2 * OUT]);
    let mut added = [0f64; OUT];
    for row in states.chunks_exact(OUT) {
        for (sum, value) in added.iter_mut().zip(row) {
            *sum += f64::from(*value);
        }
    }
    assert_eq!(bits(&narrow), bits(&wide[..W]));
    assert_eq!(bits(&wide), bits(&added.map(|x| x as f32)));
}

#[test]
fn blocks_of_rows_add_up_without_rounding_in_between() {
    let rows = [16_777_216f32, 1e20, 1., -1e20, -16_777_216., 1.];
    for cut in [2, 4] {
        let mut sum = [0.; 2];
        add_rows(&mut sum, &rows[..cut]);
        add_rows(&mut sum, &rows[cut..]);
        assert_eq!(rounded(&sum).unwrap(), [1., 1.]);
    }
}

#[test]
fn scratch_stays_within_the_largest_phase() {
    for matrix in [false, true] {
        for m in 1..=8192 {
            let n = m * W;
            let p = m.next_multiple_of(PANEL);
            let s = slots(m, m, matrix);
            let turn = |rows: usize, inner: usize| {
                if matrix {
                    rows.next_multiple_of(PANEL) * inner
                } else {
                    0
                }
            };
            let tile = m.min(TILE);
            let attention = (p + m) * W + tile * p + turn(tile, W.max(p));
            let steps = [
                n + turn(m, W),
                n + turn(m, F),
                n + m * F + turn(m, W),
                2 * n + turn(m, W),
            ];
            let most = steps.into_iter().fold(2 * n + attention, usize::max);
            assert!((2 * n + s.attention).max(s.steps) <= most, "{m} rows");
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_vendor = "apple",
    target_endian = "little"
))]
pub(super) mod probes {
    use crate::layers::{GAINS, MATRICES, Sme2, Tower, W, Workspace, team};
    use std::cell::Cell;
    use std::sync::{Arc, Mutex};
    use std::thread::{Builder, Scope, ScopedJoinHandle};

    // Test the values sent to the dependency. Cargo builds the dependency
    // without cfg(test), so its hardware queries have a separate unit test.
    thread_local! {
        static COUNTS: Cell<[usize; 4]> = const { Cell::new([0; 4]) };
    }

    pub(in crate::layers) fn participant(hardware: Option<&Sme2>) {
        if hardware.is_some() {
            let [n, calls, borrowed, grants] = COUNTS.get();
            COUNTS.set([n + 1, calls, borrowed, grants]);
        }
    }

    pub(in crate::layers) fn direct(
        left: (Option<&Sme2>, &[f32]),
        weights: &[u16],
        out: &mut [f32],
        rows: usize,
        inner: usize,
        cols: usize,
        stride: usize,
    ) -> bool {
        let used = lattice_encoder::lanes::multiply_bf16_probed(
            left, weights, out, rows, inner, cols, stride,
        );
        let [n, calls, borrowed, grants] = COUNTS.get();
        COUNTS.set([
            n,
            calls + 1,
            borrowed + usize::from(left.0.is_some()),
            grants + usize::from(used),
        ]);
        used
    }

    struct Loan {
        width: usize,
        refuse: bool,
        reports: Arc<Mutex<Vec<[usize; 4]>>>,
    }

    impl team::Workers for Loan {
        fn width(&self) -> usize {
            self.width
        }
        fn running(&self) -> bool {
            true
        }
        fn start<'s, 'e: 's>(
            &self,
            scope: &'s Scope<'s, 'e>,
            action: &'s mut (dyn FnMut() + Send),
        ) -> std::io::Result<ScopedJoinHandle<'s, ()>> {
            if self.refuse {
                return Err(std::io::ErrorKind::WouldBlock.into());
            }
            let reports = self.reports.clone();
            Builder::new().spawn_scoped(scope, move || {
                action();
                reports.lock().unwrap().push(COUNTS.get());
            })
        }
    }

    #[test]
    #[ignore = "full synthetic tower, requires SME2 on each participant"]
    fn hardware_query_counts() {
        let tower = Tower::new(vec![0x3a80; MATRICES], &vec![0x3f80; GAINS]).unwrap();
        let input = vec![1.; 12 * W];
        // One query of the processor serves all products, and each one runs on the matrix unit.
        let all_on_the_unit = |[queries, calls, borrowed, granted]: [usize; 4]| {
            assert_eq!(queries, 1);
            assert!(calls > 0 && borrowed == calls && granted == calls);
        };
        COUNTS.set([0; 4]);
        let mut work = Workspace::default();
        let plain = tower.sum(&input, W, &mut work, &mut || false).unwrap();
        assert_eq!(work.panel.capacity(), 0);
        all_on_the_unit(COUNTS.get());
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let want = bits(plain);
        for (width, refuse) in (1..=8).map(|w| (w, false)).chain([(6, true)]) {
            let host = Loan {
                width,
                refuse,
                reports: Arc::default(),
            };
            COUNTS.set([0; 4]);
            let sum = tower.sum_parallel(&input, W, &host, &mut || false).unwrap();
            assert_eq!(bits(sum), want);
            let mut reports = host.reports.lock().unwrap();
            reports.push(COUNTS.get());
            // The unit does the work of several threads, so the caller keeps the whole text.
            assert_eq!(reports.len(), 1);
            all_on_the_unit(reports[0]);
        }
    }
}
