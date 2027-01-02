//! Fixed arithmetic for a model whose output space is shared across machines.
use super::W;
use lattice_encoder::lanes::Lanes;

pub(crate) struct Positions {
    pub(super) sliding: Vec<f32>,
    pub(super) full: Vec<f32>,
}

impl Positions {
    pub(super) fn new(rows: usize) -> Self {
        Self {
            sliding: table(rows, 256, 10_000.),
            full: table(rows, 512, 1_000_000.),
        }
    }

    /// Rotates rows from the position `start` on.
    pub(super) fn turn(&self, rows: &mut [f32], width: usize, dim: usize, start: usize) {
        let table = if dim == W { &self.full } else { &self.sliding };
        let pairs = table[start * dim..].chunks_exact(dim);
        for (row, pair) in rows.chunks_exact_mut(width).zip(pairs) {
            let (cos, sin) = pair.split_at(dim / 2);
            for head in row.chunks_exact_mut(dim) {
                let (a, b) = head.split_at_mut(dim / 2);
                for i in 0..dim / 2 {
                    let (x, y) = (a[i], b[i]);
                    a[i] = x * cos[i] - y * sin[i];
                    b[i] = y * cos[i] + x * sin[i];
                }
            }
        }
    }
}

// All half-widths are powers of two. Compute theta^(-1/half) without a system pow.
fn table(rows: usize, dim: usize, theta: f64) -> Vec<f32> {
    let half = dim / 2;
    let step = (0..half.ilog2()).fold(theta.recip(), |x, _| x.sqrt());
    let mut inverse = [0f32; W / 2];
    let mut base = 1.;
    for x in &mut inverse[..half] {
        *x = base as f32;
        base *= step;
    }
    let mut angles = vec![0.; rows * dim];
    for (t, row) in angles.chunks_exact_mut(dim).enumerate() {
        let (cos, sin) = row.split_at_mut(half);
        for j in 0..half {
            (cos[j], sin[j]) = circle(t as f32 * inverse[j]);
        }
    }
    angles
}

// Round the angle in f32 as in the model. Keep pi/2 split at 30 fraction bits so that
// the first subtraction is exact under cancellation. Absolute error at most 6e-8
// against the f64 sine and cosine at the same angle over 8,192 positions of both tables.
fn circle(angle: f32) -> (f32, f32) {
    let z = f64::from(angle);
    let q = (z * std::f64::consts::FRAC_2_PI + 0.5) as u32;
    let k = f64::from(q);
    let x = (z - k * 1.570_796_326_734_125_6) - k * 6.077_100_506_506_192e-11;
    let r = x * x;
    let (mut c, mut s) = (1., 1.);
    for j in (1..=7).rev() {
        let n = 2 * j;
        c = 1. - r * (1. / f64::from(n * (n - 1))) * c;
        s = 1. - r * (1. / f64::from(n * (n + 1))) * s;
    }
    let (c, s) = (c as f32, (s * x) as f32);
    match q % 4 {
        0 => (c, s),
        1 => (-s, c),
        2 => (-c, -s),
        _ => (s, -c),
    }
}

// For a=|x| and t=sqrt(2/pi)*(a+0.044715*a^3), GELU is max(x,0)-a/(1+exp(2t)).
// Approximate the fourth root of that reciprocal, weighted by the sensitivity of
// the result. The tail correction at the cut is below 2e-8. Absolute error limits
// versus the f64 definition: 5e-7 for GELU and 1e-6 for the implied tanh.
const ROOT: [f32; 13] = [
    2.1363002e-8,
    -6.4751293e-7,
    8.156651e-6,
    -5.4840708e-5,
    2.071581e-4,
    -4.0671782e-4,
    3.0957392e-4,
    -6.670_1e-4,
    4.226364e-3,
    4.6682428e-3,
    -5.0177306e-2,
    -1.6773514e-1,
    8.408964e-1,
];

#[inline(always)]
pub(super) fn tail<L: Lanes>(a: L) -> L {
    let [start, terms @ ..] = ROOT;
    let y = terms
        .into_iter()
        .fold(L::splat(start), |v, c| L::splat(c).plus_product(v, a));
    let square = y.mul(y);
    square.mul(square)
}

#[inline(always)]
pub(super) fn gated<L: Lanes>(gate: &mut [f32], up: &[f32]) {
    let zero = L::splat(0.);
    let lim = L::splat(5.375);
    for (g, h) in gate
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(up.as_chunks::<4>().0)
    {
        let x = L::load(g);
        let a = x.max(zero.sub(x)).min(lim);
        let y = x.max(zero).plus_product(a, zero.sub(tail(a)));
        y.mul(L::load(h)).store(g);
    }
}

#[inline(always)]
pub(super) fn rms<L: Lanes>(data: &mut [f32], gain: &[f32]) -> bool {
    for row in data.chunks_exact_mut(gain.len()) {
        let mut sums = [L::splat(0.); 4];
        for tile in row.as_chunks::<4>().0.as_chunks::<4>().0 {
            for (sum, block) in sums.iter_mut().zip(tile) {
                let x = L::load(block);
                *sum = sum.plus_product(x, x);
            }
        }
        let [a, b, c, d] = sums;
        let square = a.add(b).add(c.add(d)).sum();
        if !square.is_finite() {
            return false;
        }
        let inv = L::splat((square / gain.len() as f32 + 1e-6).sqrt().recip());
        for (x, y) in row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(gain.as_chunks::<4>().0)
        {
            L::load(x).mul(inv).mul(L::load(y)).store(x);
        }
    }
    true
}
