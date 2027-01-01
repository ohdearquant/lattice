//! The arithmetic that encoders share.

use crate::lanes::{Lanes, Layout};

/// Output columns that one pass over a matrix computes together.
pub const PANEL: usize = 16;

pub type Block = [[f32; 4]; 4];

pub fn blocks(values: &[f32]) -> &[Block] {
    values.as_chunks::<4>().0.as_chunks::<4>().0
}

pub fn blocks_mut(values: &mut [f32]) -> &mut [Block] {
    values.as_chunks_mut::<4>().0.as_chunks_mut::<4>().0
}

/// Rows that start `stride` values apart.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub data: &'a [f32],
    pub stride: usize,
}

/// `out = start + a · b` for as many rows of `a` as `out` has, which start `out_stride` values apart.
///
/// `b` holds its columns in panels of [`PANEL`], `[columns / PANEL][inner][PANEL]`. `start` is one
/// row that is added to every row of the product. A matrix unit needs `room` for the rows of `a`, up
/// to the next multiple of [`PANEL`] rows.
#[inline(always)]
pub fn product<L: Lanes>(
    a: Rows<'_>,
    b: &[f32],
    inner: usize,
    start: Option<&[f32]>,
    out: &mut [f32],
    out_stride: usize,
    room: &mut [f32],
) {
    let count = out.len().div_ceil(out_stride);
    if L::MATRIX {
        L::turn(a, count, inner, room);
        return L::multiply(room, b, inner, start, out, Layout::Rows, out_stride);
    }
    for (p, panel) in b.chunks_exact(inner * PANEL).enumerate() {
        let start = start.map_or([[0.0; 4]; 4], |row| blocks(row)[p]);
        let panel = blocks(panel);
        let mut row = 0;
        while row < count {
            // A short remainder waits for each addition, so the last rows are split more evenly.
            let rows = match count - row {
                7 | 8 => 4,
                9 if cfg!(target_arch = "aarch64") => 4,
                left => left.min(6),
            };
            let data = &a.data[row * a.stride..];
            let x = |r: usize| &data[r * a.stride..][..panel.len()];
            let to = (&mut out[row * out_stride + p * PANEL..], out_stride);
            match rows {
                1 => tile::<L, _>([x(0)], panel, &start, to),
                2 => tile::<L, _>([x(0), x(1)], panel, &start, to),
                3 => tile::<L, _>([x(0), x(1), x(2)], panel, &start, to),
                4 => four::<L>([x(0), x(1), x(2), x(3)], panel, &start, to),
                5 => tile::<L, _>([x(0), x(1), x(2), x(3), x(4)], panel, &start, to),
                _ => tile::<L, _>([x(0), x(1), x(2), x(3), x(4), x(5)], panel, &start, to),
            }
            row += rows;
        }
    }
}

// Inlined on Arm, two of the six call sites get slower loads of the inputs. On x86-64 a function of
// its own would be compiled without the AVX2 and FMA that its caller enables.
#[cfg_attr(target_arch = "aarch64", inline(never))]
#[cfg_attr(not(target_arch = "aarch64"), inline(always))]
fn four<L: Lanes>(rows: [&[f32]; 4], panel: &[Block], start: &Block, to: (&mut [f32], usize)) {
    tile::<L, 4>(rows, panel, start, to)
}

/// `R` rows of one panel. Six rows keep 24 sums, four panel values and one input in registers.
#[inline(always)]
fn tile<L: Lanes, const R: usize>(
    rows: [&[f32]; R],
    panel: &[Block],
    start: &Block,
    (out, out_stride): (&mut [f32], usize),
) {
    #[cfg(target_arch = "x86_64")]
    if L::wide_tile(rows, panel, start, out, out_stride) {
        return;
    }
    let mut sums = [start.each_ref().map(L::load); R];
    for (k, b) in panel.iter().enumerate() {
        let b = b.each_ref().map(L::load);
        for i in 0..R {
            // Interleave the two halves so successive rows need not wait on one advancing address.
            let r = if R >= 5 { [0, 3, 1, 4, 2, 5][i] } else { i };
            let x = L::splat(rows[r][k]);
            for c in 0..4 {
                sums[r][c] = sums[r][c].plus_product(b[c], x);
            }
        }
    }
    for (r, sums) in sums.iter().enumerate() {
        let out = &mut blocks_mut(&mut out[r * out_stride..][..PANEL])[0];
        for c in 0..4 {
            sums[c].store(&mut out[c]);
        }
    }
}

// Shared with the eight-lane loops in lanes.
pub(crate) const EXP: [f32; 5] = [
    0.041_458_607,
    0.167_909_07,
    0.500_043_6,
    0.999_963_4,
    0.999_999_3,
];
/// `e^x` for `x` from minus infinity to 0, never below `e^-87.33`.
#[inline(always)]
fn exp<L: Lanes>(x: L) -> L {
    // Adding 1.5 * 2^23 leaves no bits for a fraction, so the sum is rounded to a whole number.
    let whole = L::splat(12_582_912.0);
    let x = x.max(L::splat(-87.33));
    let n = x
        .mul(L::splat(std::f32::consts::LOG2_E))
        .add(whole)
        .sub(whole);
    let r = x
        .plus_product(n, L::splat(-0.693_145_75))
        .plus_product(n, L::splat(-1.428_606_8e-6));
    // The polynomial of degree 4 with the smallest relative error for |r| <= ln(2) / 2.
    let [start, terms @ ..] = EXP;
    terms
        .into_iter()
        .fold(L::splat(start), |p, c| L::splat(c).plus_product(p, r))
        .mul(n.power_of_two())
}

/// Maximum per lane, starting with a possibly incomplete block.
#[inline(always)]
pub(crate) fn score_max<L: Lanes>(blocks: &[[f32; 4]], last: &[f32; 4]) -> [f32; 4] {
    let (groups, tail) = blocks.as_chunks::<4>();
    let mut max = L::load(last);
    if let Some((first, rest)) = groups.split_first() {
        let mut peaks = first.each_ref().map(L::load);
        for group in rest {
            for i in 0..4 {
                peaks[i] = peaks[i].max(L::load(&group[i]));
            }
        }
        let [a, b, c, d] = peaks;
        max = max.max(a.max(b).max(c.max(d)));
    }
    let include = |m: L, x: &[f32; 4]| m.max(L::load(x));
    let mut lanes = [0.0; 4];
    tail.iter().fold(max, include).store(&mut lanes);
    lanes
}

/// `e^((x - max) * scale)`
///
/// No score is above `max`, which is a NaN if one of them is. So `exp` gets no number above 0.
#[inline(always)]
fn weight<L: Lanes>(x: &[f32; 4], max: L, scale: L) -> L {
    exp(L::load(x).sub(max).mul(scale))
}

/// Replaces each score `x` of a row by `e^((x - max) * scale)` and returns their sum.
#[inline(always)]
pub fn weigh<L: Lanes>(row: &mut [f32], scale: f32) -> f32 {
    let (blocks, rest) = row.as_chunks_mut::<4>();
    let mut last = [f32::NEG_INFINITY; 4];
    last[..rest.len()].copy_from_slice(rest);

    let lanes = score_max::<L>(blocks, &last);
    let [a, b, c, d] = lanes.map(L::splat);
    let max = a.max(b).max(c.max(d));
    let (mut sum, blocks) = L::weigh_pairs(blocks, max, scale);
    let scale = L::splat(scale);
    for x in blocks {
        let e = weight(x, max, scale);
        e.store(x);
        sum = sum.add(e);
    }
    let mut sum = sum.sum();
    let e = weight(&last, max, scale);
    e.store(&mut last);
    for (x, e) in rest.iter_mut().zip(last) {
        *x = e;
        sum += e;
    }
    sum
}

/// [`weigh`] for up to [`PANEL`] rows at once, from [`Layout::Turned`]: value `r` of each block
/// belongs to row `r`. The sums see their values in the same order, so every number has the same bits.
/// The bits inside a NaN can differ.
#[inline(always)]
pub fn weigh_turned<L: Lanes>(group: &mut [f32], rows: usize, scale: f32, sums: &mut [f32; PANEL]) {
    let (columns, sums) = (blocks_mut(group), &mut blocks_mut(sums)[0]);
    match rows.div_ceil(4) {
        1 => weigh_fours::<L, 1>(columns, scale, sums),
        2 => weigh_fours::<L, 2>(columns, scale, sums),
        3 => weigh_fours::<L, 3>(columns, scale, sums),
        _ => weigh_fours::<L, 4>(columns, scale, sums),
    }
}

/// The first `N` times 4 rows of [`weigh_turned`].
#[inline(always)]
fn weigh_fours<L: Lanes, const N: usize>(columns: &mut [Block], scale: f32, sums: &mut Block) {
    let mut peaks = [[L::splat(f32::NEG_INFINITY); N]; 4];
    let (fours, tail) = columns.as_chunks::<4>();
    for four in fours {
        for (peak, x) in peaks.iter_mut().zip(four) {
            for r in 0..N {
                peak[r] = peak[r].max(L::load(&x[r]));
            }
        }
    }
    for x in tail {
        for r in 0..N {
            peaks[0][r] = peaks[0][r].max(L::load(&x[r]));
        }
    }
    let [a, b, c, d] = peaks;
    let max: [L; N] = std::array::from_fn(|r| a[r].max(b[r]).max(c[r].max(d[r])));
    let scale = L::splat(scale);
    for x in columns.iter_mut() {
        for r in 0..N {
            weight(&x[r], max[r], scale).store(&mut x[r]);
        }
    }
    let mut lanes = [[L::splat(0.0); N]; 4];
    let (fours, tail) = columns.as_chunks::<4>();
    for four in fours {
        for (lane, x) in lanes.iter_mut().zip(four) {
            for r in 0..N {
                lane[r] = lane[r].add(L::load(&x[r]));
            }
        }
    }
    let [a, b, c, d] = lanes;
    for r in 0..N {
        let sum = a[r].add(b[r]).add(c[r].add(d[r]));
        tail.iter()
            .fold(sum, |sum, x| sum.add(L::load(&x[r])))
            .store(&mut sums[r]);
    }
}

/// A GELU activation, in the one form that fits them all: `max(x, 0) - a * above(a)` with `a = |x|`.
///
/// For the exact GELU `above(a)` is the chance that a standard normal value lies above `a`.
#[derive(Clone, Copy)]
pub struct Gate {
    /// The eighth root of `above`, as a polynomial. The highest power stands first.
    pub terms: [f32; 9],
    /// Where `a` stops, because `a * above(a)` no longer counts.
    pub end: f32,
}

/// Applies `gate` to each value.
#[inline(always)]
pub fn gelu<L: Lanes>(values: &mut [f32], gate: &Gate) {
    let zero = L::splat(0.0);
    for x in L::gelu_pairs(values.as_chunks_mut::<4>().0, gate) {
        let v = L::load(x);
        let a = v.max(zero.sub(v)).min(L::splat(gate.end));
        let [start, terms @ ..] = gate.terms;
        let root = terms
            .into_iter()
            .fold(L::splat(start), |p, c| L::splat(c).plus_product(p, a));
        let square = root.mul(root);
        let fourth = square.mul(square);
        let above = fourth.mul(fourth);
        v.max(zero).plus_product(a, zero.sub(above)).store(x);
    }
}
