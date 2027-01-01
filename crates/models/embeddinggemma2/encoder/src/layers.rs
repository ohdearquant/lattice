//! The text tower consumes scaled input rows and returns the sum for the strict mean.
mod attention;
mod numbers;
#[cfg(test)]
mod tests;

use attention::Heads;
use lattice_encoder::kernels::{PANEL, Rows, product};
use lattice_encoder::lanes::{Lanes, Layout, Pass, dispatch};
use numbers::{Positions, gated, rms};

pub(crate) const W: usize = 512;
pub(crate) const F: usize = 2048;
const H: usize = 4;
const OUT: usize = 768;
pub(crate) const LAYERS: usize = 24;
const GROUP: usize = 4 * PANEL;
const TILE: usize = 128;
pub(crate) const MAX_TOKENS: usize = 2048;
pub(crate) const MATRICES: usize = 136_708_096;
pub(crate) const GAINS: usize = 76_824;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Error {
    Shape,
    Length(usize),
    Number,
    Stopped,
}

#[inline(always)]
fn require(valid: bool) -> Result<(), Error> {
    if valid { Ok(()) } else { Err(Error::Number) }
}

fn finite(values: &[f32]) -> bool {
    values.iter().fold(true, |ok, v| ok & v.is_finite())
}

pub(crate) fn widen(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn take<'a, T>(data: &mut &'a [T], n: usize) -> &'a [T] {
    let (slice, rest) = data.split_at(n);
    *data = rest;
    slice
}

pub(crate) struct Tower {
    matrices: Vec<u16>,
    gains: Vec<f32>,
    positions: Positions,
}

impl Tower {
    pub(crate) fn new(matrices: Vec<u16>, gains: &[u16]) -> Result<Self, Error> {
        if matrices.len() != MATRICES || gains.len() != GAINS {
            return Err(Error::Shape);
        }
        require(matrices.iter().chain(gains).all(|x| x & 0x7f80 != 0x7f80))?;
        Ok(Self {
            matrices,
            gains: gains.iter().copied().map(widen).collect(),
            positions: Positions::new(),
        })
    }

    pub(crate) fn sum(
        &self,
        scaled: &[f32],
        work: &mut Workspace,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<f32>, Error> {
        if !scaled.len().is_multiple_of(W) {
            return Err(Error::Shape);
        }
        let m = scaled.len() / W;
        if !(2..=MAX_TOKENS).contains(&m) {
            return Err(Error::Length(m));
        }
        require(finite(scaled))?;
        dispatch(Encode {
            tower: self,
            scaled,
            work,
            stop,
        })
    }
}

#[derive(Default)]
pub(crate) struct Workspace {
    hidden: Vec<f32>,
    first: Vec<f32>,
    shared: Vec<f32>,
    panel: Vec<f32>,
}

// The live ranges overlap only within each of these three phases. In particular,
// both large projections turn their input into the space of the dead K/V or up rows.
struct Slots {
    kv: usize,
    scores: usize,
    shared: usize,
}

fn slots(m: usize, matrix: bool) -> Slots {
    let padded = m.next_multiple_of(PANEL);
    let n = m * W;
    let tile = m.min(TILE);
    let kv = (3 * m + padded) * W;
    let scores = tile * padded;
    let turned = if matrix { padded * W } else { 0 };
    let attention = if matrix {
        tile.next_multiple_of(PANEL) * W.max(padded)
    } else {
        0
    };
    let shared = (kv + scores + attention)
        .max(n + m * F + turned)
        .max(n + 4 * turned);
    Slots { kv, scores, shared }
}

fn space(buf: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if buf.len() < n {
        buf.reserve_exact(n - buf.len());
        buf.resize(n, 0.);
    }
    &mut buf[..n]
}

struct Matrices<'a> {
    rows: usize,
    weights: &'a [u16],
    panel: &'a mut [f32],
}

impl Matrices<'_> {
    // Right-operand layout is [output / PANEL, inner, PANEL]. Only the small
    // column group currently consumed by the product is widened.
    #[inline(always)]
    fn project<L: Lanes>(&mut self, input: &[f32], out: &mut [f32], room: &mut [f32]) {
        self.columns::<L>(input, &mut [out], room);
    }

    #[inline(always)]
    fn columns<L: Lanes>(&mut self, input: &[f32], outputs: &mut [&mut [f32]], room: &mut [f32]) {
        let m = self.rows;
        let k = input.len() / m;
        let row = Rows {
            data: input,
            stride: k,
        };
        if L::MATRIX {
            L::turn(row, m, k, room);
        }
        let chunk = &mut self.panel[..k * GROUP];
        for out in outputs {
            let n = out.len() / m;
            let w = take(&mut self.weights, k * n);
            for (index, source) in w.chunks_exact(k * GROUP).enumerate() {
                for (dst, &word) in chunk.iter_mut().zip(source) {
                    *dst = widen(word);
                }
                let dst = &mut out[index * GROUP..];
                if L::MATRIX {
                    L::multiply(room, chunk, k, None, dst, Layout::Rows, n);
                } else {
                    product::<L>(row, chunk, k, None, dst, n, &mut []);
                }
            }
        }
    }
}

struct Encode<'a> {
    tower: &'a Tower,
    scaled: &'a [f32],
    work: &'a mut Workspace,
    stop: &'a mut dyn FnMut() -> bool,
}

#[inline(always)]
fn residual<L: Lanes>(h: &mut [f32], x: &mut [f32], gain: &[f32]) -> Result<(), Error> {
    require(rms::<L>(x, gain))?;
    for (a, b) in h.iter_mut().zip(x) {
        *a += *b;
    }
    Ok(())
}

#[inline(always)]
fn gate<L: Lanes>(x: &mut [f32], up: &[f32]) -> Result<(), Error> {
    require(finite(x))?;
    gated::<L>(x, up);
    Ok(())
}

impl Pass for Encode<'_> {
    type Out = Result<Vec<f32>, Error>;
    #[inline(always)]
    fn run<L: Lanes>(self) -> Self::Out {
        let Encode {
            tower,
            scaled,
            work,
            stop,
        } = self;
        let m = scaled.len() / W;
        let n = m * W;
        let need = slots(m, L::MATRIX);
        let h = space(&mut work.hidden, n);
        h.copy_from_slice(scaled);
        let first = space(&mut work.first, m * F);
        let shared = space(&mut work.shared, need.shared);
        let mut w = Matrices {
            rows: m,
            weights: &tower.matrices,
            panel: space(&mut work.panel, F * GROUP),
        };
        let mut gains = tower.gains.as_slice();
        let ple_norm = take(&mut gains, W);
        for layer in 0..LAYERS {
            if stop() {
                return Err(Error::Stopped);
            }
            let local = layer % 6 != 5;
            let d = if local { 256 } else { 512 };
            let width = H * d;
            let (kv, tail) = shared.split_at_mut(2 * n);
            let (key, value) = kv.split_at_mut(n);
            let (x, room) = tail.split_at_mut(n);
            x.copy_from_slice(h);
            require(rms::<L>(x, take(&mut gains, W)))?;
            let query = &mut first[..m * width];
            w.columns::<L>(x, &mut [query, key, value], room);
            require(rms::<L>(query, take(&mut gains, d)))?;
            require(rms::<L>(key, take(&mut gains, d)))?;
            require(rms::<L>(value, &[1.; W][..d]))?;
            tower.positions.turn(query, width, d);
            tower.positions.turn(key, W, d);
            let (kv, tail) = shared.split_at_mut(need.kv);
            let (scores, room) = tail.split_at_mut(need.scores);
            Heads {
                dim: d,
                queries: H,
                local,
            }
            .apply::<L>(query, kv, scores, room)?;
            let (x, room) = shared.split_at_mut(n);
            w.project::<L>(query, x, room);
            residual::<L>(h, x, take(&mut gains, W))?;

            x.copy_from_slice(h);
            require(rms::<L>(x, take(&mut gains, W)))?;
            let (up, tail) = room.split_at_mut(m * F);
            w.columns::<L>(x, &mut [first, up], tail);
            gate::<L>(first, up)?;
            w.project::<L>(first, x, room);
            residual::<L>(h, x, take(&mut gains, W))?;

            let input = &mut first[..n];
            let (change, tail) = room.split_at_mut(n);
            w.project::<L>(scaled, input, tail);
            let factor = (1. / (W as f64).sqrt()) as f32;
            for x in &mut *input {
                *x *= factor;
            }
            require(rms::<L>(input, ple_norm))?;
            w.project::<L>(h, change, tail);
            gate::<L>(change, input)?;
            w.project::<L>(change, x, tail);
            residual::<L>(h, x, take(&mut gains, W))?;
            let scalar = take(&mut gains, 1)[0];
            for x in &mut *h {
                *x *= scalar;
            }
        }
        require(rms::<L>(h, take(&mut gains, W)))?;
        // The other 256 output columns have no path to the first 512 means.
        let (x, room) = shared.split_at_mut(n);
        w.project::<L>(h, x, room);
        debug_assert_eq!(w.weights.len(), (OUT - W) * W);
        debug_assert!(gains.is_empty());
        let mut sum = vec![0.; W];
        for row in x.chunks_exact(W) {
            for (s, v) in sum.iter_mut().zip(row) {
                *s += v;
            }
        }
        require(finite(&sum))?;
        Ok(sum)
    }
}
