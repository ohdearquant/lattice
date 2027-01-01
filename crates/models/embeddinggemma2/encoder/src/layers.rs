//! The text tower consumes scaled input rows and returns the sum for the strict mean.
mod attention;
mod numbers;
pub(crate) mod team;
#[cfg(test)]
mod tests;

use attention::Heads;
use lattice_encoder::kernels::{PANEL, Rows, product};
use lattice_encoder::lanes::{Lanes, Layout, Pass, Sme2, dispatch};
use numbers::{Positions, gated, rms};
use std::sync::OnceLock;

#[cfg(all(
    not(test),
    target_arch = "aarch64",
    target_os = "macos",
    target_endian = "little"
))]
use lattice_encoder::lanes::multiply_bf16_probed as direct;
#[cfg(all(
    test,
    target_arch = "aarch64",
    target_os = "macos",
    target_endian = "little"
))]
use tests::probes::direct;

pub(crate) const W: usize = 512;
pub(crate) const F: usize = 2048;
const H: usize = 4;
pub(crate) const OUT: usize = 768;
pub(crate) const LAYERS: usize = 24;
const GROUP: usize = 4 * PANEL;
const TILE: usize = 128;
/// The longest text of the strict encoder, and the rows of the position tables that are kept.
pub(crate) const MAX_TOKENS: usize = 2048;
pub(crate) const MATRICES: usize = 136_708_096;
pub(crate) const GAINS: usize = 76_824;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Error {
    Shape,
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

/// The cosines, then the sines, of `rows` positions: 256 values each for the layers that see a
/// window, then 512 values each for the others.
pub(crate) fn positions(rows: usize) -> Vec<f32> {
    let Positions { mut sliding, full } = Positions::new(rows);
    sliding.extend(full);
    sliding
}

fn take<'a, T>(data: &mut &'a [T], n: usize) -> &'a [T] {
    let (slice, rest) = data.split_at(n);
    *data = rest;
    slice
}

pub(crate) struct Tower {
    matrices: Box<dyn AsRef<[u16]> + Send + Sync>,
    gains: Vec<f32>,
    /// Of [`MAX_TOKENS`] rows, from the first text on. Another processor reads the matrices alone.
    positions: OnceLock<Positions>,
}

impl Tower {
    pub(crate) fn new(
        matrices: impl AsRef<[u16]> + Send + Sync + 'static,
        gains: &[u16],
    ) -> Result<Self, Error> {
        let values = matrices.as_ref();
        if values.len() != MATRICES || gains.len() != GAINS {
            return Err(Error::Shape);
        }
        require(values.iter().chain(gains).all(|x| x & 0x7f80 != 0x7f80))?;
        Ok(Self {
            matrices: Box::new(matrices),
            gains: gains.iter().copied().map(widen).collect(),
            positions: OnceLock::new(),
        })
    }

    pub(crate) fn positions(&self) -> &Positions {
        self.positions.get_or_init(|| Positions::new(MAX_TOKENS))
    }

    pub(crate) fn matrices(&self) -> &[u16] {
        (*self.matrices).as_ref()
    }

    pub(crate) fn gains(&self) -> &[f32] {
        &self.gains
    }

    /// The sums of the first `columns` output columns, which is [`W`] or [`OUT`].
    pub(crate) fn sum(
        &self,
        scaled: &[f32],
        columns: usize,
        work: &mut Workspace,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<f32>, Error> {
        valid_rows(scaled)?;
        self.encode(scaled, columns, work, stop, None)
    }

    /// Every output row, `[rows, OUT]`.
    pub(crate) fn states(
        &self,
        scaled: &[f32],
        work: &mut Workspace,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<f32>, Error> {
        let m = valid_rows(scaled)?;
        self.encode(scaled, OUT, work, stop, None)?;
        Ok(work.first[..m * OUT].to_vec())
    }

    // Leaves the output rows at the start of `work.first`.
    fn encode<'a>(
        &'a self,
        scaled: &[f32],
        columns: usize,
        work: &mut Workspace,
        stop: &mut dyn FnMut() -> bool,
        team: Option<&team::Team<'a, '_>>,
    ) -> Result<Vec<f32>, Error> {
        debug_assert!(columns == W || columns == OUT);
        let mut sum = vec![0.; columns];
        dispatch(Encode::Sum {
            tower: self,
            scaled,
            work,
            stop,
            team,
            sum: &mut sum,
        })?;
        Ok(sum)
    }
}

fn valid_rows(scaled: &[f32]) -> Result<usize, Error> {
    if !scaled.len().is_multiple_of(W) {
        return Err(Error::Shape);
    }
    let m = scaled.len() / W;
    if m == 0 {
        return Err(Error::Shape);
    }
    require(finite(scaled))?;
    Ok(m)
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

type Panel<'a> = (&'a mut [f32], Option<&'a Sme2>);

// Right operand layout is [output / PANEL, inner, PANEL]. Keep one small group wide at a time.
#[inline(always)]
fn chunk<L: Lanes>(
    row: Rows<'_>,
    turned: &[f32],
    weights: &[u16],
    panel: &mut Panel<'_>,
    out: &mut [f32],
    stride: usize,
) {
    let k = row.stride;
    #[cfg(all(target_arch = "aarch64", target_os = "macos", target_endian = "little"))]
    if L::MATRIX
        && out.len() <= 2 * PANEL * stride
        && matches!(k, 4 | 8 | 64 | 256 | 512 | 1024 | 2048)
    {
        let rows = out.len().div_ceil(stride);
        direct((panel.1, turned), weights, out, rows, k, GROUP, stride);
        return;
    }
    let wide = &mut panel.0[..k * GROUP];
    for (dst, &word) in wide.iter_mut().zip(weights) {
        *dst = widen(word);
    }
    if L::MATRIX {
        L::multiply(turned, wide, k, None, out, Layout::Rows, stride)
    } else {
        product::<L>(row, wide, k, None, out, stride, &mut [])
    }
}

struct Matrices<'w, 'p, 'buf> {
    rows: usize,
    weights: &'w [u16],
    panel: Panel<'p>,
    team: Option<&'p team::Team<'w, 'buf>>,
}
impl Matrices<'_, '_, '_> {
    #[inline(always)]
    fn project<L: Lanes>(
        &mut self,
        input: &[f32],
        out: &mut [f32],
        room: &mut [f32],
    ) -> Result<(), Error> {
        self.columns::<L>(input, &mut [out], room)
    }

    #[inline(always)]
    fn columns<L: Lanes>(
        &mut self,
        input: &[f32],
        outputs: &mut [&mut [f32]],
        room: &mut [f32],
    ) -> Result<(), Error> {
        let m = self.rows;
        let k = input.len() / m;
        let row = Rows {
            data: input,
            stride: k,
        };
        if let Some(team) = self.team {
            let cols: usize = outputs.iter().map(|out| out.len() / m).sum();
            let w = take(&mut self.weights, k * cols);
            return team.columns::<L>(row, w, &mut self.panel, outputs);
        }
        if L::MATRIX {
            L::turn(row, m, k, room);
        }
        for out in outputs {
            let n = out.len() / m;
            let w = take(&mut self.weights, k * n);
            #[cfg(all(target_arch = "aarch64", target_os = "macos", target_endian = "little"))]
            if L::MATRIX && m <= 2 * PANEL && matches!((k, n), (W, W | 1024 | F) | (1024 | F, W)) {
                direct((self.panel.1, room), w, out, m, k, n, n);
                continue;
            }
            for (i, source) in w.chunks_exact(k * GROUP).enumerate() {
                chunk::<L>(row, room, source, &mut self.panel, &mut out[i * GROUP..], n);
            }
        }
        Ok(())
    }
}

// Keep the two roles in one dispatch. On x86 the smaller helper pass alone can
// inline the fallback into the thread closure, hiding its boundary from the FMA check.
enum Encode<'w, 'p, 'buf> {
    Help(&'p team::Team<'w, 'buf>),
    Sum {
        tower: &'w Tower,
        scaled: &'p [f32],
        work: &'p mut Workspace,
        stop: &'p mut dyn FnMut() -> bool,
        team: Option<&'p team::Team<'w, 'buf>>,
        sum: &'p mut [f32],
    },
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

impl Pass for Encode<'_, '_, '_> {
    type Out = Result<(), Error>;
    #[inline(always)]
    fn run<L: Lanes>(self) -> Self::Out {
        self.run_probed::<L>(None)
    }
    #[inline(always)]
    fn run_probed<L: Lanes>(self, hardware: Option<&Sme2>) -> Self::Out {
        #[cfg(all(
            test,
            target_arch = "aarch64",
            target_os = "macos",
            target_endian = "little"
        ))]
        tests::probes::participant(hardware);
        let (tower, scaled, work, stop, team, sum) = match self {
            Self::Help(team) => return team.help::<L>(hardware),
            Self::Sum {
                tower,
                scaled,
                work,
                stop,
                team,
                sum,
            } => (tower, scaled, work, stop, team, sum),
        };
        let m = scaled.len() / W;
        let n = m * W;
        let need = slots(m, L::MATRIX);
        let h = space(&mut work.hidden, n);
        h.copy_from_slice(scaled);
        let first = space(&mut work.first, m * F);
        let shared = space(&mut work.shared, need.shared);
        let mut w = Matrices {
            rows: m,
            weights: tower.matrices(),
            panel: (space(&mut work.panel, F * GROUP), hardware),
            team,
        };
        let longer;
        let positions = if m <= MAX_TOKENS {
            tower.positions()
        } else {
            longer = Positions::new(m);
            &longer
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
            w.columns::<L>(x, &mut [query, key, value], room)?;
            require(rms::<L>(query, take(&mut gains, d)))?;
            require(rms::<L>(key, take(&mut gains, d)))?;
            require(rms::<L>(value, &[1.; W][..d]))?;
            positions.turn(query, width, d);
            positions.turn(key, W, d);
            let (kv, tail) = shared.split_at_mut(need.kv);
            let (scores, room) = tail.split_at_mut(need.scores);
            Heads {
                dim: d,
                queries: H,
                local,
            }
            .apply::<L>(query, kv, scores, room)?;
            let (x, room) = shared.split_at_mut(n);
            w.project::<L>(query, x, room)?;
            residual::<L>(h, x, take(&mut gains, W))?;

            x.copy_from_slice(h);
            require(rms::<L>(x, take(&mut gains, W)))?;
            let (up, tail) = room.split_at_mut(m * F);
            w.columns::<L>(x, &mut [first, up], tail)?;
            gate::<L>(first, up)?;
            w.project::<L>(first, x, room)?;
            residual::<L>(h, x, take(&mut gains, W))?;

            let input = &mut first[..n];
            let (change, tail) = room.split_at_mut(n);
            w.project::<L>(scaled, input, tail)?;
            let factor = (1. / (W as f64).sqrt()) as f32;
            for x in &mut *input {
                *x *= factor;
            }
            require(rms::<L>(input, ple_norm))?;
            w.project::<L>(h, change, tail)?;
            gate::<L>(change, input)?;
            w.project::<L>(change, x, tail)?;
            residual::<L>(h, x, take(&mut gains, W))?;
            let scalar = take(&mut gains, 1)[0];
            for x in &mut *h {
                *x *= scalar;
            }
        }
        require(rms::<L>(h, take(&mut gains, W)))?;
        // The last 256 output columns have no path to the first 512 means.
        let columns = sum.len();
        let states = &mut first[..m * columns];
        w.project::<L>(h, states, shared)?;
        debug_assert_eq!(w.weights.len(), (OUT - columns) * W);
        debug_assert!(gains.is_empty());
        for row in states.chunks_exact(columns) {
            for (s, v) in sum.iter_mut().zip(row) {
                *s += v;
            }
        }
        require(finite(sum))
    }
}
