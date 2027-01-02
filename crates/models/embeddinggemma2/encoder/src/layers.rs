//! The text tower consumes scaled input rows and returns the sum for the strict mean.
mod attention;
mod numbers;
pub(crate) mod team;
#[cfg(test)]
mod tests;

use attention::{Heads, Store};
use lattice_encoder::kernels::{BF16_COLS, PANEL, Rows, product};
use lattice_encoder::lanes::{Lanes, Layout, Pass, Sme2, dispatch};
use numbers::{Positions, gated, rms};
use std::sync::OnceLock;

#[cfg(all(
    not(test),
    target_arch = "aarch64",
    target_vendor = "apple",
    target_endian = "little"
))]
use lattice_encoder::lanes::multiply_bf16_probed as direct;
#[cfg(all(
    test,
    target_arch = "aarch64",
    target_vendor = "apple",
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
const SHORT_ROWS: usize = 128;

/// The longest text of the strict encoder and the largest position table kept across calls.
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
    positions: OnceLock<Positions>,
    short: OnceLock<Positions>,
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
            short: OnceLock::new(),
        })
    }

    pub(crate) fn positions(&self) -> &Positions {
        self.positions.get_or_init(|| Positions::new(MAX_TOKENS))
    }

    // A short CPU call beside a busy GPU need not build the full table. File loads preheat it.
    fn positions_for<'a>(
        &'a self,
        rows: usize,
        longer: &'a mut Option<Positions>,
    ) -> &'a Positions {
        if rows > MAX_TOKENS {
            longer.insert(Positions::new(rows))
        } else if let Some(all) = self.positions.get() {
            all
        } else if rows <= SHORT_ROWS {
            self.short.get_or_init(|| Positions::new(SHORT_ROWS))
        } else {
            self.positions()
        }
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
        self.encode(scaled, columns, work, stop)
    }

    /// Every output row, `[rows, OUT]`.
    pub(crate) fn states(
        &self,
        scaled: &[f32],
        work: &mut Workspace,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<f32>, Error> {
        let m = valid_rows(scaled)?;
        self.encode(scaled, OUT, work, stop)?;
        Ok(work.first[..m * OUT].to_vec())
    }

    // Leaves the output rows at the start of `work.first`.
    fn encode(
        &self,
        scaled: &[f32],
        columns: usize,
        work: &mut Workspace,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<f32>, Error> {
        debug_assert!(columns == W || columns == OUT);
        let mut sum = vec![0.; columns];
        dispatch(Encode::Sum {
            tower: self,
            scaled,
            work,
            stop,
            sum: &mut sum,
        })?;
        rounded(&sum)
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

// Sizes of the two uses of the shared space: attention for `m` query rows whose keys span `span`
// rows, and every other step, whose live ranges overlap only within one of them. Both large
// projections turn their input into the space of the dead up rows.
struct Slots {
    packs: usize,
    scores: usize,
    attention: usize,
    steps: usize,
}

fn slots(m: usize, span: usize, matrix: bool) -> Slots {
    let padded = span.next_multiple_of(PANEL);
    let tile = m.min(TILE);
    let packs = (padded + span) * W;
    let scores = tile * padded;
    let (turned, room) = if matrix {
        (
            m.next_multiple_of(PANEL) * W,
            tile.next_multiple_of(PANEL) * W.max(padded),
        )
    } else {
        (0, 0)
    };
    Slots {
        packs,
        scores,
        attention: packs + scores + room,
        steps: m * W + (m * F + turned).max(4 * turned),
    }
}

fn space(buf: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if buf.len() < n {
        buf.reserve_exact(n - buf.len());
        buf.resize(n, 0.);
    }
    &mut buf[..n]
}

type Panel<'a> = (&'a mut [f32], Option<&'a Sme2>);

// A BF16 panel feeds two f32 panels. Widen just the current group.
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
    #[cfg(all(
        target_arch = "aarch64",
        target_vendor = "apple",
        target_endian = "little"
    ))]
    if L::MATRIX && matches!(k, 4 | 8 | 64 | 256 | 512 | 1024 | 2048) {
        let blocks = turned.chunks(2 * PANEL * k);
        for (turned, out) in blocks.zip(out.chunks_mut(2 * PANEL * stride)) {
            let rows = out.len().div_ceil(stride);
            direct((panel.1, turned), weights, out, rows, k, GROUP, stride);
        }
        return;
    }
    let wide = &mut panel.0[..k * GROUP];
    for (dst, src) in wide
        .chunks_exact_mut(k * BF16_COLS)
        .zip(weights.chunks_exact(k * BF16_COLS))
    {
        let (low, high) = dst.split_at_mut(k * PANEL);
        for ((left, right), pair) in low
            .as_chunks_mut::<PANEL>()
            .0
            .iter_mut()
            .zip(high.as_chunks_mut::<PANEL>().0)
            .zip(src.as_chunks::<BF16_COLS>().0)
        {
            let (low, high) = pair.split_at(PANEL);
            for (x, &word) in left.iter_mut().zip(low) {
                *x = widen(word);
            }
            for (x, &word) in right.iter_mut().zip(high) {
                *x = widen(word);
            }
        }
    }
    if L::MATRIX {
        L::multiply(turned, wide, k, None, out, Layout::Rows, stride)
    } else {
        product::<L>(row, wide, k, None, out, stride, &mut [])
    }
}

/// The next matrices and gains of a pass over some rows of a text.
struct Cursor<'w, 'p> {
    rows: usize,
    weights: &'w [u16],
    gains: &'w [f32],
    panel: Panel<'p>,
}
impl Cursor<'_, '_> {
    #[inline(always)]
    fn project<L: Lanes>(&mut self, input: &[f32], out: &mut [f32], room: &mut [f32]) {
        self.columns::<L>(input, &mut [out], room)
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
        for out in outputs {
            let n = out.len() / m;
            let w = take(&mut self.weights, k * n);
            #[cfg(all(
                target_arch = "aarch64",
                target_vendor = "apple",
                target_endian = "little"
            ))]
            if L::MATRIX && m <= 2 * PANEL && matches!((k, n), (W, W | 1024 | F) | (1024 | F, W)) {
                direct((self.panel.1, room), w, out, m, k, n, n);
                continue;
            }
            for (i, source) in w.chunks_exact(k * GROUP).enumerate() {
                chunk::<L>(row, room, source, &mut self.panel, &mut out[i * GROUP..], n);
            }
        }
    }

    #[inline(always)]
    fn scale<L: Lanes>(&mut self, x: &mut [f32], width: usize) -> Result<(), Error> {
        require(rms::<L>(x, take(&mut self.gains, width)))
    }

    #[inline(always)]
    fn residual<L: Lanes>(&mut self, h: &mut [f32], x: &mut [f32]) -> Result<(), Error> {
        self.scale::<L>(x, W)?;
        for (a, b) in h.iter_mut().zip(x) {
            *a += *b;
        }
        Ok(())
    }

    /// The queries, then the keys before the values, of rows that start with the position `start`.
    #[inline(always)]
    fn heads<L: Lanes>(
        &mut self,
        h: &[f32],
        query: &mut [f32],
        kv: &mut [f32],
        shared: &mut [f32],
        (positions, start): (&Positions, usize),
    ) -> Result<(), Error> {
        let width = query.len() / self.rows;
        let d = width / H;
        let (key, value) = kv.split_at_mut(h.len());
        let (x, room) = shared.split_at_mut(h.len());
        x.copy_from_slice(h);
        self.scale::<L>(x, W)?;
        self.columns::<L>(x, &mut [query, key, value], room);
        self.scale::<L>(query, d)?;
        self.scale::<L>(key, d)?;
        require(rms::<L>(value, &[1.; W][..d]))?;
        positions.turn(query, width, d, start);
        positions.turn(key, W, d, start);
        Ok(())
    }

    /// The rest of a layer, from the attention of `width` values per row at the start of `first`.
    #[inline(always)]
    fn finish<L: Lanes>(
        &mut self,
        scaled: &[f32],
        ple_norm: &[f32],
        h: &mut [f32],
        (first, width): (&mut [f32], usize),
        shared: &mut [f32],
    ) -> Result<(), Error> {
        let (m, n) = (self.rows, h.len());
        let (x, room) = shared.split_at_mut(n);
        self.project::<L>(&first[..m * width], x, room);
        self.residual::<L>(h, x)?;

        x.copy_from_slice(h);
        self.scale::<L>(x, W)?;
        let (up, tail) = room.split_at_mut(m * F);
        self.columns::<L>(x, &mut [first, up], tail);
        gate::<L>(first, up)?;
        self.project::<L>(first, x, room);
        self.residual::<L>(h, x)?;

        let input = &mut first[..n];
        let (change, tail) = room.split_at_mut(n);
        self.project::<L>(scaled, input, tail);
        let factor = (1. / (W as f64).sqrt()) as f32;
        for x in &mut *input {
            *x *= factor;
        }
        require(rms::<L>(input, ple_norm))?;
        self.project::<L>(h, change, tail);
        gate::<L>(change, input)?;
        self.project::<L>(change, x, tail);
        self.residual::<L>(h, x)?;
        let scalar = take(&mut self.gains, 1)[0];
        for x in h {
            *x *= scalar;
        }
        Ok(())
    }

    /// The output rows, as many columns as `states` has room for.
    #[inline(always)]
    fn output<L: Lanes>(
        &mut self,
        h: &mut [f32],
        states: &mut [f32],
        room: &mut [f32],
    ) -> Result<(), Error> {
        self.scale::<L>(h, W)?;
        // The last 256 output columns have no path to the first 512 means.
        self.project::<L>(h, states, room);
        debug_assert_eq!(self.weights.len(), (OUT - states.len() / self.rows) * W);
        debug_assert!(self.gains.is_empty());
        Ok(())
    }
}

/// Adds the output rows. In f32 the sum of a long text would round away more than the layers do.
fn add_rows(sum: &mut [f64], states: &[f32]) {
    for row in states.chunks_exact(sum.len()) {
        for (s, &v) in sum.iter_mut().zip(row) {
            *s += f64::from(v);
        }
    }
}

fn rounded(sum: &[f64]) -> Result<Vec<f32>, Error> {
    let sum: Vec<f32> = sum.iter().map(|&s| s as f32).collect();
    require(finite(&sum))?;
    Ok(sum)
}

fn heads_of(layer: usize) -> Heads {
    let local = layer % 6 != 5;
    Heads {
        dim: if local { 256 } else { 512 },
        queries: H,
        local,
    }
}

// Keep the two roles in one dispatch. On x86 the smaller pass alone can inline the
// fallback into the thread closure, hiding its boundary from the FMA check.
enum Encode<'w, 'p> {
    Blocks {
        team: &'p team::Team<'w>,
        stop: &'p mut dyn FnMut() -> bool,
    },
    Sum {
        tower: &'w Tower,
        scaled: &'p [f32],
        work: &'p mut Workspace,
        stop: &'p mut dyn FnMut() -> bool,
        sum: &'p mut [f64],
    },
}

#[inline(always)]
fn gate<L: Lanes>(x: &mut [f32], up: &[f32]) -> Result<(), Error> {
    require(finite(x))?;
    gated::<L>(x, up);
    Ok(())
}

impl Pass for Encode<'_, '_> {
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
            target_vendor = "apple",
            target_endian = "little"
        ))]
        tests::probes::participant(hardware);
        let (tower, scaled, work, stop, sum) = match self {
            Self::Blocks { team, stop } => return team.take_part::<L>(hardware, stop),
            Self::Sum {
                tower,
                scaled,
                work,
                stop,
                sum,
            } => (tower, scaled, work, stop, sum),
        };
        let m = scaled.len() / W;
        let n = m * W;
        let need = slots(m, m, L::MATRIX);
        let h = space(&mut work.hidden, n);
        h.copy_from_slice(scaled);
        let first = space(&mut work.first, m * F);
        let shared = space(&mut work.shared, (2 * n + need.attention).max(need.steps));
        let mut longer = None;
        let positions = tower.positions_for(m, &mut longer);
        let (ple_norm, gains) = tower.gains.split_at(W);
        // With the matrix unit every product reads the BF16 words, also once the unit is taken.
        let panel = if L::MATRIX { 0 } else { F * GROUP };
        let mut at = Cursor {
            rows: m,
            weights: tower.matrices(),
            gains,
            panel: (space(&mut work.panel, panel), hardware),
        };
        for layer in 0..LAYERS {
            if stop() {
                return Err(Error::Stopped);
            }
            let heads = heads_of(layer);
            let width = H * heads.dim;
            let query = &mut first[..m * width];
            let (kv, rest) = shared.split_at_mut(2 * n);
            at.heads::<L>(h, query, kv, rest, (positions, 0))?;
            let store = Store {
                parts: &[kv],
                rows: m,
                first: 0,
            };
            heads.apply::<L>(query, (0, m), &store, rest)?;
            at.finish::<L>(scaled, ple_norm, h, (first, width), shared)?;
        }
        let states = &mut first[..m * sum.len()];
        at.output::<L>(h, states, shared)?;
        add_rows(sum, states);
        Ok(())
    }
}
