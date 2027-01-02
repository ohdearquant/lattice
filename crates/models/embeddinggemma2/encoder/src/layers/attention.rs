//! Bidirectional grouped attention. Only whole key panels are read, only valid scores are weighed.
use super::{Error, PANEL, Slots, TILE, W, finite, require, slots};
use lattice_encoder::kernels::{Rows, product, weigh};
use lattice_encoder::lanes::Lanes;
use std::ops::Range;

/// A multiple of [`PANEL`], so that the keys of a tile start with a whole panel.
pub(super) const WINDOW: usize = 512;

#[derive(Clone, Copy)]
pub(super) struct Heads {
    pub(super) dim: usize,
    pub(super) queries: usize,
    pub(super) local: bool,
}

/// The K and V rows that a block of queries needs. Each part holds `rows` rows, the last one of a
/// text perhaps fewer: all of their K, then all of their V.
pub(super) struct Store<'a> {
    pub(super) parts: &'a [&'a [f32]],
    pub(super) rows: usize,
    /// The first row of the first part.
    pub(super) first: usize,
}

impl<'a> Store<'a> {
    /// The K and the V of every part, from the first of its rows within `span` on, and those rows
    /// counted from the start of `span`.
    fn within(
        &self,
        span: Range<usize>,
    ) -> impl Iterator<Item = (&'a [f32], &'a [f32], Range<usize>)> {
        let (size, first) = (self.rows, self.first);
        self.parts.iter().enumerate().filter_map(move |(i, part)| {
            let begin = first + i * size;
            let (k, v) = part.split_at(part.len() / 2);
            let from = begin.max(span.start);
            let to = (begin + k.len() / W).min(span.end);
            let skip = (from.min(to) - begin.min(to)) * W;
            (from < to).then(|| (&k[skip..], &v[skip..], from - span.start..to - span.start))
        })
    }
}

pub(super) fn keys(local: bool, rows: Range<usize>, count: usize) -> Range<usize> {
    if local {
        rows.start.saturating_sub(WINDOW)..count.min(rows.end + WINDOW)
    } else {
        0..count
    }
}

// K and V have stride kv_width. Store K once per group, and V once per distinct span.
// For the usual query the span is the whole sequence.
#[inline(always)]
fn pack_k<L: Lanes>(store: &Store<'_>, at: usize, span: Range<usize>, dim: usize, dst: &mut [f32]) {
    let count = span.len();
    for (k, _, rows) in store.within(span) {
        if L::MATRIX {
            let k = Rows {
                data: &k[at..],
                stride: W,
            };
            debug_assert!(rows.start.is_multiple_of(PANEL));
            L::turn(k, rows.len(), dim, &mut dst[rows.start * dim..]);
            continue;
        }
        for (row, t) in k.chunks_exact(W).zip(rows) {
            let panel = &mut dst[t / PANEL * PANEL * dim..][..dim * PANEL];
            for (block, x) in panel.chunks_exact_mut(PANEL).zip(&row[at..]) {
                block[t % PANEL] = *x;
            }
        }
    }
    if !L::MATRIX {
        let (whole, last) = (count / PANEL, count % PANEL);
        for block in dst[whole * PANEL * dim..].chunks_exact_mut(PANEL) {
            block[last..].fill(0.);
        }
    }
}

fn pack_v(store: &Store<'_>, at: usize, span: Range<usize>, dst: &mut [f32]) {
    let count = span.len();
    for (_, v, rows) in store.within(span) {
        for (p, panel) in dst.chunks_exact_mut(count * PANEL).enumerate() {
            let blocks = panel[rows.start * PANEL..].chunks_exact_mut(PANEL);
            for (block, row) in blocks.zip(v.chunks_exact(W)).take(rows.len()) {
                block.copy_from_slice(&row[at + p * PANEL..][..PANEL]);
            }
        }
    }
}

#[inline(always)]
fn weights<L: Lanes>(
    scores: &mut [f32],
    row_stride: usize,
    start: usize,
    count: usize,
    span: Range<usize>,
    local: bool,
) -> Result<(), Error> {
    for (t, row) in scores.chunks_exact_mut(row_stride).enumerate() {
        let i = start + t;
        let active = keys(local, i..i + 1, count);
        let a = active.start - span.start;
        let b = active.end - span.start;
        let valid = &mut row[a..b];
        require(finite(valid))?;
        // EmbeddingGemma2Attention supplies scaling=1.0 explicitly for both head widths.
        let sum = weigh::<L>(valid, 1.);
        require(sum.is_finite() && sum > 0.)?;
        let scale = sum.recip();
        for x in valid {
            *x *= scale;
        }
        row[..a].fill(0.);
        row[b..].fill(0.);
    }
    Ok(())
}

impl Heads {
    // q receives the result one tile at a time once its own scores have consumed it. Its rows
    // start with row `first` of `count`.
    #[inline(always)]
    pub(super) fn apply<L: Lanes>(
        &self,
        q: &mut [f32],
        (first, count): (usize, usize),
        store: &Store<'_>,
        shared: &mut [f32],
    ) -> Result<(), Error> {
        let Self {
            dim,
            queries,
            local,
        } = *self;
        let width = dim * queries;
        let rows = q.len() / width;
        let all = keys(local, first..first + rows, count);
        let copies = queries / (W / dim);
        let Slots { packs, scores, .. } = slots(rows, all.len(), L::MATRIX);
        let (pack, rest) = shared.split_at_mut(packs);
        let (scores, room) = rest.split_at_mut(scores);
        let (pk, pv) = pack.split_at_mut(all.len().next_multiple_of(PANEL) * dim);
        for group in 0..W / dim {
            let at = group * dim;
            pack_k::<L>(store, at, all.clone(), dim, pk);
            let mut prior = 0..0;
            for (t, tile) in q.chunks_mut(TILE * width).enumerate() {
                let start = first + t * TILE;
                let rows = tile.len() / width;
                let span = keys(local, start..start + rows, count);
                // The window radius is a multiple of PANEL, and so is `start` once it is larger.
                let stride = span.len().next_multiple_of(PANEL);
                let k = &pk[(span.start - all.start) * dim..][..stride * dim];
                let values = &mut pv[..span.len() * dim];
                if span != prior {
                    pack_v(store, at, span.clone(), values);
                    prior = span.clone();
                }
                let s = &mut scores[..rows * stride];
                for head in group * copies..(group + 1) * copies {
                    let query = &mut tile[head * dim..];
                    product::<L>(
                        Rows {
                            data: query,
                            stride: width,
                        },
                        k,
                        dim,
                        None,
                        s,
                        stride,
                        room,
                    );
                    weights::<L>(s, stride, start, count, span.clone(), local)?;
                    product::<L>(
                        Rows { data: s, stride },
                        values,
                        span.len(),
                        None,
                        query,
                        width,
                        room,
                    );
                }
            }
        }
        Ok(())
    }
}
