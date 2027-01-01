//! Bidirectional grouped attention. Only whole key panels are read, only valid scores are weighed.
use super::{Error, PANEL, TILE, W, finite, require};
use lattice_encoder::kernels::{Rows, product, weigh};
use lattice_encoder::lanes::Lanes;
use std::ops::Range;

const WINDOW: usize = 512;

#[derive(Clone, Copy)]
pub(super) struct Heads {
    pub(super) dim: usize,
    pub(super) queries: usize,
    pub(super) local: bool,
}

fn keys(local: bool, rows: Range<usize>, count: usize) -> Range<usize> {
    if local {
        rows.start.saturating_sub(WINDOW)..count.min(rows.end + WINDOW)
    } else {
        0..count
    }
}

// K and V have stride kv_width. Store K once per group, and V once per distinct span.
// For the usual query the span is the whole sequence.
#[inline(always)]
fn pack_k<L: Lanes>(k: Rows<'_>, count: usize, dim: usize, dst: &mut [f32]) {
    if L::MATRIX {
        L::turn(k, count, dim, dst);
    } else {
        for (p, tile) in dst.chunks_exact_mut(dim * PANEL).enumerate() {
            let begin = p * PANEL;
            let end = count.min(begin + PANEL);
            for (d, block) in tile.chunks_exact_mut(PANEL).enumerate() {
                for (x, t) in block.iter_mut().zip(begin..end) {
                    *x = k.data[t * k.stride + d];
                }
                block[end - begin..].fill(0.);
            }
        }
    }
}

fn pack_v(v: &[f32], stride: usize, span: Range<usize>, dst: &mut [f32]) {
    for (p, panel) in dst.chunks_exact_mut(span.len() * PANEL).enumerate() {
        for (block, t) in panel.chunks_exact_mut(PANEL).zip(span.clone()) {
            let i = t * stride + p * PANEL;
            block.copy_from_slice(&v[i..i + PANEL]);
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
    // q receives the result one tile at a time once its own scores have consumed it.
    #[inline(always)]
    pub(super) fn apply<L: Lanes>(
        &self,
        q: &mut [f32],
        kv: &mut [f32],
        scores: &mut [f32],
        room: &mut [f32],
    ) -> Result<(), Error> {
        let Self {
            dim,
            queries,
            local,
        } = *self;
        let width = dim * queries;
        let count = q.len() / width;
        let padded = count.next_multiple_of(PANEL);
        let copies = queries / (W / dim);
        let (k, rest) = kv.split_at_mut(count * W);
        let (v, pack) = rest.split_at_mut(count * W);
        let (pk, pv) = pack.split_at_mut(dim * padded);
        for group in 0..W / dim {
            let at = group * dim;
            pack_k::<L>(
                Rows {
                    data: &k[at..],
                    stride: W,
                },
                count,
                dim,
                pk,
            );
            let mut prior = 0..0;
            for (t, tile) in q.chunks_mut(TILE * width).enumerate() {
                let start = t * TILE;
                let rows = tile.len() / width;
                let span = keys(local, start..start + rows, count);
                // Both the window radius and the query tile height are multiples of PANEL.
                let stride = span.len().next_multiple_of(PANEL);
                let k = &pk[span.start * dim..][..stride * dim];
                let values = &mut pv[..span.len() * dim];
                if span != prior {
                    pack_v(&v[at..], W, span.clone(), values);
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
