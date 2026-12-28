//! Sequence-level backward passes for pre-training.
//!
//! [`linear_backward_seq`] takes every row of a sequence through a linear layer at
//! once. [`chunked_cross_entropy`] computes the tied-head loss and its gradients one
//! tile of rows and vocabulary at a time, so no rows-by-vocabulary buffer is ever
//! held. Both return raw sums over their rows; the caller divides once per update.
//!
//! Every gradient sum runs in a fixed order that does not depend on the tile shape:
//! an input gradient sums over the output axis in index order, a weight gradient
//! sums over rows in index order.

use std::fmt;

/// The largest logits and gradient tile, the two buffers counted together, in bytes:
/// two buffers of 1,024 rows by 256 columns of `f32`.
pub const TILE_BYTE_CAP: usize = 2 * 1024 * 256 * 4;

/// Why a sequence backward pass was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SeqError {
    /// A buffer has the wrong length.
    Length {
        /// The buffer.
        what: &'static str,
        /// The length its shape requires.
        expected: usize,
        /// The length given.
        found: usize,
    },
    /// A size overflows `usize`.
    Overflow,
    /// A tile has no rows or no columns.
    EmptyTile,
    /// A tile's two buffers exceed [`TILE_BYTE_CAP`].
    TileTooLarge {
        /// The bytes the tile asks for.
        bytes: usize,
        /// The cap.
        cap: usize,
    },
    /// A scored row names a token outside the vocabulary.
    Target {
        /// The row.
        row: usize,
        /// The token.
        id: u32,
        /// The vocabulary size.
        vocab: usize,
    },
    /// An input or a result is not finite.
    NonFinite(&'static str),
    /// A shape is inconsistent.
    Shape(&'static str),
}

impl fmt::Display for SeqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Length {
                what,
                expected,
                found,
            } => write!(f, "{what} has {found} values, expected {expected}"),
            Self::Overflow => f.write_str("a size overflows"),
            Self::EmptyTile => f.write_str("a tile has no rows or no columns"),
            Self::TileTooLarge { bytes, cap } => {
                write!(f, "a tile of {bytes} bytes exceeds the cap of {cap}")
            }
            Self::Target { row, id, vocab } => {
                write!(f, "row {row} targets {id}, outside a vocabulary of {vocab}")
            }
            Self::NonFinite(what) => write!(f, "{what} is not finite"),
            Self::Shape(what) => f.write_str(what),
        }
    }
}

impl std::error::Error for SeqError {}

pub(crate) fn product(a: usize, b: usize) -> Result<usize, SeqError> {
    a.checked_mul(b).ok_or(SeqError::Overflow)
}

pub(crate) fn check_len(what: &'static str, found: usize, expected: usize) -> Result<(), SeqError> {
    if found == expected {
        Ok(())
    } else {
        Err(SeqError::Length {
            what,
            expected,
            found,
        })
    }
}

/// The gradients of a linear layer over a sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearGrads {
    /// The input gradient `G W`, `[rows, d_in]`.
    pub d_x: Vec<f32>,
    /// The weight gradient `Gᵀ X`, `[d_out, d_in]`, summed over the rows.
    pub d_w: Vec<f32>,
}

/// The backward pass of `Y = X Wᵀ` over `rows` rows.
///
/// `x` is `[rows, d_in]`, `w` is `[d_out, d_in]` and `g = dL/dY` is `[rows, d_out]`,
/// all row-major. Each input gradient sums over the outputs in index order and each
/// weight gradient over the rows in index order.
pub fn linear_backward_seq(
    x: &[f32],
    w: &[f32],
    g: &[f32],
    rows: usize,
    d_in: usize,
    d_out: usize,
) -> Result<LinearGrads, SeqError> {
    check_len("x", x.len(), product(rows, d_in)?)?;
    check_len("w", w.len(), product(d_out, d_in)?)?;
    check_len("g", g.len(), product(rows, d_out)?)?;
    let mut d_x = vec![0.0f32; x.len()];
    let mut d_w = vec![0.0f32; w.len()];
    for r in 0..rows {
        let x_row = &x[r * d_in..(r + 1) * d_in];
        let g_row = &g[r * d_out..(r + 1) * d_out];
        let dx_row = &mut d_x[r * d_in..(r + 1) * d_in];
        for (o, &go) in g_row.iter().enumerate() {
            let w_row = &w[o * d_in..(o + 1) * d_in];
            let dw_row = &mut d_w[o * d_in..(o + 1) * d_in];
            for j in 0..d_in {
                dx_row[j] += go * w_row[j];
                dw_row[j] += go * x_row[j];
            }
        }
    }
    Ok(LinearGrads { d_x, d_w })
}

/// The shape of one logits tile: scored rows by vocabulary columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    /// Scored rows per tile.
    pub rows: usize,
    /// Vocabulary columns per tile.
    pub cols: usize,
}

impl Tile {
    /// The bytes of this tile's logits and gradient buffers together.
    pub fn live_bytes(self) -> Result<usize, SeqError> {
        product(
            product(self.rows, self.cols)?,
            2 * std::mem::size_of::<f32>(),
        )
    }
}

/// The loss and gradients of the tied head over the scored rows.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossEntropyGrads {
    /// The negative log-likelihood summed over the scored rows.
    pub nll_sum: f32,
    /// The scored rows.
    pub valid: u64,
    /// The hidden-state gradient `[rows, dim]`, zero on rows outside the mask.
    pub d_h: Vec<f32>,
    /// The head gradient `[vocab, dim]`, summed over the scored rows.
    pub d_w: Vec<f32>,
    /// The bytes of the tile buffers this call allocated.
    pub live_bytes: usize,
}

/// The tied-head cross entropy and its gradients, one tile at a time.
///
/// `h` is `[rows, dim]`, `w` is `[vocab, dim]`, and the logits are `h wᵀ`. Rows
/// where `mask` is false take no work and get a zero gradient. The first pass keeps
/// each row's maximum logit and the log of its shifted exponential sum across the
/// vocabulary tiles, apart, so a normalization term far smaller than the maximum is
/// not rounded away; the second replays every tile for `softmax - one_hot` and folds
/// it into `d_h` and `d_w`. The tile's two buffers
/// are checked against [`TILE_BYTE_CAP`] before anything is allocated. Finite inputs
/// can still sum to a gradient past the f32 range; that is refused like a non-finite
/// loss, so a returned gradient is always finite.
pub fn chunked_cross_entropy(
    h: &[f32],
    w: &[f32],
    targets: &[u32],
    mask: &[bool],
    rows: usize,
    dim: usize,
    vocab: usize,
    tile: Tile,
) -> Result<CrossEntropyGrads, SeqError> {
    let scored = scored_rows(h, w, targets, mask, rows, dim, vocab, tile)?;
    let mut d_h = vec![0.0f32; h.len()];
    let mut d_w = vec![0.0f32; w.len()];
    if scored.is_empty() {
        return Ok(CrossEntropyGrads {
            nll_sum: 0.0,
            valid: 0,
            d_h,
            d_w,
            live_bytes: 0,
        });
    }
    let tile_rows = tile.rows.min(scored.len());
    let tile_cols = tile.cols.min(vocab);
    let mut logits = vec![0.0f32; tile_rows * tile_cols];
    let mut grads = vec![0.0f32; tile_rows * tile_cols];
    let live_bytes = (logits.len() + grads.len()) * std::mem::size_of::<f32>();

    let mut nll_sum = 0.0f32;
    for block in scored.chunks(tile_rows) {
        let (max, log_sum) = first_pass(
            h,
            w,
            targets,
            block,
            dim,
            vocab,
            tile_cols,
            &mut logits,
            |_, loss| nll_sum += loss,
        )?;

        let mut start = 0;
        while start < vocab {
            let width = tile_cols.min(vocab - start);
            fill_logits(h, w, block, start, width, dim, &mut logits);
            for (i, &r) in block.iter().enumerate() {
                let t = targets[r] as usize;
                for c in 0..width {
                    let p = ((logits[i * width + c] - max[i]) - log_sum[i]).exp();
                    grads[i * width + c] = if start + c == t { p - 1.0 } else { p };
                }
            }
            for (i, &r) in block.iter().enumerate() {
                let h_row = &h[r * dim..(r + 1) * dim];
                let dh_row = &mut d_h[r * dim..(r + 1) * dim];
                for c in 0..width {
                    let dl = grads[i * width + c];
                    let v = start + c;
                    let w_row = &w[v * dim..(v + 1) * dim];
                    let dw_row = &mut d_w[v * dim..(v + 1) * dim];
                    for k in 0..dim {
                        dh_row[k] += dl * w_row[k];
                        dw_row[k] += dl * h_row[k];
                    }
                }
            }
            start += width;
        }
    }
    if !nll_sum.is_finite() {
        return Err(SeqError::NonFinite("the summed loss"));
    }
    if !d_h.iter().all(|value| value.is_finite()) {
        return Err(SeqError::NonFinite("a hidden-state gradient"));
    }
    if !d_w.iter().all(|value| value.is_finite()) {
        return Err(SeqError::NonFinite("a head gradient"));
    }
    Ok(CrossEntropyGrads {
        nll_sum,
        valid: scored.len() as u64,
        d_h,
        d_w,
        live_bytes,
    })
}

/// Return each scored row index and its negative log likelihood in ascending row order.
/// Inputs and tile limits are those of [`chunked_cross_entropy`]. Only the first pass
/// runs, with no gradient buffers, tile replay or reduction across rows.
pub fn chunked_row_nll(
    h: &[f32],
    w: &[f32],
    targets: &[u32],
    mask: &[bool],
    rows: usize,
    dim: usize,
    vocab: usize,
    tile: Tile,
) -> Result<Vec<(usize, f32)>, SeqError> {
    let scored = scored_rows(h, w, targets, mask, rows, dim, vocab, tile)?;
    let mut losses = Vec::with_capacity(scored.len());
    let tile_cols = tile.cols.min(vocab);
    let mut logits = vec![0.0; tile.rows.min(scored.len()) * tile_cols];
    for block in scored.chunks(tile.rows) {
        first_pass(
            h,
            w,
            targets,
            block,
            dim,
            vocab,
            tile_cols,
            &mut logits,
            |row, loss| losses.push((row, loss)),
        )?;
    }
    if losses.iter().any(|(_, loss)| !loss.is_finite()) {
        return Err(SeqError::NonFinite("a row loss"));
    }
    Ok(losses)
}

fn scored_rows(
    h: &[f32],
    w: &[f32],
    targets: &[u32],
    mask: &[bool],
    rows: usize,
    dim: usize,
    vocab: usize,
    tile: Tile,
) -> Result<Vec<usize>, SeqError> {
    check_len("h", h.len(), product(rows, dim)?)?;
    check_len("w", w.len(), product(vocab, dim)?)?;
    check_len("targets", targets.len(), rows)?;
    check_len("mask", mask.len(), rows)?;
    if tile.rows == 0 || tile.cols == 0 {
        return Err(SeqError::EmptyTile);
    }
    let requested = tile.live_bytes()?;
    if requested > TILE_BYTE_CAP {
        return Err(SeqError::TileTooLarge {
            bytes: requested,
            cap: TILE_BYTE_CAP,
        });
    }
    let scored: Vec<usize> = (0..rows).filter(|&r| mask[r]).collect();
    for &r in &scored {
        if targets[r] as usize >= vocab {
            return Err(SeqError::Target {
                row: r,
                id: targets[r],
                vocab,
            });
        }
    }
    if !h.iter().all(|value| value.is_finite()) {
        return Err(SeqError::NonFinite("a hidden state"));
    }
    if !w.iter().all(|value| value.is_finite()) {
        return Err(SeqError::NonFinite("a head weight"));
    }
    Ok(scored)
}

fn first_pass(
    h: &[f32],
    w: &[f32],
    targets: &[u32],
    block: &[usize],
    dim: usize,
    vocab: usize,
    tile_cols: usize,
    logits: &mut [f32],
    mut record: impl FnMut(usize, f32),
) -> Result<(Vec<f32>, Vec<f32>), SeqError> {
    let mut max = vec![f32::NEG_INFINITY; block.len()];
    let mut sum = vec![0.0f32; block.len()];
    let mut target_logit = vec![0.0f32; block.len()];
    let mut start = 0;
    while start < vocab {
        let width = tile_cols.min(vocab - start);
        fill_logits(h, w, block, start, width, dim, logits);
        for (i, &r) in block.iter().enumerate() {
            let row = &logits[i * width..(i + 1) * width];
            let tile_max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if tile_max > max[i] {
                sum[i] *= (max[i] - tile_max).exp();
                max[i] = tile_max;
            }
            for &l in row {
                sum[i] += (l - max[i]).exp();
            }
            let t = targets[r] as usize;
            if (start..start + width).contains(&t) {
                target_logit[i] = row[t - start];
            }
        }
        start += width;
    }
    for i in 0..block.len() {
        let value = sum[i].ln();
        if !max[i].is_finite() || !value.is_finite() {
            return Err(SeqError::NonFinite("a log-sum-exp"));
        }
        record(block[i], (max[i] - target_logit[i]) + value);
        sum[i] = value;
    }
    Ok((max, sum))
}

fn fill_logits(
    h: &[f32],
    w: &[f32],
    block: &[usize],
    start: usize,
    width: usize,
    dim: usize,
    out: &mut [f32],
) {
    for (i, &r) in block.iter().enumerate() {
        let h_row = &h[r * dim..(r + 1) * dim];
        for c in 0..width {
            let v = start + c;
            let w_row = &w[v * dim..(v + 1) * dim];
            let mut acc = 0.0f32;
            for k in 0..dim {
                acc += h_row[k] * w_row[k];
            }
            out[i * width + c] = acc;
        }
    }
}

#[cfg(test)]
mod tests;
