//! The layers for one long text, with the operands of every product as two 16-bit numbers.
//!
//! The matrix units multiply 16-bit numbers several times as fast as 32-bit ones. What a product
//! returns, every sum and the residual rows stay in 32 bits. The vectors lie within the limit that
//! holds between two backends and do not have the bits of the CPU.

use super::*;
use crate::shaders::TEXT_SPLIT;
use lattice_metal_runtime::simd_pipeline;
use std::ops::RangeInclusive;

/// The lengths of a text that gain from this. The weights of a head are made for at most the last
/// length.
pub(super) const ROWS: RangeInclusive<usize> = 256..=NEAR as usize;

/// Rows of a tile of the products with a matrix, of whole heads, of the scores and of the sums. Each
/// is the fastest of those measured.
const PROJECT_ROWS: u32 = 64;
const HEAD_ROWS: u32 = 32;
const SCORE_ROWS: u32 = 32;
const MIX_ROWS: u32 = 16;

pub(super) struct Split {
    rows: ComputePipelineState,
    heads: ComputePipelineState,
    project: Product,
    project_heads: Product,
    scores: Product,
    weigh: ComputePipelineState,
    mix: Product,
    gate: Product,
    residual: ComputePipelineState,
    combine: ComputePipelineState,
    scales: Vec<Scales>,
}

/// The factors of the queries and of the keys of a layer, and what takes both out of a score.
type Scales = [f32; 3];

/// The width of a head of `layer`.
fn width(layer: u32) -> u32 {
    if layer % 6 == 5 { 512 } else { 256 }
}

/// The scales of every layer, if all gains allow one.
fn scales(gains: &[f32]) -> Option<Vec<Scales>> {
    let mut at = 2 * W as usize;
    let layer = |layer| {
        let d = width(layer) as usize;
        let (queries, keys) = gains.get(at..at + 2 * d)?.split_at(d);
        at += 2 * d + 5 * W as usize + 1;
        let (q, k) = (scale(queries)?, scale(keys)?);
        Some([q, k, 1.0 / (q * k)])
    };
    (0..LAYERS).map(layer).collect()
}

/// The power of two that brings the largest of `gains` to between 128 and 256, or 2^60 if that is
/// less. A normalized head is at most 23 before its gains, so the result fits a half.
fn scale(gains: &[f32]) -> Option<f32> {
    let peak = gains.iter().fold(0.0f32, |peak, v| peak.max(v.abs()));
    let exponent = peak.to_bits() >> 23;
    (exponent <= 194).then(|| f32::from_bits((261 - exponent).min(187) << 23))
}

/// True if more than half of the rows equal the row before. Their errors are nearly equal too and add
/// up in the mean.
pub(super) fn mostly_repeats(rows: &[f32]) -> bool {
    let width = W as usize;
    let after = rows[width..].chunks_exact(width);
    let equal = rows.chunks_exact(width).zip(after).filter(|(a, b)| a == b);
    2 * equal.count() > rows.len() / width
}

impl Split {
    /// An error also if the gains of the model are out of range.
    pub(super) fn new(device: &Device, gains: &[f32]) -> Result<Self> {
        let scales = scales(gains).ok_or_else(|| runtime("a gain is out of range"))?;
        let source = format!(
            "#define EG2_PROJECT_ROWS {PROJECT_ROWS}\n#define EG2_HEAD_ROWS {HEAD_ROWS}\n\
             #define EG2_SCORE_ROWS {SCORE_ROWS}\n#define EG2_MIX_ROWS {MIX_ROWS}\n{TEXT_SPLIT}"
        );
        let library = metal_runtime::compile_library(device, &source, runtime)?;
        let simd = |name, threads| simd_pipeline(device, &library, name, threads, runtime);
        let product = |name, columns, rows, threads| -> Result<Product> {
            Ok(Product {
                pipeline: simd(name, threads)?,
                columns,
                rows,
                threads,
            })
        };
        Ok(Self {
            rows: simd("split_rows", SIMD_LANES)?,
            heads: simd("split_heads", SIMD_LANES)?,
            project: product("split_project", 32, PROJECT_ROWS, SIMD_LANES)?,
            project_heads: product("split_project_heads", 256, HEAD_ROWS, 8 * SIMD_LANES)?,
            scores: product("split_scores", 64, SCORE_ROWS, SIMD_LANES)?,
            weigh: simd("split_weigh", WIDE)?,
            mix: product("split_mix", 64, MIX_ROWS, SIMD_LANES)?,
            gate: product("split_gate", 32, PROJECT_ROWS, SIMD_LANES)?,
            residual: simd("split_residual", SIMD_LANES)?,
            combine: simd("split_combine", SIMD_LANES)?,
            scales,
        })
    }
}

impl TextState {
    /// [`TextState::encode`] for one text with the kernels of `k`.
    ///
    /// The keys and values of all rows lie in front in `packed`, and their queries after them, where
    /// the sums of the values replace them. `x` holds the input of the next product, or the scores of
    /// a block.
    pub(super) fn encode_split(
        &self,
        k: &Split,
        enc: &ComputeCommandEncoderRef,
        scratch: &Scratch,
        m: u32,
        columns: u32,
        layers: Range<u32>,
        at: &mut Position,
    ) -> Result<()> {
        let Scratch {
            input,
            hidden,
            x,
            packed,
            ..
        } = scratch;
        let (matrices, gains) = (&self.matrices, &self.gains);
        let bytes = |values: u32| u64::from(values) * size_of::<f32>() as u64;
        let start = |pipeline: &ComputePipelineState, buffers: &[(&Buffer, u32)]| {
            enc.set_compute_pipeline_state(pipeline);
            for (i, &(buffer, first)) in buffers.iter().enumerate() {
                enc.set_buffer(i as u64, Some(buffer), bytes(first));
            }
        };
        let dispatch = |columns: u32, rows: u32, depth: u64, threads: u64| {
            enc.dispatch_thread_groups(
                MTLSize::new(columns.into(), rows.into(), depth),
                MTLSize::new(threads, 1, 1),
            );
        };
        let next = &mut at.matrix;
        let mut matrix = |inner: u32, columns: u32| {
            let first = *next;
            *next += inner * columns;
            [first, inner, columns]
        };
        // The rows of `source`, `pitch` apart, times a matrix. From column `own` on those of `other` go
        // in instead.
        let project = |source: (&Buffer, u32),
                       (other, own): (&Buffer, u32),
                       pitch: u32,
                       [first, inner, n]: [u32; 3],
                       out: (&Buffer, u32),
                       restore: f32| {
            let p = &k.project;
            start(&p.pipeline, &[(matrices, 0), source, out]);
            scalar(enc, 3, &[first, inner, n, m]);
            bind(enc, 4, other);
            scalar(enc, 5, &[own, pitch]);
            scalar(enc, 6, &restore);
            dispatch(n / p.columns, m.div_ceil(p.rows), 1, p.threads);
        };
        let residual = |gain: u32, kind: u32| {
            start(&k.residual, &[(x, 0), (hidden, 0), (gains, 0)]);
            scalar(enc, 3, &[gain, kind]);
            dispatch(m, 1, 1, SIMD_LANES);
        };
        if layers.start == 0 {
            start(&k.rows, &[(input, 0), (gains, W), (hidden, 0), (x, 0)]);
            dispatch(m, 1, 1, SIMD_LANES);
        }
        let end = layers.end;
        for layer in layers {
            let d = width(layer);
            let heads = 4 * d;
            let after_heads = at.gain + W + 2 * d;
            let [queries, ..] = matrix(W, heads);
            let [shared, ..] = matrix(W, 2 * W);
            let out = matrix(heads, W);
            let [q_scale, k_scale, undo] = k.scales[layer as usize];
            let angles = if d == W { scratch.rows as u32 * 256 } else { 0 };
            // The rows of `x` times `n` heads of the matrix, of which the first is `head`.
            let prepare = |first: u32, head: u32, n: u32, to: u32| {
                let own = [
                    d,
                    at.gain + W,
                    angles,
                    head,
                    q_scale.to_bits(),
                    k_scale.to_bits(),
                ];
                if d == W {
                    let weights = [first, W, n * d];
                    project((x, 0), (x, n * d), W, weights, (packed, to), 4.0);
                    start(&k.heads, &[(packed, to), (gains, 0), (&scratch.angles, 0)]);
                    scalar(enc, 3, &own);
                    scalar(enc, 4, &n);
                    dispatch(m * n, 1, 1, SIMD_LANES);
                    return;
                }
                let p = &k.project_heads;
                start(&p.pipeline, &[(matrices, 0), (x, 0), (packed, to)]);
                scalar(enc, 3, &own);
                bind(enc, 4, gains);
                bind(enc, 5, &scratch.angles);
                scalar(enc, 6, &[first, m, n, 0]);
                dispatch(n, m.div_ceil(p.rows), 1, p.threads);
            };
            prepare(shared, 4, 2 * W / d, 0);
            let base = m * 2 * W;
            prepare(queries, 0, 4, base);
            for from in (0..m).step_by(BLOCK as usize) {
                let live = BLOCK.min(m - from);
                let (begin, end) = if d == W {
                    (0, m)
                } else {
                    (from.saturating_sub(WINDOW), m.min(from + live + WINDOW))
                };
                let keys = end - begin;
                let block = [
                    d,
                    live,
                    from,
                    begin,
                    keys,
                    base + from * heads,
                    heads,
                    undo.to_bits(),
                ];
                let product = |p: &Product, columns: u32| {
                    start(&p.pipeline, &[(packed, 0)]);
                    scalar(enc, 1, &block);
                    bind(enc, 2, x);
                    let rows = live.div_ceil(p.rows);
                    dispatch(columns.div_ceil(p.columns), rows, 4, p.threads);
                };
                product(&k.scores, keys);
                start(&k.weigh, &[(x, 0)]);
                scalar(enc, 1, &block);
                dispatch(4 * live, 1, 1, WIDE);
                product(&k.mix, d);
            }
            let sums = (packed, base);
            project(sums, (packed, W), heads, out, (x, 0), 1.0 / 256.0);
            residual(after_heads, 0);

            let [open, ..] = matrix(W, 2 * F);
            let down = matrix(F, W);
            let p = &k.gate;
            start(&p.pipeline, &[(matrices, 0), (x, 0), (packed, 0)]);
            scalar(enc, 3, &[open, m]);
            dispatch(F / p.columns, m.div_ceil(p.rows), 1, p.threads);
            project((packed, 0), (packed, W), F, down, (x, 0), 4.0);
            residual(after_heads + 2 * W, 1);

            let both = matrix(W, 2 * W);
            project((input, 0), (x, W), W, both, (packed, 0), 4.0);
            start(&k.combine, &[(packed, 0), (gains, 0)]);
            dispatch(m, 1, 1, SIMD_LANES);
            let back = matrix(W, W);
            project((packed, 0), (packed, W), 2 * W, back, (x, 0), 4.0);
            residual(after_heads + 3 * W, 2);
            at.gain = after_heads + 4 * W + 1;
        }
        if end == LAYERS {
            let last = matrix(W, columns);
            project((x, 0), (x, columns), W, last, (packed, 0), 4.0);
        }
        Ok(())
    }
}
