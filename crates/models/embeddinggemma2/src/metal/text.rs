//! The text layers on the GPU, with the bits of `lattice-encoder-embeddinggemma2` on the CPU.
//!
//! Every kernel adds the values of a sum in the order of the CPU layers. Both processors read the
//! matrices from the same memory.

use super::state::{allocate, as_f32, invalid, runtime, upload, write_f32};
use crate::model::text::TextPass;
use crate::model::{PACKED_FORWARD_MAX_TOKENS, row_sums};
use crate::shaders::{TEXT, TEXT_TENSOR};
use lattice_encoder_embeddinggemma2::TextLayers;
use lattice_inference_core::{InferenceError, warn};
use lattice_metal_runtime::{
    self as metal_runtime, SIMD_LANES, bind, context::Context, half::matrix_units, scalar,
};
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};
use std::ops::Range;
use std::sync::Arc;

#[cfg(test)]
mod tests;

type Result<T> = std::result::Result<T, InferenceError>;

const W: u32 = 512;
const F: u32 = 2048;
/// The width of the output rows.
const OUT: u32 = 768;
const LAYERS: u32 = 24;
/// Threads of a group of `activate`.
const WIDE: u64 = 4 * SIMD_LANES;
/// Columns and rows of one group of the product on the matrix units.
const TILE: [u32; 2] = [16, 8];
/// The same for the two products of attention.
const BLOCK_TILE: [u32; 2] = [32, 16];
/// Most rows of `attend_short`, which gives each key a lane.
const SHORT: u32 = SIMD_LANES as u32;
/// Query rows of a block of attention. Each has 4 heads with a score for at most every row of the
/// text, which together fit in the `W` values per row of the buffer they go to.
const BLOCK: u32 = W / 4;
/// The rows that a layer with heads of 256 sees on each side.
const WINDOW: u32 = 512;
/// Most rows of a pass in two commands.
const NEAR: u32 = 2048;

/// Most rows of a pass. The matrix units take a place in a buffer as a signed 32-bit number.
const MOST_ROWS: usize = i32::MAX as usize / (2 * F as usize);

/// A matrix product in groups of `columns` by `rows` results.
struct Product {
    pipeline: ComputePipelineState,
    columns: u32,
    rows: u32,
    threads: u64,
}

/// The products that the matrix units can do.
struct Products {
    /// Rows with a matrix of the model.
    project: Product,
    /// The query rows of a block with its keys.
    scores: Product,
    /// The weights of a block with its values.
    mix: Product,
}

struct Kernels {
    products: Products,
    first_rows: ComputePipelineState,
    prepare_heads: ComputePipelineState,
    attend_short: ComputePipelineState,
    weigh: ComputePipelineState,
    residual: ComputePipelineState,
    activate: ComputePipelineState,
    combine_ple: ComputePipelineState,
}

impl Products {
    fn new(device: &Device, library: &Library) -> Result<Self> {
        let product = |name: &str| -> Result<Product> {
            Ok(Product {
                pipeline: metal_runtime::make_pipeline(device, library, name, 64, runtime)?,
                columns: 64,
                rows: 4,
                threads: 64,
            })
        };
        Ok(Self {
            project: product("project")?,
            scores: product("scores")?,
            mix: product("mix")?,
        })
    }

    /// On the matrix units of the GPU, which give the same bits in less time.
    fn on_units(device: &Device) -> Result<Self> {
        let ([columns, rows], [block_columns, block_rows]) = (TILE, BLOCK_TILE);
        let source = format!(
            "#define EG2_TILE_COLUMNS {columns}\n#define EG2_TILE_ROWS {rows}\n\
             #define EG2_BLOCK_COLUMNS {block_columns}\n#define EG2_BLOCK_ROWS {block_rows}\n\
             {TEXT_TENSOR}"
        );
        let library = metal_runtime::compile_library(device, &source, runtime)?;
        let product = |name: &str, [columns, rows]: [u32; 2]| -> Result<Product> {
            Ok(Product {
                pipeline: metal_runtime::simd_pipeline(
                    device, &library, name, SIMD_LANES, runtime,
                )?,
                columns,
                rows,
                threads: SIMD_LANES,
            })
        };
        Ok(Self {
            project: product("tensor_project", TILE)?,
            scores: product("tensor_scores", BLOCK_TILE)?,
            mix: product("tensor_mix", BLOCK_TILE)?,
        })
    }
}

impl Kernels {
    fn new(device: &Device, units: bool) -> Result<Self> {
        let library = metal_runtime::compile_library(device, TEXT, runtime)?;
        let simd = |name| metal_runtime::simd_pipeline(device, &library, name, SIMD_LANES, runtime);
        let wide = |name| metal_runtime::make_pipeline(device, &library, name, WIDE, runtime);
        let tensor = units
            .then(|| Products::on_units(device))
            .transpose()
            .unwrap_or_else(|error| {
                warn!("EmbeddingGemma 2 does not use the matrix units of this GPU: {error}");
                None
            });
        let products = match tensor {
            Some(products) => products,
            None => Products::new(device, &library)?,
        };
        Ok(Self {
            products,
            first_rows: simd("first_rows")?,
            prepare_heads: simd("prepare_heads")?,
            attend_short: simd("attend_short")?,
            weigh: simd("weigh")?,
            residual: simd("residual")?,
            activate: wide("activate")?,
            combine_ple: simd("combine_ple")?,
        })
    }
}

/// The buffers of a pass over up to `rows` rows. Every pass writes what it reads.
struct Scratch {
    rows: usize,
    /// [`TextLayers::positions`].
    angles: Buffer,
    input: Buffer,
    /// The residual stream.
    hidden: Buffer,
    /// What the next product reads, or the result of the last one.
    x: Buffer,
    /// The heads of Q, K and V of each row, the two halves of a gated product, or the output rows.
    packed: Buffer,
}

impl Scratch {
    fn new(device: &Device, rows: usize) -> Result<Self> {
        let buffer = |name: &str, width: u32| {
            let count = metal_runtime::elements(name, rows, width as usize, invalid)?;
            allocate(device, count, name)
        };
        Ok(Self {
            rows,
            packed: buffer("eg2.packed", 2 * F)?,
            input: buffer("eg2.input", W)?,
            hidden: buffer("eg2.hidden", W)?,
            x: buffer("eg2.x", W)?,
            angles: upload(device, &TextLayers::positions(rows), "eg2.angles")?,
        })
    }
}

/// The rows to make room for: a power of two or the middle between two, from 32 on. A pass over
/// more than a pack gets what it needs, since its buffers do not stay.
fn capacity(rows: usize) -> usize {
    if rows > PACKED_FORWARD_MAX_TOKENS {
        return rows;
    }
    let rows = rows.max(32);
    let top = rows.next_power_of_two();
    let middle = top / 4 * 3;
    if rows <= middle { middle } else { top }
}

/// The sum of each column of `states`. As on the CPU one that is not finite is an error, whichever
/// columns the caller wants. It is not finite either if a single value is not.
fn finite_sums(states: &[f32], columns: u32) -> Result<Vec<f32>> {
    let sums = row_sums(states, columns as usize);
    if sums.iter().all(|v| v.is_finite()) {
        return Ok(sums);
    }
    Err(runtime("forward pass produced a non-finite value"))
}

/// How far the encoding of a pass has come in the matrices and in the gains.
#[derive(Clone, Copy)]
struct Position {
    matrix: u32,
    gain: u32,
}

/// The text layers of one model, ready to run on the GPU.
pub(super) struct TextState {
    ctx: Context,
    kernels: Kernels,
    /// The matrices of `pass` in place.
    matrices: Buffer,
    gains: Buffer,
    /// Kept from call to call up to the rows of a full pack.
    scratch: Option<Scratch>,
    /// Owns the memory of `matrices`, so it is declared after that buffer and dropped later.
    pass: Arc<TextPass>,
}

impl TextState {
    pub(super) fn new(pass: &Arc<TextPass>) -> Result<Self> {
        Self::with_units(pass, true)
    }

    /// Without `units`, the products do not run on the matrix units of the GPU.
    fn with_units(pass: &Arc<TextPass>, units: bool) -> Result<Self> {
        let layers = pass.layers()?;
        let device =
            Device::system_default().ok_or_else(|| runtime("no Metal device available"))?;
        let kernels = Kernels::new(&device, units && matrix_units(&device, runtime)?)?;
        let values = layers.matrices();
        // SAFETY: the state holds `pass`, which owns these values and never changes or moves them,
        // until after the buffer is gone, and every command has ended when a call returns.
        let matrices = unsafe {
            metal_runtime::wrap_no_copy(
                &device,
                values.as_ptr().cast(),
                size_of_val(values) as u64,
                "eg2.matrices",
            )
        }
        .map_err(runtime)?;
        Ok(Self {
            gains: upload(&device, layers.gains(), "eg2.gains")?,
            ctx: Context::new(&device)?,
            kernels,
            matrices,
            scratch: None,
            pass: Arc::clone(pass),
        })
    }

    pub(super) fn runs(&self, pass: &Arc<TextPass>) -> bool {
        Arc::ptr_eq(&self.pass, pass)
    }

    /// For each text the sum of its output rows in their first `width` columns. `rows` holds the
    /// input rows of the texts back to back, and `lengths` how many each text has.
    pub(super) fn sums(
        &mut self,
        rows: &[f32],
        lengths: &[usize],
        width: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let columns = if width <= W as usize { W } else { OUT };
        self.run(rows, lengths, columns, |mut states| {
            lengths
                .iter()
                .map(|len| {
                    let (own, later) = states.split_at(len * columns as usize);
                    states = later;
                    let mut sums = finite_sums(own, columns)?;
                    sums.truncate(width);
                    Ok(sums)
                })
                .collect()
        })
    }

    /// Every output row of one text.
    pub(super) fn states(&mut self, rows: &[f32]) -> Result<Vec<f32>> {
        self.run(rows, &[rows.len() / W as usize], OUT, |states| {
            finite_sums(states, OUT)?;
            Ok(states.to_vec())
        })
    }

    /// Hands the first `columns` values of every output row to `read`.
    fn run<T>(
        &mut self,
        rows: &[f32],
        lengths: &[usize],
        columns: u32,
        read: impl FnOnce(&[f32]) -> Result<T>,
    ) -> Result<T> {
        if lengths.is_empty() || lengths.contains(&0) {
            return Err(invalid("cannot embed an empty token sequence"));
        }
        let count = lengths
            .iter()
            .try_fold(0usize, |sum, &n| sum.checked_add(n));
        let count = count
            .filter(|n| n.checked_mul(W as usize) == Some(rows.len()))
            .ok_or_else(|| invalid(format!("the input must hold {W} values per token")))?;
        if count > MOST_ROWS {
            return Err(invalid(format!("{count} tokens are more than {MOST_ROWS}")));
        }
        if !rows.iter().all(|v| v.is_finite()) {
            return Err(invalid("the input contains a non-finite value"));
        }
        let scratch = match self.scratch.take() {
            Some(scratch) if scratch.rows >= count => scratch,
            old => {
                drop(old);
                Scratch::new(&self.ctx.device, capacity(count))?
            }
        };
        write_f32(&scratch.input, rows)?;
        let mut at = Position { matrix: 0, gain: W };
        let mut encode = |enc: &ComputeCommandEncoderRef, layers: Range<u32>| {
            self.encode(
                enc,
                &scratch,
                count as u32,
                lengths,
                columns,
                layers,
                &mut at,
            )
        };
        // The GPU starts on the first layer while the others are encoded. A long text gets a command
        // per layer, so no single one keeps the GPU from drawing the screen for long.
        if count as u32 <= NEAR {
            let parts = [0..1, 1..LAYERS].into_iter();
            self.ctx.run_parts(parts, &mut false, &mut encode)?;
        } else {
            for layer in 0..LAYERS {
                self.ctx.run(|enc| encode(enc, layer..layer + 1))?;
            }
        }
        let result = read(as_f32(&scratch.packed, count * columns as usize)?)?;
        if scratch.rows <= PACKED_FORWARD_MAX_TOKENS {
            self.scratch = Some(scratch);
        }
        Ok(result)
    }

    /// Encodes `layers` of a pass over `m` rows, and the output rows after the last one.
    fn encode(
        &self,
        enc: &ComputeCommandEncoderRef,
        scratch: &Scratch,
        m: u32,
        lengths: &[usize],
        columns: u32,
        layers: Range<u32>,
        at: &mut Position,
    ) -> Result<()> {
        let k = &self.kernels;
        let gains = &self.gains;
        let Scratch {
            input,
            hidden,
            x,
            packed,
            ..
        } = scratch;
        let launch = |pipeline: &ComputePipelineState, buffers: &[&Buffer]| {
            enc.set_compute_pipeline_state(pipeline);
            for (i, buffer) in buffers.iter().enumerate() {
                bind(enc, i as u64, buffer);
            }
        };
        let dispatch = |columns: u32, rows: u32, threads: u64| {
            enc.dispatch_thread_groups(
                MTLSize::new(columns.into(), rows.into(), 1),
                MTLSize::new(threads, 1, 1),
            );
        };
        let matrix = &mut at.matrix;
        // The next matrix has `n` columns of `inner` values. From column `layout[0]` on it goes with
        // the rows of `other` instead of those of `source`, both `layout[1]` values apart.
        let mut product = |source: &Buffer,
                           other: &Buffer,
                           out: &Buffer,
                           inner: u32,
                           n: u32,
                           layout: [u32; 2]| {
            let p = &k.products.project;
            launch(&p.pipeline, &[&self.matrices, source, out]);
            scalar(enc, 3, &[*matrix, inner, n, m]);
            bind(enc, 4, other);
            scalar(enc, 5, &layout);
            dispatch(n / p.columns, m.div_ceil(p.rows), p.threads);
            *matrix += inner * n;
        };
        let residual = |gain: u32, block: u32| {
            launch(&k.residual, &[x, hidden, gains]);
            scalar(enc, 3, &[gain, block]);
            dispatch(m, 1, SIMD_LANES);
        };
        if layers.start == 0 {
            launch(&k.first_rows, &[input, gains, hidden, x]);
            dispatch(m, 1, SIMD_LANES);
        }
        let end = layers.end;
        for layer in layers {
            let d = if layer % 6 == 5 { 512 } else { 256 };
            let (heads, row) = (4 * d, 4 * d + 2 * W);
            let after_heads = at.gain + W + 2 * d;
            product(x, x, packed, W, row, [row, W]);
            let mut first = 0u32;
            for &len in lengths {
                // The kernels count the rows of a text from zero.
                let rows = len as u32;
                let bytes = u64::from(first * row) * size_of::<f32>() as u64;
                first += rows;
                let angles = if d == W { scratch.rows as u32 * 256 } else { 0 };
                enc.set_compute_pipeline_state(&k.prepare_heads);
                enc.set_buffer(0, Some(packed), bytes);
                bind(enc, 1, gains);
                bind(enc, 2, &scratch.angles);
                scalar(enc, 3, &[d, at.gain + W, angles, 0]);
                dispatch(rows * (4 + 2 * W / d), 1, SIMD_LANES);
                if rows <= SHORT {
                    enc.set_compute_pipeline_state(&k.attend_short);
                    enc.set_buffer(0, Some(packed), bytes);
                    scalar(enc, 1, &[d, rows]);
                    dispatch(4 * rows, 1, SIMD_LANES);
                    continue;
                }
                for from in (0..rows).step_by(BLOCK as usize) {
                    let live = BLOCK.min(rows - from);
                    let (begin, end) = if d == W {
                        (0, rows)
                    } else {
                        let end = rows.min(from + live + WINDOW);
                        (from.saturating_sub(WINDOW), end)
                    };
                    let keys = end - begin;
                    let block = |p: &Product, columns: u32| {
                        enc.set_compute_pipeline_state(&p.pipeline);
                        enc.set_buffer(0, Some(packed), bytes);
                        scalar(enc, 1, &[d, live, from, begin, keys]);
                        bind(enc, 2, x);
                        let groups = (columns.div_ceil(p.columns), live.div_ceil(p.rows));
                        enc.dispatch_thread_groups(
                            MTLSize::new(groups.0.into(), groups.1.into(), 4),
                            MTLSize::new(p.threads, 1, 1),
                        );
                    };
                    block(&k.products.scores, keys);
                    launch(&k.weigh, &[x]);
                    scalar(enc, 1, &[d, live, from, begin, keys]);
                    dispatch((4 * live).div_ceil(SIMD_LANES as u32), 1, SIMD_LANES);
                    block(&k.products.mix, d);
                }
            }
            product(packed, packed, x, heads, W, [W, row]);
            residual(after_heads, 0);

            product(x, x, packed, W, 2 * F, [2 * F, W]);
            launch(&k.activate, &[packed]);
            dispatch(m * (F / WIDE as u32), 1, WIDE);
            product(packed, packed, x, F, W, [W, 2 * F]);
            residual(after_heads + 2 * W, 1);

            product(input, hidden, packed, W, 2 * W, [W, W]);
            launch(&k.combine_ple, &[packed, gains]);
            dispatch(m, 1, SIMD_LANES);
            product(packed, packed, x, W, W, [W, 2 * W]);
            residual(after_heads + 3 * W, 2);
            at.gain = after_heads + 4 * W + 1;
        }
        if end < LAYERS {
            return Ok(());
        }
        product(x, x, packed, W, columns, [columns, W]);
        let layers = self.pass.layers()?;
        if (at.matrix + (OUT - columns) * W) as usize != layers.matrices().len()
            || (at.gain + W) as usize != layers.gains().len()
        {
            return Err(runtime("the layers did not use every weight"));
        }
        Ok(())
    }
}
