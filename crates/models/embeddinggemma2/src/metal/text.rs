//! The text layers on the GPU, with the bits of `lattice-encoder-embeddinggemma2` on the CPU.
//!
//! Every kernel adds the values of a sum in the order of the CPU layers. Both processors read the
//! matrices from the same memory. The layers in `split` are quicker and give other bits.

use super::state::{allocate, as_f32, invalid, runtime, upload, write_at};
use crate::model::text::TextPass;
use crate::model::{EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS, PACKED_FORWARD_MAX_TOKENS, row_sums};
use crate::shaders::{TEXT, TEXT_TENSOR};
use crate::words::WordRows;
use lattice_encoder_embeddinggemma2::TextLayers;
use lattice_inference_core::{InferenceError, warn};
use lattice_metal_runtime::{
    self as metal_runtime, SIMD_LANES, bind, context::Context, half::matrix_units, scalar,
};
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};
use std::ops::Range;
use std::sync::Arc;

mod split;
#[cfg(all(test, target_os = "macos"))]
mod tests;

use split::Split;

type Result<T> = std::result::Result<T, InferenceError>;

const W: u32 = 512;
const F: u32 = 2048;
/// The width of the output rows.
const OUT: u32 = 768;
const LAYERS: u32 = 24;
/// Threads of a group of `activate`.
const WIDE: u64 = 4 * SIMD_LANES;
/// Columns and rows of one group of the product on the matrix units.
const TILE: [u32; 2] = [32, 8];
/// Most rows of a product that is faster in tiles of half the columns.
const FEW: u32 = 16;
/// The same for the two products of attention.
const BLOCK_TILE: [u32; 2] = [32, 16];
/// Most rows of `attend_short`, which gives each key a lane.
const SHORT: u32 = SIMD_LANES as u32;
/// Query rows of a block of attention. Each has 4 heads with a score for at most every row of the
/// text, which together fit in the `W` values per row of the buffer they go to.
const BLOCK: u32 = W / 4;
/// Space after the keys and values for four global blocks of queries or eight local blocks.
const QUERIES: u32 = 4 * BLOCK * 4 * W;
/// The rows that a layer with heads of 256 sees on each side.
const WINDOW: u32 = 512;
/// Most rows of a pass in two commands.
const NEAR: u32 = 2048;
const MIN_ROWS: usize = 32;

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
    /// The same for up to [`FEW`] rows.
    few: Option<Product>,
    /// The query rows of a block with its keys.
    scores: Product,
    /// The weights of a block with its values.
    mix: Product,
}

struct Kernels {
    products: Products,
    /// True if `products` are those of the matrix units.
    units: bool,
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
            few: None,
            scores: product("scores")?,
            mix: product("mix")?,
        })
    }

    /// On the matrix units of the GPU, which give the same bits in less time.
    fn on_units(device: &Device) -> Result<Self> {
        let ([columns, rows], [block_columns, block_rows]) = (TILE, BLOCK_TILE);
        let source = format!(
            "#define EG2_TILE_ROWS {rows}\n\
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
            project: product("tensor_project_32", TILE)?,
            few: Some(product("tensor_project_16", [columns / 2, rows])?),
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
        let units = tensor.is_some();
        let products = match tensor {
            Some(products) => products,
            None => Products::new(device, &library)?,
        };
        Ok(Self {
            products,
            units,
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
    small_requests: u8,
    /// Positions restart for each text. The table only needs to cover the longest one.
    angle_rows: usize,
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
    fn reserve(
        device: &Device,
        old: Option<Self>,
        count: usize,
        lengths: &[usize],
    ) -> Result<Self> {
        let texts = lengths.len();
        let need = capacity(lengths.iter().copied().max().unwrap_or(0));
        let upload_angles = || upload(device, &TextLayers::positions(need), "eg2.angles");
        let (angle_rows, angles) = match old {
            Some(mut scratch) if scratch.fits(count, texts) => {
                if scratch.angle_rows < need {
                    drop(scratch.angles);
                    scratch.angles = upload_angles()?;
                    scratch.angle_rows = need;
                }
                return Ok(scratch);
            }
            Some(scratch) if scratch.angle_rows >= need => (scratch.angle_rows, scratch.angles),
            old => {
                // Release the temporary CPU table before allocating the other buffers.
                drop(old);
                (need, upload_angles()?)
            }
        };
        let rows = capacity(count);
        let buffer = |name: &str| {
            let count = metal_runtime::elements(name, rows, W as usize, invalid)?;
            allocate(device, count, name)
        };
        Ok(Self {
            rows,
            small_requests: 0,
            input: buffer("eg2.input")?,
            hidden: buffer("eg2.hidden")?,
            x: buffer("eg2.x")?,
            packed: allocate(device, packed_values(rows, texts), "eg2.packed")?,
            angle_rows,
            angles,
        })
    }

    fn angle_start(&self, dim: u32) -> u32 {
        if dim == W {
            self.angle_rows as u32 * 256
        } else {
            0
        }
    }

    /// How many values `packed` holds.
    fn room(&self) -> usize {
        self.packed.length() as usize / size_of::<f32>()
    }

    fn fits(&self, rows: usize, texts: usize) -> bool {
        self.rows >= rows && self.room() >= packed_values(rows, texts)
    }
}

/// The values of `packed` for texts of `rows` rows together. One text of more than a pack gets room
/// for its keys and values and for the queries of a batch, or for all queries up to [`NEAR`] rows.
fn packed_values(rows: usize, texts: usize) -> usize {
    if texts != 1 || rows <= PACKED_FORWARD_MAX_TOKENS || rows > EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS
    {
        return rows * (2 * F) as usize;
    }
    let queries = if rows <= NEAR as usize {
        rows * (4 * W) as usize
    } else {
        QUERIES as usize
    };
    rows * (2 * W) as usize + queries
}

/// The rows to make room for: a power of two or the middle between two, from 32 on. A pass over
/// more than [`NEAR`] rows gets what it needs, since its buffers do not stay.
fn capacity(rows: usize) -> usize {
    if rows > NEAR as usize {
        return rows;
    }
    let rows = rows.max(MIN_ROWS);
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

pub(super) enum Input<'a> {
    Words(WordRows<'a>),
    Values(&'a [f32]),
}

impl Input<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Words(rows) => rows.len(),
            Self::Values(rows) => rows.len(),
        }
    }

    fn count(&self, lengths: &[usize]) -> Result<usize> {
        if lengths.is_empty() || lengths.contains(&0) {
            return Err(invalid("cannot embed an empty token sequence"));
        }
        let count = lengths
            .iter()
            .try_fold(0usize, |sum, &n| sum.checked_add(n));
        let count = count
            .filter(|n| n.checked_mul(W as usize) == Some(self.len()))
            .ok_or_else(|| invalid(format!("the input must hold {W} values per token")))?;
        if count > MOST_ROWS {
            return Err(invalid(format!("{count} tokens are more than {MOST_ROWS}")));
        }
        Ok(count)
    }

    fn upload(&self, mut scratch: Result<Scratch>) -> Result<Scratch> {
        // File reads and the final checkpoint check take precedence over non-finite
        // values, which in turn take precedence over allocation and copy failures.
        let mut finite = true;
        self.gather(|first, block| {
            finite &= block.iter().all(|v| v.is_finite());
            if let Ok(s) = &scratch
                && let Err(e) = write_at(&s.input, first, block)
            {
                scratch = Err(e);
            }
        })?;
        if !finite {
            return Err(invalid("the input contains a non-finite value"));
        }
        scratch
    }

    fn gather(&self, mut take: impl FnMut(usize, &[f32])) -> Result<()> {
        match self {
            Self::Words(rows) => rows.gather(&mut [0.; 8 * W as usize], take),
            Self::Values(rows) => {
                take(0, rows);
                Ok(())
            }
        }
    }
}

/// The text layers of one model, ready to run on the GPU.
pub(super) struct TextState {
    ctx: Context,
    kernels: Kernels,
    /// Made for the first text that is long enough. `None` inside if this GPU or model cannot.
    split: Option<Option<Split>>,
    /// The matrices of `pass` in place.
    matrices: Buffer,
    gains: Buffer,
    /// Kept from call to call up to [`NEAR`] rows.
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
            split: None,
            matrices,
            scratch: None,
            pass: Arc::clone(pass),
        })
    }

    pub(super) fn runs(&self, pass: &Arc<TextPass>) -> bool {
        Arc::ptr_eq(&self.pass, pass)
    }

    /// Count the largest pass once per completed request. A batch may have many passes,
    /// and a pass may be retried. Let the next request choose the new size.
    pub(super) fn finish_request(&mut self, peak: usize) {
        let Some(s) = &mut self.scratch else {
            return;
        };
        if peak == 0 || s.rows == MIN_ROWS {
            return;
        }
        if peak >= s.rows / 4 {
            s.small_requests = 0;
            return;
        }
        s.small_requests += 1;
        if s.small_requests == 4 {
            self.scratch = None;
        }
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn retained_rows(&self) -> Option<(usize, usize)> {
        self.scratch.as_ref().map(|s| (s.rows, s.angle_rows))
    }

    /// The least length of a text that gains from a pass of its own in [`TextState::quick_sums`].
    pub(super) fn quick_from(&self) -> usize {
        if self.kernels.units && !matches!(self.split, Some(None)) {
            return *split::ROWS.start();
        }
        usize::MAX
    }

    /// For each text the sum of its output rows in their first `width` columns, with the bits of the
    /// CPU. `rows` holds the input rows of the texts back to back, and `lengths` how many each text
    /// has.
    pub(super) fn sums(
        &mut self,
        rows: &[f32],
        lengths: &[usize],
        width: usize,
    ) -> Result<Vec<Vec<f32>>> {
        self.add_up(Input::Values(rows), lengths, width, false)
    }

    /// As [`TextState::sums`], but one long text alone goes through the quicker layers of [`split`],
    /// whose vectors only lie within the limit that holds between two backends.
    pub(super) fn quick_sums(
        &mut self,
        rows: Input<'_>,
        lengths: &[usize],
        width: usize,
    ) -> Result<Vec<Vec<f32>>> {
        self.add_up(rows, lengths, width, true)
    }

    fn add_up(
        &mut self,
        rows: Input<'_>,
        lengths: &[usize],
        width: usize,
        quick: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let columns = if width <= W as usize { W } else { OUT };
        self.run(rows, lengths, columns, quick, |mut states| {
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

    /// Every output row of one text, with the bits of the CPU.
    pub(super) fn states(&mut self, rows: Input<'_>) -> Result<Vec<f32>> {
        let count = rows.len() / W as usize;
        self.run(rows, &[count], OUT, false, |states| {
            finite_sums(states, OUT)?;
            Ok(states.to_vec())
        })
    }

    /// Hands the first `columns` values of every output row to `read`.
    fn run<T>(
        &mut self,
        rows: Input<'_>,
        lengths: &[usize],
        columns: u32,
        quick: bool,
        read: impl Fn(&[f32]) -> Result<T>,
    ) -> Result<T> {
        let count = rows.count(lengths).or_else(|error| {
            // As before, an unreadable table wins even for a malformed pack.
            rows.gather(|_, _| {})?;
            Err(error)
        })?;
        let mut scratch = rows.upload(Scratch::reserve(
            &self.ctx.device,
            self.scratch.take(),
            count,
            lengths,
        ))?;
        let wanted = quick
            && lengths.len() == 1
            && split::ROWS.contains(&count)
            && self.kernels.units
            && !split::mostly_repeats(as_f32(&scratch.input, rows.len())?);
        if wanted && self.split.is_none() {
            let split = Split::new(&self.ctx.device, self.pass.layers()?.gains());
            self.split = Some(
                split
                    .map_err(|error| {
                        warn!("EmbeddingGemma 2 runs long texts without 16-bit operands: {error}");
                    })
                    .ok(),
            );
        }
        let mut split = self
            .split
            .as_ref()
            .and_then(Option::as_ref)
            .filter(|_| wanted);
        let result = loop {
            match self.pass_over(&scratch, count, lengths, columns, split, &read)? {
                // split_rows overwrites input with pairs of halves, even on a failed pass.
                Err(_) if split.take().is_some() => scratch = rows.upload(Ok(scratch))?,
                result => break result?,
            }
        };
        if scratch.rows <= NEAR as usize {
            self.scratch = Some(scratch);
        }
        Ok(result)
    }

    /// Runs every layer, with the kernels of `split` if there are any. The outer error is one of the
    /// device, the inner one that of `read`.
    fn pass_over<T>(
        &self,
        scratch: &Scratch,
        count: usize,
        lengths: &[usize],
        columns: u32,
        split: Option<&Split>,
        read: impl Fn(&[f32]) -> Result<T>,
    ) -> Result<Result<T>> {
        let mut at = Position { matrix: 0, gain: W };
        let mut encode = |enc: &ComputeCommandEncoderRef, layers: Range<u32>| {
            let (m, at) = (count as u32, &mut at);
            match split {
                Some(k) => self.encode_split(k, enc, scratch, m, columns, layers.clone(), at),
                None => self.encode(enc, scratch, m, lengths, columns, layers.clone(), at),
            }?;
            if layers.end == LAYERS {
                self.used_all(at, columns)
            } else {
                Ok(())
            }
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
        Ok(read(as_f32(&scratch.packed, count * columns as usize)?))
    }

    /// An error if the last layer did not end with the last matrix and the last gain.
    fn used_all(&self, at: &Position, columns: u32) -> Result<()> {
        let layers = self.pass.layers()?;
        if (at.matrix + (OUT - columns) * W) as usize == layers.matrices().len()
            && (at.gain + W) as usize == layers.gains().len()
        {
            return Ok(());
        }
        Err(runtime("the layers did not use every weight"))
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
        let cursor = &mut at.matrix;
        let mut matrix = |inner: u32, columns: u32| {
            let base = *cursor;
            *cursor += inner * columns;
            [base, inner, columns]
        };
        // From column layout[0] on, the product reads other instead of source. Both use pitch layout[1].
        let product = |(source, start): (&Buffer, u64),
                       other: &Buffer,
                       (out, dest): (&Buffer, u64),
                       [base, inner, n]: [u32; 3],
                       layout: [u32; 2],
                       rows: u32| {
            let few = k.products.few.as_ref().filter(|_| rows <= FEW);
            let p = few.unwrap_or(&k.products.project);
            enc.set_compute_pipeline_state(&p.pipeline);
            bind(enc, 0, &self.matrices);
            enc.set_buffer(1, Some(source), start);
            enc.set_buffer(2, Some(out), dest);
            scalar(enc, 3, &[base, inner, n, rows]);
            bind(enc, 4, other);
            scalar(enc, 5, &layout);
            dispatch(n / p.columns, rows.div_ceil(p.rows), p.threads);
        };
        let whole = |src: &Buffer, other: &Buffer, out: &Buffer, weights, layout| {
            product((src, 0), other, (out, 0), weights, layout, m);
        };
        let bytes = |values: u32| u64::from(values) * size_of::<f32>() as u64;
        let normalize = |first: u32, rows: u32, gain: u32| {
            enc.set_compute_pipeline_state(&k.first_rows);
            bind(enc, 0, input);
            bind(enc, 1, gains);
            enc.set_buffer(2, Some(hidden), bytes(first * W));
            bind(enc, 3, x);
            scalar(enc, 4, &gain);
            dispatch(rows, 1, SIMD_LANES);
        };
        // Too little room for all heads of a row at once: the queries go in batches, and so do the
        // rows of the feed-forward block, in whole tiles.
        let split = scratch.room() < (m * 2 * F) as usize;
        let step = if split {
            scratch.room() / (2 * F) as usize / TILE[1] as usize * TILE[1] as usize
        } else {
            m as usize
        };
        let residual = |first: u32, rows: u32, gain: u32, block: u32| {
            enc.set_compute_pipeline_state(&k.residual);
            bind(enc, 0, x);
            enc.set_buffer(1, Some(hidden), bytes(first * W));
            bind(enc, 2, gains);
            scalar(enc, 3, &[gain, block]);
            dispatch(rows, 1, SIMD_LANES);
        };
        if layers.start == 0 {
            normalize(0, m, 0);
        }
        let end = layers.end;
        for layer in layers {
            let d = if layer % 6 == 5 { 512 } else { 256 };
            let (heads, row) = (4 * d, 4 * d + 2 * W);
            let after_heads = at.gain + W + 2 * d;
            let [q, _, _] = matrix(W, row);
            let out = matrix(heads, W);
            let angles = scratch.angle_start(d);
            let prepare = |offset: u64, rope: u32, kind: u32, groups: u32| {
                enc.set_compute_pipeline_state(&k.prepare_heads);
                enc.set_buffer(0, Some(packed), offset);
                bind(enc, 1, gains);
                bind(enc, 2, &scratch.angles);
                scalar(enc, 3, &[d, at.gain + W, angles + rope, kind]);
                dispatch(groups, 1, SIMD_LANES);
            };
            // Finish every K and V before changing any residual row.
            let kv_pitch = if split { 2 * W } else { row };
            let start = if split { q + heads * W } else { q };
            whole(x, x, packed, [start, W, kv_pitch], [kv_pitch, W]);
            let mut first = 0;
            for &len in lengths {
                let rows = len as u32;
                let offset = bytes(first * kv_pitch);
                first += rows;
                prepare(offset, 0, if split { 2 } else { 0 }, rows * (kv_pitch / d));
                if rows <= SHORT {
                    enc.set_compute_pipeline_state(&k.attend_short);
                    enc.set_buffer(0, Some(packed), offset);
                    scalar(enc, 1, &[d, rows]);
                    dispatch(4 * rows, 1, SIMD_LANES);
                    continue;
                }
                let (base, pitch, batch) = if split {
                    (rows * kv_pitch, heads, QUERIES / heads)
                } else {
                    (0, row, rows)
                };
                for begin_query in (0..rows).step_by(batch as usize) {
                    let count = batch.min(rows - begin_query);
                    if split {
                        // Only the first batch still has the normalized input in x.
                        if begin_query != 0 {
                            normalize(begin_query, count, at.gain);
                        }
                        product(
                            (x, 0),
                            x,
                            (packed, bytes(base)),
                            [q, W, heads],
                            [heads, W],
                            count,
                        );
                        prepare(bytes(base), begin_query * d, 1, count * 4);
                    }
                    for from in (begin_query..begin_query + count).step_by(BLOCK as usize) {
                        let live = BLOCK.min(begin_query + count - from);
                        let (begin, end) = if d == W {
                            (0, rows)
                        } else {
                            let end = rows.min(from + live + WINDOW);
                            (from.saturating_sub(WINDOW), end)
                        };
                        let keys = end - begin;
                        let query = base + (from - begin_query) * pitch;
                        let args = [d, live, from, begin, keys, query, pitch, kv_pitch];
                        let block = |p: &Product, columns: u32| {
                            enc.set_compute_pipeline_state(&p.pipeline);
                            enc.set_buffer(0, Some(packed), offset);
                            scalar(enc, 1, &args);
                            bind(enc, 2, x);
                            let groups = (columns.div_ceil(p.columns), live.div_ceil(p.rows));
                            enc.dispatch_thread_groups(
                                MTLSize::new(groups.0.into(), groups.1.into(), 4),
                                MTLSize::new(p.threads, 1, 1),
                            );
                        };
                        block(&k.products.scores, keys);
                        launch(&k.weigh, &[x]);
                        scalar(enc, 1, &args);
                        dispatch(4 * live, 1, SIMD_LANES);
                        block(&k.products.mix, d);
                    }
                    if split {
                        product(
                            (packed, bytes(base)),
                            packed,
                            (x, 0),
                            out,
                            [W, pitch],
                            count,
                        );
                        residual(begin_query, count, after_heads, 1);
                    }
                }
            }
            if split {
                normalize(0, m, after_heads + W);
            } else {
                whole(packed, packed, x, out, [W, row]);
                residual(0, m, after_heads, 0);
            }

            let up = matrix(W, 2 * F);
            let down = matrix(F, W);
            for first in (0..m).step_by(step) {
                let live = (step as u32).min(m - first);
                let part = (x, bytes(first * W));
                product(part, x, (packed, 0), up, [2 * F, W], live);
                launch(&k.activate, &[packed]);
                dispatch(live * (F / WIDE as u32), 1, WIDE);
                product((packed, 0), packed, part, down, [W, 2 * F], live);
            }
            residual(0, m, after_heads + 2 * W, 1);

            whole(input, hidden, packed, matrix(W, 2 * W), [W, W]);
            launch(&k.combine_ple, &[packed, gains]);
            dispatch(m, 1, SIMD_LANES);
            whole(packed, packed, x, matrix(W, W), [W, 2 * W]);
            residual(0, m, after_heads + 3 * W, 2);
            at.gain = after_heads + 4 * W + 1;
        }
        if end == LAYERS {
            whole(x, x, packed, matrix(W, columns), [columns, W]);
        }
        Ok(())
    }
}
