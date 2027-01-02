//! Attention over chosen positions of a history.
//!
//! A model scores groups of positions with a small index, keeps the best groups and attends to
//! their positions only. The kernels are in
//! [`msl::CHOSEN_ATTENTION`](crate::msl::CHOSEN_ATTENTION).
//!
//! A function that reads what another wrote needs a serial encoder, the kind
//! `new_compute_command_encoder` returns. So does [`ChosenAttention::encode_attention`], which
//! encodes two dispatches. What a function reads must not overlap what it writes.

pub mod run;

use lattice_inference_core::InferenceError;
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};

use crate::q4::{check_apart, check_lanes, check_words, invalid};
use crate::{
    At, ELEMENT_THREADS, SIMD_LANES, bind, element_dispatch, elements, make_pipeline, scalar,
    simd_pipeline, upload_bytes,
};

/// Most entries of a [`PositionList`].
pub const MAX_POSITIONS: usize = 2056;
/// Widest head of [`ChosenAttention::encode_attention`].
pub const MAX_HEAD_WIDTH: usize = 256;
/// Most pairs of a [`HeadNorm`] rotation.
pub const MAX_PAIRS: usize = 256;
/// Most independent rows of one [query batch](QueryBatch).
pub const MAX_QUERIES: usize = 16;
const NO_POSITION: u32 = u32::MAX;
const GROUP_THREADS: u64 = 256;
/// Entries of a list that one task of the attention reads.
const TASK_ENTRIES: usize = 32;
/// Most query heads of one task. They share a key head.
const TASK_HEADS: usize = 8;

/// How keys and values are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryFormat {
    /// 16-bit floats.
    F16,
    /// 32-bit floats.
    F32,
}

impl HistoryFormat {
    /// Bytes of one value.
    pub fn bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Where the heads of an input vector are.
#[derive(Debug, Clone, Copy)]
pub struct HeadLayout {
    /// Number of heads.
    pub heads: usize,
    /// Values from the start of one head to the next.
    pub stride: usize,
    /// The input is the mean of this many rows.
    pub rows: usize,
    /// Values from the start of one row to the next.
    pub row_stride: usize,
}

impl HeadLayout {
    /// One row of `heads` heads, `stride` values apart.
    pub fn row(heads: usize, stride: usize) -> Self {
        Self {
            heads,
            stride,
            rows: 1,
            row_stride: 0,
        }
    }

    /// Values the input must hold for heads of `width` values, as far as the kernel can count them in
    /// 32 bits.
    fn values(&self, width: usize) -> Option<usize> {
        let rows = self.rows.checked_sub(1)?.checked_mul(self.row_stride)?;
        let heads = self.heads.checked_sub(1)?.checked_mul(self.stride)?;
        let values = rows.checked_add(heads)?.checked_add(width)?;
        u32::try_from(values).is_ok().then_some(values)
    }
}

/// A table of (cosine, sine) pairs shared by the heads of each input row.
/// A group of rows uses the rotation of its first row after averaging.
#[derive(Debug, Clone, Copy)]
pub struct HistoryRotations<'a> {
    /// Consecutive f32 pairs for every source row, at an 8-byte boundary.
    pub table: At<'a>,
    /// Pairs per source row, up to [`MAX_PAIRS`].
    pub pairs: usize,
    /// Number of independent output rows.
    pub groups: usize,
}

#[derive(Clone, Copy)]
enum Rotations<'a> {
    Inline(&'a [[f32; 2]]),
    Table(At<'a>, usize),
}

/// An RMS norm over each head. Its stored weight is the scale minus one.
#[derive(Debug)]
pub struct HeadNorm {
    weight: Buffer,
    width: usize,
    epsilon: f32,
}

impl HeadNorm {
    /// A norm over heads of `width` values.
    ///
    /// # Errors
    ///
    /// Returns an error if `width` is zero or too large, or if `weight` holds fewer than `width` f32
    /// values.
    pub fn new(weight: &Buffer, width: usize, epsilon: f32) -> Result<Self, InferenceError> {
        if width == 0 {
            return Err(invalid("a head norm needs a width".into()));
        }
        check_lanes("head norm", width)?;
        check_words("head norm", weight, width)?;
        Ok(Self {
            weight: weight.clone(),
            width,
            epsilon,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct HeadsParams {
    width: u32,
    input_stride: u32,
    rows: u32,
    row_stride: u32,
    pairs: u32,
    epsilon: f32,
}

/// Entries of a list of `keep` groups of `group` positions and of an unfinished group.
fn list_length(keep: usize, group: usize) -> Result<usize, InferenceError> {
    keep.checked_mul(group)
        .and_then(|kept| kept.checked_add(group.checked_sub(1)?))
        .filter(|&length| length > 0 && keep > 0 && length <= MAX_POSITIONS)
        .ok_or_else(|| {
            invalid(format!(
                "a list of {keep} groups of {group} positions does not hold 1 to {MAX_POSITIONS}"
            ))
        })
}

/// Positions chosen by [`ChosenAttention::encode_choice`], in ascending order.
#[derive(Debug)]
pub struct PositionList {
    buffer: Buffer,
    keep: usize,
    group: usize,
    length: usize,
}

impl PositionList {
    /// Room for `keep` groups of `group` positions and for the positions of an unfinished group.
    ///
    /// # Errors
    ///
    /// Returns an error if a count is zero, if the list is longer than [`MAX_POSITIONS`], or if it
    /// cannot be allocated.
    pub fn new(device: &Device, keep: usize, group: usize) -> Result<Self, InferenceError> {
        let length = list_length(keep, group)?;
        let empty = vec![NO_POSITION; length];
        let bytes: &[u8] = bytemuck::cast_slice(&empty);
        Ok(Self {
            buffer: upload_bytes(device, bytes.len(), "chosen positions", [Ok(bytes)])
                .map_err(InferenceError::Inference)?,
            keep,
            group,
            length,
        })
    }

    /// The listed positions. Call it after the command that writes them has completed.
    pub fn read(&self) -> Vec<usize> {
        // SAFETY: the buffer was allocated with `length` initialized u32 values, and the caller
        // waits for the command that writes them.
        let entries = unsafe {
            std::slice::from_raw_parts(self.buffer.contents().cast::<u32>(), self.length)
        };
        let listed = entries.iter().filter(|&&position| position != NO_POSITION);
        listed.map(|&position| position as usize).collect()
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct IndexParams {
    keys: u32,
    first: u32,
    group: u32,
    keep: u32,
    heads: u32,
    width: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct ChooseParams {
    first: u32,
    keep: u32,
    group: u32,
    last: u32,
}

/// The keys of an index.
#[derive(Debug, Clone, Copy)]
pub struct IndexKeys<'a> {
    /// `count` keys of `width` values in the format of the history.
    pub keys: &'a Buffer,
    /// Keys to score.
    pub count: usize,
    /// Values of one key, a multiple of 4.
    pub width: usize,
}

/// Keys and values of the positions so far.
#[derive(Debug, Clone, Copy)]
pub struct History<'a> {
    /// `[positions, key_heads, width]` in the format of the history.
    pub keys: &'a Buffer,
    /// Values in the same layout.
    pub values: &'a Buffer,
    /// Positions held. Listed positions past them are skipped.
    pub positions: usize,
}

/// Sizes of an attention layer.
#[derive(Debug, Clone, Copy)]
pub struct AttentionSizes {
    /// Query heads.
    pub heads: usize,
    /// Key heads. Each serves the same number of consecutive query heads.
    pub key_heads: usize,
    /// Values of a head, a multiple of 4.
    pub width: usize,
    /// Factor of the products of queries and keys.
    pub scale: f32,
}

impl AttentionSizes {
    fn check(&self) -> Result<(), InferenceError> {
        let &Self {
            heads,
            key_heads,
            width,
            ..
        } = self;
        if width == 0
            || width > MAX_HEAD_WIDTH
            || !width.is_multiple_of(4)
            || heads == 0
            || !heads.is_multiple_of(key_heads)
        {
            return Err(invalid(format!(
                "attention cannot have {heads} heads on {key_heads} key heads of {width} values"
            )));
        }
        Ok(())
    }

    /// Values that [`AttentionBuffers::parts`] must hold for a [`PositionList`] of `keep` groups of
    /// `group` positions.
    ///
    /// # Errors
    ///
    /// Returns an error if these are not the sizes of an attention layer or of a list, or if the
    /// kernels cannot count the values in 32 bits.
    pub fn part_values(&self, keep: usize, group: usize) -> Result<usize, InferenceError> {
        self.check()?;
        self.values_of_parts(list_length(keep, group)?)
    }

    /// Tasks that share the query heads of one key head.
    fn chunks(&self) -> usize {
        (self.heads / self.key_heads).div_ceil(TASK_HEADS)
    }

    /// A task leaves the sums of its heads, their best scores and their total weights.
    fn values_of_parts(&self, length: usize) -> Result<usize, InferenceError> {
        let blocks = length.div_ceil(TASK_ENTRIES);
        let tasks = (self.key_heads * self.chunks()).saturating_mul(blocks);
        elements(
            "attention parts",
            tasks,
            TASK_HEADS * (self.width + 2),
            invalid,
        )
    }
}

/// The vectors of one use of [`ChosenAttention::encode_attention`].
#[derive(Clone, Copy)]
pub struct AttentionBuffers<'a> {
    /// `[heads, width]` f32 values.
    pub queries: At<'a>,
    /// Room for [`AttentionSizes::part_values`] f32 values. Its content is overwritten.
    pub parts: &'a Buffer,
    /// `[heads, width]` f32 values.
    pub output: At<'a>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct ChosenParams {
    length: u32,
    blocks: u32,
    first: u32,
    last: u32,
    group: u32,
    key_heads: u32,
    heads_per_key: u32,
    chunks: u32,
    width: u32,
    scale: f32,
}

/// Copies f32 values into a history.
pub struct HistoryStore {
    pipeline: ComputePipelineState,
    format: HistoryFormat,
}

impl HistoryStore {
    /// Build the kernel from a library that contains
    /// [`msl::CHOSEN_ATTENTION`](crate::msl::CHOSEN_ATTENTION).
    ///
    /// # Errors
    ///
    /// Returns an error if the library lacks the kernel or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        format: HistoryFormat,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let name = match format {
            HistoryFormat::F16 => "attention_store_f16",
            HistoryFormat::F32 => "attention_store_f32",
        };
        Ok(Self {
            pipeline: make_pipeline(device, library, name, ELEMENT_THREADS, runtime)?,
            format,
        })
    }

    /// The format of the history.
    pub fn format(&self) -> HistoryFormat {
        self.format
    }

    /// Encode a copy of `values` f32 values into the format of the history.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a buffer is too short or if input and output overlap.
    pub fn encode(
        &self,
        enc: &ComputeCommandEncoderRef,
        input: At<'_>,
        values: usize,
        output: At<'_>,
    ) -> Result<(), InferenceError> {
        let read = input.check("stored input", Some(values), 4)?;
        let written = output.check("stored output", Some(values), self.format.bytes())?;
        check_apart("stored input and output", read, written)?;
        let values = count("stored values", values)?;
        enc.set_compute_pipeline_state(&self.pipeline);
        input.bind(enc, 0);
        output.bind(enc, 1);
        scalar(enc, 2, &values);
        element_dispatch(enc, values);
        Ok(())
    }
}

/// The kernels, for one format of the history.
pub struct ChosenAttention {
    format: HistoryFormat,
    heads: ComputePipelineState,
    query_rows: ComputePipelineState,
    heads_to_history: ComputePipelineState,
    history_rows: ComputePipelineState,
    store: HistoryStore,
    scores: ComputePipelineState,
    choose: ComputePipelineState,
    parts: ComputePipelineState,
    join: ComputePipelineState,
}

fn count(name: &str, value: usize) -> Result<u32, InferenceError> {
    u32::try_from(value).map_err(|_| invalid(format!("{name}: {value} is too large")))
}

impl ChosenAttention {
    /// Build the kernels from a library that contains
    /// [`msl::CHOSEN_ATTENTION`](crate::msl::CHOSEN_ATTENTION).
    ///
    /// # Errors
    ///
    /// Returns an error if the library lacks a kernel or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        format: HistoryFormat,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let suffix = match format {
            HistoryFormat::F16 => "f16",
            HistoryFormat::F32 => "f32",
        };
        let pipeline = |name: &str, threads| simd_pipeline(device, library, name, threads, runtime);
        Ok(Self {
            format,
            heads: pipeline("attention_heads_f32", SIMD_LANES)?,
            query_rows: pipeline("attention_queries", SIMD_LANES)?,
            heads_to_history: pipeline(&format!("attention_heads_{suffix}"), SIMD_LANES)?,
            history_rows: pipeline(&format!("attention_history_{suffix}"), SIMD_LANES)?,
            store: HistoryStore::new(device, library, format, runtime)?,
            scores: pipeline(&format!("index_scores_{suffix}"), GROUP_THREADS)?,
            choose: pipeline("choose_positions", GROUP_THREADS)?,
            parts: pipeline(&format!("chosen_parts_{suffix}"), SIMD_LANES)?,
            join: pipeline("chosen_join", SIMD_LANES)?,
        })
    }

    /// The format of keys and values.
    pub fn format(&self) -> HistoryFormat {
        self.format
    }

    /// Encode the norm of each head of `input` and its rotation into f32 values.
    ///
    /// `rotation` holds the cosine and sine of each pair. Value `i` is paired with value
    /// `i + rotation.len()`; the values after the pairs are not rotated.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a size does not fit or if `output` overlaps the input
    /// or the norm.
    pub fn encode_heads(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm: &HeadNorm,
        input: At<'_>,
        layout: HeadLayout,
        rotation: &[[f32; 2]],
        output: At<'_>,
    ) -> Result<(), InferenceError> {
        Self::dispatch_heads(
            enc,
            &self.heads,
            4,
            norm,
            (input, layout, 1),
            Rotations::Inline(rotation),
            output,
        )
    }

    /// Like [`Self::encode_heads`], into the format of the history.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a size does not fit or if `output` overlaps the input
    /// or the norm.
    pub fn encode_heads_to_history(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm: &HeadNorm,
        input: At<'_>,
        layout: HeadLayout,
        rotation: &[[f32; 2]],
        output: At<'_>,
    ) -> Result<(), InferenceError> {
        let (pipeline, bytes) = (&self.heads_to_history, self.format.bytes());
        Self::dispatch_heads(
            enc,
            pipeline,
            bytes,
            norm,
            (input, layout, 1),
            Rotations::Inline(rotation),
            output,
        )
    }

    /// Normalize and rotate groups of consecutive input rows into packed history.
    ///
    /// Each output row averages `layout.rows` source rows, one head at a time.
    /// `layout.row_stride` separates every two source rows, including across groups.
    /// The rotation table contains a row for each source row. With zero pairs,
    /// bind at least one unused pair.
    ///
    /// # Errors
    ///
    /// Refuses empty groups, invalid sizes or offsets, and any overlap of the
    /// destination with an input, including the rotation table, before encoding.
    pub fn encode_history_rows(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm: &HeadNorm,
        input: At<'_>,
        layout: HeadLayout,
        rotations: HistoryRotations<'_>,
        output: At<'_>,
    ) -> Result<(), InferenceError> {
        Self::dispatch_heads(
            enc,
            &self.history_rows,
            self.format.bytes(),
            norm,
            (input, layout, rotations.groups),
            Rotations::Table(rotations.table, rotations.pairs),
            output,
        )
    }

    fn dispatch_heads(
        enc: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        bytes: usize,
        norm: &HeadNorm,
        (input, layout, queries): (At<'_>, HeadLayout, usize),
        rotations: Rotations<'_>,
        output: At<'_>,
    ) -> Result<(), InferenceError> {
        let span = HeadLayout {
            rows: elements("head rows", queries, layout.rows, invalid)?,
            ..layout
        };
        let read = input.check("heads", span.values(norm.width), 4)?;
        let pairs = match rotations {
            Rotations::Inline(values) => {
                let pairs = values.len() / queries;
                if !values.len().is_multiple_of(queries) || pairs > MAX_PAIRS / queries.div_ceil(2)
                {
                    return Err(invalid("rotation rows do not fit the inline tables".into()));
                }
                pairs
            }
            Rotations::Table(_, pairs) => pairs,
        };
        if pairs > MAX_PAIRS || pairs > norm.width / 2 {
            return Err(invalid(format!(
                "{pairs} rotated pairs do not fit a head of {} values",
                norm.width
            )));
        }
        let heads = elements("heads", layout.heads, queries, invalid)?;
        let values = elements("normalized heads", heads, norm.width, invalid)?;
        let written = output.check("normalized heads", Some(values), bytes)?;
        let weight = check_words("head norm", &norm.weight, norm.width)?;
        for read in [read, weight] {
            check_apart("normalized heads and an input", read, written)?;
        }
        if let Rotations::Table(table, _) = rotations {
            if !table.offset.is_multiple_of(8) || (span.rows > 1 && layout.row_stride == 0) {
                return Err(invalid("invalid rotation offset or head row stride".into()));
            }
            let n = elements("history rotations", span.rows, pairs, invalid)?;
            let turns = table.check("history rotations", Some(n.max(1)), 8)?;
            check_apart("normalized heads and rotations", turns, written)?;
        }
        let params = HeadsParams {
            width: count("head width", norm.width)?,
            input_stride: count("head stride", layout.stride)?,
            rows: count("head rows", layout.rows)?,
            row_stride: count("head row stride", layout.row_stride)?,
            pairs: pairs as u32,
            epsilon: norm.epsilon,
        };
        enc.set_compute_pipeline_state(pipeline);
        input.bind(enc, 0);
        bind(enc, 1, &norm.weight);
        match rotations {
            Rotations::Table(table, _) => table.bind(enc, 2),
            Rotations::Inline(values) => {
                let split = queries.div_ceil(2) * pairs;
                let mut turns = [[0.0f32; 2]; MAX_PAIRS];
                turns[..split].copy_from_slice(&values[..split]);
                scalar(enc, 2, &turns);
                if queries > 1 {
                    let rest = &values[split..];
                    turns[..rest.len()].copy_from_slice(rest);
                    scalar(enc, 5, &turns);
                }
            }
        }
        output.bind(enc, 3);
        scalar(enc, 4, &params);
        enc.dispatch_thread_groups(
            MTLSize::new(layout.heads as u64, queries as u64, 1),
            MTLSize::new(SIMD_LANES, 1, 1),
        );
        Ok(())
    }

    /// Encode a copy of `values` f32 values into the format of the history.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a buffer is too short or if input and output overlap.
    pub fn encode_store(
        &self,
        enc: &ComputeCommandEncoderRef,
        input: At<'_>,
        values: usize,
        output: At<'_>,
    ) -> Result<(), InferenceError> {
        self.store.encode(enc, input, values, output)
    }

    /// Encode the score of every key: `scale` times the sum over `heads` query heads of the product
    /// with the key, where a negative product counts as zero.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a buffer is too short, if `scores` is also an input, or
    /// if the width is not a positive multiple of 4.
    pub fn encode_scores(
        &self,
        enc: &ComputeCommandEncoderRef,
        queries: &Buffer,
        heads: usize,
        index: IndexKeys<'_>,
        scale: f32,
        scores: &Buffer,
    ) -> Result<(), InferenceError> {
        let scored = count("index keys", index.count)?;
        self.dispatch_scores(
            enc,
            queries.into(),
            index.keys,
            scores.into(),
            1,
            IndexParams {
                keys: scored,
                first: scored,
                group: 1,
                keep: 0,
                heads: count("index heads", heads)?,
                width: count("index width", index.width)?,
                scale,
            },
        )
    }

    fn dispatch_scores(
        &self,
        enc: &ComputeCommandEncoderRef,
        queries: At<'_>,
        keys: &Buffer,
        scores: At<'_>,
        rows: usize,
        params: IndexParams,
    ) -> Result<(), InferenceError> {
        let (scored, width) = (params.keys as usize, params.width as usize);
        if !queries.offset.is_multiple_of(16) {
            return Err(invalid("index queries need 16-byte alignment".into()));
        }
        if width == 0 || !width.is_multiple_of(4) {
            return Err(invalid(format!("an index key cannot have {width} values")));
        }
        let bytes = self.format.bytes();
        let row = elements("index queries", params.heads as usize, width, invalid)?;
        let values = elements("index query rows", rows, row, invalid)?;
        let reads = [
            queries.check("index queries", Some(values), 4)?,
            At::from(keys).check("index keys", scored.checked_mul(width), bytes)?,
        ];
        let written = scores.check("index scores", scored.checked_mul(rows), 4)?;
        for read in reads {
            check_apart("index scores and what they are made from", read, written)?;
        }
        if scored == 0 {
            return Ok(());
        }
        enc.set_compute_pipeline_state(&self.scores);
        queries.bind(enc, 0);
        bind(enc, 1, keys);
        scores.bind(enc, 2);
        scalar(enc, 3, &params);
        enc.dispatch_thread_groups(
            MTLSize::new(
                u64::from(params.keys).div_ceil(ELEMENT_THREADS),
                rows as u64,
                1,
            ),
            MTLSize::new(ELEMENT_THREADS, 1, 1),
        );
        Ok(())
    }

    /// Encode the choice among `positions` positions: the groups with the best scores as far as the
    /// list has room, then every position after the last whole group.
    ///
    /// Equal scores go to the lower group and NaN ranks below every number.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if there are fewer scores than whole groups, if the scores
    /// lie in the list, or if there are too many positions.
    pub fn encode_choice(
        &self,
        enc: &ComputeCommandEncoderRef,
        scores: &Buffer,
        positions: usize,
        list: &PositionList,
    ) -> Result<(), InferenceError> {
        self.batch(list, 1, positions, (&list.buffer).into())?
            .encode_choice(enc, scores.into())
    }

    /// Encode `softmax(scale * query . keys) * values` over the listed positions for every head.
    ///
    /// A head is zero if the history holds none of the listed positions, if one of its scores is NaN
    /// or positive infinity, or if all of them are negative infinity.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a buffer is too short, if `parts` or `output` overlaps
    /// another buffer, if queries or output do not start at a multiple of 16 bytes, or if the sizes
    /// are not valid.
    pub fn encode_attention(
        &self,
        enc: &ComputeCommandEncoderRef,
        sizes: AttentionSizes,
        history: History<'_>,
        list: &PositionList,
        buffers: AttentionBuffers<'_>,
    ) -> Result<(), InferenceError> {
        self.batch(list, 1, history.positions, (&list.buffer).into())?
            .encode_attention(
                enc,
                sizes,
                history,
                buffers.queries,
                buffers.parts.into(),
                buffers.output,
            )
    }

    /// Work on consecutive queries whose last row sees `positions` history entries.
    /// `earlier` holds one packed list of u32 positions per row except the last.
    /// Only the last writes to `list`. A single query ignores `earlier`.
    ///
    /// # Errors
    ///
    /// Refuses invalid position counts, short storage or more than [`MAX_QUERIES`] rows.
    pub fn batch<'a>(
        &'a self,
        list: &'a PositionList,
        rows: usize,
        positions: usize,
        earlier: At<'a>,
    ) -> Result<QueryBatch<'a>, InferenceError> {
        if !(1..=MAX_QUERIES).contains(&rows) || (rows > 1 && rows > positions) {
            return Err(invalid(format!("{rows} queries for {positions} positions")));
        }
        let first = count("positions", positions)? - (rows - 1) as u32;
        let earlier = if rows == 1 {
            (&list.buffer).into()
        } else {
            earlier
        };
        let previous = earlier.check("earlier lists", Some((rows - 1) * list.length), 4)?;
        let last = check_words("chosen positions", &list.buffer, list.length)?;
        check_apart("earlier and final lists", previous, last)?;
        Ok(QueryBatch {
            kernels: self,
            list,
            earlier,
            lists: [previous, last],
            rows,
            positions,
            first,
        })
    }
}

/// A group of consecutive queries. Use the same serial encoder for all its steps.
#[derive(Clone, Copy)]
pub struct QueryBatch<'a> {
    kernels: &'a ChosenAttention,
    list: &'a PositionList,
    earlier: At<'a>,
    lists: [crate::q4::Span<'a>; 2],
    rows: usize,
    positions: usize,
    first: u32,
}

impl QueryBatch<'_> {
    /// Normalize and rotate the heads of each query, writing consecutive f32 rows.
    /// `layout.row_stride` separates queries and `layout.rows` must be one.
    ///
    /// # Errors
    ///
    /// Refuses invalid sizes, overlapping output or more than [`MAX_PAIRS`] pairs in
    /// the larger of two halves of the batch. The rotations are in query order.
    pub fn encode_heads(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm: &HeadNorm,
        input: At<'_>,
        layout: HeadLayout,
        rotations: &[[f32; 2]],
        output: At<'_>,
    ) -> Result<(), InferenceError> {
        if layout.rows != 1 {
            return Err(invalid("a query head needs a single row".into()));
        }
        let pipeline = if self.rows == 1 {
            &self.kernels.heads
        } else {
            &self.kernels.query_rows
        };
        ChosenAttention::dispatch_heads(
            enc,
            pipeline,
            4,
            norm,
            (input, layout, self.rows),
            Rotations::Inline(rotations),
            output,
        )
    }

    /// Score whole groups visible to each row. Rows that keep all groups write nothing.
    /// The score stride is the number of whole groups visible to the last row.
    ///
    /// # Errors
    ///
    /// Refuses a different stride, invalid sizes, misaligned queries or overlapping output.
    pub fn encode_scores(
        &self,
        enc: &ComputeCommandEncoderRef,
        queries: At<'_>,
        heads: usize,
        index: IndexKeys<'_>,
        scale: f32,
        scores: At<'_>,
    ) -> Result<(), InferenceError> {
        if index.count != self.positions / self.list.group {
            return Err(invalid("wrong number of index keys".into()));
        }
        self.kernels.dispatch_scores(
            enc,
            queries,
            index.keys,
            scores,
            self.rows,
            IndexParams {
                keys: index.count as u32,
                first: self.first,
                group: self.list.group as u32,
                keep: self.list.keep as u32,
                heads: count("index heads", heads)?,
                width: count("index width", index.width)?,
                scale,
            },
        )
    }

    /// Select the visible positions of each row in ascending order.
    ///
    /// # Errors
    ///
    /// Refuses a short or overlapping score range or too many positions.
    pub fn encode_choice(
        &self,
        enc: &ComputeCommandEncoderRef,
        scores: At<'_>,
    ) -> Result<(), InferenceError> {
        let list = self.list;
        let groups = self.positions / list.group;
        let read = scores.check("group scores", groups.checked_mul(self.rows), 4)?;
        for written in self.lists {
            check_apart("group scores and chosen positions", read, written)?;
        }
        // The kernel adds smaller counts to positions in 32 bits.
        count("twice the positions", self.positions.saturating_mul(2))?;
        let params = ChooseParams {
            first: self.first,
            keep: list.keep as u32,
            group: list.group as u32,
            last: (self.rows - 1) as u32,
        };
        enc.set_compute_pipeline_state(&self.kernels.choose);
        scores.bind(enc, 0);
        bind(enc, 1, &list.buffer);
        scalar(enc, 2, &params);
        self.earlier.bind(enc, 3);
        enc.dispatch_thread_groups(
            MTLSize::new(self.rows as u64, 1, 1),
            MTLSize::new(GROUP_THREADS, 1, 1),
        );
        Ok(())
    }

    /// Attend to the lists chosen for this batch. Queries and outputs are packed rows.
    /// Allow [`AttentionSizes::part_values`] f32 values per row for `parts`.
    ///
    /// # Errors
    ///
    /// Refuses a different history length, invalid sizes, misalignment or overlapping writes.
    pub fn encode_attention(
        &self,
        enc: &ComputeCommandEncoderRef,
        sizes: AttentionSizes,
        history: History<'_>,
        queries: At<'_>,
        parts: At<'_>,
        output: At<'_>,
    ) -> Result<(), InferenceError> {
        if self.positions != history.positions {
            return Err(invalid("query and history lengths differ".into()));
        }
        let list = self.list;
        sizes.check()?;
        let AttentionSizes {
            heads,
            key_heads,
            width,
            scale,
        } = sizes;
        for (name, at) in [("queries", queries), ("output", output), ("parts", parts)] {
            if !at.offset.is_multiple_of(16) {
                return Err(invalid(format!(
                    "attention {name}: {} is not a multiple of 16 bytes",
                    at.offset
                )));
            }
        }
        let stored = history
            .positions
            .checked_mul(key_heads)
            .and_then(|heads| heads.checked_mul(width));
        let bytes = self.kernels.format.bytes();
        let row = elements("attention queries", heads, width, invalid)?;
        let values = elements("attention query rows", self.rows, row, invalid)?;
        let [earlier, last] = self.lists;
        let reads = [
            At::from(history.keys).check("attention keys", stored, bytes)?,
            At::from(history.values).check("attention values", stored, bytes)?,
            queries.check("attention queries", Some(values), 4)?,
            earlier,
            last,
        ];
        let room = sizes.values_of_parts(list.length)?;
        let between = parts.check("attention parts", room.checked_mul(self.rows), 4)?;
        let written = output.check("attention output", Some(values), 4)?;
        check_apart("attention parts and output", between, written)?;
        for read in reads {
            check_apart("attention parts and input", read, between)?;
            check_apart("attention output and input", read, written)?;
        }
        // The list ascends, so entry n is at least n. The entries from the number of positions on are
        // not in the history.
        let length = history.positions.clamp(1, list.length);
        let (blocks, chunks) = (length.div_ceil(TASK_ENTRIES), sizes.chunks());
        let params = ChosenParams {
            length: list.length as u32,
            blocks: blocks as u32,
            first: self.first,
            last: (self.rows - 1) as u32,
            group: list.group as u32,
            key_heads: count("key heads", key_heads)?,
            heads_per_key: count("heads", heads / key_heads)?,
            chunks: count("tasks", chunks)?,
            width: width as u32,
            scale,
        };
        let threads = MTLSize::new(SIMD_LANES, 1, 1);
        enc.set_compute_pipeline_state(&self.kernels.parts);
        queries.bind(enc, 0);
        bind(enc, 1, history.keys);
        bind(enc, 2, history.values);
        bind(enc, 3, &list.buffer);
        parts.bind(enc, 4);
        self.earlier.bind(enc, 6);
        scalar(enc, 5, &params);
        let tasks = key_heads * chunks * blocks;
        enc.dispatch_thread_groups(MTLSize::new(tasks as u64, self.rows as u64, 1), threads);
        enc.set_compute_pipeline_state(&self.kernels.join);
        parts.bind(enc, 0);
        output.bind(enc, 1);
        scalar(enc, 2, &params);
        enc.dispatch_thread_groups(MTLSize::new(heads as u64, self.rows as u64, 1), threads);
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
