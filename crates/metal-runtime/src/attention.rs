//! Attention over chosen positions of a history.
//!
//! A model scores groups of positions with a small index, keeps the best groups and attends to
//! their positions only. The kernels are in
//! [`msl::CHOSEN_ATTENTION`](crate::msl::CHOSEN_ATTENTION).
//!
//! Each function encodes one dispatch. One that reads what another wrote needs a serial encoder, the
//! kind `new_compute_command_encoder` returns. What a dispatch reads must not overlap what it
//! writes.

use lattice_inference_core::InferenceError;
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};

use crate::q4::{check_apart, check_words, invalid};
use crate::{At, bind, element_dispatch, elements, make_pipeline, scalar, upload_bytes};

/// Most entries of a [`PositionList`].
pub const MAX_POSITIONS: usize = 2056;
/// Widest head of [`ChosenAttention::encode_attention`].
pub const MAX_HEAD_WIDTH: usize = 256;
/// Most pairs of a [`HeadNorm`] rotation.
pub const MAX_PAIRS: usize = 256;
const NO_POSITION: u32 = u32::MAX;
const HEAD_THREADS: u64 = 32;
const GROUP_THREADS: u64 = 256;
const SIMD_WIDTH: u64 = 32;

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
    /// Returns an error if `width` is zero or `weight` holds fewer than `width` f32 values.
    pub fn new(weight: &Buffer, width: usize, epsilon: f32) -> Result<Self, InferenceError> {
        if width == 0 {
            return Err(invalid("a head norm needs a width".into()));
        }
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
        let length = keep
            .checked_mul(group)
            .and_then(|kept| kept.checked_add(group.checked_sub(1)?))
            .filter(|&length| length > 0 && keep > 0 && length <= MAX_POSITIONS)
            .ok_or_else(|| {
                invalid(format!(
                    "a list of {keep} groups of {group} positions does not hold 1 to {MAX_POSITIONS}"
                ))
            })?;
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
    heads: u32,
    width: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct ChooseParams {
    groups: u32,
    keep: u32,
    group: u32,
    tail: u32,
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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct ChosenParams {
    length: u32,
    stored: u32,
    key_heads: u32,
    heads_per_key: u32,
    width: u32,
    scale: f32,
}

/// The kernels, for one format of the history.
pub struct ChosenAttention {
    format: HistoryFormat,
    heads: ComputePipelineState,
    heads_to_history: ComputePipelineState,
    store: ComputePipelineState,
    scores: ComputePipelineState,
    choose: ComputePipelineState,
    attention: ComputePipelineState,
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
        let pipeline = |name: &str, threads| {
            let pipeline = make_pipeline(device, library, name, threads, runtime)?;
            if pipeline.thread_execution_width() != SIMD_WIDTH {
                return Err(runtime(format!(
                    "{name} needs simdgroups of {SIMD_WIDTH} lanes, the device has {}",
                    pipeline.thread_execution_width()
                )));
            }
            Ok(pipeline)
        };
        Ok(Self {
            format,
            heads: pipeline("attention_heads_f32", HEAD_THREADS)?,
            heads_to_history: pipeline(&format!("attention_heads_{suffix}"), HEAD_THREADS)?,
            store: pipeline(&format!("attention_store_{suffix}"), GROUP_THREADS)?,
            scores: pipeline(&format!("index_scores_{suffix}"), GROUP_THREADS)?,
            choose: pipeline("choose_positions", GROUP_THREADS)?,
            attention: pipeline(&format!("chosen_attention_{suffix}"), GROUP_THREADS)?,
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
        Self::dispatch_heads(enc, &self.heads, 4, norm, (input, layout), rotation, output)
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
            (input, layout),
            rotation,
            output,
        )
    }

    fn dispatch_heads(
        enc: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        bytes: usize,
        norm: &HeadNorm,
        (input, layout): (At<'_>, HeadLayout),
        rotation: &[[f32; 2]],
        output: At<'_>,
    ) -> Result<(), InferenceError> {
        let pairs = rotation.len();
        if pairs > MAX_PAIRS || 2 * pairs > norm.width {
            return Err(invalid(format!(
                "{pairs} rotated pairs do not fit a head of {} values",
                norm.width
            )));
        }
        let read = input.check("heads", layout.values(norm.width), 4)?;
        let values = elements("normalized heads", layout.heads, norm.width, invalid)?;
        let written = output.check("normalized heads", Some(values), bytes)?;
        let weight = check_words("head norm", &norm.weight, norm.width)?;
        for read in [read, weight] {
            check_apart("normalized heads and an input", read, written)?;
        }
        let params = HeadsParams {
            width: count("head width", norm.width)?,
            input_stride: count("head stride", layout.stride)?,
            rows: count("head rows", layout.rows)?,
            row_stride: count("head row stride", layout.row_stride)?,
            pairs: pairs as u32,
            epsilon: norm.epsilon,
        };
        let mut turns = [[0.0f32; 2]; MAX_PAIRS];
        turns[..pairs].copy_from_slice(rotation);
        enc.set_compute_pipeline_state(pipeline);
        input.bind(enc, 0);
        bind(enc, 1, &norm.weight);
        scalar(enc, 2, &turns);
        output.bind(enc, 3);
        scalar(enc, 4, &params);
        enc.dispatch_thread_groups(
            MTLSize::new(layout.heads as u64, 1, 1),
            MTLSize::new(HEAD_THREADS, 1, 1),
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
        let read = input.check("stored input", Some(values), 4)?;
        let written = output.check("stored output", Some(values), self.format.bytes())?;
        check_apart("stored input and output", read, written)?;
        let values = count("stored values", values)?;
        enc.set_compute_pipeline_state(&self.store);
        input.bind(enc, 0);
        output.bind(enc, 1);
        scalar(enc, 2, &values);
        element_dispatch(enc, values);
        Ok(())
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
        let IndexKeys {
            keys,
            count: scored,
            width,
        } = index;
        if width == 0 || !width.is_multiple_of(4) {
            return Err(invalid(format!("an index key cannot have {width} values")));
        }
        let bytes = self.format.bytes();
        let values = elements("index queries", heads, width, invalid)?;
        let reads = [
            At::from(queries).check("index queries", Some(values), 4)?,
            At::from(keys).check("index keys", scored.checked_mul(width), bytes)?,
        ];
        let written = At::from(scores).check("index scores", Some(scored), 4)?;
        for read in reads {
            check_apart("index scores and what they are made from", read, written)?;
        }
        let params = IndexParams {
            keys: count("index keys", scored)?,
            heads: count("index heads", heads)?,
            width: count("index width", width)?,
            scale,
        };
        if scored == 0 {
            return Ok(());
        }
        enc.set_compute_pipeline_state(&self.scores);
        bind(enc, 0, queries);
        bind(enc, 1, keys);
        bind(enc, 2, scores);
        scalar(enc, 3, &params);
        element_dispatch(enc, params.keys);
        Ok(())
    }

    /// Encode the choice among `positions` positions: the groups with the best scores as far as the
    /// list has room, then every position after the last whole group.
    ///
    /// Equal scores go to the lower group and NaN ranks below every number.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if there are fewer scores than whole groups or too many
    /// positions.
    pub fn encode_choice(
        &self,
        enc: &ComputeCommandEncoderRef,
        scores: &Buffer,
        positions: usize,
        list: &PositionList,
    ) -> Result<(), InferenceError> {
        let groups = positions / list.group;
        check_words("group scores", scores, groups)?;
        // The kernel adds smaller counts to positions in 32 bits.
        count("twice the positions", positions.saturating_mul(2))?;
        let params = ChooseParams {
            groups: groups as u32,
            keep: list.keep as u32,
            group: list.group as u32,
            tail: (positions % list.group) as u32,
        };
        enc.set_compute_pipeline_state(&self.choose);
        bind(enc, 0, scores);
        bind(enc, 1, &list.buffer);
        scalar(enc, 2, &params);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(GROUP_THREADS, 1, 1));
        Ok(())
    }

    /// Encode `softmax(scale * query . keys) * values` over the listed positions for every head.
    /// `queries` and `output` hold `[heads, width]` f32 values.
    ///
    /// A head is zero if the history holds none of the listed positions, if one of its scores is NaN
    /// or positive infinity, or if all of them are negative infinity.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a buffer is too short, if `output` is also an input, or
    /// if the sizes are not valid.
    pub fn encode_attention(
        &self,
        enc: &ComputeCommandEncoderRef,
        sizes: AttentionSizes,
        queries: &Buffer,
        history: History<'_>,
        list: &PositionList,
        output: &Buffer,
    ) -> Result<(), InferenceError> {
        let AttentionSizes {
            heads,
            key_heads,
            width,
            scale,
        } = sizes;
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
        let stored = history
            .positions
            .checked_mul(key_heads)
            .and_then(|heads| heads.checked_mul(width));
        let bytes = self.format.bytes();
        let values = elements("attention queries", heads, width, invalid)?;
        let reads = [
            At::from(history.keys).check("attention keys", stored, bytes)?,
            At::from(history.values).check("attention values", stored, bytes)?,
            At::from(queries).check("attention queries", Some(values), 4)?,
        ];
        let written = At::from(output).check("attention output", Some(values), 4)?;
        for read in reads {
            check_apart("attention output and input", read, written)?;
        }
        let params = ChosenParams {
            length: list.length as u32,
            stored: count("positions", history.positions)?,
            key_heads: count("key heads", key_heads)?,
            heads_per_key: count("heads", heads / key_heads)?,
            width: width as u32,
            scale,
        };
        enc.set_compute_pipeline_state(&self.attention);
        bind(enc, 0, queries);
        bind(enc, 1, history.keys);
        bind(enc, 2, history.values);
        bind(enc, 3, &list.buffer);
        bind(enc, 4, output);
        scalar(enc, 5, &params);
        enc.dispatch_thread_groups(
            MTLSize::new(heads as u64, 1, 1),
            MTLSize::new(GROUP_THREADS, 1, 1),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
