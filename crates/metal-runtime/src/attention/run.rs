//! Attention over the latest positions of a history.
//!
//! A query reads a run of positions that ends with its own. The history is a ring: position `p` is
//! in place `p % capacity`. The kernels are in [`msl::RUN_ATTENTION`](crate::msl::RUN_ATTENTION).
//!
//! [`RunAttention::encode`] encodes two dispatches, and the second reads what the first wrote. It
//! needs a serial encoder, the kind `new_compute_command_encoder` returns.

use std::ops::Range;

use lattice_inference_core::InferenceError;
use metal::{ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};

use super::{AttentionSizes, HistoryFormat, count};
use crate::q4::{check_apart, invalid};
use crate::{At, Constant, SIMD_LANES, constants_pipeline, elements, scalar};

/// Positions that the lanes of a task read together.
const BLOCK: usize = 32;
/// Most tasks that share a run.
const MOST_TASKS: usize = 128;
/// Most query heads of a task. They share a key head.
const MOST_HEADS: usize = 8;

/// What the kernels are built for.
#[derive(Debug, Clone, Copy)]
pub struct RunOptions {
    /// How the history is stored.
    pub format: HistoryFormat,
    /// Scores have a [`DistanceBias`].
    pub bias: bool,
    /// Each query head has a sink, see [`RunQuery::sink`].
    pub sink: bool,
}

/// The latest positions of a history.
#[derive(Clone, Copy)]
pub struct Ring<'a> {
    /// `[capacity, key_heads, width]` in the format of the history.
    pub keys: At<'a>,
    /// Values in the same layout.
    pub values: At<'a>,
    /// Places. Position `p` is in place `p % capacity`.
    pub capacity: usize,
}

/// A term of the score that depends on how far back a position is.
#[derive(Clone, Copy)]
pub struct DistanceBias<'a> {
    /// `[heads, extent]` f32 values. The query's own position has distance 0.
    pub values: At<'a>,
    /// Distances with a bias. Farther positions have none.
    pub extent: usize,
}

/// The vectors of one use of [`RunAttention::encode`].
#[derive(Clone, Copy)]
pub struct RunQuery<'a> {
    /// `[heads, width]` f32 values.
    pub queries: At<'a>,
    /// Given if and only if the kernels are built with [`RunOptions::bias`].
    pub bias: Option<DistanceBias<'a>>,
    /// `[heads]` f32 scores that take part in the softmax and have a value of zero. Given if and
    /// only if the kernels are built with [`RunOptions::sink`].
    pub sink: Option<At<'a>>,
    /// Room for [`RunAttention::part_values`] f32 values. Its content is overwritten.
    pub parts: At<'a>,
    /// `[heads, width]` f32 values.
    pub output: At<'a>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct RunParams {
    length: u32,
    span: u32,
    tasks: u32,
    start: u32,
    capacity: u32,
    key_heads: u32,
    heads_per_key: u32,
    chunks: u32,
    width: u32,
    extent: u32,
    scale: f32,
}

/// Positions of a task and the number of tasks for a run of `length` positions.
fn split(length: usize) -> (usize, usize) {
    let blocks = length.div_ceil(BLOCK);
    let each = blocks.div_ceil(MOST_TASKS);
    (each * BLOCK, blocks.div_ceil(each))
}

/// The kernels for one attention layer.
pub struct RunAttention {
    sizes: AttentionSizes,
    options: RunOptions,
    task_heads: usize,
    parts: ComputePipelineState,
    join: ComputePipelineState,
}

impl RunAttention {
    /// Build the kernels from a library that contains
    /// [`msl::RUN_ATTENTION`](crate::msl::RUN_ATTENTION).
    ///
    /// # Errors
    ///
    /// Returns an error if the sizes are not valid, if the library lacks a kernel or if the device
    /// cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        sizes: AttentionSizes,
        options: RunOptions,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        sizes.check()?;
        let few = sizes.heads / sizes.key_heads <= MOST_HEADS / 2;
        let task_heads = if few { MOST_HEADS / 2 } else { MOST_HEADS };
        // A lane holds four values of a head, or eight.
        let groups = sizes.width.div_ceil(4 * SIMD_LANES as usize);
        let constants = [
            (64, Constant::U32(task_heads as u32)),
            (65, Constant::U32(groups as u32)),
            (66, Constant::Bool(options.bias)),
            (67, Constant::Bool(options.sink)),
        ];
        let pipeline =
            |name: &str| constants_pipeline(device, library, name, &constants, SIMD_LANES, runtime);
        let suffix = match options.format {
            HistoryFormat::F16 => "f16",
            HistoryFormat::F32 => "f32",
        };
        Ok(Self {
            sizes,
            options,
            task_heads,
            parts: pipeline(&format!("run_parts_{suffix}"))?,
            join: pipeline("run_join")?,
        })
    }

    /// Tasks that share the query heads of one key head.
    fn chunks(&self) -> usize {
        (self.sizes.heads / self.sizes.key_heads).div_ceil(self.task_heads)
    }

    /// Values that [`RunQuery::parts`] must hold for runs of up to `longest` positions.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernels cannot count the values in 32 bits.
    pub fn part_values(&self, longest: usize) -> Result<usize, InferenceError> {
        let tasks = longest.div_ceil(BLOCK).min(MOST_TASKS);
        // A task leaves the sums of its heads, their best scores and their total weights.
        elements(
            "attention parts",
            (self.sizes.key_heads * self.chunks()).saturating_mul(tasks),
            self.task_heads * (self.sizes.width + 2),
            invalid,
        )
    }

    /// Encode `softmax(scale * query . keys + bias) * values` over `positions` for every head. The
    /// last of them is the query's own.
    ///
    /// A head is zero if one of its scores is NaN or positive infinity, or if all of them are
    /// negative infinity.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if the ring does not hold the positions, if an option is
    /// not given as the kernels were built, if a buffer is too short, if `parts` or `output`
    /// overlaps another buffer, or if keys, values, queries, parts or output do not start at a
    /// multiple of 16 bytes.
    pub fn encode(
        &self,
        enc: &ComputeCommandEncoderRef,
        ring: Ring<'_>,
        positions: Range<usize>,
        query: RunQuery<'_>,
    ) -> Result<(), InferenceError> {
        let AttentionSizes {
            heads,
            key_heads,
            width,
            scale,
        } = self.sizes;
        let RunQuery {
            queries,
            bias,
            sink,
            parts,
            output,
        } = query;
        let length = positions.len();
        // The kernel adds a place and an entry of the run in 32 bits.
        if length == 0 || length > ring.capacity || ring.capacity > i32::MAX as usize {
            return Err(invalid(format!(
                "attention cannot read {length} positions from a ring of {} places",
                ring.capacity
            )));
        }
        if (bias.is_some(), sink.is_some()) != (self.options.bias, self.options.sink) {
            return Err(invalid(
                "attention needs the options that its kernels were built with".into(),
            ));
        }
        if bias.is_some_and(|bias| bias.extent == 0 || bias.extent > i32::MAX as usize) {
            return Err(invalid(
                "a distance bias needs an extent of 1 to 2^31 - 1".into(),
            ));
        }
        for (name, at) in [
            ("keys", ring.keys),
            ("values", ring.values),
            ("queries", queries),
            ("parts", parts),
            ("output", output),
        ] {
            if !at.offset.is_multiple_of(16) {
                return Err(invalid(format!(
                    "attention {name}: {} is not a multiple of 16 bytes",
                    at.offset
                )));
            }
        }
        let bytes = self.options.format.bytes();
        let stored = ring
            .capacity
            .checked_mul(key_heads)
            .and_then(|heads| heads.checked_mul(width));
        let values = elements("attention queries", heads, width, invalid)?;
        let biased =
            |bias: DistanceBias<'_>| elements("distance bias", heads, bias.extent, invalid);
        let reads = [
            Some(ring.keys.check("attention keys", stored, bytes)?),
            Some(ring.values.check("attention values", stored, bytes)?),
            Some(queries.check("attention queries", Some(values), 4)?),
            match bias {
                Some(bias) => {
                    let values = Some(biased(bias)?);
                    Some(bias.values.check("distance bias", values, 4)?)
                }
                None => None,
            },
            match sink {
                Some(sink) => Some(sink.check("attention sinks", Some(heads), 4)?),
                None => None,
            },
        ];
        let room = self.part_values(length)?;
        let between = parts.check("attention parts", Some(room), 4)?;
        let written = output.check("attention output", Some(values), 4)?;
        check_apart("attention parts and output", between, written)?;
        for read in reads.into_iter().flatten() {
            check_apart("attention parts and input", read, between)?;
            check_apart("attention output and input", read, written)?;
        }
        let (span, tasks) = split(length);
        let chunks = self.chunks();
        let params = RunParams {
            length: length as u32,
            span: count("positions of a task", span)?,
            tasks: tasks as u32,
            start: (positions.start % ring.capacity) as u32,
            capacity: ring.capacity as u32,
            key_heads: count("key heads", key_heads)?,
            heads_per_key: count("heads", heads / key_heads)?,
            chunks: count("tasks", chunks)?,
            width: width as u32,
            extent: count("distances", bias.map_or(0, |bias| bias.extent))?,
            scale,
        };
        let threads = MTLSize::new(SIMD_LANES, 1, 1);
        enc.set_compute_pipeline_state(&self.parts);
        queries.bind(enc, 0);
        ring.keys.bind(enc, 1);
        ring.values.bind(enc, 2);
        parts.bind(enc, 3);
        scalar(enc, 4, &params);
        if let Some(bias) = bias {
            bias.values.bind(enc, 5);
        }
        let groups = key_heads * chunks * tasks;
        enc.dispatch_thread_groups(MTLSize::new(groups as u64, 1, 1), threads);
        enc.set_compute_pipeline_state(&self.join);
        parts.bind(enc, 0);
        output.bind(enc, 1);
        scalar(enc, 2, &params);
        if let Some(sink) = sink {
            sink.bind(enc, 3);
        }
        enc.dispatch_thread_groups(MTLSize::new(heads as u64, 1, 1), threads);
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
