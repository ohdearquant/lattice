//! One step of a mixture-of-experts layer: choose experts, multiply their packed matrices and
//! add their weighted outputs.
//!
//! A step takes the same number of dispatches however many experts are chosen, and the CPU does
//! not wait between them. The kernels are in [`msl::EXPERTS`](crate::msl::EXPERTS).
//!
//! The matrices of an expert are found through a slot. While all experts are in memory, the slot
//! of an expert is its id. An expert without a slot is never replaced by another one: the output
//! becomes NaN, and the route read back after the step says which expert was missing.
//!
//! The dispatches of a step read what the ones before them wrote, so a step needs a serial encoder.
//! That is the kind `new_compute_command_encoder` returns.

use lattice_inference_core::InferenceError;
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};

use crate::dense::{DenseMatrix, GemvDense};
use crate::half::blocks_fit;
use crate::q4::{
    Q4_THREADS, Span, check_aligned, check_apart, check_range, check_words, invalid,
    q4_matrix_bytes, q4_pipeline,
};
use crate::{At, bind, make_pipeline, scalar, upload_bytes};

mod grouped;
pub(crate) use grouped::HalfExperts;
pub use grouped::{ExpertBatch, GroupedExperts, GroupedSquaredExperts};
mod packed;
pub use packed::{CappedExperts, CappedOptions, ExpertEncoding, PackedExpertKernels, PackedSlots};
mod squared;
pub use squared::{SquaredBank, SquaredExpertKernels, SquaredExperts};

/// Most experts a router can score.
pub const MAX_EXPERTS: usize = 1024;
/// Most experts one token can use.
pub const MAX_CHOSEN: usize = 16;
const NO_SLOT: u32 = u32::MAX;
const ROUTE_THREADS: u64 = 256;

fn words(device: &Device, label: &str, values: &[u32]) -> Result<Buffer, InferenceError> {
    let bytes: &[u8] = bytemuck::cast_slice(values);
    upload_bytes(device, bytes.len(), label, [Ok(bytes)]).map_err(InferenceError::Inference)
}

/// One matrix for each slot, a fixed distance apart.
#[derive(Debug, Clone)]
pub struct SlotMatrices {
    /// The buffer that holds them.
    pub buffer: Buffer,
    /// Byte offset of the matrix of slot 0.
    pub offset: u64,
    /// Bytes from the matrix of one slot to that of the next.
    pub stride: u64,
}

impl SlotMatrices {
    /// Everything from the matrix of slot 0 to that of the last slot.
    fn span(
        &self,
        name: &str,
        slots: usize,
        rows: usize,
        columns: usize,
    ) -> Result<Span<'_>, InferenceError> {
        let bytes = q4_matrix_bytes(rows, columns)?;
        check_aligned(name, self.offset)?;
        check_aligned(name, self.stride)?;
        self.byte_span(name, slots, bytes)
    }

    fn byte_span(&self, name: &str, slots: usize, bytes: u64) -> Result<Span<'_>, InferenceError> {
        let last = (slots as u64)
            .checked_sub(1)
            .ok_or_else(|| invalid("an expert bank needs at least one slot".into()))?;
        if last > 0 && self.stride < bytes {
            return Err(invalid(format!(
                "{name}: slots {} bytes apart overlap, a matrix has {bytes} bytes",
                self.stride
            )));
        }
        let all = last
            .checked_mul(self.stride)
            .and_then(|distance| distance.checked_add(bytes))
            .ok_or_else(|| invalid(format!("{name}: the size of {slots} slots overflows")))?;
        check_range(name, &self.buffer, self.offset, all)
    }

    /// Whether half precision has a value for each weight of the matrices, of `bytes` bytes each.
    ///
    /// # Safety
    ///
    /// The matrix of every slot lies in the buffer, and nothing writes it during the call.
    unsafe fn fit_half(&self, slots: usize, bytes: u64) -> Result<bool, InferenceError> {
        let mut fit = true;
        for slot in 0..slots as u64 {
            let at = At {
                buffer: &self.buffer,
                offset: self.offset + slot * self.stride,
            };
            // SAFETY: the caller vouches for both.
            fit &= unsafe { blocks_fit(at, bytes) }?;
        }
        Ok(fit)
    }
}

/// The 4-bit matrices of the experts that are in memory.
///
/// An expert maps `x` to `down * (silu(gate * x) * (up * x))`.
#[derive(Debug, Clone)]
pub struct ExpertBank {
    gate: SlotMatrices,
    up: SlotMatrices,
    down: SlotMatrices,
    hidden: u32,
    width: u32,
    slots: usize,
    /// Whether grouped products may round the weights to half precision.
    rounds: bool,
}

impl ExpertBank {
    /// `gate` and `up` hold matrices of `width` rows and `hidden` columns, `down` holds matrices of
    /// `hidden` rows and `width` columns.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no slot, if a side is not a multiple of the block size, if an
    /// offset or a stride is not a multiple of 4, if slots overlap, or if a matrix does not lie in
    /// its buffer.
    pub fn new(
        [hidden, width]: [usize; 2],
        slots: usize,
        gate: SlotMatrices,
        up: SlotMatrices,
        down: SlotMatrices,
    ) -> Result<Self, InferenceError> {
        gate.span("expert gate", slots, width, hidden)?;
        up.span("expert up", slots, width, hidden)?;
        down.span("expert down", slots, hidden, width)?;
        Ok(Self {
            gate,
            up,
            down,
            hidden: hidden as u32,
            width: width as u32,
            slots,
            rounds: false,
        })
    }

    /// Let [`GroupedExperts`] round the weights to half precision if it has a value for each of
    /// them, and return whether it has. The slots must not get weights without one afterwards:
    /// their products would be infinities.
    ///
    /// # Errors
    ///
    /// Returns an error if a matrix is not in shared memory.
    ///
    /// # Safety
    ///
    /// No submitted command or other thread may write the matrices during the call.
    pub unsafe fn round_weights(&mut self) -> Result<bool, InferenceError> {
        let (hidden, width) = (self.hidden as usize, self.width as usize);
        let first = q4_matrix_bytes(width, hidden)?;
        let down = q4_matrix_bytes(hidden, width)?;
        let mut fit = true;
        for (matrices, bytes) in [(&self.gate, first), (&self.up, first), (&self.down, down)] {
            // SAFETY: `new` checked that the matrix of every slot lies in the buffer, and the
            // caller keeps every writer away.
            fit &= unsafe { matrices.fit_half(self.slots, bytes) }?;
        }
        self.rounds = fit;
        Ok(fit)
    }
}

/// A layer that chooses experts for each token.
#[derive(Debug)]
pub struct ExpertLayer<B = ExpertBank> {
    bank: B,
    slot_count: usize,
    router: DenseMatrix,
    slots: Buffer,
    params: RouteParams,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
struct RouteParams {
    experts: u32,
    chosen: u32,
}

impl ExpertLayer {
    /// `router` has one row of `hidden` values for each expert, and `chosen` experts run for each
    /// token. The first experts take the slots of `bank` in order.
    ///
    /// # Errors
    ///
    /// Returns an error if a count is out of range, if the rows of `router` have another length, or
    /// if the slot table cannot be allocated.
    pub fn new(
        device: &Device,
        bank: ExpertBank,
        router: DenseMatrix,
        chosen: usize,
    ) -> Result<Self, InferenceError> {
        let params = RouteParams::new(&router, chosen, bank.slots, bank.hidden as usize)?;
        Self::from_bank(device, bank.slots, bank, router, params)
    }
}

impl RouteParams {
    fn new(
        router: &DenseMatrix,
        chosen: usize,
        slots: usize,
        hidden: usize,
    ) -> Result<Self, InferenceError> {
        let [experts, columns] = router.sides();
        if experts > MAX_EXPERTS || chosen == 0 || chosen > MAX_CHOSEN.min(experts) {
            return Err(invalid(format!(
                "cannot choose {chosen} of {experts} experts: the limits are {MAX_CHOSEN} of {MAX_EXPERTS}"
            )));
        }
        if slots > experts {
            return Err(invalid(format!(
                "{slots} slots are more than the {experts} experts"
            )));
        }
        if columns != hidden {
            return Err(invalid(format!(
                "a router with {columns} columns cannot score inputs of {hidden} values"
            )));
        }
        Ok(Self {
            experts: experts as u32,
            chosen: chosen as u32,
        })
    }
}

impl<B> ExpertLayer<B> {
    fn from_bank(
        device: &Device,
        slot_count: usize,
        bank: B,
        router: DenseMatrix,
        params: RouteParams,
    ) -> Result<Self, InferenceError> {
        let table: Vec<u32> = (0..params.experts)
            .map(|id| {
                if (id as usize) < slot_count {
                    id
                } else {
                    NO_SLOT
                }
            })
            .collect();
        Ok(Self {
            router,
            slots: words(device, "expert slots", &table)?,
            params,
            slot_count,
            bank,
        })
    }

    /// Record where the matrices of `expert` are, or that they are not in memory.
    ///
    /// Call it only while no submitted step uses this layer.
    ///
    /// # Errors
    ///
    /// Returns an error if the expert or the slot does not exist.
    pub fn set_slot(&mut self, expert: usize, slot: Option<usize>) -> Result<(), InferenceError> {
        let (experts, slots) = (self.params.experts as usize, self.slot_count);
        if expert >= experts || slot.is_some_and(|slot| slot >= slots) {
            return Err(invalid(format!(
                "expert {expert} cannot take slot {slot:?}: there are {experts} experts and {slots} slots"
            )));
        }
        let value = slot.map_or(NO_SLOT, |slot| slot as u32);
        // SAFETY: the table was allocated with one initialized u32 for each expert and `expert` is
        // below their number. The caller keeps the GPU off the table during this call.
        unsafe { self.slots.contents().cast::<u32>().add(expert).write(value) };
        Ok(())
    }
}

/// An expert that runs for every token, weighted by `sigmoid(gate * x)`.
#[derive(Debug)]
pub struct GatedExpert {
    bank: ExpertBank,
    gate: DenseMatrix,
}

impl GatedExpert {
    /// The expert in slot 0 of `bank`. `gate` is one row of `hidden` values.
    ///
    /// # Errors
    ///
    /// Returns an error if `gate` has other sides.
    pub fn new(bank: ExpertBank, gate: DenseMatrix) -> Result<Self, InferenceError> {
        let [rows, columns] = gate.sides();
        if [rows, columns] != [1, bank.hidden as usize] {
            return Err(invalid(format!(
                "a gate of {rows} by {columns} cannot score inputs of {} values",
                bank.hidden
            )));
        }
        Ok(Self { bank, gate })
    }
}

/// An expert chosen for a token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChosenExpert {
    /// Expert id.
    pub id: usize,
    /// Factor of its output.
    pub weight: f32,
    /// Where its matrices were read, or `None` if they were not in memory.
    pub slot: Option<usize>,
}

/// The experts chosen by one step, written by the GPU.
#[derive(Debug)]
pub struct ExpertRoute {
    buffer: Buffer,
    chosen: usize,
}

// Only for initialized route and work buffers, after the GPU writes complete.
fn route_words(buffer: &Buffer, start: usize, count: usize) -> &[u32] {
    let words = buffer.length() as usize / size_of::<u32>();
    assert!(start <= words && count <= words - start);
    // SAFETY: callers use aligned shared storage, wait for the last writer and
    // supply a range inside the buffer as checked above.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<u32>().add(start), count) }
}

fn read_choices(words: &[u32], chosen: usize) -> Vec<ChosenExpert> {
    (0..chosen)
        .map(|rank| ChosenExpert {
            id: words[rank] as usize,
            weight: f32::from_bits(words[chosen + rank]),
            slot: match words[2 * chosen + rank] {
                NO_SLOT => None,
                slot => Some(slot as usize),
            },
        })
        .collect()
}

impl ExpertRoute {
    /// Room for `chosen` experts.
    ///
    /// # Errors
    ///
    /// Returns an error if the count is out of range or the buffer cannot be allocated.
    pub fn new(device: &Device, chosen: usize) -> Result<Self, InferenceError> {
        if chosen == 0 || chosen > MAX_CHOSEN {
            return Err(invalid(format!(
                "a route holds 1 to {MAX_CHOSEN} experts, not {chosen}"
            )));
        }
        Ok(Self {
            buffer: words(device, "expert route", &vec![0; 3 * chosen + 1])?,
            chosen,
        })
    }

    /// The chosen experts, best first. Call it after the step has completed.
    pub fn read(&self) -> Vec<ChosenExpert> {
        read_choices(route_words(&self.buffer, 0, 3 * self.chosen), self.chosen)
    }

    /// How many chosen experts were not in memory. A nonzero count invalidates the output.
    /// Call it after the step has completed.
    pub fn missing(&self) -> usize {
        route_words(&self.buffer, 3 * self.chosen, 1)[0] as usize
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct ExpertParams {
    gate_stride: u64,
    up_stride: u64,
    down_stride: u64,
    hidden: u32,
    width: u32,
    chosen: u32,
    add: u32,
}

impl ExpertParams {
    fn new(
        [gate_stride, up_stride, down_stride]: [u64; 3],
        [hidden, width]: [u32; 2],
        chosen: u32,
        output: ExpertOutput,
    ) -> Self {
        Self {
            gate_stride,
            up_stride,
            down_stride,
            hidden,
            width,
            chosen,
            add: u32::from(output == ExpertOutput::Add),
        }
    }
}

/// What a step does with the values already in its output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertOutput {
    /// Replace them.
    Replace,
    /// Start from them and add the experts, best first.
    Add,
}

/// The vectors of a step. `inner` is scratch space and must be a buffer of its own. `output` may be
/// the same buffer as `input`.
#[derive(Clone, Copy)]
pub struct ExpertVectors<'a> {
    /// `hidden` f32 values.
    pub input: &'a Buffer,
    /// Room for `chosen * width` f32 values, and for as many as the layer has experts.
    pub inner: &'a Buffer,
    /// Room for `hidden` f32 values.
    pub output: &'a Buffer,
}

impl ExpertVectors<'_> {
    /// Each row of `scoring` gives one score, kept in the scratch space until the experts run.
    fn check(
        &self,
        bank: &ExpertBank,
        scoring: &DenseMatrix,
        route: &ExpertRoute,
        chosen: usize,
    ) -> Result<(), InferenceError> {
        Self::check_count(route, chosen)?;
        let [scores, _] = scoring.sides();
        let (hidden, width) = (bank.hidden as usize, bank.width as usize);
        let written = self.written(hidden, scores.max(chosen * width))?;
        let weights = [
            scoring.span()?,
            bank.gate.span("expert gate", bank.slots, width, hidden)?,
            bank.up.span("expert up", bank.slots, width, hidden)?,
            bank.down.span("expert down", bank.slots, hidden, width)?,
        ];
        Self::check_weights(written, weights)
    }

    fn check_count(route: &ExpertRoute, chosen: usize) -> Result<(), InferenceError> {
        if route.chosen != chosen {
            return Err(invalid(format!(
                "the route has room for {} experts, the step chooses {chosen}",
                route.chosen
            )));
        }
        Ok(())
    }

    /// Check vectors of `words` values and scratch space for `scratch`, and return the places that
    /// a step writes.
    fn written(&self, words: usize, scratch: usize) -> Result<[Span<'_>; 2], InferenceError> {
        let input = check_words("expert input", self.input, words)?;
        let inner = check_words("expert scratch", self.inner, scratch)?;
        let output = check_words("expert output", self.output, words)?;
        check_apart("expert input and scratch", input, inner)?;
        check_apart("expert scratch and output", inner, output)?;
        Ok([inner, output])
    }

    fn check_weights<const N: usize>(
        written: [Span<'_>; 2],
        weights: [Span<'_>; N],
    ) -> Result<(), InferenceError> {
        for weights in weights {
            for written in written {
                check_apart("expert weights and a written vector", weights, written)?;
            }
        }
        Ok(())
    }
}

fn rank_rows<B>(
    enc: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    layer: &ExpertLayer<B>,
    scores: &Buffer,
    routes: &Buffer,
    count: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    bind(enc, 0, scores);
    bind(enc, 1, &layer.slots);
    bind(enc, 2, routes);
    scalar(enc, 3, &layer.params);
    enc.dispatch_thread_groups(
        MTLSize::new(count.into(), 1, 1),
        MTLSize::new(ROUTE_THREADS, 1, 1),
    );
}

/// What a choice by sigmoid scores reads besides the scores.
#[derive(Debug)]
struct BiasedRoute {
    /// Three values for each expert: the bias that only the ranking sees, and a factor for each of
    /// its two products.
    factors: Buffer,
    /// Factor of the normalized weights.
    scale: f32,
}

impl BiasedRoute {
    fn new(
        device: &Device,
        experts: u32,
        bias: &[f32],
        products: Option<&[[f32; 2]]>,
        scale: f32,
    ) -> Result<Self, InferenceError> {
        if !scale.is_normal() || scale < 0.0 {
            return Err(invalid(format!("invalid expert route scale {scale}")));
        }
        if bias.len() != experts as usize {
            return Err(invalid("expected a selection bias per expert".into()));
        }
        let factors: Vec<u32> = bias
            .iter()
            .enumerate()
            .flat_map(|(id, &bias)| {
                let [first, second] = products.map_or([1.0; 2], |products| products[id]);
                [bias, first, second].map(f32::to_bits)
            })
            .collect();
        Ok(Self {
            factors: words(device, "expert factors", &factors)?,
            scale,
        })
    }

    fn pipeline(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<ComputePipelineState, InferenceError> {
        make_pipeline(
            device,
            library,
            "expert_biased_route",
            ROUTE_THREADS,
            runtime,
        )
    }

    /// Choose for `count` rows of scores.
    fn encode<B>(
        &self,
        enc: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        layer: &ExpertLayer<B>,
        [scores, routes]: [&Buffer; 2],
        count: u32,
    ) {
        bind(enc, 4, &self.factors);
        scalar(enc, 5, &self.scale);
        rank_rows(enc, pipeline, layer, scores, routes, count);
    }
}

/// The kernels of a step.
pub struct ExpertKernels {
    dense: GemvDense,
    route: ComputePipelineState,
    gate: ComputePipelineState,
    first: ComputePipelineState,
    second: ComputePipelineState,
}

impl ExpertKernels {
    /// Build the kernels from a library that contains
    /// [`msl::GEMV_DENSE`](crate::msl::GEMV_DENSE), and [`msl::GEMV_Q4`](crate::msl::GEMV_Q4)
    /// followed by [`msl::EXPERTS`](crate::msl::EXPERTS).
    ///
    /// # Errors
    ///
    /// Returns an error if the library lacks a kernel or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            dense: GemvDense::new(device, library, runtime)?,
            route: make_pipeline(device, library, "expert_route", ROUTE_THREADS, runtime)?,
            gate: make_pipeline(device, library, "expert_gate", 1, runtime)?,
            first: q4_pipeline(device, library, "expert_first_q4", runtime)?,
            second: q4_pipeline(device, library, "expert_second_q4", runtime)?,
        })
    }

    /// Encode one step of `layer`: four dispatches. `route` receives the chosen experts.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a buffer is too short, if the scratch buffer is also
    /// the input or the output, if the step would write to its weights, or if `route` has room for
    /// another number of experts than the layer chooses.
    pub fn encode_layer(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &ExpertLayer,
        route: &ExpertRoute,
        vectors: ExpertVectors<'_>,
        output: ExpertOutput,
    ) -> Result<(), InferenceError> {
        let chosen = layer.params.chosen as usize;
        vectors.check(&layer.bank, &layer.router, route, chosen)?;
        self.encode_route(enc, layer, [vectors.input, vectors.inner], route)?;
        self.dispatch_products(enc, &layer.bank, route, vectors, output);
        Ok(())
    }

    /// Encode an expert that always runs: four dispatches. `route` receives its weight.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a buffer is too short, if the scratch buffer is also
    /// the input or the output, if the step would write to its weights, or if `route` does not have
    /// room for exactly one expert.
    pub fn encode_gated(
        &self,
        enc: &ComputeCommandEncoderRef,
        expert: &GatedExpert,
        route: &ExpertRoute,
        vectors: ExpertVectors<'_>,
        output: ExpertOutput,
    ) -> Result<(), InferenceError> {
        vectors.check(&expert.bank, &expert.gate, route, 1)?;
        self.dense
            .encode(enc, &expert.gate, vectors.input, vectors.inner)?;
        enc.set_compute_pipeline_state(&self.gate);
        bind(enc, 0, vectors.inner);
        bind(enc, 1, &route.buffer);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));
        self.dispatch_products(enc, &expert.bank, route, vectors, output);
        Ok(())
    }

    /// Score every expert for `input` into `scores`, then choose: two dispatches.
    fn encode_route(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &ExpertLayer,
        [input, scores]: [&Buffer; 2],
        route: &ExpertRoute,
    ) -> Result<(), InferenceError> {
        self.dense.encode(enc, &layer.router, input, scores)?;
        rank_rows(enc, &self.route, layer, scores, &route.buffer, 1);
        Ok(())
    }

    fn dispatch_products(
        &self,
        enc: &ComputeCommandEncoderRef,
        bank: &ExpertBank,
        route: &ExpertRoute,
        vectors: ExpertVectors<'_>,
        output: ExpertOutput,
    ) {
        let strides = [&bank.gate, &bank.up, &bank.down].map(|matrices| matrices.stride);
        let sides = [bank.hidden, bank.width];
        let params = ExpertParams::new(strides, sides, route.chosen as u32, output);
        let threads = MTLSize::new(Q4_THREADS, 1, 1);

        enc.set_compute_pipeline_state(&self.first);
        bind(enc, 0, vectors.input);
        enc.set_buffer(1, Some(&bank.gate.buffer), bank.gate.offset);
        enc.set_buffer(2, Some(&bank.up.buffer), bank.up.offset);
        bind(enc, 3, &route.buffer);
        bind(enc, 4, vectors.inner);
        scalar(enc, 5, &params);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(bank.width), route.chosen as u64, 1),
            threads,
        );

        enc.set_compute_pipeline_state(&self.second);
        bind(enc, 0, vectors.inner);
        enc.set_buffer(1, Some(&bank.down.buffer), bank.down.offset);
        bind(enc, 2, &route.buffer);
        bind(enc, 3, vectors.output);
        scalar(enc, 4, &params);
        enc.dispatch_thread_groups(MTLSize::new(u64::from(bank.hidden / 2), 1, 1), threads);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
