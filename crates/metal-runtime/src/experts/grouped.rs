//! Grouped expert products. A row number and its original rank travel together
//! so the last reduction can still run in rank order.

use super::*;
use crate::dense::{DenseFormat, GemmBf16};
use crate::half::{HalfGemmQ4, HalfInputs};
use crate::{At, GemmGroup, simd_pipeline};

mod half;
pub(crate) use half::HalfExperts;
mod squared;
pub use squared::GroupedSquaredExperts;

const WORK_WORDS: usize = 28 + 257 + 512 + 512 + 496;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Shape {
    vectors: u32,
    experts: u32,
    chosen: u32,
    width: u32,
    stripe: u32,
}

impl Shape {
    fn route_words(self) -> usize {
        self.vectors as usize * (3 * self.chosen as usize + 1)
    }

    fn mask_words(self) -> usize {
        self.experts as usize * self.vectors.div_ceil(32) as usize
    }
}

/// How the inputs of an expert are split into tasks, as in the shader's `ExpertTiles`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Tiles {
    most: [u32; 2],
    rows: [u32; 3],
    grid: [u32; 6],
}

impl Tiles {
    /// Those of the FP32 products. A group computes `single` rows of the first product of a
    /// single input.
    fn full(p: Shape, single: u32) -> Self {
        let (first, down) = (p.width / 32, p.stripe / 32);
        Self {
            most: [2, 16],
            rows: [1, 8, 32],
            grid: [p.width / single, first, first, p.stripe / 8, down, down],
        }
    }
}

struct Tables {
    masks: Buffer,
    work: Buffer,
    index: Buffer,
}

struct Grouping {
    ballots: ComputePipelineState,
    jobs: ComputePipelineState,
    indices: ComputePipelineState,
}

impl Grouping {
    fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let make = |name| simd_pipeline(device, library, name, ROUTE_THREADS, runtime);
        Ok(Self {
            ballots: make("expert_ballots")?,
            jobs: make("expert_jobs")?,
            indices: make("expert_indices")?,
        })
    }

    fn ballots(&self, enc: &ComputeCommandEncoderRef, p: Shape, routes: &Buffer, t: &Tables) {
        enc.set_compute_pipeline_state(&self.ballots);
        bind(enc, 0, routes);
        bind(enc, 1, &t.masks);
        scalar(enc, 2, &p);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(p.vectors.div_ceil(32)), 1, 1),
            MTLSize::new(ROUTE_THREADS, 1, 1),
        );
    }

    fn jobs(&self, enc: &ComputeCommandEncoderRef, p: Shape, tiles: Tiles, t: &Tables) {
        enc.set_compute_pipeline_state(&self.jobs);
        bind(enc, 0, &t.masks);
        bind(enc, 1, &t.work);
        scalar(enc, 2, &p);
        scalar(enc, 3, &tiles);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(ROUTE_THREADS, 1, 1));
    }

    fn indices(&self, enc: &ComputeCommandEncoderRef, p: Shape, routes: &Buffer, t: &Tables) {
        enc.set_compute_pipeline_state(&self.indices);
        bind(enc, 0, routes);
        bind(enc, 1, &t.masks);
        bind(enc, 2, &t.work);
        bind(enc, 3, &t.index);
        scalar(enc, 4, &p);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(p.experts.div_ceil(8)), 1, 1),
            MTLSize::new(ROUTE_THREADS, 1, 1),
        );
    }
}

/// Per-layer scratch and last routing choices for a group of tokens.
///
/// Keep each expert in one slot throughout the step. Job ids refer to experts.
pub struct ExpertBatch {
    limit: Shape,
    active: usize,
    routes: Buffer,
    tables: Tables,
    contributions: Buffer,
    rounded: Option<Rounded>,
}

/// The room for rounded vectors, and the fewest rows of a step that uses it.
#[derive(Clone)]
struct Rounded {
    room: HalfInputs,
    fewest: u32,
}

/// How a step chooses its experts and weighs them.
#[derive(Clone, Copy)]
enum Choice<'a> {
    /// The only one, by the sigmoid of its score.
    Gate,
    /// The best scores, by their softmax.
    Softmax(&'a ExpertLayer),
    /// The best biased sigmoids, by their share.
    Biased(&'a ExpertLayer<SquaredExperts>),
}

impl<'a> Choice<'a> {
    /// The counts of a layer that chooses, and its slot table.
    fn table(self) -> Option<(RouteParams, &'a Buffer)> {
        match self {
            Self::Gate => None,
            Self::Softmax(layer) => Some((layer.params, &layer.slots)),
            Self::Biased(layer) => Some((layer.params, &layer.slots)),
        }
    }
}

#[derive(Clone, Copy)]
struct Weights<'a> {
    /// Without one, the first product is squared where it is positive.
    gate: Option<&'a SlotMatrices>,
    up: &'a SlotMatrices,
    down: &'a SlotMatrices,
    hidden: u32,
    width: u32,
    slots: usize,
    rounds: bool,
    router: &'a DenseMatrix,
    choice: Choice<'a>,
}

impl<'a> Weights<'a> {
    fn gated(bank: &'a ExpertBank, router: &'a DenseMatrix, choice: Choice<'a>) -> Self {
        Self {
            gate: Some(&bank.gate),
            up: &bank.up,
            down: &bank.down,
            hidden: bank.hidden,
            width: bank.width,
            slots: bank.slots,
            rounds: bank.rounds,
            router,
            choice,
        }
    }

    fn params(self, chosen: u32, output: ExpertOutput) -> ExpertParams {
        let gate = self.gate.map_or(0, |gate| gate.stride);
        let strides = [gate, self.up.stride, self.down.stride];
        ExpertParams::new(strides, [self.hidden, self.width], chosen, output)
    }

    /// Refuse a step that would write to the weights.
    fn check(self, written: [Span<'_>; 2]) -> Result<(), InferenceError> {
        let (hidden, width) = (self.hidden as usize, self.width as usize);
        ExpertVectors::check_weights(written, [self.router.span()?])?;
        for (name, matrices, rows, columns) in [
            ("expert gate", self.gate, width, hidden),
            ("expert up", Some(self.up), width, hidden),
            ("expert down", Some(self.down), hidden, width),
        ] {
            if let Some(matrices) = matrices {
                let span = matrices.span(name, self.slots, rows, columns)?;
                ExpertVectors::check_weights(written, [span])?;
            }
        }
        Ok(())
    }
}

impl<'a> From<&'a ExpertLayer> for Weights<'a> {
    fn from(layer: &'a ExpertLayer) -> Self {
        Self::gated(&layer.bank, &layer.router, Choice::Softmax(layer))
    }
}

impl<'a> From<&'a GatedExpert> for Weights<'a> {
    fn from(shared: &'a GatedExpert) -> Self {
        Self::gated(&shared.bank, &shared.gate, Choice::Gate)
    }
}

impl Shape {
    fn new<'a>(layer: impl Into<Weights<'a>>, vectors: usize) -> Result<Self, InferenceError> {
        let layer = layer.into();
        let (hidden, width) = (layer.hidden, layer.width);
        let (experts, chosen) = layer
            .choice
            .table()
            .map_or((1, 1), |(params, _)| (params.experts, params.chosen));
        let bad = || {
            invalid(format!(
                "unsupported expert batch {vectors} rows, {chosen} of {experts} experts, {hidden} by {width}"
            ))
        };
        let m = u32::try_from(vectors).map_err(|_| bad())?;
        // The ballot table has 256 producers, each visiting up to eight ranks
        // per row. The first single-row grid has one 128-thread group per column.
        if !(2..=1024).contains(&m)
            || experts > 256
            || chosen > 8
            || hidden.checked_mul(m).is_none()
            || width.checked_mul(chosen * m).is_none()
            || width.checked_mul(Q4_THREADS as u32).is_none()
        {
            return Err(bad());
        }
        if layer.router.format() != DenseFormat::Bf16 {
            return Err(invalid("grouped experts require a BF16 router".into()));
        }
        Ok(Self {
            vectors: m,
            experts,
            chosen,
            width,
            stripe: hidden.min(256),
        })
    }

    fn inner(self) -> usize {
        // Scores are dead once the separate ranking dispatch has finished.
        (self.vectors * self.experts.max(self.chosen * self.width)) as usize
    }
}

impl ExpertBatch {
    /// Allocate reusable tables for 2 to 1,024 rows, at most 256 experts
    /// and up to 8 choices per row. The router must use BF16.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported dimensions, overflow or a failed allocation.
    pub fn new(
        device: &Device,
        layer: &ExpertLayer,
        capacity: usize,
    ) -> Result<Self, InferenceError> {
        let p = Shape::new(layer, capacity)?;
        Self::allocate(device, p, None)
    }

    /// Allocate room for rounded vectors of up to `columns` values. Steps of `fewest` or more rows
    /// with this batch, or with one made from it by [`next_layer`](Self::next_layer) afterwards,
    /// then use the matrix units where [the kernels](GroupedExperts::with_half) and
    /// [the weights](ExpertBank::round_weights) allow it. `columns` covers both the hidden size
    /// and the inner width of all their experts.
    ///
    /// # Errors
    ///
    /// Returns an error if the size overflows or the allocation fails.
    pub fn round_inputs(
        &mut self,
        device: &Device,
        columns: usize,
        fewest: u32,
    ) -> Result<(), InferenceError> {
        let vectors = half::vectors(self.limit.vectors * self.limit.chosen);
        let room = HalfInputs::new(device, vectors as usize, columns)?;
        self.rounded = Some(Rounded { room, fewest });
        Ok(())
    }

    /// Keep a second set of choices and indirect grids for a later, serialized layer.
    /// The ballot, index and product buffers have a single writer across the whole set.
    /// Use the same device and serialize the batches. With a gate, size the routing
    /// record for one shared expert. Otherwise keep the current routing geometry.
    ///
    /// # Errors
    ///
    /// Returns an error if the gate cannot use the shared storage or allocation fails.
    pub fn next_layer(
        &self,
        device: &Device,
        gate: Option<&GatedExpert>,
    ) -> Result<Self, InferenceError> {
        let limit = self.limit;
        let p = match gate {
            Some(gate) => Shape::new(gate, limit.vectors as usize)?,
            None => limit,
        };
        if p.stripe > limit.stripe {
            return Err(invalid("shared expert needs a wider product buffer".into()));
        }
        Self::allocate(device, p, Some(self))
    }

    fn allocate(device: &Device, p: Shape, reuse: Option<&Self>) -> Result<Self, InferenceError> {
        let policy = crate::BufferPolicy {
            zero_length: crate::ZeroLengthPolicy::Exact,
            invalid,
            runtime: InferenceError::Inference,
        };
        let storage = |label, n, source: fn(&Self) -> &Buffer| match reuse {
            Some(previous) => Ok(source(previous).clone()),
            None => crate::allocate(device, n, label, policy),
        };
        let ranks = (p.vectors * p.chosen) as usize;
        Ok(Self {
            limit: p,
            active: 0,
            routes: words(device, "grouped routes", &vec![0; p.route_words()])?,
            tables: Tables {
                masks: storage("expert ballots", p.mask_words(), |a| &a.tables.masks)?,
                work: words(device, "expert grids and tasks", &[u32::MAX; WORK_WORDS])?,
                index: storage("input ranks", ranks.div_ceil(2), |a| &a.tables.index)?,
            },
            contributions: storage("expert contributions", ranks * p.stripe as usize, |a| {
                &a.contributions
            })?,
            rounded: reuse.and_then(|previous| previous.rounded.clone()),
        })
    }

    /// Number of f32 values needed in `ExpertVectors::inner` at capacity.
    pub fn inner_values(&self) -> usize {
        self.limit.inner()
    }

    /// Check every encoded row after completion, without allocating a vector per token.
    ///
    /// # Errors
    ///
    /// Refuses a missing or invalid table, a different row count or an unavailable expert.
    pub fn check_rows(&self, expected: usize) -> Result<(), InferenceError> {
        if expected == 0 || self.active != expected || route_words(&self.tables.work, 0, 4)[3] != 0
        {
            return Err(invalid(format!("invalid expert table for {expected} rows")));
        }
        let k = self.limit.chosen as usize;
        let stride = 3 * k + 1;
        let words = route_words(&self.routes, 0, expected * stride);
        for (i, row) in words.chunks_exact(stride).enumerate() {
            if row[3 * k] != 0
                || row[2 * k..3 * k].contains(&NO_SLOT)
                || row[..k].iter().any(|&id| id >= self.limit.experts)
            {
                return Err(invalid(format!("unavailable expert in row {i}")));
            }
        }
        Ok(())
    }

    /// Read one row in rank order after the command has completed successfully.
    /// A choice without a slot invalidates the whole output of that row.
    ///
    /// # Errors
    ///
    /// Returns an error if the row was not encoded or the expert table is invalid.
    pub fn read(&self, row: usize) -> Result<Vec<ChosenExpert>, InferenceError> {
        if row >= self.active {
            return Err(invalid(format!(
                "no expert row {row} in {} rows",
                self.active
            )));
        }
        let chosen = self.limit.chosen as usize;
        let stride = 3 * chosen + 1;
        if route_words(&self.tables.work, 0, 4)[3] != 0 {
            return Err(invalid("invalid expert table".into()));
        }
        Ok(read_choices(
            route_words(&self.routes, row * stride, stride),
            chosen,
        ))
    }
}

impl GroupedExperts {
    fn step<'a>(
        &'a self,
        layer: impl Into<Weights<'a>>,
        batch: &'a ExpertBatch,
        vectors: ExpertVectors<'a>,
        output: ExpertOutput,
        count: usize,
    ) -> Result<Step<'a>, InferenceError> {
        let layer = layer.into();
        let p = Shape::new(layer, count)?;
        let limit = batch.limit;
        if p.vectors > limit.vectors
            || p.experts != limit.experts
            || p.chosen != limit.chosen
            || p.width != limit.width
            || p.stripe != limit.stripe
        {
            return Err(invalid("workspace does not fit this expert batch".into()));
        }
        layer.check(vectors.written(count * layer.hidden as usize, p.inner())?)?;
        let tile = GemmGroup::router(p.experts as usize, count)?;
        let half = match (&self.half, &batch.rounded) {
            (Some(kernels), Some(Rounded { room, fewest }))
                if layer.rounds && p.vectors >= *fewest =>
            {
                let ranks = p.vectors * p.chosen;
                room.check(half::vectors(ranks), layer.hidden.max(layer.width))?;
                Some((kernels, room))
            }
            _ => None,
        };
        Ok(Step {
            kernels: self,
            layer,
            batch,
            vectors,
            p,
            params: layer.params(p.chosen, output),
            tile,
            half,
        })
    }

    fn run<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: impl Into<Weights<'a>>,
        batch: &mut ExpertBatch,
        vectors: ExpertVectors<'_>,
        output: ExpertOutput,
        count: usize,
    ) -> Result<(), InferenceError> {
        batch.active = 0;
        let layer: Weights<'_> = layer.into();
        self.step(layer, batch, vectors, output, count)?
            .encode(enc)?;
        batch.active = count;
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Slice {
    p: ExpertParams,
    stripe: u32,
    start: u32,
}

/// Kernels of a routed Q4 step for several input vectors.
pub struct GroupedExperts {
    single: GemvDense,
    product: GemmBf16,
    route: ComputePipelineState,
    gate: ComputePipelineState,
    zero_slot: Buffer,
    group: Grouping,
    first: [ComputePipelineState; 3],
    down: [ComputePipelineState; 3],
    reduce: ComputePipelineState,
    half: Option<HalfExperts>,
}

impl GroupedExperts {
    /// Build from [GEMV_Q4](crate::msl::GEMV_Q4), [GEMV_DENSE](crate::msl::GEMV_DENSE),
    /// [EXPERTS](crate::msl::EXPERTS), [GEMM](crate::msl::GEMM) and
    /// [GROUPED_EXPERTS](crate::msl::GROUPED_EXPERTS), in order.
    ///
    /// # Errors
    ///
    /// Returns an error if a kernel is absent or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let first = ["expert_first_1", "expert_first_8", "expert_first_32"];
        Self::build(device, library, runtime, "expert_route", first)
    }

    fn build(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
        route: &str,
        first: [&str; 3],
    ) -> Result<Self, InferenceError> {
        let pipeline = |name| simd_pipeline(device, library, name, Q4_THREADS, runtime);
        Ok(Self {
            single: GemvDense::new(device, library, runtime)?,
            product: GemmBf16::new(device, library, runtime)?,
            route: make_pipeline(device, library, route, ROUTE_THREADS, runtime)?,
            gate: make_pipeline(device, library, "expert_gate", 1, runtime)?,
            zero_slot: words(device, "shared expert slot", &[0])?,
            group: Grouping::new(device, library, runtime)?,
            first: [
                pipeline(first[0])?,
                pipeline(first[1])?,
                pipeline(first[2])?,
            ],
            down: [
                pipeline("expert_down_1")?,
                pipeline("expert_down_8")?,
                pipeline("expert_down_32")?,
            ],
            reduce: pipeline("expert_reduce")?,
            half: None,
        })
    }

    /// Multiply on the matrix units in the steps of batches that
    /// [round their inputs](ExpertBatch::round_inputs).
    #[must_use]
    pub fn with_half(mut self, kernels: &HalfGemmQ4) -> Self {
        self.half = Some(kernels.experts.clone());
        self
    }

    /// Encode all `count` input rows on a serial encoder. Input and output may coincide.
    /// Provide `count * hidden` floats for each and [the scratch size](ExpertBatch::inner_values)
    /// for `vectors.inner`. Do not change slots or reuse this workspace until the commands finish,
    /// except for a later step on the same serial encoder, which overwrites the routes.
    ///
    /// # Errors
    ///
    /// Returns an error before the first dispatch for a mismatched batch, an unsupported router,
    /// a short buffer, a write to weights, or scratch that overlaps the input or output.
    pub fn encode(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &ExpertLayer,
        batch: &mut ExpertBatch,
        vectors: ExpertVectors<'_>,
        output: ExpertOutput,
        count: usize,
    ) -> Result<(), InferenceError> {
        self.run(enc, layer, batch, vectors, output, count)
    }

    /// One always-on expert with a sigmoid gate, over the same row layout.
    /// Feed it the gate record from [`ExpertBatch::next_layer`]. The gate scores
    /// occupy the start of `inner` until selection. This replaces the output.
    ///
    /// # Errors
    ///
    /// Refuses an unsupported shape, mismatched record, short buffer, write to weights
    /// or overlapping vectors before encoding anything.
    pub fn encode_gated(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate: &GatedExpert,
        batch: &mut ExpertBatch,
        vectors: ExpertVectors<'_>,
        count: usize,
    ) -> Result<(), InferenceError> {
        batch.active = 0;
        let step = self.step(gate, batch, vectors, ExpertOutput::Replace, count)?;
        let values = count * gate.bank.hidden as usize;
        check_apart(
            "shared expert input and output",
            check_words("shared input", step.vectors.input, values)?,
            check_words("shared output", step.vectors.output, values)?,
        )?;
        step.encode(enc)?;
        batch.active = count;
        Ok(())
    }
}

struct Step<'a> {
    kernels: &'a GroupedExperts,
    layer: Weights<'a>,
    batch: &'a ExpertBatch,
    vectors: ExpertVectors<'a>,
    p: Shape,
    params: ExpertParams,
    tile: Option<GemmGroup>,
    half: Option<(&'a HalfExperts, &'a HalfInputs)>,
}

impl Step<'_> {
    fn encode(&self, enc: &ComputeCommandEncoderRef) -> Result<(), InferenceError> {
        self.scores(enc)?;
        self.select(enc);
        let (p, t, r) = (self.p, &self.batch.tables, &self.batch.routes);
        let group = &self.kernels.group;
        group.ballots(enc, p, r, t);
        group.jobs(enc, p, self.tiles(), t);
        group.indices(enc, p, r, t);
        if let Some((kernels, room)) = self.half {
            kernels.encode(enc, self, room);
            return Ok(());
        }
        for tier in 0..3 {
            self.first(enc, tier);
        }
        for start in (0..self.layer.hidden).step_by(p.stripe as usize) {
            for tier in 0..3 {
                self.down(enc, tier, start);
            }
            self.reduce(enc, start);
        }
        Ok(())
    }

    fn tiles(&self) -> Tiles {
        match self.half {
            Some(_) => Tiles::half(self.p),
            None => Tiles::full(self.p, if self.layer.gate.is_some() { 1 } else { 2 }),
        }
    }

    fn slots(&self) -> &Buffer {
        let table = self.layer.choice.table();
        table.map_or(&self.kernels.zero_slot, |(_, slots)| slots)
    }

    fn scores(&self, enc: &ComputeCommandEncoderRef) -> Result<(), InferenceError> {
        let Some(tile) = self.tile else {
            return self.single_scores(enc);
        };
        self.kernels.product.encode(
            enc,
            self.layer.router,
            self.vectors.input,
            self.vectors.inner,
            tile,
        )
    }

    fn single_scores(&self, enc: &ComputeCommandEncoderRef) -> Result<(), InferenceError> {
        for row in 0..u64::from(self.p.vectors) {
            let input = At {
                buffer: self.vectors.input,
                offset: row * u64::from(self.layer.hidden) * 4,
            };
            let scores = At {
                buffer: self.vectors.inner,
                offset: row * u64::from(self.p.experts) * 4,
            };
            self.kernels
                .single
                .encode(enc, self.layer.router, input, scores)?;
        }
        Ok(())
    }

    fn select(&self, enc: &ComputeCommandEncoderRef) {
        let (scores, routes, rows) = (self.vectors.inner, &self.batch.routes, self.p.vectors);
        let route = &self.kernels.route;
        match self.layer.choice {
            Choice::Gate => {
                enc.set_compute_pipeline_state(&self.kernels.gate);
                bind(enc, 0, scores);
                bind(enc, 1, routes);
                enc.dispatch_thread_groups(MTLSize::new(rows.into(), 1, 1), MTLSize::new(1, 1, 1));
            }
            Choice::Softmax(layer) => rank_rows(enc, route, layer, scores, routes, rows),
            Choice::Biased(layer) => {
                let biased = &layer.bank.route;
                biased.encode(enc, route, layer, [scores, routes], rows);
            }
        }
    }

    fn slice(&self, start: u32) -> Slice {
        Slice {
            p: self.params,
            stripe: self.p.stripe,
            start,
        }
    }

    fn first(&self, enc: &ComputeCommandEncoderRef, tier: usize) {
        self.dispatch(enc, tier, None);
    }

    fn down(&self, enc: &ComputeCommandEncoderRef, tier: usize, start: u32) {
        self.dispatch(enc, tier, Some(start));
    }

    fn dispatch(&self, enc: &ComputeCommandEncoderRef, tier: usize, start: Option<u32>) {
        let (layer, t) = (self.layer, &self.batch.tables);
        let (stage, pipeline, input, matrix, dest) = if start.is_some() {
            (
                3,
                &self.kernels.down[tier],
                self.vectors.inner,
                layer.down,
                &self.batch.contributions,
            )
        } else {
            (
                0,
                &self.kernels.first[tier],
                self.vectors.input,
                layer.gate.unwrap_or(layer.up),
                self.vectors.inner,
            )
        };
        enc.set_compute_pipeline_state(pipeline);
        bind(enc, 0, input);
        enc.set_buffer(1, Some(&matrix.buffer), matrix.offset);
        enc.set_buffer(2, Some(&layer.up.buffer), layer.up.offset);
        bind(enc, 3, self.slots());
        bind(enc, 4, &t.work);
        bind(enc, 5, &t.index);
        bind(enc, 6, dest);
        scalar(enc, 7, &self.slice(start.unwrap_or(0)));
        self.dispatch_tasks(enc, stage + tier, Q4_THREADS);
    }

    /// Dispatch with the given one of the six grids.
    fn dispatch_tasks(&self, enc: &ComputeCommandEncoderRef, grid: usize, threads: u64) {
        let offset = 16 * (1 + grid) as u64;
        let work = &self.batch.tables.work;
        enc.dispatch_thread_groups_indirect(work, offset, MTLSize::new(threads, 1, 1));
    }

    fn reduce(&self, enc: &ComputeCommandEncoderRef, start: u32) {
        enc.set_compute_pipeline_state(&self.kernels.reduce);
        bind(enc, 0, &self.batch.contributions);
        bind(enc, 1, &self.batch.routes);
        bind(enc, 2, &self.batch.tables.work);
        bind(enc, 3, self.vectors.output);
        scalar(enc, 4, &self.slice(start));
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(self.p.vectors), 1, 1),
            MTLSize::new(Q4_THREADS, 1, 1),
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
