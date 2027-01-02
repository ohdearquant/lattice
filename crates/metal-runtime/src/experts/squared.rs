//! Experts without a gate, chosen for a token by a sigmoid score plus a bias.

use super::*;
use crate::{ELEMENT_THREADS, element_dispatch, elements};

/// The 4-bit matrices of the experts that are in memory.
///
/// An expert maps `x` to `down * max(up * x, 0)^2`.
#[derive(Debug, Clone)]
pub struct SquaredBank {
    pub(super) up: SlotMatrices,
    pub(super) down: SlotMatrices,
    pub(super) hidden: u32,
    pub(super) width: u32,
    pub(super) slots: usize,
    /// Whether grouped products may round the weights to half precision.
    pub(super) rounds: bool,
}

impl SquaredBank {
    /// `up` holds matrices of `width` rows and `hidden` columns, `down` holds matrices of `hidden`
    /// rows and `width` columns.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no slot, if a side is not a multiple of the block size, if an
    /// offset or a stride is not a multiple of 4, if slots overlap, or if a matrix does not lie in
    /// its buffer.
    pub fn new(
        [hidden, width]: [usize; 2],
        slots: usize,
        up: SlotMatrices,
        down: SlotMatrices,
    ) -> Result<Self, InferenceError> {
        up.span("expert up", slots, width, hidden)?;
        down.span("expert down", slots, hidden, width)?;
        Ok(Self {
            up,
            down,
            hidden: hidden as u32,
            width: width as u32,
            slots,
            rounds: false,
        })
    }

    /// Let [`GroupedSquaredExperts`] round the weights to half precision, as
    /// [`ExpertBank::round_weights`] does for experts with a gate.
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
        let mut fit = true;
        for (matrices, [rows, columns]) in
            [(&self.up, [width, hidden]), (&self.down, [hidden, width])]
        {
            let bytes = q4_matrix_bytes(rows, columns)?;
            // SAFETY: `new` checked that the matrix of every slot lies in the buffer, and the
            // caller keeps every writer away.
            fit &= unsafe { matrices.fit_half(self.slots, bytes) }?;
        }
        self.rounds = fit;
        Ok(fit)
    }

    /// Check the vectors of a step with `scratch` values of scratch space, and return the places
    /// it writes.
    fn check<'a>(
        &self,
        vectors: &'a ExpertVectors<'_>,
        scratch: usize,
    ) -> Result<[Span<'a>; 2], InferenceError> {
        let (hidden, width) = (self.hidden as usize, self.width as usize);
        let written = vectors.written(hidden, scratch)?;
        let weights = [
            self.up.span("expert up", self.slots, width, hidden)?,
            self.down.span("expert down", self.slots, hidden, width)?,
        ];
        ExpertVectors::check_weights(written, weights)?;
        Ok(written)
    }
}

/// The experts of a layer that chooses by a biased score. Construct it with
/// [`ExpertLayer::squared`].
#[derive(Debug)]
pub struct SquaredExperts {
    pub(super) bank: SquaredBank,
    pub(super) route: BiasedRoute,
}

impl ExpertLayer<SquaredExperts> {
    /// `router` has one row of `hidden` values for each expert, and `chosen` experts run for each
    /// token: those with the largest `sigmoid(router * x) + bias`. An expert weighs its share of
    /// the chosen sigmoids, without the bias, times `scale`. The first experts take the slots of
    /// `bank` in order.
    ///
    /// # Errors
    ///
    /// Returns an error if a count is out of range, if the rows of `router` have another length, if
    /// `bias` does not have one value for each expert, if `scale` is not a positive normal number,
    /// or if a buffer cannot be allocated.
    pub fn squared(
        device: &Device,
        bank: SquaredBank,
        router: DenseMatrix,
        chosen: usize,
        bias: &[f32],
        scale: f32,
    ) -> Result<Self, InferenceError> {
        let slots = bank.slots;
        let params = RouteParams::new(&router, chosen, slots, bank.hidden as usize)?;
        let route = BiasedRoute::new(device, params.experts, bias, None, scale)?;
        Self::from_bank(
            device,
            slots,
            SquaredExperts { bank, route },
            router,
            params,
        )
    }
}

/// The kernels of the experts of one token.
pub struct SquaredExpertKernels {
    dense: GemvDense,
    route: ComputePipelineState,
    first: ComputePipelineState,
    second: ComputePipelineState,
    square: ComputePipelineState,
}

impl SquaredExpertKernels {
    /// Build the kernels from a library compiled with fast math off that contains
    /// [`msl::GEMV_DENSE`](crate::msl::GEMV_DENSE), and [`msl::GEMV_Q4`](crate::msl::GEMV_Q4)
    /// followed by [`msl::EXPERTS`](crate::msl::EXPERTS),
    /// [`msl::BIASED_ROUTE`](crate::msl::BIASED_ROUTE) and
    /// [`msl::SQUARED_EXPERTS`](crate::msl::SQUARED_EXPERTS).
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
            route: BiasedRoute::pipeline(device, library, runtime)?,
            first: q4_pipeline(device, library, "expert_squared_first_q4", runtime)?,
            second: q4_pipeline(device, library, "expert_second_q4", runtime)?,
            square: make_pipeline(device, library, "expert_square", ELEMENT_THREADS, runtime)?,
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
        layer: &ExpertLayer<SquaredExperts>,
        route: &ExpertRoute,
        vectors: ExpertVectors<'_>,
        output: ExpertOutput,
    ) -> Result<(), InferenceError> {
        let SquaredExperts {
            bank,
            route: biased,
        } = &layer.bank;
        let chosen = layer.params.chosen as usize;
        ExpertVectors::check_count(route, chosen)?;
        // The router writes every score into inner before the chosen experts reuse it.
        let scratch = (chosen * bank.width as usize).max(layer.params.experts as usize);
        let written = bank.check(&vectors, scratch)?;
        ExpertVectors::check_weights(written, [layer.router.span()?])?;
        self.dense
            .encode(enc, &layer.router, vectors.input, vectors.inner)?;
        biased.encode(enc, &self.route, layer, [vectors.inner, &route.buffer], 1);
        self.dispatch_products(enc, bank, route, vectors, output);
        Ok(())
    }

    /// Encode `values = max(values, 0)^2` for `count` values. An expert that runs for every token is
    /// this between the products with its two matrices.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if the buffer is too short.
    pub fn encode_square(
        &self,
        enc: &ComputeCommandEncoderRef,
        values: &Buffer,
        count: usize,
    ) -> Result<(), InferenceError> {
        let count = elements("expert products", count, 1, invalid)?;
        check_words("expert products", values, count)?;
        let count = count as u32;
        enc.set_compute_pipeline_state(&self.square);
        bind(enc, 0, values);
        scalar(enc, 1, &count);
        element_dispatch(enc, count);
        Ok(())
    }

    fn dispatch_products(
        &self,
        enc: &ComputeCommandEncoderRef,
        bank: &SquaredBank,
        route: &ExpertRoute,
        vectors: ExpertVectors<'_>,
        output: ExpertOutput,
    ) {
        let strides = [0, bank.up.stride, bank.down.stride];
        let sides = [bank.hidden, bank.width];
        let params = ExpertParams::new(strides, sides, route.chosen as u32, output);
        let pairs = |rows: u32, ranks: usize| MTLSize::new(u64::from(rows / 2), ranks as u64, 1);
        for (pipeline, source, matrices, target, groups) in [
            (
                &self.first,
                vectors.input,
                &bank.up,
                vectors.inner,
                pairs(bank.width, route.chosen),
            ),
            (
                &self.second,
                vectors.inner,
                &bank.down,
                vectors.output,
                pairs(bank.hidden, 1),
            ),
        ] {
            enc.set_compute_pipeline_state(pipeline);
            bind(enc, 0, source);
            enc.set_buffer(1, Some(&matrices.buffer), matrices.offset);
            bind(enc, 2, &route.buffer);
            bind(enc, 3, target);
            scalar(enc, 4, &params);
            enc.dispatch_thread_groups(groups, MTLSize::new(Q4_THREADS, 1, 1));
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
pub(super) mod tests;
