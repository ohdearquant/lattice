//! The grouped step of experts without a gate.

use super::*;

impl<'a> From<&'a ExpertLayer<SquaredExperts>> for Weights<'a> {
    fn from(layer: &'a ExpertLayer<SquaredExperts>) -> Self {
        let bank = &layer.bank.bank;
        Self {
            gate: None,
            up: &bank.up,
            down: &bank.down,
            hidden: bank.hidden,
            width: bank.width,
            slots: bank.slots,
            rounds: bank.rounds,
            router: &layer.router,
            choice: Choice::Biased(layer),
        }
    }
}

impl ExpertBatch {
    /// The same as [`new`](Self::new) for a layer of experts without a gate.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported dimensions, overflow or a failed allocation.
    pub fn squared(
        device: &Device,
        layer: &ExpertLayer<SquaredExperts>,
        capacity: usize,
    ) -> Result<Self, InferenceError> {
        Self::allocate(device, Shape::new(layer, capacity)?, None)
    }
}

/// [`GroupedExperts`] for a layer of experts without a gate that chooses by a biased score.
pub struct GroupedSquaredExperts(GroupedExperts);

impl GroupedSquaredExperts {
    /// Build from a library compiled with fast math off that contains
    /// [GEMV_Q4](crate::msl::GEMV_Q4), [GEMV_DENSE](crate::msl::GEMV_DENSE),
    /// [EXPERTS](crate::msl::EXPERTS), [BIASED_ROUTE](crate::msl::BIASED_ROUTE),
    /// [GEMM](crate::msl::GEMM) and [GROUPED_EXPERTS](crate::msl::GROUPED_EXPERTS), in order.
    ///
    /// # Errors
    ///
    /// Returns an error if a kernel is absent or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let first = ["expert_squared_1", "expert_squared_8", "expert_squared_32"];
        GroupedExperts::build(device, library, runtime, "expert_biased_route", first).map(Self)
    }

    /// Multiply on the matrix units in the steps of batches that
    /// [round their inputs](ExpertBatch::round_inputs), with banks that
    /// [round their weights](SquaredBank::round_weights).
    ///
    /// # Errors
    ///
    /// Returns an error if the device cannot run a kernel.
    pub fn with_half(
        mut self,
        device: &Device,
        kernels: &HalfGemmQ4,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let half = kernels.experts.squared(device, &kernels.library, runtime)?;
        self.0.half = Some(half);
        Ok(self)
    }

    /// Encode all `count` input rows, as [`GroupedExperts::encode`] does for experts with a gate.
    ///
    /// # Errors
    ///
    /// Returns an error before the first dispatch for a mismatched batch, an unsupported router,
    /// a short buffer, a write to weights, or scratch that overlaps the input or output.
    pub fn encode(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &ExpertLayer<SquaredExperts>,
        batch: &mut ExpertBatch,
        vectors: ExpertVectors<'_>,
        output: ExpertOutput,
        count: usize,
    ) -> Result<(), InferenceError> {
        self.0.run(enc, layer, batch, vectors, output, count)
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
