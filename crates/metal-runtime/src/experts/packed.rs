//! Single-token projections from alternating gate and up rows. The slot
//! table follows the matrices. Bias and multipliers follow the expert id.

use super::*;
use crate::{SIMD_LANES, elements, simd_pipeline};

/// Byte-addressed code and block-scale matrices for all resident slots.
/// Rows have no padding. Offsets and slot strides may differ between the
/// two streams and need no alignment. Distinct buffers must not alias.
#[derive(Debug, Clone)]
pub struct PackedSlots {
    /// E2M1 nibbles or E4M3 bytes in row order.
    pub codes: SlotMatrices,
    /// One scale per block in the same order.
    pub scales: SlotMatrices,
}

/// Encoding shared by both projections of each expert.
#[derive(Debug, Clone, Copy)]
pub enum ExpertEncoding<'a> {
    /// E2M1 pairs, one UE4M3 scale per 16 values, and a pair of
    /// `[gate_up, down]` multipliers per expert, in expert id order.
    Nvfp4(&'a [[f32; 2]]),
    /// E4M3 values with an E8M0 scale per 32 values.
    Mxfp8,
}

/// Geometry and function of a biased sigmoid route with capped gate and up.
#[derive(Debug, Clone, Copy)]
pub struct CappedOptions {
    /// Intermediate values per expert.
    pub width: usize,
    /// Matrices resident per projection.
    pub slots: usize,
    /// Experts chosen per token.
    pub chosen: usize,
    /// Scale applied after normalizing the chosen scores.
    pub route_scale: f32,
    /// Softcap on the gate projection, excluding the sigmoid.
    pub gate_cap: f32,
    /// Softcap on the up projection.
    pub up_cap: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
struct CappedParams {
    hidden: u32,
    width: u32,
    chosen: u32,
    add: u32,
    gate_cap: f32,
    up_cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct PackedSlotLayout {
    codes: u64,
    scales: u64,
    code_stride: u64,
    scale_stride: u64,
}

impl PackedSlots {
    fn layout(&self) -> PackedSlotLayout {
        PackedSlotLayout {
            codes: self.codes.offset,
            scales: self.scales.offset,
            code_stride: self.codes.stride,
            scale_stride: self.scales.stride,
        }
    }
}

/// Two packed projections with a capped activation. Construct with
/// [`ExpertLayer::packed`].
#[derive(Debug)]
pub struct CappedExperts {
    gate_up: PackedSlots,
    down: PackedSlots,
    factors: Buffer,
    route_scale: f32,
    nvfp4: bool,
    params: CappedParams,
}

impl CappedExperts {
    fn spans(&self, slots: usize) -> Result<[Span<'_>; 4], InferenceError> {
        let values = u64::from(self.params.hidden) * u64::from(self.params.width);
        let (codes, scales) = if self.nvfp4 {
            (values / 2, values / 16)
        } else {
            (values, values / 32)
        };
        Ok([
            self.gate_up
                .codes
                .byte_span("gate/up codes", slots, 2 * codes)?,
            self.gate_up
                .scales
                .byte_span("gate/up scales", slots, 2 * scales)?,
            self.down.codes.byte_span("down codes", slots, codes)?,
            self.down.scales.byte_span("down scales", slots, scales)?,
        ])
    }
}

impl ExpertLayer<CappedExperts> {
    /// Build a layer from a router with one row per expert, one selection bias
    /// per expert and two projections per slot. The first alternates gate and
    /// up rows (`2 * width` by hidden), the second is hidden by `width`.
    /// As in [`crate::packed`], the loader must validate the stored block bytes.
    /// The first experts occupy the slots in order until [`Self::set_slot`].
    ///
    /// # Errors
    ///
    /// Rejects invalid counts or byte ranges, incomplete blocks, negative or
    /// nonfinite multipliers, nonpositive or non-normal caps or route scale,
    /// overflowing cap products and allocation failures.
    pub fn packed(
        device: &Device,
        router: DenseMatrix,
        options: CappedOptions,
        bias: &[f32],
        [gate_up, down]: [PackedSlots; 2],
        encoding: ExpertEncoding<'_>,
    ) -> Result<Self, InferenceError> {
        let [experts, hidden] = router.sides();
        let CappedOptions {
            width,
            slots,
            chosen,
            route_scale,
            gate_cap,
            up_cap,
        } = options;
        let params = RouteParams::new(&router, chosen, slots, hidden)?;
        let nvfp4 = matches!(encoding, ExpertEncoding::Nvfp4(_));
        let block = if nvfp4 { 16 } else { 32 };
        if width == 0 || !hidden.is_multiple_of(block) || !width.is_multiple_of(block) {
            return Err(invalid(format!(
                "packed experts need whole {block}-value blocks on both sides"
            )));
        }
        // The shader indexes a pair of matrix rows in u32. This bound and
        // hidden >= 16 also cover rank * width and the final lane increment.
        let rows = elements("gate/up rows", 2, width, invalid)?;
        elements("gate/up matrix", rows, hidden, invalid)?;
        if [route_scale, gate_cap, up_cap]
            .iter()
            .any(|&v| !v.is_normal() || v < 0.0)
            || !(gate_cap * up_cap).is_finite()
        {
            return Err(invalid("invalid expert caps or route scale".into()));
        }
        if bias.len() != experts {
            return Err(invalid("expected a selection bias per expert".into()));
        }
        let multipliers = match encoding {
            ExpertEncoding::Nvfp4(values) => {
                if values.len() != experts
                    || values
                        .iter()
                        .flatten()
                        .any(|m| !m.is_finite() || m.is_sign_negative())
                {
                    return Err(invalid(
                        "expected two finite nonnegative multipliers per expert".into(),
                    ));
                }
                Some(values)
            }
            ExpertEncoding::Mxfp8 => None,
        };
        let mut factors = Vec::with_capacity(3 * experts);
        for (id, &selection) in bias.iter().enumerate() {
            let [first, second] = multipliers.map_or([1.0; 2], |m| m[id]);
            factors.extend([selection.to_bits(), first.to_bits(), second.to_bits()]);
        }
        let bank = CappedExperts {
            gate_up,
            down,
            factors: words(device, "expert factors", &factors)?,
            route_scale,
            nvfp4,
            params: CappedParams {
                hidden: hidden as u32,
                width: width as u32,
                chosen: params.chosen,
                add: 0,
                gate_cap,
                up_cap,
            },
        };
        bank.spans(slots)?;
        Self::from_bank(device, slots, bank, router, params)
    }
}

/// Four dispatches per token, independent of the number of chosen experts.
pub struct PackedExpertKernels {
    dense: GemvDense,
    route: ComputePipelineState,
    nvfp4: [ComputePipelineState; 2],
    mxfp8: [ComputePipelineState; 2],
}

impl PackedExpertKernels {
    /// Compile the variants from a library with [`crate::msl::GEMV_DENSE`],
    /// [`crate::msl::PACKED_EXPERTS`] and its prerequisites, with fast math off.
    ///
    /// # Errors
    ///
    /// Returns an error for missing kernels or unsupported thread configurations.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let pair = |first: &str, second: &str| -> Result<_, InferenceError> {
            Ok([
                simd_pipeline(device, library, first, SIMD_LANES, runtime)?,
                simd_pipeline(device, library, second, 4 * SIMD_LANES, runtime)?,
            ])
        };
        Ok(Self {
            dense: GemvDense::new(device, library, runtime)?,
            route: make_pipeline(
                device,
                library,
                "expert_biased_route",
                ROUTE_THREADS,
                runtime,
            )?,
            nvfp4: pair("expert_first_nvfp4", "expert_second_nvfp4")?,
            mxfp8: pair("expert_first_mxfp8", "expert_second_mxfp8")?,
        })
    }

    /// Encode one token on a serial encoder. A missing slot invalidates the
    /// entire output and increments [`ExpertRoute::missing`].
    ///
    /// # Errors
    ///
    /// Encodes nothing on a route size mismatch, a short buffer, scratch
    /// aliasing either vector or any write to a weight.
    pub fn encode_layer(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &ExpertLayer<CappedExperts>,
        route: &ExpertRoute,
        vectors: ExpertVectors<'_>,
        output: ExpertOutput,
    ) -> Result<(), InferenceError> {
        let bank = &layer.bank;
        let mut p = bank.params;
        p.add = u32::from(output == ExpertOutput::Add);
        ExpertVectors::check_count(route, p.chosen as usize)?;
        let scratch = (p.width as usize * route.chosen).max(layer.params.experts as usize);
        let written = vectors.written(p.hidden as usize, scratch)?;
        let [a, b, c, d] = bank.spans(layer.slot_count)?;
        ExpertVectors::check_weights(written, [layer.router.span()?, a, b, c, d])?;

        self.dense
            .encode(enc, &layer.router, vectors.input, vectors.inner)?;
        self.choose(enc, layer, vectors.inner, &route.buffer, 1);
        let [first, second] = if bank.nvfp4 { &self.nvfp4 } else { &self.mxfp8 };
        for (pipeline, matrices, src, dst, grid, threads) in [
            (
                first,
                &bank.gate_up,
                vectors.input,
                vectors.inner,
                MTLSize::new(p.width.into(), p.chosen.into(), 1),
                SIMD_LANES,
            ),
            (
                second,
                &bank.down,
                vectors.inner,
                vectors.output,
                MTLSize::new((p.hidden / 2).into(), 1, 1),
                4 * SIMD_LANES,
            ),
        ] {
            enc.set_compute_pipeline_state(pipeline);
            bind(enc, 0, src);
            bind(enc, 1, &matrices.codes.buffer);
            bind(enc, 2, &matrices.scales.buffer);
            bind(enc, 3, &bank.factors);
            bind(enc, 4, &route.buffer);
            bind(enc, 5, dst);
            scalar(enc, 6, &matrices.layout());
            scalar(enc, 7, &p);
            enc.dispatch_thread_groups(grid, MTLSize::new(threads, 1, 1));
        }
        Ok(())
    }

    fn choose(
        &self,
        enc: &ComputeCommandEncoderRef,
        layer: &ExpertLayer<CappedExperts>,
        scores: &Buffer,
        routes: &Buffer,
        count: u32,
    ) {
        bind(enc, 4, &layer.bank.factors);
        scalar(enc, 5, &layer.bank.route_scale);
        rank_rows(enc, &self.route, layer, scores, routes, count);
    }
}

#[cfg(test)]
mod tests;
