//! Private weight-ingress validation seam (lattice#800).
//!
//! Weight-loading correctness checks (finite-value scans, shape/extent
//! validation) used to be scattered per-loader with materially different
//! coverage — `SafetensorsFile::get_f32_tensor` validated header bounds and
//! byte length at open time, but silently accepted NaN/Inf in the decoded
//! tensor data itself (lattice#793). This module is the one seam every
//! external-bytes-to-tensor ingestion path in this crate is expected to
//! route through immediately before a tensor view escapes to a caller, so
//! the same class of gap cannot silently reopen at the next loader.
//!
//! Safetensors F32/F16/BF16 and native KHF1 normalize to `f32` before this
//! seam (`SafetensorsFile::get_f32_tensor` widens F16/BF16 before
//! returning); native Q4 files stream their block metadata through it
//! without materializing an additional payload copy. In-memory Q8
//! construction validates its decoded f32 source before quantization and
//! its derived Q8 data/scales before returning, so the seam covers the
//! conversion boundary as a whole. Other payload forms named in
//! lattice#800 are added as their loaders start calling into this seam.

use lattice_inference_core::InferenceError;

#[cfg(test)]
thread_local! {
    static DECODED_F32_FINITE_CHECK_COUNT: std::cell::Cell<usize> = const {
        std::cell::Cell::new(0)
    };
}

#[cfg(test)]
pub(super) fn reset_decoded_f32_finite_check_count() {
    DECODED_F32_FINITE_CHECK_COUNT.set(0);
}

#[cfg(test)]
pub(super) fn decoded_f32_finite_check_count() -> usize {
    DECODED_F32_FINITE_CHECK_COUNT.get()
}

#[cfg(test)]
fn record_decoded_f32_finite_check() {
    DECODED_F32_FINITE_CHECK_COUNT.set(DECODED_F32_FINITE_CHECK_COUNT.get() + 1);
}

/// Sealed carrier for one tensor's ingested payload plus its provenance.
///
/// Construction only happens through the payload-specific constructors, so
/// a call site cannot fabricate an already-"validated" value and skip
/// [`validate_ingested_tensor`].
#[derive(Debug)]
pub struct IngestedTensor<'a> {
    source: &'a str,
    tensor_name: &'a str,
    shape: &'a [usize],
    expected_shape: Option<&'a [usize]>,
    payload: IngestPayload<'a>,
}

#[derive(Debug, Clone, Copy)]
enum IngestPayload<'a> {
    /// Already widened to `f32`. `dtype_label` names the *source* dtype
    /// ("F32", "F16", "BF16") for error messages — the slice itself is
    /// always `f32` by the time it reaches this seam.
    DecodedF32 {
        values: &'a [f32],
        dtype_label: &'static str,
        error_kind: IngressErrorKind,
        /// Set only after widening's reduction has covered every value, avoiding
        /// a second pass over a newly materialized tensor.
        known_finite: bool,
    },
    /// Derived Q8 data and per-row scales.
    Q8 {
        data: &'a [i8],
        scales: &'a [f32],
    },
    NativeQ4 {
        original_len: usize,
        block_count: usize,
    },
    NativeQ4Block(Q4BlockMetadata),
}

#[derive(Debug, Clone, Copy)]
struct Q4BlockMetadata {
    index: usize,
    scale_bits: u16,
    bias_bits: u16,
}

#[derive(Debug, Clone, Copy)]
enum IngressErrorKind {
    InvalidSafetensors,
    InvalidInput,
}

impl IngressErrorKind {
    fn error(self, message: String) -> InferenceError {
        match self {
            Self::InvalidSafetensors => InferenceError::InvalidSafetensors(message),
            Self::InvalidInput => InferenceError::InvalidInput(message),
        }
    }
}

/// Shared provenance, shape, and finite-value validator for one-pass
/// decoders.
///
/// Byte-stream readers reduce raw non-finite markers while materializing
/// each decode group, then use [`Self::finish_f64_materialization`].
/// Narrowing writers use the shared finite-f16 encoder, then call
/// [`Self::observe_finite`] before publishing a completed payload.
pub struct DecodedTensorValidator<'a> {
    source: &'a str,
    tensor_name: &'a str,
    shape: &'a [usize],
    dtype_label: &'static str,
    error_kind: IngressErrorKind,
    numel: usize,
    seen: usize,
}

impl<'a> DecodedTensorValidator<'a> {
    fn new(
        source: &'a str,
        tensor_name: &'a str,
        shape: &'a [usize],
        dtype_label: &'static str,
        error_kind: IngressErrorKind,
        numel: usize,
        decoded_len: usize,
    ) -> Result<Self, InferenceError> {
        if decoded_len != numel {
            return Err(error_kind.error(format!(
                "{source}: tensor {tensor_name} ({dtype_label}) decoded element count \
                 {decoded_len} does not match shape {shape:?} (shape product {numel})",
            )));
        }
        Ok(Self {
            source,
            tensor_name,
            shape,
            dtype_label,
            error_kind,
            numel,
            seen: 0,
        })
    }

    /// Construct a validator for one SafeTensors decode.
    pub fn safetensors(
        source: &'a str,
        tensor_name: &'a str,
        shape: &'a [usize],
        dtype_label: &'static str,
        decoded_len: usize,
    ) -> Result<Self, InferenceError> {
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| {
                InferenceError::InvalidSafetensors(format!(
                    "{source}: tensor {tensor_name} shape {shape:?} overflows usize element count",
                ))
            })?;
        Self::new(
            source,
            tensor_name,
            shape,
            dtype_label,
            IngressErrorKind::InvalidSafetensors,
            numel,
            decoded_len,
        )
    }

    /// Construct a validator for derived values before they are serialized.
    pub fn decoded_input(
        source: &'a str,
        tensor_name: &'a str,
        shape: &'a [usize],
        dtype_label: &'static str,
        decoded_len: usize,
    ) -> Result<Self, InferenceError> {
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| {
                InferenceError::InvalidInput(format!(
                    "{source}: tensor {tensor_name} shape {shape:?} overflows usize element count",
                ))
            })?;
        Self::new(
            source,
            tensor_name,
            shape,
            dtype_label,
            IngressErrorKind::InvalidInput,
            numel,
            decoded_len,
        )
    }

    #[cold]
    pub(crate) fn reject_non_finite_at(&self, index: usize, value: f64) -> InferenceError {
        self.error_kind.error(format!(
            "{}: tensor {} ({}) has non-finite value {value} at element index \
             {} of {} (shape {:?})",
            self.source, self.tensor_name, self.dtype_label, index, self.numel, self.shape,
        ))
    }

    #[cold]
    fn reject_non_finite(&self, value: f64) -> InferenceError {
        self.reject_non_finite_at(self.seen, value)
    }

    pub fn reject_f16_bits(&self, bits: u16) -> InferenceError {
        let value = crate::half_bits::f16_bits_to_f32(bits);
        self.reject_non_finite(value as f64)
    }

    pub fn reject_bf16_bits_at(&self, index: usize, bits: u16) -> InferenceError {
        let value = crate::half_bits::bf16_bits_to_f32(bits);
        self.reject_non_finite_at(index, value as f64)
    }

    #[inline(always)]
    pub fn observe_finite(&mut self) {
        self.seen += 1;
    }

    /// Complete a one-pass f64 materialization whose decode loop reduced
    /// raw non-finite markers without branching. The valid path never
    /// traverses the materialized tensor again; only an already-invalid
    /// input is scanned to recover its first offending index for diagnostics.
    #[inline]
    pub fn finish_f64_materialization(
        self,
        values: &[f64],
        has_non_finite: bool,
    ) -> Result<(), InferenceError> {
        if has_non_finite
            && let Some((index, &value)) = values
                .iter()
                .enumerate()
                .find(|(_, value)| !value.is_finite())
        {
            return Err(self.reject_non_finite_at(index, value));
        }
        Ok(())
    }

    /// Confirm the decoder observed exactly the declared element count.
    #[inline]
    pub fn finish(self) -> Result<(), InferenceError> {
        if self.seen != self.numel {
            return Err(self.count_error("observed", self.seen));
        }
        Ok(())
    }

    /// Check the output length after validating the input in chunks.
    #[inline]
    pub(crate) fn finish_count(self, produced: usize) -> Result<(), InferenceError> {
        if produced != self.numel {
            return Err(self.count_error("produced", produced));
        }
        Ok(())
    }

    #[cold]
    fn count_error(&self, verb: &str, count: usize) -> InferenceError {
        self.error_kind.error(format!(
            "{}: tensor {} ({}) decoder {verb} {count} elements, expected {} for shape {:?}",
            self.source, self.tensor_name, self.dtype_label, self.numel, self.shape,
        ))
    }
}

impl<'a> IngestedTensor<'a> {
    /// Wrap an already f32-widened tensor slice for validation.
    pub fn decoded_f32(
        source: &'a str,
        tensor_name: &'a str,
        shape: &'a [usize],
        dtype_label: &'static str,
        values: &'a [f32],
    ) -> Self {
        Self {
            source,
            tensor_name,
            shape,
            expected_shape: None,
            payload: IngestPayload::DecodedF32 {
                values,
                dtype_label,
                error_kind: IngressErrorKind::InvalidSafetensors,
                known_finite: false,
            },
        }
    }

    // Used unconditionally by `f32_weights.rs`'s F16/BF16 materialization arms
    // (always compiled) and, under the `f16` feature, by its F8 arms.
    pub(super) fn decoded_f32_known_finite(
        source: &'a str,
        tensor_name: &'a str,
        shape: &'a [usize],
        dtype_label: &'static str,
        values: &'a [f32],
    ) -> Self {
        Self {
            source,
            tensor_name,
            shape,
            expected_shape: None,
            payload: IngestPayload::DecodedF32 {
                values,
                dtype_label,
                error_kind: IngressErrorKind::InvalidSafetensors,
                known_finite: true,
            },
        }
    }

    /// Wrap the decoded f32 source of an in-memory Q8 conversion.
    pub fn q8_source(
        source: &'a str,
        tensor_name: &'a str,
        shape: &'a [usize],
        values: &'a [f32],
    ) -> Self {
        Self {
            source,
            tensor_name,
            shape,
            expected_shape: None,
            payload: IngestPayload::DecodedF32 {
                values,
                dtype_label: "F32",
                error_kind: IngressErrorKind::InvalidInput,
                known_finite: false,
            },
        }
    }

    /// Wrap derived Q8 matrix data and scales for validation.
    pub fn q8(
        source: &'a str,
        tensor_name: &'a str,
        shape: &'a [usize],
        data: &'a [i8],
        scales: &'a [f32],
    ) -> Self {
        Self {
            source,
            tensor_name,
            shape,
            expected_shape: None,
            payload: IngestPayload::Q8 { data, scales },
        }
    }

    /// Wrap native Q4 layout and optional per-block metadata for validation.
    pub fn native_q4(
        source: &'a str,
        tensor_name: &'a str,
        shape: &'a [usize],
        original_len: usize,
        block_count: usize,
    ) -> Self {
        Self {
            source,
            tensor_name,
            shape,
            expected_shape: None,
            payload: IngestPayload::NativeQ4 {
                original_len,
                block_count,
            },
        }
    }

    /// Wrap one native Q4 block's serialized metadata for validation.
    pub fn native_q4_block(
        source: &'a str,
        tensor_name: &'a str,
        index: usize,
        scale_bits: u16,
        bias_bits: u16,
    ) -> Self {
        Self {
            source,
            tensor_name,
            shape: &[],
            expected_shape: None,
            payload: IngestPayload::NativeQ4Block(Q4BlockMetadata {
                index,
                scale_bits,
                bias_bits,
            }),
        }
    }

    /// Require the declared tensor shape to match the model configuration's geometry.
    pub fn with_expected_shape(mut self, expected_shape: &'a [usize]) -> Self {
        self.expected_shape = Some(expected_shape);
        self
    }
}

fn checked_shape_numel(
    tensor: &IngestedTensor<'_>,
    error_kind: IngressErrorKind,
) -> Result<usize, InferenceError> {
    tensor
        .shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| {
            error_kind.error(format!(
                "{}: tensor {} shape {:?} overflows usize element count",
                tensor.source, tensor.tensor_name, tensor.shape,
            ))
        })
}

// A reduction lets the compiler check several values at once. Bound the
// second, ordered search to one group even when the first failure is late.
fn first_non_finite(values: &[f32]) -> Option<(usize, f32)> {
    const GROUP: usize = 256;
    let (block, failed) = values.chunks(GROUP).enumerate().find(|(_, chunk)| {
        chunk.iter().fold(false, |bad, value| {
            #[cfg(test)]
            record_decoded_f32_finite_check();
            bad | !value.is_finite()
        })
    })?;
    failed
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
        .map(|(i, &value)| (block * GROUP + i, value))
}

/// Validate one ingested tensor at the exact point its bytes become trusted
/// tensor data: the declared shape's element count must not overflow, the
/// payload's element count must exactly match that shape, and every element
/// must be finite (NaN and either infinity are rejected; signed zero and
/// subnormals are accepted).
///
/// Safetensors failures use `InferenceError::InvalidSafetensors`; in-memory
/// conversion failures use `InferenceError::InvalidInput`. Both carry source
/// label, tensor name, dtype, shape, and (for a finite-value failure) the
/// first offending element index.
pub fn validate_ingested_tensor(tensor: IngestedTensor<'_>) -> Result<(), InferenceError> {
    if let Some(expected_shape) = tensor.expected_shape
        && tensor.shape != expected_shape
    {
        return Err(InferenceError::InvalidSafetensors(format!(
            "{}: tensor {} has shape {:?}, expected {:?}",
            tensor.source, tensor.tensor_name, tensor.shape, expected_shape,
        )));
    }

    match tensor.payload {
        IngestPayload::DecodedF32 {
            values,
            dtype_label,
            error_kind,
            known_finite,
        } => {
            let numel = checked_shape_numel(&tensor, error_kind)?;
            if values.len() != numel {
                return Err(error_kind.error(format!(
                    "{}: tensor {} ({dtype_label}) decoded element count {} does not match \
                     shape {:?} (shape product {numel})",
                    tensor.source,
                    tensor.tensor_name,
                    values.len(),
                    tensor.shape,
                )));
            }
            if !known_finite && let Some((idx, bad)) = first_non_finite(values) {
                return Err(error_kind.error(format!(
                    "{}: tensor {} ({dtype_label}) has non-finite value {bad} at element index \
                     {idx} of {numel} (shape {:?})",
                    tensor.source, tensor.tensor_name, tensor.shape,
                )));
            }
            Ok(())
        }
        IngestPayload::Q8 { data, scales } => {
            if tensor.shape.len() != 2 {
                return Err(InferenceError::InvalidInput(format!(
                    "{}: tensor {} (Q8) shape {:?} must have exactly two dimensions",
                    tensor.source, tensor.tensor_name, tensor.shape,
                )));
            }
            let numel = checked_shape_numel(&tensor, IngressErrorKind::InvalidInput)?;
            if data.len() != numel {
                return Err(InferenceError::InvalidInput(format!(
                    "{}: tensor {} (Q8) data element count {} does not match shape {:?} \
                     (expected {numel})",
                    tensor.source,
                    tensor.tensor_name,
                    data.len(),
                    tensor.shape,
                )));
            }

            let expected_scales = tensor.shape[0];
            if scales.len() != expected_scales {
                return Err(InferenceError::InvalidInput(format!(
                    "{}: tensor {} (Q8) scale count {} does not match row count \
                     {expected_scales} (shape {:?})",
                    tensor.source,
                    tensor.tensor_name,
                    scales.len(),
                    tensor.shape,
                )));
            }
            // Single pass over `scales`: both the non-finite and non-positive checks below
            // scan the same per-row scale vector, so fusing them avoids a second full read.
            // Priority is preserved exactly — non-finite is reported before non-positive when
            // a row somehow triggers both (e.g. `-inf`, which `is_finite()` rejects but
            // `<= 0.0` also matches) — by resolving `first_non_finite` first below.
            let mut first_non_finite: Option<(usize, f32)> = None;
            let mut first_non_positive: Option<(usize, f32)> = None;
            for (row, &scale) in scales.iter().enumerate() {
                if first_non_finite.is_none() && !scale.is_finite() {
                    first_non_finite = Some((row, scale));
                }
                if first_non_positive.is_none() && scale <= 0.0 {
                    first_non_positive = Some((row, scale));
                }
            }
            if let Some((row, scale)) = first_non_finite {
                return Err(InferenceError::InvalidInput(format!(
                    "{}: tensor {} (Q8) has non-finite scale {scale} at row {row} of \
                     {expected_scales} (shape {:?})",
                    tensor.source, tensor.tensor_name, tensor.shape,
                )));
            }
            if let Some((row, scale)) = first_non_positive {
                return Err(InferenceError::InvalidInput(format!(
                    "{}: tensor {} (Q8) has non-positive scale {scale} at row {row} of \
                     {expected_scales} (shape {:?})",
                    tensor.source, tensor.tensor_name, tensor.shape,
                )));
            }
            Ok(())
        }
        IngestPayload::NativeQ4 {
            original_len,
            block_count,
        } => {
            let numel = checked_shape_numel(&tensor, IngressErrorKind::InvalidSafetensors)?;
            if original_len != numel {
                return Err(InferenceError::InvalidSafetensors(format!(
                    "{}: tensor {} (Q4) original_len {original_len} does not match shape {:?} \
                     (expected {numel})",
                    tensor.source, tensor.tensor_name, tensor.shape,
                )));
            }
            let expected_blocks = original_len.div_ceil(super::q4_weights::Q4_BLOCK_WEIGHTS);
            if block_count != expected_blocks {
                return Err(InferenceError::InvalidSafetensors(format!(
                    "{}: tensor {} (Q4) block count {block_count} does not match original_len \
                     {original_len} (expected {expected_blocks})",
                    tensor.source, tensor.tensor_name,
                )));
            }
            Ok(())
        }
        IngestPayload::NativeQ4Block(metadata) => {
            let scale = super::half_bits::f16_bits_to_f32(metadata.scale_bits);
            let bias = super::half_bits::f16_bits_to_f32(metadata.bias_bits);
            // A negative scale is admitted: every consumer computes `nibble * scale + bias`,
            // so the block's weights are `bias` and `bias + 15 * scale` in either order. A
            // zero scale (either sign) carries no step and is refused like a non-finite one.
            if !scale.is_finite() || scale == 0.0 {
                return Err(InferenceError::InvalidSafetensors(format!(
                    "{}: tensor {} (Q4) block {} has invalid scale {scale}; scale must be \
                     finite and nonzero",
                    tensor.source, tensor.tensor_name, metadata.index,
                )));
            }
            if !bias.is_finite() {
                return Err(InferenceError::InvalidSafetensors(format!(
                    "{}: tensor {} (Q4) block {} has non-finite bias {bias}",
                    tensor.source, tensor.tensor_name, metadata.index,
                )));
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests;
