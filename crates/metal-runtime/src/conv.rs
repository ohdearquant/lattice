//! Convolutions over the latest tokens of a sequence, each channel on its own.
//!
//! A sequence keeps the inputs that later tokens read again. The
//! kernel is [`msl::CAUSAL_CONV`](crate::msl::CAUSAL_CONV).

use lattice_inference_core::InferenceError;
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, Library};

use crate::q4::{check_apart, check_words, invalid};
use crate::{At, ELEMENT_THREADS, bind, element_dispatch, elements, make_pipeline, scalar};

/// Sizes of a [`CausalConv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvSizes {
    /// Values of one input.
    pub channels: usize,
    /// Inputs that are added up for one output.
    pub taps: usize,
    /// Tokens between two of them.
    pub dilation: usize,
}

/// What is applied to the sum of a [`CausalConv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvActivation {
    /// Nothing.
    None,
    /// `x * sigmoid(x)`.
    Silu,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
struct ConvParams {
    channels: u32,
    taps: u32,
    dilation: u32,
    rows: u32,
    cursor: u32,
    held: u32,
    silu: u32,
    count: u32,
}

/// The weights of a convolution.
#[derive(Debug, Clone)]
pub struct CausalConv {
    weights: Buffer,
    params: ConvParams,
}

impl CausalConv {
    /// `weights` holds `taps` f32 values for each channel, the one for the newest input last.
    ///
    /// # Errors
    ///
    /// Returns an error if a size is zero or too large, or if `weights` is too short.
    pub fn new(
        weights: &Buffer,
        sizes: ConvSizes,
        activation: ConvActivation,
    ) -> Result<Self, InferenceError> {
        let ConvSizes {
            channels,
            taps,
            dilation,
        } = sizes;
        if channels == 0 || taps == 0 || dilation == 0 {
            return Err(invalid(format!("a convolution cannot have {sizes:?}")));
        }
        let rows = elements("convolution reach", taps - 1, dilation, invalid)?;
        elements("kept convolution inputs", rows, channels, invalid)?;
        let values = elements("convolution weights", channels, taps, invalid)?;
        elements("convolution dilation", dilation, 1, invalid)?;
        check_words("convolution weights", weights, values)?;
        Ok(Self {
            weights: weights.clone(),
            params: ConvParams {
                channels: channels as u32,
                taps: taps as u32,
                dilation: dilation as u32,
                rows: rows as u32,
                cursor: 0,
                held: 0,
                silu: u32::from(activation == ConvActivation::Silu),
                count: 1,
            },
        })
    }

    /// How many f32 values a sequence keeps between its tokens.
    pub fn kept_values(&self) -> usize {
        self.params.rows as usize * self.params.channels as usize
    }
}

/// Runs a [`CausalConv`].
pub struct ConvKernel {
    pipeline: ComputePipelineState,
}

impl ConvKernel {
    /// Build the kernel from a library that contains
    /// [`msl::CAUSAL_CONV`](crate::msl::CAUSAL_CONV).
    ///
    /// # Errors
    ///
    /// Returns an error if the library lacks the kernel or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            pipeline: make_pipeline(device, library, "causal_conv", ELEMENT_THREADS, runtime)?,
        })
    }

    /// Encode the output for the next token of a sequence, after `tokens` earlier ones.
    ///
    /// `kept` holds [`CausalConv::kept_values`] values that belong to the sequence. The tokens must
    /// run in order. A new sequence starts with `tokens` at zero and need not clear them.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a vector does not lie in its buffer, if two of them
    /// overlap, or if one that is written overlaps the weights.
    pub fn encode<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        conv: &CausalConv,
        tokens: usize,
        input: impl Into<At<'a>>,
        kept: &Buffer,
        output: impl Into<At<'a>>,
    ) -> Result<(), InferenceError> {
        self.encode_rows(enc, conv, tokens, 1, input, kept, output)
    }

    /// Run consecutive tokens of the same sequence, starting after `tokens` earlier ones.
    /// Both input and output hold `count` rows of channels. The ring has the same
    /// length as for [one token](Self::encode).
    ///
    /// # Errors
    ///
    /// Refuses an empty or oversized batch, a short range, overlapping vectors
    /// or a write to weights before encoding anything.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rows<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        conv: &CausalConv,
        tokens: usize,
        count: usize,
        input: impl Into<At<'a>>,
        kept: &Buffer,
        output: impl Into<At<'a>>,
    ) -> Result<(), InferenceError> {
        let (input, output) = (input.into(), output.into());
        let ConvParams {
            channels,
            taps,
            rows,
            ..
        } = conv.params;
        let size = elements("convolution rows", count, channels as usize, invalid)?;
        if size == 0 {
            return Err(invalid("empty convolution batch".into()));
        }
        let read = input.check("convolution input", Some(size), 4)?;
        let state = check_words("kept convolution inputs", kept, conv.kept_values())?;
        let written = output.check("convolution output", Some(size), 4)?;
        check_apart("convolution input and output", read, written)?;
        check_apart("convolution input and kept inputs", read, state)?;
        check_apart("kept convolution inputs and output", state, written)?;
        let values = channels as usize * taps as usize;
        let weights = check_words("convolution weights", &conv.weights, values)?;
        for written in [state, written] {
            check_apart("convolution weights and a written vector", weights, written)?;
        }
        let params = ConvParams {
            count: count as u32,
            cursor: tokens.checked_rem(rows as usize).unwrap_or(0) as u32,
            held: tokens.min(rows as usize) as u32,
            ..conv.params
        };
        enc.set_compute_pipeline_state(&self.pipeline);
        input.bind(enc, 0);
        bind(enc, 1, &conv.weights);
        bind(enc, 2, kept);
        output.bind(enc, 3);
        scalar(enc, 4, &params);
        element_dispatch(enc, channels);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
