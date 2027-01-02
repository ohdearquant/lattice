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
    bias: Option<Buffer>,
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
            bias: None,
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

    /// Start the sum of each channel from one of the f32 values in `bias`, before the activation.
    /// Such a convolution runs with [`ConvMode::Bias`].
    ///
    /// # Errors
    ///
    /// Returns an error if `bias` holds fewer values than there are channels.
    pub fn with_bias(self, bias: &Buffer) -> Result<Self, InferenceError> {
        check_words("convolution bias", bias, self.params.channels as usize)?;
        Ok(Self {
            bias: Some(bias.clone()),
            ..self
        })
    }

    /// How many f32 values a sequence keeps between its tokens.
    pub fn kept_values(&self) -> usize {
        self.params.rows as usize * self.params.channels as usize
    }
}

/// Choose a convolution kernel once, before encoding any rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvMode {
    /// Use only the stored taps.
    Plain,
    /// Start from the values given to [`CausalConv::with_bias`].
    Bias,
    /// Add the current input to the sum, then divide.
    Skip,
    /// Add per-head taps supplied with each input.
    TokenTaps,
    /// Use per-head taps and the skip connection.
    TokenTapsAndSkip,
}

impl ConvMode {
    fn select(bias: bool, skip: bool, taps: bool) -> Option<Self> {
        match (bias, skip, taps) {
            (false, false, false) => Some(Self::Plain),
            (true, false, false) => Some(Self::Bias),
            (false, true, false) => Some(Self::Skip),
            (false, false, true) => Some(Self::TokenTaps),
            (false, true, true) => Some(Self::TokenTapsAndSkip),
            (true, ..) => None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct ConvExtra {
    per_head: u32,
    divisor: f32,
}

/// Runs a [`CausalConv`].
pub struct ConvKernel {
    pipeline: ComputePipelineState,
    mode: ConvMode,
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
        Self::with_mode(device, library, ConvMode::Plain, runtime)
    }

    /// Build the specialization that accepts the options in `mode`.
    ///
    /// # Errors
    ///
    /// Returns an error if the library lacks this kernel or the device cannot run it.
    pub fn with_mode(
        device: &Device,
        library: &Library,
        mode: ConvMode,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let name = match mode {
            ConvMode::Plain => "causal_conv",
            ConvMode::Bias => "causal_conv_bias",
            ConvMode::Skip => "causal_conv_skip",
            ConvMode::TokenTaps => "causal_conv_token",
            ConvMode::TokenTapsAndSkip => "causal_conv_token_skip",
        };
        Ok(Self {
            pipeline: make_pipeline(device, library, name, ELEMENT_THREADS, runtime)?,
            mode,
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
    /// overlap, if one that is written overlaps the weights or the bias, or if the kernel was built
    /// for another [`ConvMode`].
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
        self.encode_with_options(enc, conv, tokens, count, input, kept, output, None, None)
    }

    /// Like [`Self::encode_rows`], with options matching [`Self::with_mode`].
    /// `skip_divisor` adds the current input and divides by this positive value before activation.
    /// `token_taps` supplies the head count and f32 additions in [row, head, lag] order,
    /// lag zero first. Each head covers an equal, contiguous group of channels.
    /// The stored weights still use [channel, tap] order with the newest input last.
    ///
    /// # Errors
    ///
    /// Also refuses mismatched modes, invalid divisors or head counts, and additions
    /// outside the buffer or overlapping either write.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_options<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        conv: &CausalConv,
        tokens: usize,
        count: usize,
        input: impl Into<At<'a>>,
        kept: &Buffer,
        output: impl Into<At<'a>>,
        skip_divisor: Option<f32>,
        token_taps: Option<(usize, At<'a>)>,
    ) -> Result<(), InferenceError> {
        let mode = ConvMode::select(
            conv.bias.is_some(),
            skip_divisor.is_some(),
            token_taps.is_some(),
        );
        if mode != Some(self.mode) {
            return Err(invalid("convolution options differ from the kernel".into()));
        }
        let divisor = skip_divisor.unwrap_or(1.0);
        if !divisor.is_finite() || divisor <= 0.0 {
            return Err(invalid("invalid convolution divisor".into()));
        }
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
        let (per_head, extra, additions) = if let Some((heads, at)) = token_taps {
            let channels = channels as usize;
            if heads == 0 || !channels.is_multiple_of(heads) {
                return Err(invalid("convolution heads must divide the channels".into()));
            }
            // heads <= channels, and channels * taps was checked at construction.
            let values = elements(
                "convolution token taps",
                count,
                heads * taps as usize,
                invalid,
            )?;
            let additions = at.check("convolution token taps", Some(values), 4)?;
            ((channels / heads) as u32, at, Some(additions))
        } else {
            (channels, input, None)
        };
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
        if let Some(bias) = &conv.bias {
            let bias = check_words("convolution bias", bias, channels as usize)?;
            for written in [state, written] {
                check_apart("convolution bias and a written vector", bias, written)?;
            }
        }
        if let Some(additions) = additions {
            check_apart("convolution token taps and output", additions, written)?;
            check_apart("convolution token taps and kept inputs", additions, state)?;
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
        if let Some(bias) = &conv.bias {
            bind(enc, 5, bias);
        } else if self.mode != ConvMode::Plain {
            extra.bind(enc, 5);
            scalar(enc, 6, &ConvExtra { per_head, divisor });
        }
        element_dispatch(enc, channels);
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
