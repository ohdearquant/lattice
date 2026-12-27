//! Gated linear attention.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::conv::{CausalConv, ConvActivation, ConvSizes};
use lattice_metal_runtime::dense::DenseMatrix;
use lattice_metal_runtime::q4::Q4Matrix;
use metal::{Buffer, Device};

use super::Pass;
use super::context::{clear, floats};
use super::kernels::LinearParams;
use super::weights::Loader;
use crate::config::{OutputGate, Qwen4TextConfig};

/// Vectors between the kernels of one token.
pub(super) struct LinearVectors {
    projected: Buffer,
    filtered: Buffer,
    gates: Buffer,
    alpha: Buffer,
    beta: Buffer,
    heads: Buffer,
}

impl LinearVectors {
    pub(super) fn new(device: &Device, config: &Qwen4TextConfig) -> Result<Self, InferenceError> {
        let linear = &config.linear_attention;
        let (values, heads) = (linear.value_width(), linear.num_value_heads);
        let projected = 2 * linear.key_width() + values;
        Ok(Self {
            projected: floats(device, "linear attention projection", &[projected])?,
            filtered: floats(device, "filtered projection", &[projected])?,
            gates: floats(device, "linear attention gates", &[values])?,
            alpha: floats(device, "linear attention decay", &[heads])?,
            beta: floats(device, "linear attention write gates", &[heads])?,
            heads: floats(device, "linear attention heads", &[values])?,
        })
    }
}

/// What a sequence keeps for one layer.
pub(super) struct LinearState {
    memory: Buffer,
    filter: Buffer,
}

impl LinearState {
    pub(super) fn clear(&self) {
        clear(&self.memory);
    }
}

pub(super) struct LinearAttention {
    params: LinearParams,
    projection: Q4Matrix,
    gates: Q4Matrix,
    alpha: DenseMatrix,
    beta: DenseMatrix,
    a_log: Buffer,
    dt_bias: Buffer,
    filter: CausalConv,
    scale: Buffer,
    output: Q4Matrix,
}

impl LinearAttention {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        let (linear, hidden) = (&config.linear_attention, config.hidden_size);
        let (values, heads) = (linear.value_width(), linear.num_value_heads);
        let projected = 2 * linear.key_width() + values;
        let name = |tensor: &str| format!("{prefix}.{tensor}");
        let filter = loader.f32(&name("conv1d.weight"), &[projected, 1, linear.conv_kernel])?;
        Ok(Self {
            params: LinearParams {
                key_width: linear.key_head_dim as u32,
                value_width: linear.value_head_dim as u32,
                key_heads: linear.num_key_heads as u32,
                value_heads: heads as u32,
                epsilon: loader.epsilon,
                silu_gate: u32::from(linear.output_gate == OutputGate::Silu),
            },
            projection: loader.q4(&name("in_proj_qkv.weight"), projected, hidden)?,
            gates: loader.q4(&name("in_proj_z.weight"), values, hidden)?,
            alpha: loader.bf16(&name("in_proj_a.weight"), heads, hidden)?,
            beta: loader.bf16(&name("in_proj_b.weight"), heads, hidden)?,
            a_log: loader.f32(&name("A_log"), &[heads])?,
            dt_bias: loader.f32(&name("dt_bias"), &[heads])?,
            filter: CausalConv::new(
                &filter,
                ConvSizes {
                    channels: projected,
                    taps: linear.conv_kernel,
                    dilation: 1,
                },
                ConvActivation::Silu,
            )?,
            scale: loader.f32(&name("norm.weight"), &[linear.value_head_dim])?,
            output: loader.q4(&name("out_proj.weight"), hidden, values)?,
        })
    }

    pub(super) fn state(&self, device: &Device) -> Result<LinearState, InferenceError> {
        let p = &self.params;
        let memory = [p.value_heads, p.value_width, p.key_width].map(|size| size as usize);
        Ok(LinearState {
            memory: floats(device, "linear attention memory", &memory)?,
            filter: floats(device, "kept projections", &[self.filter.kept_values()])?,
        })
    }

    pub(super) fn encode(
        &self,
        pass: &Pass<'_>,
        vectors: &LinearVectors,
        state: &LinearState,
    ) -> Result<(), InferenceError> {
        let Pass {
            enc,
            kernels,
            streams,
            tokens,
        } = pass;
        let input = &streams.mixed;
        kernels
            .q4
            .encode(enc, &self.projection, input, &vectors.projected)?;
        kernels.q4.encode(enc, &self.gates, input, &vectors.gates)?;
        kernels
            .dense
            .encode(enc, &self.alpha, input, &vectors.alpha)?;
        kernels
            .dense
            .encode(enc, &self.beta, input, &vectors.beta)?;
        kernels.conv.encode(
            enc,
            &self.filter,
            *tokens,
            &vectors.projected,
            &state.filter,
            &vectors.filtered,
        )?;
        kernels.linear_attention(
            enc,
            [
                &vectors.filtered,
                &vectors.gates,
                &vectors.alpha,
                &vectors.beta,
                &self.a_log,
                &self.dt_bias,
                &self.scale,
                &state.memory,
                &vectors.heads,
            ],
            &self.params,
        );
        kernels
            .q4
            .encode(enc, &self.output, &vectors.heads, &streams.output)
    }
}
