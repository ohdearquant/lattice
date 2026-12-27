//! Gated linear attention.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::context::{self, floats};
use lattice_metal_runtime::conv::{CausalConv, ConvActivation, ConvSizes};
use metal::{Buffer, Device};

use super::Pass;
use super::kernels::LinearParams;
use super::weights::{Loader, Projection};
use crate::config::{OutputGate, Qwen4TextConfig};

/// What a sequence keeps for one layer.
pub(super) struct LinearState {
    pub(super) memory: Buffer,
    pub(super) filter: Buffer,
}

impl LinearState {
    pub(super) fn clear(&self) {
        // SAFETY: the memory comes from `floats`, in shared memory. A decoder waits for its commands
        // before it returns, so none of them uses the sequence here.
        unsafe { context::clear(&self.memory) };
    }
}

pub(super) struct LinearAttention {
    params: LinearParams,
    projection: Projection,
    gates: Projection,
    alpha: Projection,
    beta: Projection,
    a_log: Buffer,
    dt_bias: Buffer,
    filter: CausalConv,
    scale: Buffer,
    output: Projection,
    #[cfg(test)]
    pub(super) poison_inputs: Option<(Buffer, [Buffer; 3])>,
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
            #[cfg(test)]
            poison_inputs: None,
            params: LinearParams {
                key_width: linear.key_head_dim as u32,
                value_width: linear.value_head_dim as u32,
                key_heads: linear.num_key_heads as u32,
                value_heads: heads as u32,
                epsilon: loader.epsilon,
                count: 1,
                silu_gate: u32::from(linear.output_gate == OutputGate::Silu),
            },
            projection: loader.q4(&name("in_proj_qkv.weight"), projected, hidden)?,
            gates: loader.q4(&name("in_proj_z.weight"), values, hidden)?,
            alpha: loader.dense(&name("in_proj_a.weight"), heads, hidden)?,
            beta: loader.dense(&name("in_proj_b.weight"), heads, hidden)?,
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
        state: &LinearState,
        history_only: bool,
    ) -> Result<(), InferenceError> {
        let (enc, kernels, streams) = (pass.enc, pass.kernels, pass.streams);
        let [projection, filtered, gates] = &streams.scratch;
        let input = &streams.mixed;
        self.projection.encode(pass, input, projection)?;
        self.gates.encode(pass, input, gates)?;
        self.alpha.encode(pass, input, &streams.alpha)?;
        self.beta.encode(pass, input, &streams.beta)?;
        kernels.conv.encode_rows(
            enc,
            &self.filter,
            pass.tokens,
            pass.count,
            projection,
            &state.filter,
            filtered,
        )?;
        // The convolution has consumed the projection. Reuse it for the smaller readout.
        let heads = projection;
        kernels.linear_attention(
            enc,
            [
                filtered,
                gates,
                &streams.alpha,
                &streams.beta,
                &self.a_log,
                &self.dt_bias,
                &self.scale,
                &state.memory,
                heads,
            ],
            &LinearParams {
                count: pass.count as u32,
                ..self.params
            },
        );
        #[cfg(test)]
        if let Some((poison, seen)) = &self.poison_inputs {
            for (input, saved) in [filtered, &streams.alpha, &streams.beta]
                .into_iter()
                .zip(seen)
            {
                let len = (input.length() / 4) as usize;
                kernels.copy(enc, poison.into(), input.into(), len)?;
                kernels.copy(enc, input.into(), saved.into(), len)?;
            }
        }
        if !history_only {
            self.output.encode(pass, heads, &streams.output)?;
        }
        Ok(())
    }
}
