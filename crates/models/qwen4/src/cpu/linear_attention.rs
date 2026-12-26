//! Gated linear attention, computed by the kernel shared with the other model families.

use lattice_compute::attention::gdn::{
    GatedDeltaNetScratch, GatedDeltaNetState, GatedDeltaNetWeights, GdnDimensions, GdnGeometry,
    GdnOutputGate, gated_delta_net_step,
};
use lattice_inference_core::InferenceError;

use super::load::Loader;
use crate::config::{OutputGate, Qwen4TextConfig};

#[derive(Debug)]
pub(super) struct LinearAttention {
    geometry: GdnGeometry,
    weights: GatedDeltaNetWeights,
    state: GatedDeltaNetState,
    scratch: GatedDeltaNetScratch,
}

impl LinearAttention {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        prefix: &str,
        config: &Qwen4TextConfig,
    ) -> Result<Self, InferenceError> {
        let linear = &config.linear_attention;
        let hidden = config.hidden_size;
        let heads = linear.num_value_heads;
        let values = linear.value_width();
        let qkv = 2 * linear.key_width() + values;
        let geometry = GdnGeometry::new(GdnDimensions {
            hidden_size: hidden,
            num_key_heads: linear.num_key_heads,
            num_value_heads: heads,
            key_head_dim: linear.key_head_dim,
            value_head_dim: linear.value_head_dim,
            conv_kernel_dim: linear.conv_kernel,
            rms_norm_eps: loader.norm_epsilon,
        })?
        .with_output_gate(match linear.output_gate {
            OutputGate::Sigmoid => GdnOutputGate::Sigmoid,
            OutputGate::Silu => GdnOutputGate::Silu,
        });
        let name = |tensor: &str| format!("{prefix}.{tensor}");
        let weights = GatedDeltaNetWeights {
            in_proj_qkv: loader.matrix(&name("in_proj_qkv.weight"), &[qkv, hidden])?,
            in_proj_qkv_rows: qkv,
            in_proj_qkv_cols: hidden,
            in_proj_z: loader.matrix(&name("in_proj_z.weight"), &[values, hidden])?,
            in_proj_z_rows: values,
            in_proj_z_cols: hidden,
            in_proj_b: loader.values(&name("in_proj_b.weight"), &[heads, hidden])?,
            in_proj_b_rows: heads,
            in_proj_b_cols: hidden,
            in_proj_a: loader.values(&name("in_proj_a.weight"), &[heads, hidden])?,
            in_proj_a_rows: heads,
            in_proj_a_cols: hidden,
            a_log: loader.values(&name("A_log"), &[heads])?,
            dt_bias: loader.values(&name("dt_bias"), &[heads])?,
            conv1d_weight: loader.values(&name("conv1d.weight"), &[qkv, 1, linear.conv_kernel])?,
            conv_dim: qkv,
            kernel_size: linear.conv_kernel,
            norm_weight: loader.values(&name("norm.weight"), &[linear.value_head_dim])?,
            out_proj: loader.matrix(&name("out_proj.weight"), &[hidden, values])?,
            out_proj_rows: hidden,
            out_proj_cols: values,
        };
        let mut scratch = GatedDeltaNetScratch::default();
        scratch.ensure_capacity(qkv, values, heads, hidden);
        Ok(Self {
            scratch,
            state: GatedDeltaNetState::from_geometry(&geometry),
            geometry,
            weights,
        })
    }

    pub(super) fn reset(&mut self) {
        self.state.reset();
    }

    pub(super) fn step(&mut self, input: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; self.geometry.hidden_size()];
        gated_delta_net_step(
            input,
            &mut self.state,
            &self.weights,
            &self.geometry,
            &mut self.scratch,
            &mut output,
        );
        output
    }
}
