//! Token recurrence in the order of the cached step in Transformers v5.27.1.

use lattice_compute::attention::gdn::{sigmoid, softplus};
use lattice_compute::forward::cpu::{rms_norm, weight_matrix::WeightMatrix};

use super::{Raw, project};

pub(super) struct Mamba {
    pub input: WeightMatrix,
    pub kernel: Vec<f32>,
    pub bias: Vec<f32>,
    pub a: Vec<f32>,
    pub skip: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
    pub output: WeightMatrix,
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn convolve(row: &mut [f32], history: &mut [f32], weights: &[f32], bias: &[f32], taps: usize) {
    let span = taps - 1;
    for (i, x) in row.iter_mut().enumerate() {
        let kernel = &weights[i * taps..(i + 1) * taps];
        let past = &mut history[i * span..(i + 1) * span];
        let mut acc = bias[i];
        for (&w, &v) in kernel.iter().zip(past.iter()) {
            acc += w * v;
        }
        acc += kernel[span] * *x;
        if span > 0 {
            past.copy_within(1.., 0);
            past[span - 1] = *x;
        }
        *x = silu(acc);
    }
}

impl Mamba {
    pub(super) fn apply(
        &self,
        c: &Raw,
        input: &[f32],
        out: &mut [f32],
        work: &mut [f32],
        state: &mut [f32],
        history: &mut [f32],
    ) {
        let width = self.norm.len();
        let channels = self.bias.len();
        let fused = &mut work[..width + channels + c.mamba_num_heads];
        project(&self.input, input, fused);
        let (gate, rest) = fused.split_at_mut(width);
        let (xbc, time) = rest.split_at_mut(channels);
        convolve(xbc, history, &self.kernel, &self.bias, c.conv_kernel);
        let (x, bc) = xbc.split_at(width);
        let n = c.ssm_state_size;
        let (b, readout) = bc.split_at(c.n_groups * n);
        let heads_per_group = c.mamba_num_heads / c.n_groups;
        for (head, &t) in time.iter().enumerate() {
            let start = (head / heads_per_group) * n;
            let dt = softplus(t + self.dt_bias[head]);
            let decay = (dt * self.a[head]).exp();
            for lane in 0..c.mamba_head_dim {
                let i = head * c.mamba_head_dim + lane;
                let mut y = 0.0;
                for (j, cell) in state[i * n..(i + 1) * n].iter_mut().enumerate() {
                    *cell = *cell * decay + dt * b[start + j] * x[i];
                    y += *cell * readout[start + j];
                }
                gate[i] = (y + self.skip[head] * x[i]) * silu(gate[i]);
            }
        }
        // The gate contributes to the RMS denominator, independently in each group.
        let group = width / c.n_groups;
        for (row, weight) in gate
            .chunks_exact_mut(group)
            .zip(self.norm.chunks_exact(group))
        {
            rms_norm(row, weight, group, c.layer_norm_epsilon);
        }
        project(&self.output, gate, out);
    }
}
