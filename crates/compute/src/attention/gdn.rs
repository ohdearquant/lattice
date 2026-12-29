//! GatedDeltaNet: linear attention with gated recurrent state updates.
//!
//! This implements the GatedDeltaNet attention mechanism used in Qwen3.5-2B's
//! 18 linear-attention layers. Each step maintains a recurrent state matrix S
//! per head (key_dim x value_dim) and a causal conv1d buffer.
//!
//! Algorithm per step:
//! 1. Project input → Q, K, V, output gate z, update rate beta, decay alpha
//! 2. Causal depthwise conv1d on QKV
//! 3. L2-normalize Q and K
//! 4. Compute decay gate: g = exp(-exp(A_log) * softplus(alpha + dt_bias))
//! 5. Update recurrent state: S = g*S + outer(k, (v - S@k) * beta)
//! 6. Retrieve output: o = S @ q / sqrt(key_dim)
//! 7. Gated RMSNorm + output projection

use crate::forward::cpu::bf16_matmul::Bf16MatmulScratch;
use crate::forward::cpu::matmul_bt;
use crate::forward::cpu::weight_matrix::{WeightMatrix, WeightView};
use lattice_inference_core::InferenceError;

/// **Unstable**: the dimensions of one GatedDeltaNet layer, as passed to [`GdnGeometry::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdnDimensions {
    /// Width of the hidden state the layer reads and writes.
    pub hidden_size: usize,
    /// Number of query/key heads.
    pub num_key_heads: usize,
    /// Number of value heads; a whole multiple of `num_key_heads`.
    pub num_value_heads: usize,
    /// Width of one query/key head.
    pub key_head_dim: usize,
    /// Width of one value head.
    pub value_head_dim: usize,
    /// Length of the causal depthwise convolution kernel.
    pub conv_kernel_dim: usize,
    /// Epsilon of the gated RMS norm applied to each output head.
    pub rms_norm_eps: f32,
}

/// **Unstable**: activation of the output gate of a GatedDeltaNet layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GdnOutputGate {
    /// `x * sigmoid(x)`, as Qwen3.5 uses.
    #[default]
    Silu,
    /// `1 / (1 + exp(-x))`, as Qwen4 uses.
    Sigmoid,
}

/// **Unstable**: validated geometry of one GatedDeltaNet layer.
///
/// Built only by [`GdnGeometry::new`], which checks that every dimension is non-zero, that the
/// value heads divide evenly over the key heads, that the norm epsilon is finite and positive,
/// that the QKV and output widths do not overflow `usize`, and that the recurrent state and the
/// convolution weights each fit in the largest allocation. Scratch buffers sized from these widths
/// are not bounded here. The derived widths are computed on read, never stored separately.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdnGeometry {
    dims: GdnDimensions,
    output_gate: GdnOutputGate,
}

impl GdnGeometry {
    /// **Unstable**: validate `dims` as the geometry of one GatedDeltaNet layer.
    ///
    /// Returns [`InferenceError::InvalidInput`] naming the first dimension that fails.
    pub fn new(dims: GdnDimensions) -> Result<Self, InferenceError> {
        let invalid = |reason: String| {
            InferenceError::InvalidInput(format!("invalid GatedDeltaNet geometry: {reason}"))
        };
        for (name, value) in [
            ("hidden_size", dims.hidden_size),
            ("num_key_heads", dims.num_key_heads),
            ("num_value_heads", dims.num_value_heads),
            ("key_head_dim", dims.key_head_dim),
            ("value_head_dim", dims.value_head_dim),
            ("conv_kernel_dim", dims.conv_kernel_dim),
        ] {
            if value == 0 {
                return Err(invalid(format!("{name} must be > 0")));
            }
        }
        if !dims.num_value_heads.is_multiple_of(dims.num_key_heads) {
            return Err(invalid(format!(
                "num_value_heads ({}) must be a multiple of num_key_heads ({})",
                dims.num_value_heads, dims.num_key_heads
            )));
        }
        if !(dims.rms_norm_eps.is_finite() && dims.rms_norm_eps > 0.0) {
            return Err(invalid(format!(
                "rms_norm_eps ({}) must be finite and > 0.0",
                dims.rms_norm_eps
            )));
        }
        let overflow = |what: &str| invalid(format!("{what} overflows usize"));
        let query_key = dims
            .num_key_heads
            .checked_mul(dims.key_head_dim)
            .and_then(|width| width.checked_mul(2))
            .ok_or_else(|| overflow("2 * num_key_heads * key_head_dim"))?;
        let output = dims
            .num_value_heads
            .checked_mul(dims.value_head_dim)
            .ok_or_else(|| overflow("num_value_heads * value_head_dim"))?;
        let qkv = query_key
            .checked_add(output)
            .ok_or_else(|| overflow("the qkv width"))?;
        let conv_weights = qkv
            .checked_mul(dims.conv_kernel_dim)
            .ok_or_else(|| overflow("qkv width * conv_kernel_dim"))?;
        let state = output
            .checked_mul(dims.key_head_dim)
            .ok_or_else(|| overflow("num_value_heads * key_head_dim * value_head_dim"))?;
        let max_floats = isize::MAX as usize / std::mem::size_of::<f32>();
        for (what, floats) in [
            ("the recurrent state", state),
            ("the conv1d weights", conv_weights),
        ] {
            if floats > max_floats {
                return Err(invalid(format!(
                    "{what} ({floats} f32 values) exceeds the largest allocation"
                )));
            }
        }
        Ok(Self {
            dims,
            output_gate: GdnOutputGate::default(),
        })
    }

    /// **Unstable**: the same geometry with `gate` as the activation of the output gate. A new
    /// geometry uses SiLU.
    #[must_use]
    pub fn with_output_gate(self, gate: GdnOutputGate) -> Self {
        Self {
            output_gate: gate,
            ..self
        }
    }

    /// **Unstable**: activation of the output gate.
    #[inline]
    pub fn output_gate(&self) -> GdnOutputGate {
        self.output_gate
    }

    /// **Unstable**: the dimensions this geometry was built from.
    #[inline]
    pub fn dimensions(&self) -> GdnDimensions {
        self.dims
    }

    /// **Unstable**: width of the hidden state.
    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.dims.hidden_size
    }

    /// **Unstable**: number of query/key heads.
    #[inline]
    pub fn num_key_heads(&self) -> usize {
        self.dims.num_key_heads
    }

    /// **Unstable**: number of value heads.
    #[inline]
    pub fn num_value_heads(&self) -> usize {
        self.dims.num_value_heads
    }

    /// **Unstable**: width of one query/key head.
    #[inline]
    pub fn key_head_dim(&self) -> usize {
        self.dims.key_head_dim
    }

    /// **Unstable**: width of one value head.
    #[inline]
    pub fn value_head_dim(&self) -> usize {
        self.dims.value_head_dim
    }

    /// **Unstable**: length of the causal convolution kernel.
    #[inline]
    pub fn conv_kernel_dim(&self) -> usize {
        self.dims.conv_kernel_dim
    }

    /// **Unstable**: epsilon of the gated RMS norm.
    #[inline]
    pub fn rms_norm_eps(&self) -> f32 {
        self.dims.rms_norm_eps
    }

    /// **Unstable**: width of the fused QKV projection, `2 * num_key_heads * key_head_dim +
    /// num_value_heads * value_head_dim`.
    #[inline]
    pub fn qkv_dim(&self) -> usize {
        self.dims.num_key_heads * self.dims.key_head_dim
            + self.dims.num_key_heads * self.dims.key_head_dim
            + self.dims.num_value_heads * self.dims.value_head_dim
    }

    /// **Unstable**: width of the layer's head outputs, `num_value_heads * value_head_dim`.
    #[inline]
    pub fn output_dim(&self) -> usize {
        self.dims.num_value_heads * self.dims.value_head_dim
    }
}

/// **Unstable**: weight tensors for one GatedDeltaNet layer, one field per operator input in
/// the row-major layouts noted on each field.
#[derive(Debug, Clone)]
pub struct GatedDeltaNetWeights {
    /// QKV projection: [qkv_dim, hidden_size] where qkv_dim = Q_dim + K_dim + V_dim
    pub in_proj_qkv: WeightMatrix,
    pub in_proj_qkv_rows: usize,
    pub in_proj_qkv_cols: usize,

    /// Output gate projection: [output_dim, hidden_size]
    pub in_proj_z: WeightMatrix,
    pub in_proj_z_rows: usize,
    pub in_proj_z_cols: usize,

    /// Update rate projection: [num_heads, hidden_size]
    pub in_proj_b: Vec<f32>,
    pub in_proj_b_rows: usize,
    pub in_proj_b_cols: usize,

    /// Decay input projection: [num_heads, hidden_size]
    pub in_proj_a: Vec<f32>,
    pub in_proj_a_rows: usize,
    pub in_proj_a_cols: usize,

    /// Learnable log-decay: `[num_heads]`
    pub a_log: Vec<f32>,

    /// Learnable time-step bias: `[num_heads]`
    pub dt_bias: Vec<f32>,

    /// Depthwise conv1d weights: [qkv_dim, 1, kernel_size] stored as [qkv_dim, kernel_size]
    pub conv1d_weight: Vec<f32>,
    pub conv_dim: usize,
    pub kernel_size: usize,

    /// Output gated RMSNorm gamma: `[output_dim]`
    pub norm_weight: Vec<f32>,

    /// Output projection: [hidden_size, output_dim]
    pub out_proj: WeightMatrix,
    pub out_proj_rows: usize,
    pub out_proj_cols: usize,
}

impl GatedDeltaNetWeights {
    /// **Unstable**: borrow every tensor of the layer as a [`GatedDeltaNetWeightsView`].
    pub fn view(&self) -> GatedDeltaNetWeightsView<'_> {
        GatedDeltaNetWeightsView {
            in_proj_qkv: self.in_proj_qkv.view(),
            in_proj_qkv_rows: self.in_proj_qkv_rows,
            in_proj_qkv_cols: self.in_proj_qkv_cols,
            in_proj_z: self.in_proj_z.view(),
            in_proj_z_rows: self.in_proj_z_rows,
            in_proj_z_cols: self.in_proj_z_cols,
            in_proj_b: &self.in_proj_b,
            in_proj_b_rows: self.in_proj_b_rows,
            in_proj_b_cols: self.in_proj_b_cols,
            in_proj_a: &self.in_proj_a,
            in_proj_a_rows: self.in_proj_a_rows,
            in_proj_a_cols: self.in_proj_a_cols,
            a_log: &self.a_log,
            dt_bias: &self.dt_bias,
            conv1d_weight: &self.conv1d_weight,
            conv_dim: self.conv_dim,
            kernel_size: self.kernel_size,
            norm_weight: &self.norm_weight,
            out_proj: self.out_proj.view(),
            out_proj_rows: self.out_proj_rows,
            out_proj_cols: self.out_proj_cols,
        }
    }
}

/// **Unstable**: borrowed weight tensors of one GatedDeltaNet layer.
///
/// The fields and their row-major layouts are those of [`GatedDeltaNetWeights`]. The three large
/// projections are matrix views, so their elements can live in any storage that outlives the view.
#[derive(Debug, Clone, Copy)]
pub struct GatedDeltaNetWeightsView<'a> {
    /// QKV projection: [qkv_dim, hidden_size] where qkv_dim = Q_dim + K_dim + V_dim
    pub in_proj_qkv: WeightView<'a>,
    pub in_proj_qkv_rows: usize,
    pub in_proj_qkv_cols: usize,

    /// Output gate projection: [output_dim, hidden_size]
    pub in_proj_z: WeightView<'a>,
    pub in_proj_z_rows: usize,
    pub in_proj_z_cols: usize,

    /// Update rate projection: [num_heads, hidden_size]
    pub in_proj_b: &'a [f32],
    pub in_proj_b_rows: usize,
    pub in_proj_b_cols: usize,

    /// Decay input projection: [num_heads, hidden_size]
    pub in_proj_a: &'a [f32],
    pub in_proj_a_rows: usize,
    pub in_proj_a_cols: usize,

    /// Learnable log-decay: `[num_heads]`
    pub a_log: &'a [f32],

    /// Learnable time-step bias: `[num_heads]`
    pub dt_bias: &'a [f32],

    /// Depthwise conv1d weights: [qkv_dim, 1, kernel_size] stored as [qkv_dim, kernel_size]
    pub conv1d_weight: &'a [f32],
    pub conv_dim: usize,
    pub kernel_size: usize,

    /// Gated RMSNorm gamma, applied to each head: `[value_head_dim]`
    pub norm_weight: &'a [f32],

    /// Output projection: [hidden_size, output_dim]
    pub out_proj: WeightView<'a>,
    pub out_proj_rows: usize,
    pub out_proj_cols: usize,
}

/// **Unstable**: recurrent KV state for GatedDeltaNet; layout tied to Qwen3.5 architecture.
#[derive(Debug, Clone)]
pub struct GatedDeltaNetState {
    /// Recurrent state matrices: [num_heads, key_dim, value_dim] in f32.
    /// Stored flat as num_heads consecutive key_dim*value_dim blocks.
    pub s_matrices: Vec<f32>,

    /// Conv1d rolling buffer: [conv_dim, kernel_size - 1].
    /// Each channel maintains the last (kernel_size - 1) inputs.
    pub conv_buffer: Vec<f32>,

    key_dim: usize,
    value_dim: usize,
}

impl GatedDeltaNetState {
    /// **Unstable**: allocate zeroed recurrent state for one layer of `geometry`.
    pub fn from_geometry(geometry: &GdnGeometry) -> Self {
        let value_heads = geometry.num_value_heads();
        let key_dim = geometry.key_head_dim();
        let value_dim = geometry.value_head_dim();
        let conv_dim = geometry.qkv_dim();
        let buf_len = geometry.conv_kernel_dim() - 1;

        Self {
            s_matrices: vec![0.0; value_heads * key_dim * value_dim],
            conv_buffer: vec![0.0; conv_dim * buf_len],
            key_dim,
            value_dim,
        }
    }

    /// **Unstable**: zero all recurrent state matrices and conv buffers.
    pub fn reset(&mut self) {
        self.s_matrices.fill(0.0);
        self.conv_buffer.fill(0.0);
    }

    /// Snapshot the live recurrent state for speculative rollback.
    /// See ADR-052: snapshot-before-draft protocol.
    pub fn snapshot(&self) -> GdnLayerSnapshot {
        (self.s_matrices.clone(), self.conv_buffer.clone())
    }

    /// Restore recurrent state from a prior `snapshot`.
    ///
    /// The caller must ensure the snapshot came from the same geometry; matching
    /// buffer lengths alone do not establish this. Both lengths are checked before
    /// either buffer is modified.
    ///
    /// # Panics
    ///
    /// Panics if either snapshot buffer has a different length from the state.
    pub fn restore_from(&mut self, snap: &GdnLayerSnapshot) {
        if let Err(err) = self.try_restore_from(snap) {
            panic!("{err}");
        }
    }

    /// Restore a snapshot after validating both buffer lengths.
    ///
    /// Matching lengths do not prove that the snapshot has the same geometry;
    /// callers must ensure that separately. On error, neither buffer is modified.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidInput`] if either buffer length differs.
    pub fn try_restore_from(&mut self, snap: &GdnLayerSnapshot) -> Result<(), InferenceError> {
        if self.s_matrices.len() != snap.0.len() || self.conv_buffer.len() != snap.1.len() {
            return Err(InferenceError::InvalidInput(format!(
                "GatedDeltaNet snapshot lengths ({}, {}) do not match state lengths ({}, {})",
                snap.0.len(),
                snap.1.len(),
                self.s_matrices.len(),
                self.conv_buffer.len()
            )));
        }
        self.s_matrices.copy_from_slice(&snap.0);
        self.conv_buffer.copy_from_slice(&snap.1);
        Ok(())
    }

    /// Access S matrix for head h as a mutable slice [key_dim, value_dim].
    #[inline]
    fn s_matrix_mut(&mut self, h: usize) -> &mut [f32] {
        let size = self.key_dim * self.value_dim;
        &mut self.s_matrices[h * size..(h + 1) * size]
    }
}

/// Opaque snapshot of one GDN layer's recurrent state.
///
/// Layout: `(s_matrices clone, conv_buffer clone)`. See ADR-052.
pub type GdnLayerSnapshot = (Vec<f32>, Vec<f32>);

/// Snapshot of all GDN layers for a single model instance.
pub type GdnSnapshot = Vec<GdnLayerSnapshot>;

/// **Unstable**: scratch buffers for the scalar GatedDeltaNet step; buffer set may change.
#[derive(Debug, Default)]
pub struct GatedDeltaNetScratch {
    qkv_proj: Vec<f32>,
    z_proj: Vec<f32>,
    beta_proj: Vec<f32>,
    alpha_proj: Vec<f32>,
    conv_input: Vec<f32>,
    conv_output: Vec<f32>,
    output_heads: Vec<f32>,
    gated_norm_buf: Vec<f32>,
    final_out: Vec<f32>,
    bf16: Bf16MatmulScratch,
}

impl GatedDeltaNetScratch {
    /// **Unstable**: grow scratch buffers to fit the given projections.
    pub fn ensure_capacity(
        &mut self,
        qkv_dim: usize,
        output_dim: usize,
        num_heads: usize,
        hidden_size: usize,
    ) {
        resize_if_needed(&mut self.qkv_proj, qkv_dim);
        resize_if_needed(&mut self.z_proj, output_dim);
        resize_if_needed(&mut self.beta_proj, num_heads);
        resize_if_needed(&mut self.alpha_proj, num_heads);
        resize_if_needed(&mut self.conv_input, qkv_dim);
        resize_if_needed(&mut self.conv_output, qkv_dim);
        resize_if_needed(&mut self.output_heads, output_dim);
        resize_if_needed(&mut self.gated_norm_buf, output_dim);
        resize_if_needed(&mut self.final_out, hidden_size);
    }
}

#[inline]
fn resize_if_needed(buf: &mut Vec<f32>, needed: usize) {
    if buf.len() < needed {
        buf.resize(needed, 0.0);
    }
}

/// **Unstable**: scalar GatedDeltaNet single-token step; being replaced by fused SIMD path.
///
/// Process a single token through the GatedDeltaNet layer.
///
/// `input`: hidden state `[hidden_size]`
/// `state`: mutable recurrent state for this layer
/// `weights`: layer weights
/// `geometry`: the layer's validated geometry
/// `scratch`: reusable scratch buffers
/// `output`: output buffer `[hidden_size]`, written in-place
pub fn gated_delta_net_step(
    input: &[f32],
    state: &mut GatedDeltaNetState,
    weights: &GatedDeltaNetWeights,
    geometry: &GdnGeometry,
    scratch: &mut GatedDeltaNetScratch,
    output: &mut [f32],
) {
    gated_delta_net_step_view(input, state, &weights.view(), geometry, scratch, output);
}

/// **Unstable**: [`gated_delta_net_step`] over borrowed layer weights.
///
/// The owned entry point calls this one, so both run the same arithmetic. The arguments are the
/// same apart from `weights`.
pub fn gated_delta_net_step_view(
    input: &[f32],
    state: &mut GatedDeltaNetState,
    weights: &GatedDeltaNetWeightsView<'_>,
    geometry: &GdnGeometry,
    scratch: &mut GatedDeltaNetScratch,
    output: &mut [f32],
) {
    gated_delta_net_step_with(
        input,
        state,
        weights,
        geometry,
        scratch,
        output,
        |_, _, _| {},
    );
}

/// **Unstable**: the matrix products a scalar GatedDeltaNet step can adjust.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnProjection {
    /// Concatenated queries, keys and values, before the causal convolution.
    Qkv,
    /// Gate values before the gated normalization.
    Z,
    /// The final projection of the normalized, gated heads.
    Output,
}

/// **Unstable**: [`gated_delta_net_step_view`] with an in-place adjustment after each
/// [`GdnProjection`]. The callback receives that matrix's input and output rows.
/// The update and decay projections are unchanged.
#[inline(always)]
pub fn gated_delta_net_step_with(
    input: &[f32],
    state: &mut GatedDeltaNetState,
    weights: &GatedDeltaNetWeightsView<'_>,
    geometry: &GdnGeometry,
    scratch: &mut GatedDeltaNetScratch,
    output: &mut [f32],
    mut adjust: impl FnMut(GdnProjection, &[f32], &mut [f32]),
) {
    let hidden = geometry.hidden_size();
    let num_heads = geometry.num_key_heads();
    let value_heads = geometry.num_value_heads();
    let ratio = value_heads / num_heads;
    let key_dim = geometry.key_head_dim();
    let value_dim = geometry.value_head_dim();
    let qkv_dim = geometry.qkv_dim();
    let output_dim = geometry.output_dim();
    let kernel_size = geometry.conv_kernel_dim();

    scratch.ensure_capacity(qkv_dim, output_dim, value_heads, hidden);

    // 1. Projections (BLAS: input [1, hidden] @ weight^T [qkv_dim, hidden])
    let qkv = &mut scratch.qkv_proj[..qkv_dim];
    weights
        .in_proj_qkv
        .matmul_bt(input, qkv, 1, hidden, qkv_dim, &mut scratch.bf16);

    adjust(GdnProjection::Qkv, input, qkv);

    let z = &mut scratch.z_proj[..output_dim];
    weights
        .in_proj_z
        .matmul_bt(input, z, 1, hidden, output_dim, &mut scratch.bf16);

    adjust(GdnProjection::Z, input, z);

    matmul_bt(
        input,
        weights.in_proj_b,
        &mut scratch.beta_proj[..value_heads],
        1,
        hidden,
        value_heads,
    );

    matmul_bt(
        input,
        weights.in_proj_a,
        &mut scratch.alpha_proj[..value_heads],
        1,
        hidden,
        value_heads,
    );

    // Apply sigmoid to beta
    for b in &mut scratch.beta_proj[..value_heads] {
        *b = sigmoid(*b);
    }

    // 2. Conv1d (causal, depthwise)
    // Shift conv buffer left and append new QKV
    apply_causal_conv1d(
        &scratch.qkv_proj[..qkv_dim],
        &mut state.conv_buffer,
        weights.conv1d_weight,
        &mut scratch.conv_output[..qkv_dim],
        qkv_dim,
        kernel_size,
    );

    // 2b. Apply SiLU activation to conv output (critical — HuggingFace applies this before split)
    for v in &mut scratch.conv_output[..qkv_dim] {
        *v = *v / (1.0 + (-*v).exp()); // silu(x) = x * sigmoid(x)
    }

    // 3. Split conv output into Q, K, V per head
    let q_total = num_heads * key_dim;
    let k_total = num_heads * key_dim;
    // V starts after Q and K
    let v_offset = q_total + k_total;

    // 4-7. Process each head (value-head loop; Q/K use k_head = h/ratio)
    for h in 0..value_heads {
        let k_head = h / ratio;
        let q_start = k_head * key_dim;
        let k_start = q_total + k_head * key_dim;
        let v_start = v_offset + h * value_dim;

        // Extract per-head Q, K, V
        let mut q = scratch.conv_output[q_start..q_start + key_dim].to_vec();
        let mut k = scratch.conv_output[k_start..k_start + key_dim].to_vec();
        let v: Vec<f32> = scratch.conv_output[v_start..v_start + value_dim].to_vec();

        // 4. L2-normalize Q and K
        l2_normalize_vec(&mut q);
        l2_normalize_vec(&mut k);

        // 5. Compute decay gate
        let alpha_h = scratch.alpha_proj[h];
        let g = compute_decay_gate(weights.a_log[h], alpha_h, weights.dt_bias[h]);

        // 6. Recurrent state update
        let s = state.s_matrix_mut(h);

        // Decay: S *= g
        for val in s.iter_mut() {
            *val *= g;
        }

        // Retrieve: kv_mem = S^T @ k → [value_dim]
        // S is [key_dim, value_dim], k is [key_dim]
        // kv_mem[j] = sum_i S[i,j] * k[i]
        let mut kv_mem = vec![0.0f32; value_dim];
        for i in 0..key_dim {
            for j in 0..value_dim {
                kv_mem[j] += s[i * value_dim + j] * k[i];
            }
        }

        // Delta: delta = (v - kv_mem) * beta
        let beta_h = scratch.beta_proj[h];
        let mut delta = vec![0.0f32; value_dim];
        for j in 0..value_dim {
            delta[j] = (v[j] - kv_mem[j]) * beta_h;
        }

        // Update: S += outer(k, delta)
        for i in 0..key_dim {
            for j in 0..value_dim {
                s[i * value_dim + j] += k[i] * delta[j];
            }
        }

        // 7. Output: o = S^T @ q / sqrt(key_dim)
        let scale = 1.0 / (key_dim as f32).sqrt();
        let out_start = h * value_dim;
        for j in 0..value_dim {
            let mut sum = 0.0f32;
            for i in 0..key_dim {
                sum += s[i * value_dim + j] * q[i];
            }
            scratch.output_heads[out_start + j] = sum * scale;
        }
    }

    // 8. Gated RMSNorm + output projection
    // norm_weight is [value_dim] (per-head), applied to each head independently
    // Then gated with z: out = gate(z) * (x / rms(x)) * gamma (per head)
    let value_dim = geometry.value_head_dim();
    let gamma = &weights.norm_weight[..value_dim];
    let eps = geometry.rms_norm_eps();
    for h in 0..value_heads {
        let head = h * value_dim..(h + 1) * value_dim;
        let x = &scratch.output_heads[head.clone()];
        let z = &scratch.z_proj[head.clone()];
        let out = &mut scratch.gated_norm_buf[head];
        match geometry.output_gate() {
            GdnOutputGate::Silu => gated_rms_norm(x, z, gamma, out, eps),
            GdnOutputGate::Sigmoid => sigmoid_gated_rms_norm(x, z, gamma, out, eps),
        }
    }

    // Output projection: [1, output_dim] @ out_proj^T [hidden, output_dim]
    let heads = &scratch.gated_norm_buf[..output_dim];
    let output = &mut output[..hidden];
    weights
        .out_proj
        .matmul_bt(heads, output, 1, output_dim, hidden, &mut scratch.bf16);
    adjust(GdnProjection::Output, heads, output);
}

/// Apply causal depthwise conv1d.
///
/// Maintains a rolling buffer of the last (kernel_size - 1) inputs.
/// For each channel independently: output[ch] = sum(buffer[ch, :] * weight[ch, :])
fn apply_causal_conv1d(
    new_input: &[f32],
    conv_buffer: &mut [f32],
    conv_weight: &[f32],
    output: &mut [f32],
    conv_dim: usize,
    kernel_size: usize,
) {
    let buf_len = kernel_size - 1;

    for ch in 0..conv_dim {
        // Compute convolution: last (kernel_size-1) values from buffer + new value
        let mut sum = 0.0f32;

        // Weights are stored as [conv_dim, kernel_size] — one row per channel
        let w_offset = ch * kernel_size;

        // Buffer values (oldest to newest)
        for t in 0..buf_len {
            sum += conv_buffer[ch * buf_len + t] * conv_weight[w_offset + t];
        }

        // Current input value (last weight)
        sum += new_input[ch] * conv_weight[w_offset + buf_len];

        output[ch] = sum;

        // Shift buffer left and append new value
        for t in 0..buf_len.saturating_sub(1) {
            conv_buffer[ch * buf_len + t] = conv_buffer[ch * buf_len + t + 1];
        }
        if buf_len > 0 {
            conv_buffer[ch * buf_len + buf_len - 1] = new_input[ch];
        }
    }
}

/// **Unstable**: scalar L2 normalisation; may be replaced by SIMD path from gdn_fused.
///
/// L2-normalize a vector in-place. Matches FLA library: x / sqrt(sum(x^2) + eps).
///
/// ADR-080 C1 fail-closed (#850): a non-finite input (NaN/Inf lane) makes `norm_sq`
/// non-finite too (squaring any non-finite value yields +inf or NaN, and summing any
/// non-finite term keeps the sum non-finite), so checking `norm_sq.is_finite()` alone
/// detects the whole-vector invalid case. GDN state persists across tokens, so letting
/// a poisoned vector through here would contaminate every subsequent token; the whole
/// vector is assigned the literal `0.0` directly rather than multiplied through a
/// zeroed reciprocal (`NaN * 0.0 == NaN` under IEEE-754, so a plain guarded-reciprocal
/// multiply cannot recover a poisoned lane). A zero-input vector stays the CPU's
/// original epsilon-regularized graceful case (`norm_sq == 0.0` is finite, so it flows
/// through the normal path and yields an all-zero output via the numerator).
#[inline]
pub fn l2_normalize_vec(x: &mut [f32]) {
    let eps = 1e-6f32;
    let norm_sq: f32 = x.iter().map(|v| v * v).sum();
    if !norm_sq.is_finite() {
        for v in x.iter_mut() {
            *v = 0.0;
        }
        return;
    }
    let inv_norm = 1.0 / (norm_sq + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv_norm;
    }
}

/// Compute decay gate: g = exp(-exp(a_log) * softplus(alpha + dt_bias))
#[inline]
fn compute_decay_gate(a_log: f32, alpha: f32, dt_bias: f32) -> f32 {
    // `a_log.exp()` overflows f32 to +inf for a_log > ~88. Paired with a very negative
    // `alpha + dt_bias` (softplus underflows to 0.0), the product is `inf * 0.0` = NaN and
    // `exp(NaN)` = NaN — which then propagates through the recurrent state S and poisons
    // every subsequent token. Clamp the decay rate to finite so the product stays finite:
    // `huge * 0 = 0` → g = 1 (the dt≈0 "no decay" limit), `huge * positive` → -inf → g = 0
    // (full decay). No effect for valid checkpoints, where a_log stays O(1).
    let a = a_log.exp().min(f32::MAX);
    let sp = softplus(alpha + dt_bias);
    (-a * sp).exp()
}

/// **Unstable**: numerically-stable softplus, shared with gdn_fused.
///
/// softplus(x) = ln(1 + exp(x)), numerically stable.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x // For large x, ln(1+exp(x)) ≈ x
    } else {
        // `(1.0 + x.exp()).ln()` rounds to 0 below x ≈ -16.6 in f32, where the true value is
        // ≈ exp(x); `ln_1p` keeps that tail, so the decay gate still decays there.
        x.exp().ln_1p()
    }
}

/// **Unstable**: sigmoid activation, shared with gdn_fused.
///
/// sigmoid(x) = 1 / (1 + exp(-x))
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// **Unstable**: gated RMSNorm scalar reference path; used in tests as parity baseline.
///
/// Gated RMSNorm: out = silu(z) * (x / rms(x)) * gamma
///
/// `x`: input `[dim]`
/// `z`: output gate `[dim]` (NOT sigmoided — raw projection output used as gate)
/// `gamma`: learnable scale `[dim]`
/// `out`: output buffer `[dim]`
/// `eps`: epsilon for numerical stability
pub fn gated_rms_norm(x: &[f32], z: &[f32], gamma: &[f32], out: &mut [f32], eps: f32) {
    // silu(z) = z * sigmoid(z) = z / (1 + exp(-z))
    rms_norm_gated_by(x, z, gamma, out, eps, |z| z / (1.0 + (-z).exp()));
}

/// **Unstable**: [`gated_rms_norm`] with a sigmoid gate: out = sigmoid(z) * (x / rms(x)) * gamma
pub fn sigmoid_gated_rms_norm(x: &[f32], z: &[f32], gamma: &[f32], out: &mut [f32], eps: f32) {
    rms_norm_gated_by(x, z, gamma, out, eps, sigmoid);
}

#[inline]
fn rms_norm_gated_by(
    x: &[f32],
    z: &[f32],
    gamma: &[f32],
    out: &mut [f32],
    eps: f32,
    gate: impl Fn(f32) -> f32,
) {
    let dim = x.len();
    debug_assert_eq!(z.len(), dim);
    debug_assert_eq!(gamma.len(), dim);
    debug_assert!(out.len() >= dim);

    // RMS of x
    let sum_sq: f32 = x.iter().map(|v| v * v).sum();
    let rms = (sum_sq / dim as f32 + eps).sqrt();
    let inv_rms = 1.0 / rms;

    // Reference: hidden = weight * rms_norm(x) * activation(gate)
    for i in 0..dim {
        out[i] = (x[i] * inv_rms) * gamma[i] * gate(z[i]);
    }
}

#[cfg(test)]
mod tests;
