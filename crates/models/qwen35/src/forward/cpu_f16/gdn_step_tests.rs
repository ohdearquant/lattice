use super::*;

/// A decay gate that underflows to exactly zero must not multiply an
/// overflowing `S^T @ k`: `0 * inf` is NaN and would poison the state.
#[test]
fn gdn_f16_step_zero_decay_keeps_an_overflowing_state_finite() {
    let cfg = Qwen35Config::qwen35_2b();
    let hidden = cfg.hidden_size;
    let qkv_dim = cfg.linear_qkv_dim();
    let output_dim = cfg.linear_output_dim();
    let num_heads = cfg.linear_num_key_heads;
    let kernel_size = cfg.linear_conv_kernel_dim;

    // f16 1.0 projections and conv taps make every key component positive.
    let weights = F16GatedDeltaNetWeights {
        in_proj_qkv: vec![0x3C00u16; qkv_dim * hidden],
        in_proj_qkv_rows: qkv_dim,
        in_proj_qkv_cols: hidden,
        in_proj_z: vec![0u16; output_dim * hidden],
        in_proj_z_rows: output_dim,
        in_proj_z_cols: hidden,
        in_proj_b: vec![0u16; num_heads * hidden],
        in_proj_b_rows: num_heads,
        in_proj_b_cols: hidden,
        in_proj_a: vec![0u16; num_heads * hidden],
        in_proj_a_rows: num_heads,
        in_proj_a_cols: hidden,
        a_log: vec![10.0f32; num_heads],
        dt_bias: vec![20.0f32; num_heads],
        conv1d_weight: vec![1.0f32; qkv_dim * kernel_size],
        conv_dim: qkv_dim,
        kernel_size,
        norm_weight: vec![0.0f32; output_dim],
        out_proj: vec![0u16; hidden * output_dim],
        out_proj_rows: hidden,
        out_proj_cols: output_dim,
    };

    let mut state = GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(&cfg));
    state.s_matrices.fill(f32::MAX);
    let mut scratch = GatedDeltaNetFusedScratch::default();
    let input = vec![1.0f32; hidden];
    let mut output = vec![0.0f32; hidden];

    gated_delta_net_step_fused_f16(
        &input,
        &mut state,
        &weights,
        &cfg,
        &mut scratch,
        &mut output,
    );

    assert!(state.s_matrices.iter().all(|v| v.is_finite()));
    assert!(output.iter().all(|v| v.is_finite()));
}
