use super::*;
use lattice_arch::qwen35_config::{LayerType, Qwen35Config};

struct NullTensorSource;

/// A mock tensor source backed by a HashMap. Returns MissingTensor for unknown names.
struct MockTensorSource {
    tensors: std::collections::HashMap<String, (Vec<f32>, Vec<usize>)>,
}

impl TensorSource for MockTensorSource {
    fn has_tensor(&mut self, name: &str) -> Result<bool, InferenceError> {
        Ok(self.tensors.contains_key(name))
    }
    fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>, InferenceError> {
        Ok(self.tensors.get(name).map(|(_, s)| s.clone()))
    }
    fn get_f32_tensor_owned(
        &mut self,
        name: &str,
    ) -> Result<(Vec<f32>, Vec<usize>), InferenceError> {
        self.tensors
            .get(name)
            .map(|(d, s)| (d.clone(), s.clone()))
            .ok_or_else(|| InferenceError::MissingTensor(name.to_string()))
    }
}

/// A mock tensor source whose declared metadata shape (`tensor_shape`) can differ
/// from the actual stored tensor shape, and which counts calls to
/// `get_f32_tensor_owned`. Used to prove the shape preflight in
/// `load_owned_tensor_checked` rejects a mismatch from metadata alone, without
/// ever materializing the owned buffer.
struct CallCountingMockTensorSource {
    /// name -> (data, declared shape returned by `tensor_shape`)
    tensors: std::collections::HashMap<String, (Vec<f32>, Vec<usize>)>,
    owned_get_calls: std::cell::Cell<usize>,
}

impl TensorSource for CallCountingMockTensorSource {
    fn has_tensor(&mut self, name: &str) -> Result<bool, InferenceError> {
        Ok(self.tensors.contains_key(name))
    }
    fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>, InferenceError> {
        Ok(self.tensors.get(name).map(|(_, s)| s.clone()))
    }
    fn get_f32_tensor_owned(
        &mut self,
        name: &str,
    ) -> Result<(Vec<f32>, Vec<usize>), InferenceError> {
        self.owned_get_calls.set(self.owned_get_calls.get() + 1);
        self.tensors
            .get(name)
            .map(|(d, s)| (d.clone(), s.clone()))
            .ok_or_else(|| InferenceError::MissingTensor(name.to_string()))
    }
}

/// A mock tensor source that counts calls to `get_f32_tensor_owned`, so a test can
/// assert a shape mismatch is caught from the header-declared shape without ever
/// copying the tensor's data.
struct CountingTensorSource {
    tensors: std::collections::HashMap<String, (Vec<f32>, Vec<usize>)>,
    materialize_calls: std::cell::Cell<usize>,
}

impl TensorSource for CountingTensorSource {
    fn has_tensor(&mut self, name: &str) -> Result<bool, InferenceError> {
        Ok(self.tensors.contains_key(name))
    }
    fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>, InferenceError> {
        Ok(self.tensors.get(name).map(|(_, s)| s.clone()))
    }
    fn get_f32_tensor_owned(
        &mut self,
        name: &str,
    ) -> Result<(Vec<f32>, Vec<usize>), InferenceError> {
        self.materialize_calls.set(self.materialize_calls.get() + 1);
        self.tensors
            .get(name)
            .map(|(d, s)| (d.clone(), s.clone()))
            .ok_or_else(|| InferenceError::MissingTensor(name.to_string()))
    }
}

impl TensorSource for NullTensorSource {
    fn has_tensor(&mut self, _name: &str) -> Result<bool, InferenceError> {
        Ok(false)
    }
    fn tensor_shape(&mut self, _name: &str) -> Result<Option<Vec<usize>>, InferenceError> {
        Ok(None)
    }
    fn get_f32_tensor_owned(
        &mut self,
        name: &str,
    ) -> Result<(Vec<f32>, Vec<usize>), InferenceError> {
        Err(InferenceError::MissingTensor(name.to_string()))
    }
}

/// Verify that a key-head-shaped in_proj_b tensor in an asymmetric GDN config is rejected
/// at load time (returns Err, not Ok or panic).
#[test]
fn gdn_decay_tensor_key_head_shape_rejected() {
    // qwen36_35b_a3b has linear_num_key_heads=16, linear_num_value_heads=Some(32) —
    // an asymmetric config so the shape check actually does something.
    let cfg = Qwen35Config::qwen36_35b_a3b();
    let hidden = cfg.hidden_size; // 2048
    let key_heads = cfg.linear_num_key_heads; // 16
    let value_heads = cfg.linear_num_value_heads(); // 32
    let qkv_dim = cfg.linear_qkv_dim();
    let output_dim = cfg.linear_output_dim();

    assert_ne!(
        key_heads, value_heads,
        "test requires asymmetric key/value heads"
    );

    let prefix = "layers.0";
    let mut src = MockTensorSource {
        tensors: [
            // qkv and z are correctly-shaped so the in_proj_b mismatch below is the
            // first (and only) error load_linear_attention_weights should surface.
            (
                format!("{prefix}.linear_attn.in_proj_qkv.weight"),
                (vec![0.0f32; qkv_dim * hidden], vec![qkv_dim, hidden]),
            ),
            (
                format!("{prefix}.linear_attn.in_proj_z.weight"),
                (vec![0.0f32; output_dim * hidden], vec![output_dim, hidden]),
            ),
            // in_proj_b is key-head-shaped ([16, hidden]) instead of value-head-shaped
            // ([32, hidden]) — this should be caught by load_owned_tensor_checked
            (
                format!("{prefix}.linear_attn.in_proj_b.weight"),
                (vec![0.0f32; key_heads * hidden], vec![key_heads, hidden]),
            ),
        ]
        .into_iter()
        .collect(),
    };

    let result = load_linear_attention_weights(&mut src, &cfg, prefix, CpuWeightStore::F32);

    match result {
        Err(InferenceError::ShapeMismatch {
            name,
            expected,
            actual,
        }) => {
            assert!(
                name.contains("in_proj_b"),
                "mismatch should name the in_proj_b tensor, got: {name}"
            );
            assert_eq!(
                expected,
                vec![value_heads, hidden],
                "expected shape should be value-head-sized"
            );
            assert_eq!(
                actual,
                vec![key_heads, hidden],
                "actual shape should reflect the key-head-shaped data we supplied"
            );
        }
        Err(e) => panic!("expected ShapeMismatch, got a different error: {e}"),
        Ok(_) => panic!("expected Err for key-head-shaped decay tensor, got Ok"),
    }
}

/// A finite but undersized dense-FFN `gate_proj` tensor must be rejected during
/// loading (`Err(ShapeMismatch)`), not accepted and left to panic downstream in
/// the GEMM bounds assertion during the forward pass.
#[test]
fn dense_ffn_undersized_gate_proj_shape_rejected() {
    let cfg = Qwen35Config::qwen35_0_8b();
    let hidden = cfg.hidden_size;
    let intermediate = cfg.intermediate_size;
    let prefix = "layers.0";
    let undersized_rows = intermediate / 2;

    let mut src = MockTensorSource {
        tensors: [(
            format!("{prefix}.mlp.gate_proj.weight"),
            (
                vec![0.0f32; undersized_rows * hidden],
                vec![undersized_rows, hidden],
            ),
        )]
        .into_iter()
        .collect(),
    };

    match load_dense_ffn_weights(&mut src, &cfg, prefix, CpuWeightStore::F32) {
        Err(InferenceError::ShapeMismatch {
            name,
            expected,
            actual,
        }) => {
            assert!(
                name.contains("gate_proj"),
                "mismatch should name the gate_proj tensor, got: {name}"
            );
            assert_eq!(expected, vec![intermediate, hidden]);
            assert_eq!(actual, vec![undersized_rows, hidden]);
        }
        Err(e) => panic!("expected ShapeMismatch, got a different error: {e}"),
        Ok(_) => panic!("expected Err for undersized gate_proj, got Ok"),
    }
}

/// A `gate_proj` tensor whose safetensors-declared axis shape is transposed
/// (`[hidden, intermediate]` instead of `[intermediate, hidden]`) but has the same
/// total element count must be rejected, not silently reinterpreted as row-major.
/// Before the loader validated declared axis shapes, only the flattened element
/// count was checked, so a transposed tensor with matching element count passed
/// ingress and was misparsed, producing silently wrong outputs downstream.
#[test]
fn dense_ffn_rejects_transposed_gate_proj_with_matching_element_count() {
    let cfg = Qwen35Config {
        hidden_size: 4,
        intermediate_size: 8,
        ..Qwen35Config::qwen35_2b()
    };
    let hidden = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let prefix = "layers.0";

    let mut src = MockTensorSource {
        tensors: [
            // Declared as [hidden, intermediate] — the transpose of the expected
            // [intermediate, hidden] — with the same total element count (32).
            (
                format!("{prefix}.mlp.gate_proj.weight"),
                (vec![0.0f32; hidden * inter], vec![hidden, inter]),
            ),
            (
                format!("{prefix}.mlp.up_proj.weight"),
                (vec![0.0f32; inter * hidden], vec![inter, hidden]),
            ),
            (
                format!("{prefix}.mlp.down_proj.weight"),
                (vec![0.0f32; hidden * inter], vec![hidden, inter]),
            ),
        ]
        .into_iter()
        .collect(),
    };

    match load_dense_ffn_weights(&mut src, &cfg, prefix, CpuWeightStore::F32) {
        Err(InferenceError::ShapeMismatch {
            name,
            expected,
            actual,
        }) => {
            assert!(
                name.contains("gate_proj"),
                "mismatch should name the gate_proj tensor, got: {name}"
            );
            assert_eq!(expected, vec![inter, hidden]);
            assert_eq!(actual, vec![hidden, inter]);
        }
        Err(e) => panic!("expected ShapeMismatch, got a different error: {e}"),
        Ok(_) => panic!("expected Err for transposed gate_proj, got Ok"),
    }
}

/// A finite but undersized full-attention `q_proj` tensor (half the required
/// `2*q_dim` rows for the attn_output_gate=true fused Q+gate projection) must be
/// rejected during loading, not accepted and left to panic downstream.
#[test]
fn full_attention_undersized_q_proj_shape_rejected() {
    let cfg = Qwen35Config::qwen35_0_8b();
    let hidden = cfg.hidden_size;
    let q_dim = cfg.full_q_dim();
    let prefix = "layers.0";
    let undersized_rows = q_dim; // expected 2*q_dim; supply only q_dim rows

    let mut src = MockTensorSource {
        tensors: [(
            format!("{prefix}.self_attn.q_proj.weight"),
            (
                vec![0.0f32; undersized_rows * hidden],
                vec![undersized_rows, hidden],
            ),
        )]
        .into_iter()
        .collect(),
    };

    let result = load_full_attention_weights(&mut src, &cfg, prefix, CpuWeightStore::F32);

    match result {
        Err(InferenceError::ShapeMismatch {
            name,
            expected,
            actual,
        }) => {
            assert!(
                name.contains("q_proj"),
                "mismatch should name the q_proj tensor, got: {name}"
            );
            assert_eq!(expected, vec![2 * q_dim, hidden]);
            assert_eq!(actual, vec![undersized_rows, hidden]);
        }
        Err(e) => panic!("expected ShapeMismatch, got a different error: {e}"),
        Ok(_) => panic!("expected Err for undersized q_proj, got Ok"),
    }
}

/// A finite but undersized GDN `in_proj_qkv` tensor must be rejected during
/// loading, not accepted and left to panic downstream.
#[test]
fn gdn_undersized_in_proj_qkv_shape_rejected() {
    let cfg = Qwen35Config::qwen35_0_8b();
    let hidden = cfg.hidden_size;
    let qkv_dim = cfg.linear_qkv_dim();
    let prefix = "layers.0";
    let undersized_rows = qkv_dim / 2;

    let mut src = MockTensorSource {
        tensors: [(
            format!("{prefix}.linear_attn.in_proj_qkv.weight"),
            (
                vec![0.0f32; undersized_rows * hidden],
                vec![undersized_rows, hidden],
            ),
        )]
        .into_iter()
        .collect(),
    };

    let result = load_linear_attention_weights(&mut src, &cfg, prefix, CpuWeightStore::F32);

    match result {
        Err(InferenceError::ShapeMismatch {
            name,
            expected,
            actual,
        }) => {
            assert!(
                name.contains("in_proj_qkv"),
                "mismatch should name the in_proj_qkv tensor, got: {name}"
            );
            assert_eq!(expected, vec![qkv_dim, hidden]);
            assert_eq!(actual, vec![undersized_rows, hidden]);
        }
        Err(e) => panic!("expected ShapeMismatch, got a different error: {e}"),
        Ok(_) => panic!("expected Err for undersized in_proj_qkv, got Ok"),
    }
}

#[test]
fn shape_mismatch_rejected_before_tensor_data_is_materialized() {
    let mut src = CountingTensorSource {
        tensors: [("t".to_string(), (vec![0.0f32; 4], vec![4, 1]))]
            .into_iter()
            .collect(),
        materialize_calls: std::cell::Cell::new(0),
    };

    let result = load_owned_tensor_checked(&mut src, "t", &[1, 4]);

    assert!(
        matches!(result, Err(InferenceError::ShapeMismatch { .. })),
        "expected ShapeMismatch, got {result:?}"
    );
    assert_eq!(
        src.materialize_calls.get(),
        0,
        "a declared-shape mismatch must be rejected before the tensor data is copied"
    );
}

#[test]
fn moe_missing_num_experts_returns_err_not_panic() {
    let mut cfg = Qwen35Config::qwen36_35b_a3b();
    cfg.num_experts = None;
    cfg.num_experts_per_tok = Some(8);
    let mut src = NullTensorSource;
    let result = load_moe_ffn_weights(&mut src, &cfg, "layers.0", cfg.hidden_size);
    match result {
        Err(InferenceError::InvalidInput(msg)) => {
            assert!(
                msg.contains("num_experts"),
                "message should name the field: {msg}"
            );
        }
        Err(e) => panic!("expected InvalidInput, got a different error: {e}"),
        Ok(_) => panic!("expected Err, got Ok"),
    }
}

#[test]
fn moe_missing_num_experts_per_tok_returns_err_not_panic() {
    let mut cfg = Qwen35Config::qwen36_35b_a3b();
    cfg.num_experts = Some(256);
    cfg.num_experts_per_tok = None;
    let mut src = NullTensorSource;
    let result = load_moe_ffn_weights(&mut src, &cfg, "layers.0", cfg.hidden_size);
    match result {
        Err(InferenceError::InvalidInput(msg)) => {
            assert!(
                msg.contains("num_experts_per_tok"),
                "message should name the field: {msg}"
            );
        }
        Err(e) => panic!("expected InvalidInput, got a different error: {e}"),
        Ok(_) => panic!("expected Err, got Ok"),
    }
}

// ── checked_* overflow-guard boundary tests ─────────────────────────────────────
//
// These dimension products are derived from config.json fields (an untrusted
// checkpoint directory). A config with maliciously large but individually
// in-range `usize` fields (e.g. num_attention_heads and head_dim each valid
// on their own) can make the *product* overflow usize, which would silently
// wrap to a small value in release builds and load a shape-incompatible
// (undersized) tensor buffer, or panic in debug builds. `checked_*` must
// reject the overflowing case with a typed `InvalidInput` error and accept a
// large-but-non-overflowing product.

#[test]
fn checked_double_accepts_large_valid_and_rejects_overflow() {
    assert_eq!(checked_double(usize::MAX / 2, "x").unwrap(), usize::MAX - 1);
    assert!(checked_double(usize::MAX, "x").is_err());
}

#[test]
fn checked_full_q_dim_accepts_large_valid_and_rejects_overflow() {
    let mut cfg = Qwen35Config::qwen35_0_8b();
    cfg.num_attention_heads = 1 << 40;
    cfg.head_dim = 1 << 20;
    assert_eq!(checked_full_q_dim(&cfg).unwrap(), 1 << 60);

    cfg.num_attention_heads = usize::MAX;
    cfg.head_dim = 2;
    match checked_full_q_dim(&cfg) {
        Err(InferenceError::InvalidInput(msg)) => assert!(msg.contains("q_dim")),
        other => panic!("expected InvalidInput overflow error, got {other:?}"),
    }
}

#[test]
fn checked_full_kv_dim_accepts_large_valid_and_rejects_overflow() {
    let mut cfg = Qwen35Config::qwen35_0_8b();
    cfg.num_key_value_heads = 1 << 40;
    cfg.head_dim = 1 << 20;
    assert_eq!(checked_full_kv_dim(&cfg).unwrap(), 1 << 60);

    cfg.num_key_value_heads = usize::MAX;
    cfg.head_dim = 2;
    match checked_full_kv_dim(&cfg) {
        Err(InferenceError::InvalidInput(msg)) => assert!(msg.contains("kv_dim")),
        other => panic!("expected InvalidInput overflow error, got {other:?}"),
    }
}

#[test]
fn checked_linear_qkv_dim_accepts_large_valid_and_rejects_overflow() {
    let mut cfg = Qwen35Config::qwen35_0_8b();
    cfg.linear_num_key_heads = 1 << 20;
    cfg.linear_key_head_dim = 1 << 20;
    cfg.linear_num_value_heads = Some(1 << 20);
    cfg.linear_value_head_dim = 1 << 20;
    // k = v = 1<<40, qkv = k + k + v = 3<<40 -- large but well within usize range.
    assert_eq!(checked_linear_qkv_dim(&cfg).unwrap(), 3 * (1usize << 40));

    cfg.linear_num_key_heads = usize::MAX;
    cfg.linear_key_head_dim = 2;
    match checked_linear_qkv_dim(&cfg) {
        Err(InferenceError::InvalidInput(msg)) => assert!(msg.contains("overflows usize")),
        other => panic!("expected InvalidInput overflow error, got {other:?}"),
    }
}

#[test]
fn checked_linear_output_dim_accepts_large_valid_and_rejects_overflow() {
    let mut cfg = Qwen35Config::qwen35_0_8b();
    cfg.linear_num_value_heads = Some(1 << 40);
    cfg.linear_value_head_dim = 1 << 20;
    assert_eq!(checked_linear_output_dim(&cfg).unwrap(), 1 << 60);

    cfg.linear_num_value_heads = Some(usize::MAX);
    cfg.linear_value_head_dim = 2;
    match checked_linear_output_dim(&cfg) {
        Err(InferenceError::InvalidInput(msg)) => assert!(msg.contains("output_dim")),
        other => panic!("expected InvalidInput overflow error, got {other:?}"),
    }
}

// ── shape-preflight-before-materialization tests ───────────────────────────────
//
// `load_owned_tensor_checked` must reject a shape mismatch using only the
// metadata `tensor_shape` returns, before ever calling `get_f32_tensor_owned`.
// A checkpoint tensor whose declared shape is oversized should not pay the cost
// of decoding/copying the owned buffer just to be rejected afterward.

#[test]
fn mismatched_shape_rejected_without_materializing_owned_buffer() {
    let name = "layers.0.mlp.gate_proj.weight";
    // Declared (metadata) shape is huge and mismatched; the actual stored data is
    // tiny, so if the preflight were skipped and get_f32_tensor_owned were called,
    // it would return this tiny buffer paired with the huge declared shape below.
    let declared_mismatched_shape = vec![1 << 20, 1 << 20];
    let mut src = CallCountingMockTensorSource {
        tensors: [(
            name.to_string(),
            (vec![0.0f32; 4], declared_mismatched_shape.clone()),
        )]
        .into_iter()
        .collect(),
        owned_get_calls: std::cell::Cell::new(0),
    };

    let result = load_owned_tensor_checked(&mut src, name, &[4, 4]);

    match result {
        Err(InferenceError::ShapeMismatch {
            name: got_name,
            expected,
            actual,
        }) => {
            assert_eq!(got_name, name);
            assert_eq!(expected, vec![4, 4]);
            assert_eq!(actual, declared_mismatched_shape);
        }
        other => panic!("expected ShapeMismatch, got {other:?}"),
    }
    assert_eq!(
        src.owned_get_calls.get(),
        0,
        "a mismatched tensor must be rejected via the metadata preflight \
             without ever materializing the owned buffer"
    );
}

#[test]
fn correctly_shaped_tensor_still_loads() {
    let name = "layers.0.mlp.gate_proj.weight";
    let mut src = CallCountingMockTensorSource {
        tensors: [(name.to_string(), (vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]))]
            .into_iter()
            .collect(),
        owned_get_calls: std::cell::Cell::new(0),
    };

    let result = load_owned_tensor_checked(&mut src, name, &[2, 2]);

    assert_eq!(result.unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        src.owned_get_calls.get(),
        1,
        "a correctly-shaped tensor must still be materialized exactly once"
    );
}

#[test]
fn moe_gate_up_shape_overflow_returns_err_not_panic() {
    let mut cfg = Qwen35Config::qwen36_35b_a3b();
    cfg.num_experts = Some(256);
    cfg.num_experts_per_tok = Some(8);
    cfg.moe_intermediate_size = Some(usize::MAX);
    let hidden = cfg.hidden_size;
    // The router's gate.weight is present and correctly shaped so the loader
    // actually reaches the overflowing gate_up_proj shape computation instead of
    // failing earlier on a missing tensor.
    let mut src = MockTensorSource {
        tensors: [(
            "layers.0.mlp.gate.weight".to_string(),
            (vec![0.0f32; 256 * hidden], vec![256, hidden]),
        )]
        .into_iter()
        .collect(),
    };
    let result = load_moe_ffn_weights(&mut src, &cfg, "layers.0", hidden);
    match result {
        Err(InferenceError::InvalidInput(msg)) => {
            assert!(
                msg.contains("moe_intermediate_size"),
                "message should name the field: {msg}"
            );
        }
        Err(e) => panic!("expected InvalidInput, got a different error: {e}"),
        Ok(_) => panic!("expected Err for overflowing moe_intermediate_size, got Ok"),
    }
}

/// A tiny, single-layer, dense-FFN, linear-attention-only config used to exercise
/// `load_weights` end-to-end without a real checkpoint.
fn tiny_linear_layer_cfg() -> Qwen35Config {
    Qwen35Config {
        hidden_size: 4,
        num_hidden_layers: 1,
        vocab_size: 4,
        intermediate_size: 8,
        linear_num_key_heads: 1,
        linear_key_head_dim: 2,
        linear_num_value_heads: Some(1),
        linear_value_head_dim: 2,
        linear_conv_kernel_dim: 2,
        layer_types: vec![LayerType::LinearAttention],
        layer_mask: vec![true],
        tie_word_embeddings: true,
        ..Qwen35Config::qwen35_2b()
    }
}

/// Build a complete, cfg-consistent tensor set for `tiny_linear_layer_cfg()`, with
/// `input_layernorm`/`post_attention_layernorm` shaped `[hidden]` (or overridden via
/// `iln_len`/`paln_len` to a malformed length).
fn tiny_linear_layer_tensors(
    cfg: &Qwen35Config,
    iln_len: usize,
    paln_len: usize,
) -> MockTensorSource {
    let hidden = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let vocab = cfg.vocab_size;
    let qkv_dim = cfg.linear_qkv_dim();
    let output_dim = cfg.linear_output_dim();
    let value_heads = cfg.linear_num_value_heads();
    let kernel_size = cfg.linear_conv_kernel_dim;
    let prefix = "model.language_model.layers.0";

    MockTensorSource {
        tensors: [
            (
                "model.language_model.embed_tokens.weight".to_string(),
                (vec![0.0f32; vocab * hidden], vec![vocab, hidden]),
            ),
            (
                "model.language_model.norm.weight".to_string(),
                (vec![1.0f32; hidden], vec![hidden]),
            ),
            (
                format!("{prefix}.input_layernorm.weight"),
                (vec![1.0f32; iln_len], vec![iln_len]),
            ),
            (
                format!("{prefix}.post_attention_layernorm.weight"),
                (vec![1.0f32; paln_len], vec![paln_len]),
            ),
            (
                format!("{prefix}.mlp.gate_proj.weight"),
                (vec![0.0f32; inter * hidden], vec![inter, hidden]),
            ),
            (
                format!("{prefix}.mlp.up_proj.weight"),
                (vec![0.0f32; inter * hidden], vec![inter, hidden]),
            ),
            (
                format!("{prefix}.mlp.down_proj.weight"),
                (vec![0.0f32; hidden * inter], vec![hidden, inter]),
            ),
            (
                format!("{prefix}.linear_attn.in_proj_qkv.weight"),
                (vec![0.0f32; qkv_dim * hidden], vec![qkv_dim, hidden]),
            ),
            (
                format!("{prefix}.linear_attn.in_proj_z.weight"),
                (vec![0.0f32; output_dim * hidden], vec![output_dim, hidden]),
            ),
            (
                format!("{prefix}.linear_attn.in_proj_b.weight"),
                (
                    vec![0.0f32; value_heads * hidden],
                    vec![value_heads, hidden],
                ),
            ),
            (
                format!("{prefix}.linear_attn.in_proj_a.weight"),
                (
                    vec![0.0f32; value_heads * hidden],
                    vec![value_heads, hidden],
                ),
            ),
            (
                format!("{prefix}.linear_attn.A_log"),
                (vec![0.0f32; value_heads], vec![value_heads]),
            ),
            (
                format!("{prefix}.linear_attn.dt_bias"),
                (vec![0.0f32; value_heads], vec![value_heads]),
            ),
            (
                format!("{prefix}.linear_attn.conv1d.weight"),
                (
                    vec![0.0f32; qkv_dim * kernel_size],
                    vec![qkv_dim, 1, kernel_size],
                ),
            ),
            (
                format!("{prefix}.linear_attn.norm.weight"),
                (
                    vec![1.0f32; cfg.linear_value_head_dim],
                    vec![cfg.linear_value_head_dim],
                ),
            ),
            (
                format!("{prefix}.linear_attn.out_proj.weight"),
                (vec![0.0f32; hidden * output_dim], vec![hidden, output_dim]),
            ),
        ]
        .into_iter()
        .collect(),
    }
}

/// A malformed per-layer `input_layernorm` (length `hidden - 1`, e.g. from a
/// checkpoint's `config.json` disagreeing with its own tensor) must be rejected by
/// `load_weights`, not silently truncate: before this guard, the unchecked
/// `load_owned_tensor` accepted any length and `qwen35_rms_norm` zipped only the
/// shared prefix, producing wrong logits with no error signal.
#[test]
fn load_weights_rejects_malformed_input_layernorm() {
    let cfg = tiny_linear_layer_cfg();
    let hidden = cfg.hidden_size;
    let mut src = tiny_linear_layer_tensors(&cfg, hidden - 1, hidden);
    let validated = cfg.clone().validate().expect("tiny cfg must validate");
    match load_weights(&mut src, &validated) {
        Err(InferenceError::ShapeMismatch { name, .. }) => {
            assert!(
                name.contains("input_layernorm"),
                "error must name input_layernorm, got: {name}"
            );
        }
        Err(e) => panic!("expected ShapeMismatch, got a different error: {e}"),
        Ok(_) => panic!("expected Err for malformed input_layernorm, got Ok"),
    }
}

/// Same as above for `post_attention_layernorm`.
#[test]
fn load_weights_rejects_malformed_post_attention_layernorm() {
    let cfg = tiny_linear_layer_cfg();
    let hidden = cfg.hidden_size;
    let mut src = tiny_linear_layer_tensors(&cfg, hidden, hidden - 1);
    let validated = cfg.clone().validate().expect("tiny cfg must validate");
    match load_weights(&mut src, &validated) {
        Err(InferenceError::ShapeMismatch { name, .. }) => {
            assert!(
                name.contains("post_attention_layernorm"),
                "error must name post_attention_layernorm, got: {name}"
            );
        }
        Err(e) => panic!("expected ShapeMismatch, got a different error: {e}"),
        Ok(_) => panic!("expected Err for malformed post_attention_layernorm, got Ok"),
    }
}

#[test]
fn load_weights_accepts_correctly_shaped_layernorms() {
    let cfg = tiny_linear_layer_cfg();
    let hidden = cfg.hidden_size;
    let mut src = tiny_linear_layer_tensors(&cfg, hidden, hidden);
    let validated = cfg.clone().validate().expect("tiny cfg must validate");
    load_weights(&mut src, &validated).expect("correctly shaped layernorms must load");
}

fn flat_tensors(source: &MockTensorSource) -> MockTensorSource {
    MockTensorSource {
        tensors: source
            .tensors
            .iter()
            .map(|(name, value)| {
                let name = name
                    .strip_prefix(LANGUAGE_MODEL_PREFIX)
                    .map(|suffix| format!("{FLAT_MODEL_PREFIX}{suffix}"))
                    .unwrap_or_else(|| name.clone());
                (name, value.clone())
            })
            .collect(),
    }
}

fn write_tiny_safetensors(path: &std::path::Path, source: &MockTensorSource) {
    let mut tensors: Vec<_> = source.tensors.iter().collect();
    tensors.sort_by(|a, b| a.0.cmp(b.0));
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, (values, shape)) in tensors {
        let start = data.len();
        for value in values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.extend_from_slice(&data);
    std::fs::write(path, file).unwrap();
}

#[test]
fn real_safetensors_load_equivalent_cpu_weights_for_both_namespaces() {
    let cfg = tiny_linear_layer_cfg();
    let mut language = tiny_linear_layer_tensors(&cfg, cfg.hidden_size, cfg.hidden_size);
    for (index, (_, (values, _))) in language.tensors.iter_mut().enumerate() {
        values.fill(index as f32 + 1.0);
    }
    let flat = flat_tensors(&language);
    let dir = tempfile::tempdir().unwrap();
    let language_path = dir.path().join("language.safetensors");
    let flat_path = dir.path().join("flat.safetensors");
    write_tiny_safetensors(&language_path, &language);
    write_tiny_safetensors(&flat_path, &flat);
    let mut language_file = lattice_weights::SafetensorsFile::open(&language_path).unwrap();
    let mut flat_file = lattice_weights::SafetensorsFile::open(&flat_path).unwrap();
    let language_weights =
        super::super::f16_loading::load_f16_weights(&language_file, &cfg).unwrap();
    let flat_weights = super::super::f16_loading::load_f16_weights(&flat_file, &cfg).unwrap();
    assert_eq!(format!("{language_weights:?}"), format!("{flat_weights:?}"));
    let validated = cfg.validate().expect("tiny config must validate");
    validate_required_tensor_names(&mut language_file, &validated).unwrap();
    validate_required_tensor_names(&mut flat_file, &validated).unwrap();
    let a = load_weights(&mut language_file, &validated).unwrap();
    let b = load_weights(&mut flat_file, &validated).unwrap();
    assert_tiny_weights_equal(&a, &b);
}

#[test]
fn missing_embedding_anchor_is_rejected_during_prefix_resolution() {
    let mut source = CountingTensorSource {
        tensors: std::collections::HashMap::new(),
        materialize_calls: std::cell::Cell::new(0),
    };
    assert!(
        matches!(source_tensor_prefix(&mut source),
        Err(InferenceError::MissingTensor(name)) if name == LANGUAGE_MODEL_EMBED),
        "missing anchors must refuse prefix selection"
    );
    assert_eq!(source.materialize_calls.get(), 0);
}

#[test]
fn missing_embedding_anchor_is_rejected_before_owned_materialization() {
    let mut source = CountingTensorSource {
        tensors: std::collections::HashMap::new(),
        materialize_calls: std::cell::Cell::new(0),
    };
    let validated = tiny_linear_layer_cfg().validate().unwrap();
    assert!(matches!(load_weights(&mut source, &validated),
        Err(InferenceError::MissingTensor(name)) if name == LANGUAGE_MODEL_EMBED));
    assert_eq!(
        source.materialize_calls.get(),
        0,
        "namespace refusal must precede owned tensor reads"
    );
    assert!(
        matches!(validate_required_tensor_names(&mut source, &validated),
        Err(InferenceError::MissingTensor(name)) if name == LANGUAGE_MODEL_EMBED)
    );
}

#[test]
fn real_safetensors_rejects_missing_embedding_anchor_in_f16_loader() {
    let cfg = tiny_linear_layer_cfg();
    let mut source = tiny_linear_layer_tensors(&cfg, cfg.hidden_size, cfg.hidden_size);
    source.tensors.remove(LANGUAGE_MODEL_EMBED).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("missing-embedding.safetensors");
    write_tiny_safetensors(&path, &source);
    let file = lattice_weights::SafetensorsFile::open(&path).unwrap();
    assert!(
        matches!(super::super::f16_loading::load_f16_weights(&file, &cfg),
        Err(InferenceError::MissingTensor(name)) if name == LANGUAGE_MODEL_EMBED)
    );
}

#[test]
fn real_safetensors_rejects_both_embedding_anchors_in_f16_loader() {
    let cfg = tiny_linear_layer_cfg();
    let mut source = tiny_linear_layer_tensors(&cfg, cfg.hidden_size, cfg.hidden_size);
    let embedding = source.tensors[LANGUAGE_MODEL_EMBED].clone();
    source
        .tensors
        .insert(FLAT_MODEL_EMBED.to_string(), embedding);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("both.safetensors");
    write_tiny_safetensors(&path, &source);
    let file = lattice_weights::SafetensorsFile::open(&path).unwrap();
    let err = super::super::f16_loading::load_f16_weights(&file, &cfg).unwrap_err();
    assert!(
        matches!(err, InferenceError::InvalidSafetensors(ref message)
        if message.contains(LANGUAGE_MODEL_EMBED) && message.contains(FLAT_MODEL_EMBED))
    );
}

#[test]
fn real_safetensors_rejects_required_tensor_under_other_namespace() {
    let cfg = tiny_linear_layer_cfg();
    let language = tiny_linear_layer_tensors(&cfg, cfg.hidden_size, cfg.hidden_size);
    let mut flat = flat_tensors(&language);
    let flat_name = "model.layers.0.input_layernorm.weight";
    let language_name = "model.language_model.layers.0.input_layernorm.weight";
    let tensor = flat.tensors.remove(flat_name).unwrap();
    flat.tensors.insert(language_name.to_string(), tensor);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed.safetensors");
    write_tiny_safetensors(&path, &flat);
    let mut file = lattice_weights::SafetensorsFile::open(&path).unwrap();
    let err = super::super::f16_loading::load_f16_weights(&file, &cfg).unwrap_err();
    assert!(matches!(err, InferenceError::MissingTensor(ref name) if name == flat_name));
    let validated = cfg.validate().expect("tiny config must validate");
    assert!(
        matches!(validate_required_tensor_names(&mut file, &validated),
        Err(InferenceError::MissingTensor(ref name)) if name == flat_name)
    );
}

#[test]
fn flat_and_language_model_names_load_equal_weights() {
    let cfg = tiny_linear_layer_cfg();
    let mut language = tiny_linear_layer_tensors(&cfg, cfg.hidden_size, cfg.hidden_size);
    for (index, (_, (values, _))) in language.tensors.iter_mut().enumerate() {
        values.fill(index as f32 + 1.0);
    }
    let mut flat = flat_tensors(&language);
    let validated = cfg.validate().expect("tiny config must validate");
    validate_required_tensor_names(&mut language, &validated).unwrap();
    validate_required_tensor_names(&mut flat, &validated).unwrap();
    let a = load_weights(&mut language, &validated).unwrap();
    let b = load_weights(&mut flat, &validated).unwrap();
    assert_tiny_weights_equal(&a, &b);
}

fn assert_tiny_weights_equal(a: &ModelWeights, b: &ModelWeights) {
    assert_eq!(a.embed_tokens, b.embed_tokens);
    assert_eq!(a.lm_head, b.lm_head);
    assert_eq!(a.final_norm, b.final_norm);
    assert_eq!(a.layers.len(), b.layers.len());
    for ((a_attn, a_common), (b_attn, b_common)) in a.layers.iter().zip(&b.layers) {
        assert_eq!(a_common.input_layernorm, b_common.input_layernorm);
        assert_eq!(
            a_common.post_attention_layernorm,
            b_common.post_attention_layernorm
        );
        let (FeedForwardWeights::Dense(a_ffn), FeedForwardWeights::Dense(b_ffn)) =
            (&a_common.ffn, &b_common.ffn)
        else {
            panic!("fixture must have dense feed-forward weights");
        };
        assert_eq!(a_ffn.gate_proj, b_ffn.gate_proj);
        assert_eq!(a_ffn.up_proj, b_ffn.up_proj);
        assert_eq!(a_ffn.down_proj, b_ffn.down_proj);
        let (AttentionWeights::Linear(a), AttentionWeights::Linear(b)) = (a_attn, b_attn) else {
            panic!("fixture must have linear attention weights");
        };
        assert_eq!(a.in_proj_qkv, b.in_proj_qkv);
        assert_eq!(a.in_proj_z, b.in_proj_z);
        assert_eq!(a.in_proj_b, b.in_proj_b);
        assert_eq!(a.in_proj_a, b.in_proj_a);
        assert_eq!(a.a_log, b.a_log);
        assert_eq!(a.dt_bias, b.dt_bias);
        assert_eq!(a.conv1d_weight, b.conv1d_weight);
        assert_eq!(a.norm_weight, b.norm_weight);
        assert_eq!(a.out_proj, b.out_proj);
    }
}

#[test]
fn both_embedding_anchors_are_rejected() {
    let cfg = tiny_linear_layer_cfg();
    let mut source = tiny_linear_layer_tensors(&cfg, cfg.hidden_size, cfg.hidden_size);
    let embedding = source.tensors[LANGUAGE_MODEL_EMBED].clone();
    source
        .tensors
        .insert(FLAT_MODEL_EMBED.to_string(), embedding);
    let validated = cfg.validate().expect("tiny config must validate");
    for err in [
        validate_required_tensor_names(&mut source, &validated).unwrap_err(),
        match load_weights(&mut source, &validated) {
            Ok(_) => panic!("both anchors must be rejected"),
            Err(err) => err,
        },
    ] {
        assert!(
            matches!(err, InferenceError::InvalidSafetensors(ref message)
            if message.contains(LANGUAGE_MODEL_EMBED) && message.contains(FLAT_MODEL_EMBED))
        );
    }
}

#[test]
fn required_tensor_in_other_namespace_is_rejected() {
    let cfg = tiny_linear_layer_cfg();
    let language = tiny_linear_layer_tensors(&cfg, cfg.hidden_size, cfg.hidden_size);
    let mut flat = flat_tensors(&language);
    let flat_name = "model.layers.0.input_layernorm.weight";
    let language_name = "model.language_model.layers.0.input_layernorm.weight";
    let tensor = flat.tensors.remove(flat_name).unwrap();
    flat.tensors.insert(language_name.to_string(), tensor);
    let validated = cfg.validate().expect("tiny config must validate");
    assert!(
        matches!(validate_required_tensor_names(&mut flat, &validated),
        Err(InferenceError::MissingTensor(ref name)) if name == flat_name)
    );
    assert!(matches!(load_weights(&mut flat, &validated),
        Err(InferenceError::MissingTensor(ref name)) if name == flat_name));
}

#[test]
fn unused_other_namespace_tensor_is_ignored() {
    let cfg = tiny_linear_layer_cfg();
    let language = tiny_linear_layer_tensors(&cfg, cfg.hidden_size, cfg.hidden_size);
    let mut flat = flat_tensors(&language);
    flat.tensors.insert(
        "model.language_model.unused.weight".to_string(),
        (vec![1.0], vec![1]),
    );
    let validated = cfg.validate().expect("tiny config must validate");
    validate_required_tensor_names(&mut flat, &validated).unwrap();
    load_weights(&mut flat, &validated).expect("unused tensor must be ignored");
}

/// Regression for #1035: a finite, undersized dense-FFN tensor must cause
/// `load_weights` — the routine `Qwen35Model::from_safetensors` uses to assemble a
/// model — to return `Err`, not reach the forward pass and panic in the release-active
/// GEMM bounds guard.
#[test]
fn load_weights_rejects_undersized_dense_ffn_tensor() {
    let cfg = tiny_linear_layer_cfg();
    let hidden = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let mut src = tiny_linear_layer_tensors(&cfg, hidden, hidden);
    // down_proj declared as [hidden, inter - 1] instead of [hidden, inter] --
    // finite, just smaller than the config requires.
    src.tensors.insert(
        "model.language_model.layers.0.mlp.down_proj.weight".to_string(),
        (vec![0.0f32; hidden * (inter - 1)], vec![hidden, inter - 1]),
    );

    let validated = cfg.clone().validate().expect("tiny cfg must validate");
    match load_weights(&mut src, &validated) {
        Err(InferenceError::ShapeMismatch { name, .. }) => {
            assert!(
                name.contains("down_proj"),
                "error must name down_proj, got: {name}"
            );
        }
        Err(e) => panic!("expected ShapeMismatch, got a different error: {e}"),
        Ok(_) => panic!(
            "expected Err for undersized down_proj, got Ok (an undersized tensor would \
                 reach the forward pass and panic in the GEMM bounds guard)"
        ),
    }
}

/// A config with `num_attention_heads = 2^63` and `head_dim = 2` overflows
/// `full_q_dim()`/`full_kv_dim()` in release builds. `load_full_attention_weights`
/// must reject this via the checked accessors before deriving a wrapped, undersized
/// expected tensor shape for `q_proj`/`k_proj`/`v_proj`/`o_proj` — a checkpoint that
/// happens to match the wrapped shape would otherwise load successfully and panic
/// (or corrupt state) once the forward pass indexes by the original, unwrapped head
/// count.
#[test]
fn load_full_attention_weights_rejects_overflowing_config() {
    let cfg = Qwen35Config {
        num_attention_heads: 1 << 63,
        num_key_value_heads: 1 << 63,
        head_dim: 2,
        ..Qwen35Config::qwen35_2b()
    };
    let mut src = NullTensorSource;

    match load_full_attention_weights(&mut src, &cfg, "layers.0", CpuWeightStore::F32) {
        Err(InferenceError::InvalidInput(msg)) => {
            assert!(
                msg.contains("overflow"),
                "error must describe the overflow, got: {msg}"
            );
        }
        Err(e) => panic!("expected InvalidInput, got a different error: {e}"),
        Ok(_) => panic!(
            "expected Err for overflowing full-attention config, got Ok (would derive a \
                 wrapped tensor shape and panic downstream)"
        ),
    }
}

/// Same overflow-rejection contract for the GatedDeltaNet dimension helpers used by
/// `load_weights`: a pathological `linear_num_key_heads` / `linear_key_head_dim` /
/// `linear_value_head_dim` combination must surface as a typed error at ingress
/// instead of wrapping into an undersized `qkv_dim`/`output_dim`.
#[test]
fn load_weights_rejects_overflowing_linear_attention_config() {
    let cfg = Qwen35Config {
        linear_num_key_heads: 1 << 63,
        linear_num_value_heads: Some(1 << 63),
        linear_key_head_dim: 2,
        linear_value_head_dim: 2,
        ..Qwen35Config::qwen35_2b()
    };
    // `load_weights` only accepts a validated config, so the pathological combination
    // is rejected before it can reach the loader at all -- the contract this test
    // guards (no wrapped `qkv_dim`/`output_dim` ever reaches tensor assembly) now
    // holds one layer earlier. The per-helper loader guard is covered directly by
    // `load_linear_attention_weights_rejects_overflowing_config`.
    let err = cfg
        .validate()
        .expect_err("overflowing linear-attention config must not validate")
        .to_string();
    assert!(
        !err.is_empty(),
        "rejection must carry a diagnostic, got an empty message"
    );
}

/// Writes `source` as one safetensors file, storing each tensor `as_bf16` selects as BF16 (the
/// value's top 16 bits) and every other tensor as F32.
fn write_tiny_safetensors_with_bf16(
    path: &std::path::Path,
    source: &MockTensorSource,
    as_bf16: impl Fn(&str) -> bool,
) {
    let mut tensors: Vec<_> = source.tensors.iter().collect();
    tensors.sort_by(|a, b| a.0.cmp(b.0));
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, (values, shape)) in tensors {
        let start = data.len();
        let dtype = if as_bf16(name) {
            for value in values {
                data.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
            }
            "BF16"
        } else {
            for value in values {
                data.extend_from_slice(&value.to_le_bytes());
            }
            "F32"
        };
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.extend_from_slice(&data);
    std::fs::write(path, file).unwrap();
}

/// The tiny tensor set with distinct values that bf16 represents exactly.
fn tiny_bf16_exact_tensors(cfg: &Qwen35Config) -> MockTensorSource {
    let mut source = tiny_linear_layer_tensors(cfg, cfg.hidden_size, cfg.hidden_size);
    for (index, (_, (values, _))) in source.tensors.iter_mut().enumerate() {
        for (offset, value) in values.iter_mut().enumerate() {
            *value = ((index * 7 + offset) % 13) as f32 * 0.25 - 1.5;
        }
    }
    source
}

fn tiny_matrices(weights: &ModelWeights) -> Vec<(&'static str, &WeightMatrix)> {
    let (AttentionWeights::Linear(gdn), common) = &weights.layers[0] else {
        panic!("the tiny config has one linear-attention layer");
    };
    let FeedForwardWeights::Dense(ffn) = &common.ffn else {
        panic!("the tiny config is dense");
    };
    vec![
        ("embed_tokens", &weights.embed_tokens),
        ("in_proj_qkv", &gdn.in_proj_qkv),
        ("in_proj_z", &gdn.in_proj_z),
        ("out_proj", &gdn.out_proj),
        ("gate_proj", &ffn.gate_proj),
        ("up_proj", &ffn.up_proj),
        ("down_proj", &ffn.down_proj),
    ]
}

#[test]
fn bf16_store_holds_bf16_matrices_as_bits_and_every_other_tensor_as_f32() {
    let cfg = tiny_linear_layer_cfg();
    let source = tiny_bf16_exact_tensors(&cfg);
    let total = source.tensors.len();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    write_tiny_safetensors_with_bf16(&path, &source, |_| true);
    let validated = cfg.validate().expect("tiny config must validate");

    let mut file = lattice_weights::SafetensorsFile::open(&path).unwrap();
    let (bf16, report) =
        load_weights_with_store(&mut file, &validated, CpuWeightStore::Bf16).unwrap();
    let mut file = lattice_weights::SafetensorsFile::open(&path).unwrap();
    let (f32, f32_report) =
        load_weights_with_store(&mut file, &validated, CpuWeightStore::F32).unwrap();

    let bf16_matrices = tiny_matrices(&bf16);
    let f32_matrices = tiny_matrices(&f32);
    for ((name, held), (_, reference)) in bf16_matrices.iter().zip(&f32_matrices) {
        assert!(
            held.is_bf16(),
            "{name} is BF16 on disk and must be held as bf16"
        );
        assert!(!reference.is_bf16(), "{name} must be f32 in the f32 store");
        assert_eq!(
            held.to_f32().as_ref(),
            reference.as_f32().unwrap(),
            "{name}: the two stores must hold the same values"
        );
        assert_eq!(held.held_bytes() * 2, reference.held_bytes(), "{name}");
    }
    let matrices = bf16_matrices.len();
    assert_eq!(report.store(), CpuWeightStore::Bf16);
    assert_eq!(report.count("BF16", CpuWeightStore::Bf16), matrices);
    assert_eq!(report.count("BF16", CpuWeightStore::F32), total - matrices);
    assert_eq!(f32_report.count("BF16", CpuWeightStore::F32), total);
    assert_eq!(f32_report.held_as(CpuWeightStore::Bf16), 0);
    let line = report.to_string();
    assert_eq!(
        line,
        format!(
            "cpu weight store bf16: {} BF16 held as f32, {matrices} BF16 held as bf16",
            total - matrices
        )
    );
}

#[cfg(feature = "load-observer")]
#[test]
fn wide_table_probe_changes_only_the_tied_embedding() {
    use CpuWeightStore::{Bf16, F32};
    let cfg = tiny_linear_layer_cfg();
    let mut canonical = tiny_bf16_exact_tensors(&cfg);
    for (values, _) in canonical.tensors.values_mut() {
        if let Some(first) = values.first_mut() {
            *first = -0.0;
        }
    }
    let flat = flat_tensors(&canonical);
    let validated = cfg.validate().unwrap();
    let dir = tempfile::tempdir().unwrap();
    for (tag, data) in [("canonical", &canonical), ("flat", &flat)] {
        let path = dir.path().join(format!("{tag}.safetensors"));
        write_tiny_safetensors_with_bf16(&path, data, |_| true);
        let mut file = lattice_weights::SafetensorsFile::open(&path).unwrap();
        let (mixed, report) = load_staged_weights(&mut file, &validated, Bf16, F32).unwrap();
        let (wide, _) = load_weights_with_store(&mut file, &validated, F32).unwrap();
        assert!(mixed.lm_head.is_none());
        let matrices = tiny_matrices(&mixed);
        let held = matrices.len() - 1;
        for ((name, matrix), (_, baseline)) in matrices.into_iter().zip(tiny_matrices(&wide)) {
            assert_eq!(matrix.is_bf16(), name != "embed_tokens", "{tag} {name}");
            let a = matrix.to_f32();
            let b = baseline.as_f32().unwrap();
            assert_eq!(a.len(), b.len());
            assert!(
                a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "{tag} {name}"
            );
        }
        assert_eq!(report.count("BF16", Bf16), held);
        assert_eq!(report.count("BF16", F32), data.tensors.len() - held);
    }
    let mut untied = tiny_linear_layer_cfg();
    untied.tie_word_embeddings = false;
    assert!(matches!(
        load_staged_weights(&mut NullTensorSource, &untied.validate().unwrap(), Bf16, F32),
        Err(InferenceError::InvalidInput(msg)) if msg.contains("tied embeddings")
    ));
}

#[test]
fn bf16_store_keeps_matrices_of_other_dtypes_in_f32_and_says_so() {
    let cfg = tiny_linear_layer_cfg();
    let source = tiny_bf16_exact_tensors(&cfg);
    let total = source.tensors.len();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    write_tiny_safetensors_with_bf16(&path, &source, |_| false);
    let validated = cfg.validate().expect("tiny config must validate");
    let mut file = lattice_weights::SafetensorsFile::open(&path).unwrap();
    let (weights, report) =
        load_weights_with_store(&mut file, &validated, CpuWeightStore::Bf16).unwrap();
    for (name, matrix) in tiny_matrices(&weights) {
        assert!(!matrix.is_bf16(), "{name} is F32 on disk and must stay f32");
    }
    assert_eq!(report.count("F32", CpuWeightStore::F32), total);
    assert_eq!(
        report.to_string(),
        format!(
            "cpu weight store bf16: {total} F32 held as f32; \
             the checkpoint stores no matrix as BF16, so every matrix stays f32"
        )
    );
}

#[test]
fn bf16_store_holds_only_the_matrices_stored_as_bf16() {
    let cfg = tiny_linear_layer_cfg();
    let source = tiny_bf16_exact_tensors(&cfg);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    write_tiny_safetensors_with_bf16(&path, &source, |name| name.contains(".mlp."));
    let validated = cfg.validate().expect("tiny config must validate");
    let mut file = lattice_weights::SafetensorsFile::open(&path).unwrap();
    let (weights, report) =
        load_weights_with_store(&mut file, &validated, CpuWeightStore::Bf16).unwrap();
    for (name, matrix) in tiny_matrices(&weights) {
        let expect_bf16 =
            name.ends_with("_proj") && !name.starts_with("in_proj") && name != "out_proj";
        assert_eq!(matrix.is_bf16(), expect_bf16, "{name}");
    }
    assert_eq!(report.count("BF16", CpuWeightStore::Bf16), 3);
}

#[test]
fn bf16_store_refuses_a_moe_checkpoint_before_reading_a_tensor() {
    let validated = Qwen35Config::qwen36_35b_a3b()
        .validate()
        .expect("the MoE preset validates");
    assert!(validated.is_moe());
    match load_weights_with_store(&mut NullTensorSource, &validated, CpuWeightStore::Bf16) {
        Err(InferenceError::InvalidInput(message)) => {
            assert!(message.contains("not measured"), "{message}");
        }
        Err(other) => panic!("expected the store refusal, got {other}"),
        Ok(_) => panic!("a MoE checkpoint must refuse the bf16 store"),
    }
    // The f32 store gets past the refusal and fails on the empty source instead.
    match load_weights_with_store(&mut NullTensorSource, &validated, CpuWeightStore::F32) {
        Err(InferenceError::InvalidInput(message)) => {
            assert!(!message.contains("not measured"), "{message}");
        }
        Err(_) => {}
        Ok(_) => panic!("an empty source cannot load"),
    }
}

#[test]
fn bf16_store_holds_as_bits_names_exactly_the_tensors_the_loader_holds_as_bits() {
    let cfg = tiny_linear_layer_cfg();
    let canonical = tiny_bf16_exact_tensors(&cfg);
    let flat = flat_tensors(&canonical);
    let validated = cfg.validate().expect("tiny config must validate");
    let dir = tempfile::tempdir().unwrap();
    for (namespace, source) in [("canonical", &canonical), ("flat", &flat)] {
        let named = source
            .tensors
            .keys()
            .filter(|name| bf16_store_holds_as_bits(name))
            .count();
        assert_eq!(named, tiny_matrices_count(), "{namespace}");
        // Stored as BF16: exactly the named tensors, then everything else.
        for named_as_bf16 in [true, false] {
            let path = dir
                .path()
                .join(format!("{namespace}-{named_as_bf16}.safetensors"));
            write_tiny_safetensors_with_bf16(&path, source, |name| {
                bf16_store_holds_as_bits(name) == named_as_bf16
            });
            let mut file = lattice_weights::SafetensorsFile::open(&path).unwrap();
            let (_, report) =
                load_weights_with_store(&mut file, &validated, CpuWeightStore::Bf16).unwrap();
            let (held_as_bits, bf16_held_as_f32) = if named_as_bf16 {
                (named, 0)
            } else {
                (0, source.tensors.len() - named)
            };
            assert_eq!(
                report.count("BF16", CpuWeightStore::Bf16),
                held_as_bits,
                "{namespace}, named tensors stored as BF16: {named_as_bf16}"
            );
            assert_eq!(
                report.count("BF16", CpuWeightStore::F32),
                bf16_held_as_f32,
                "{namespace}, named tensors stored as BF16: {named_as_bf16}"
            );
        }
    }
}

fn tiny_matrices_count() -> usize {
    let cfg = tiny_linear_layer_cfg();
    let weights = load_weights(
        &mut tiny_bf16_exact_tensors(&cfg),
        &cfg.validate().expect("tiny config must validate"),
    )
    .unwrap();
    tiny_matrices(&weights).len()
}

#[test]
fn bf16_store_holds_as_bits_covers_each_dense_matrix_and_no_other_required_tensor() {
    let kept_f32 = [
        "norm.weight",
        "in_proj_a.weight",
        "in_proj_b.weight",
        "A_log",
        "dt_bias",
        "conv1d.weight",
    ];
    let dense = [
        Qwen35Config::qwen35_0_8b(),
        Qwen35Config::qwen35_2b(),
        Qwen35Config::qwen36_27b(),
        Qwen35Config {
            tie_word_embeddings: false,
            ..Qwen35Config::qwen35_0_8b()
        },
    ];
    for cfg in dense {
        assert!(!cfg.is_moe());
        let layers = cfg.num_hidden_layers;
        let full = (0..layers).filter(|&i| cfg.is_full_attention(i)).count();
        assert!(
            full > 0 && full < layers,
            "each preset mixes both layer kinds"
        );
        let head = usize::from(!cfg.tie_word_embeddings);
        let expected = 1 + head + 4 * full + 3 * (layers - full) + 3 * layers;
        for prefix in [LANGUAGE_MODEL_PREFIX, FLAT_MODEL_PREFIX] {
            let names = qwen_required_tensor_names_with_prefix(&cfg, prefix);
            let (held, rest): (Vec<_>, Vec<_>) = names
                .iter()
                .partition(|name| bf16_store_holds_as_bits(name));
            assert_eq!(
                held.len(),
                expected,
                "{prefix}, tied: {}",
                cfg.tie_word_embeddings
            );
            for name in rest {
                assert!(
                    kept_f32.iter().any(|suffix| name.ends_with(suffix)),
                    "{name} is neither a matrix nor a tensor the loader keeps in f32"
                );
            }
        }
    }
    for name in [
        "model.visual.blocks.0.mlp.gate_proj.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.x.mlp.gate_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
    ] {
        assert!(!bf16_store_holds_as_bits(name), "{name}");
    }
}
