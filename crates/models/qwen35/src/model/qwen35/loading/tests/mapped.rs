//! A load that reads its large matrices in place, against the owned bf16 store.
use super::super::mapped::{MappedBacking, mapped_backing};
use super::*;
use crate::model::qwen35::PrefillInput;
use crate::model::qwen35::model::Qwen35Model;
use lattice_compute::option_scoring::OptionScores;
use lattice_weights::__internal::{Pin, SnapshotRoot, safetensors_from_snapshot};
use lattice_weights::SafetensorsFile;
use lattice_weights::consumed::ConsumedBytes;
use std::path::{Path, PathBuf};

const PREFIX: &str = "model.language_model.";

/// Linear and full-attention layers in which no two matrix dimensions are equal, so a view
/// with swapped dimensions cannot score the same.
fn hybrid_cfg(tied: bool) -> Qwen35Config {
    Qwen35Config {
        hidden_size: 48,
        num_hidden_layers: 4,
        vocab_size: 61,
        intermediate_size: 80,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 16,
        partial_rotary_factor: 0.25,
        rope_parameters: None,
        linear_num_key_heads: 2,
        linear_key_head_dim: 8,
        linear_num_value_heads: Some(4),
        linear_value_head_dim: 10,
        linear_conv_kernel_dim: 3,
        layer_types: vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ],
        layer_mask: vec![true; 4],
        full_attention_interval: 2,
        max_position_embeddings: 512,
        tie_word_embeddings: tied,
        ..Qwen35Config::qwen35_2b()
    }
}

fn hybrid_tensors(cfg: &Qwen35Config) -> MockTensorSource {
    let (hidden, inter) = (cfg.hidden_size, cfg.intermediate_size);
    let (qkv, output) = (cfg.linear_qkv_dim(), cfg.linear_output_dim());
    let heads = cfg.linear_num_value_heads();
    let (q, kv) = (cfg.full_q_dim(), cfg.full_kv_dim());
    let mut shapes = vec![
        (
            format!("{PREFIX}embed_tokens.weight"),
            vec![cfg.vocab_size, hidden],
        ),
        (format!("{PREFIX}norm.weight"), vec![hidden]),
    ];
    if !cfg.tie_word_embeddings {
        shapes.push(("lm_head.weight".to_owned(), vec![cfg.vocab_size, hidden]));
    }
    for (index, kind) in cfg.layer_types.iter().enumerate() {
        let mut layer = vec![
            ("input_layernorm.weight", vec![hidden]),
            ("post_attention_layernorm.weight", vec![hidden]),
            ("mlp.gate_proj.weight", vec![inter, hidden]),
            ("mlp.up_proj.weight", vec![inter, hidden]),
            ("mlp.down_proj.weight", vec![hidden, inter]),
        ];
        layer.extend(match kind {
            LayerType::LinearAttention => vec![
                ("linear_attn.in_proj_qkv.weight", vec![qkv, hidden]),
                ("linear_attn.in_proj_z.weight", vec![output, hidden]),
                ("linear_attn.in_proj_b.weight", vec![heads, hidden]),
                ("linear_attn.in_proj_a.weight", vec![heads, hidden]),
                ("linear_attn.A_log", vec![heads]),
                ("linear_attn.dt_bias", vec![heads]),
                (
                    "linear_attn.conv1d.weight",
                    vec![qkv, 1, cfg.linear_conv_kernel_dim],
                ),
                ("linear_attn.norm.weight", vec![cfg.linear_value_head_dim]),
                ("linear_attn.out_proj.weight", vec![hidden, output]),
            ],
            LayerType::FullAttention => vec![
                ("self_attn.q_proj.weight", vec![2 * q, hidden]),
                ("self_attn.k_proj.weight", vec![kv, hidden]),
                ("self_attn.v_proj.weight", vec![kv, hidden]),
                ("self_attn.o_proj.weight", vec![hidden, q]),
                ("self_attn.q_norm.weight", vec![cfg.head_dim]),
                ("self_attn.k_norm.weight", vec![cfg.head_dim]),
            ],
        });
        shapes.extend(
            layer
                .into_iter()
                .map(|(name, shape)| (format!("{PREFIX}layers.{index}.{name}"), shape)),
        );
    }
    let mut noise = 0x9e37_79b9_7f4a_7c15_u64;
    let tensors = shapes.into_iter().map(|(name, shape)| {
        let values = (0..shape.iter().product())
            .map(|_| {
                noise ^= noise << 13;
                noise ^= noise >> 7;
                noise ^= noise << 17;
                (noise >> 40) as f32 / (1_u64 << 24) as f32 - 0.5
            })
            .collect();
        (name, (values, shape))
    });
    MockTensorSource {
        tensors: tensors.collect(),
    }
}

struct Checkpoint {
    _dir: tempfile::TempDir,
    path: PathBuf,
    cfg: ValidatedQwen35Config,
    tensors: MockTensorSource,
}

impl Checkpoint {
    fn new(cfg: Qwen35Config, as_bf16: impl Fn(&str) -> bool) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let tensors = hybrid_tensors(&cfg);
        write_tiny_safetensors_with_bf16(&path, &tensors, as_bf16);
        let cfg = cfg.validate().expect("the hybrid config validates");
        Self {
            _dir: dir,
            path,
            cfg,
            tensors,
        }
    }

    fn owned(&self) -> (ModelWeights, WeightLoadReport) {
        load_weights_with_store(&mut open(&self.path), &self.cfg, CpuWeightStore::Bf16).unwrap()
    }

    fn mapped(&self) -> Result<(ModelWeights, WeightLoadReport), InferenceError> {
        load_mapped_weights(&mut private(&self.path), &self.cfg)
    }

    /// The names of the large matrices, and how many values they and all other tensors hold.
    fn matrices(&self) -> (Vec<&str>, usize, usize) {
        let (mut names, mut large, mut small) = (Vec::new(), 0, 0);
        for (name, (values, _)) in &self.tensors.tensors {
            if bf16_store_holds_as_bits(name) {
                names.push(name.as_str());
                large += values.len();
            } else {
                small += values.len();
            }
        }
        (names, large, small)
    }
}

fn open(path: &Path) -> SafetensorsFile {
    SafetensorsFile::open(path).unwrap()
}

/// The checkpoint at `path`, mapped from a private copy of it as a mapped load requires.
fn private(path: &Path) -> SafetensorsFile {
    let dir = path.parent().unwrap().canonicalize().unwrap();
    let name = path.file_name().unwrap().to_str().unwrap();
    let bytes = std::fs::read(path).unwrap();
    let pin = Pin {
        name,
        len: bytes.len() as u64,
        digest: ConsumedBytes::capture(&bytes, name, &mut |_| {}).digest(),
    };
    let root = SnapshotRoot::open(&dir).unwrap();
    let copy = root.stage(&dir, "test", &[pin]).unwrap();
    safetensors_from_snapshot(copy, name).unwrap()
}

fn refusal<T>(result: Result<T, InferenceError>) -> String {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.to_string(),
    }
}

fn bits(values: &[f32]) -> Vec<u64> {
    values.iter().map(|v| u64::from(v.to_bits())).collect()
}

fn score_bits(scores: &OptionScores) -> Vec<u64> {
    [&scores.logits[..], &scores.probs, &[scores.label_mass]]
        .into_iter()
        .flat_map(bits)
        .collect()
}

/// Every value a caller can read from scoring: stepped, fresh, continued, packed and per token.
fn outputs(model: &Qwen35Model) -> Vec<(&'static str, Vec<u64>)> {
    let tokens: Vec<u32> = (0..37).map(|i| (i * 7 + 3) % 61).collect();
    let letters = [5, 9, 11, 2];
    let prefix = model.prefill_scoring_prefix(&tokens[..20]).unwrap();
    let rows = [
        (&tokens[..], &letters[..]),
        (&tokens[..31], &letters),
        (&tokens[..24], &letters),
    ];
    let packed = model.score_option_rows_shared_prefix(&rows).unwrap();
    let readout = model
        .prefill_readout(PrefillInput::TokenIds(&tokens), &[0, 17, 36], &letters)
        .unwrap();
    let continuations = model
        .score_continuations(&tokens[..9], &[vec![1, 2, 3], vec![4]])
        .unwrap();
    vec![
        (
            "stepped logits",
            bits(&model.forward_prompt_debug(&tokens).unwrap()),
        ),
        (
            "token losses",
            bits(&model.compute_token_nlls(&tokens).unwrap()),
        ),
        (
            "stepped options",
            score_bits(&model.score_option_letters(&tokens, &letters).unwrap()),
        ),
        (
            "fresh prefill",
            score_bits(
                &model
                    .score_option_letters_batched(&tokens, &letters)
                    .unwrap(),
            ),
        ),
        (
            "continued prefix",
            score_bits(
                &model
                    .score_option_letters_after_prefix(&prefix, &tokens, &letters)
                    .unwrap(),
            ),
        ),
        ("packed rows", packed.iter().flat_map(score_bits).collect()),
        (
            "readout",
            readout.iter().flat_map(|row| bits(row)).collect(),
        ),
        (
            "continuations",
            continuations.iter().map(|score| score.to_bits()).collect(),
        ),
    ]
}

#[test]
fn mapped_weights_score_bit_for_bit_like_the_owned_bf16_store() {
    let tokenizer = || crate::model::qwen35::test_support::tiny_zero_model().tokenizer;
    for tied in [true, false] {
        let checkpoint = Checkpoint::new(hybrid_cfg(tied), |_| true);
        let (weights, report) = checkpoint.owned();
        let owned = Qwen35Model::assemble(
            checkpoint.cfg.clone().into_inner(),
            weights,
            tokenizer(),
            Some(256),
            report,
        );
        let mut mapped = Qwen35Model::from_mapped_safetensors(
            private(&checkpoint.path),
            checkpoint.cfg.clone(),
            tokenizer(),
            Some(256),
        )
        .unwrap();
        assert_eq!(mapped.max_context(), 256);
        assert_eq!(mapped.weights.lm_head.is_none(), tied);

        let expected = outputs(&owned);
        for ((what, actual), (_, expected)) in outputs(&mapped).iter().zip(&expected) {
            assert_eq!(actual, expected, "{what}, tied head {tied}");
        }
        let logits = &expected[0].1;
        assert_eq!(logits.len(), 61);
        assert!(logits.windows(2).any(|pair| pair[0] != pair[1]));

        let (names, large, small) = checkpoint.matrices();
        assert_eq!(
            mapped.load_report.mapped,
            Some(MappedBacking {
                mappings: 1,
                ranges: names.len(),
                mapped_bytes: 2 * large,
                owned_bytes: 4 * small,
            })
        );
        assert_eq!(
            mapped.load_report.to_string(),
            format!(
                "{}; {} matrices read in place ({} bytes, distinct mappings: 1), {} bytes in memory",
                owned.load_report,
                names.len(),
                2 * large,
                4 * small
            )
        );

        assert!(mapped.weights.embed_tokens.as_f32_mut().is_none());
        #[cfg(feature = "train-backward")]
        {
            assert!(mapped.gdn_layer_weights(0).is_none());
            assert!(mapped.gqa_layer_weights(1).is_none());
        }
    }
}

#[test]
fn mapped_load_refuses_a_zero_window() {
    let checkpoint = Checkpoint::new(hybrid_cfg(true), |_| true);
    let tokenizer = crate::model::qwen35::test_support::tiny_zero_model().tokenizer;
    let error = refusal(Qwen35Model::from_mapped_safetensors(
        private(&checkpoint.path),
        checkpoint.cfg.clone(),
        tokenizer,
        Some(0),
    ));
    assert!(error.contains("max_positions"), "{error}");
}

/// The checkpoint a caller names can change for as long as the model reads it.
#[test]
fn mapped_load_refuses_the_checkpoint_itself() {
    let checkpoint = Checkpoint::new(hybrid_cfg(true), |_| true);
    let tokenizer = crate::model::qwen35::test_support::tiny_zero_model().tokenizer;
    let error = refusal(Qwen35Model::from_mapped_safetensors(
        open(&checkpoint.path),
        checkpoint.cfg.clone(),
        tokenizer,
        Some(256),
    ));
    assert!(error.contains("not a private copy"), "{error}");
}

/// One matrix of another dtype fails the load instead of being widened into memory.
#[test]
fn mapped_load_refuses_each_matrix_it_would_have_to_copy() {
    let all = Checkpoint::new(hybrid_cfg(false), bf16_store_holds_as_bits);
    let (_, report) = all.mapped().expect("small tensors may be f32");
    let (names, ..) = all.matrices();
    assert_eq!(names.len(), 2 + 2 * 6 + 2 * 7);
    assert_eq!(report.count("BF16", CpuWeightStore::Bf16), names.len());
    for name in names {
        let checkpoint = Checkpoint::new(hybrid_cfg(false), |tensor| tensor != name);
        checkpoint.owned();
        let error = refusal(checkpoint.mapped());
        assert!(error.contains(name), "{name}: {error}");
    }
}

#[test]
fn mapped_load_refuses_a_transposed_matrix_and_a_moe_config() {
    let checkpoint = Checkpoint::new(hybrid_cfg(true), |_| true);
    let narrow = Qwen35Config {
        intermediate_size: 40,
        ..hybrid_cfg(true)
    };
    let narrow = narrow.validate().unwrap();
    assert!(matches!(
        load_mapped_weights(&mut private(&checkpoint.path), &narrow),
        Err(InferenceError::ShapeMismatch { name, .. }) if name.contains("gate_proj")
    ));
    let moe = Qwen35Config::qwen36_35b_a3b().validate().unwrap();
    let error = refusal(load_mapped_weights(&mut private(&checkpoint.path), &moe));
    assert!(error.contains("not measured"), "{error}");
}

type Field = fn(&mut ModelWeights) -> &mut ModelMatrix;

fn dense(weights: &mut ModelWeights, layer: usize) -> &mut DenseFfnWeights {
    match &mut weights.layers[layer].1.ffn {
        FeedForwardWeights::Dense(dense) => dense,
        FeedForwardWeights::Moe(_) => panic!("the hybrid config is dense"),
    }
}

fn full(weights: &mut ModelWeights) -> &mut FullAttentionLayerWeights {
    match &mut weights.layers[1].0 {
        AttentionWeights::Full(full) => full,
        _ => panic!("layer 1 is a full-attention layer"),
    }
}

/// Whatever route put a matrix in memory, the finished weights are refused before scoring.
#[test]
fn mapped_weights_with_one_copied_matrix_are_refused() {
    let checkpoint = Checkpoint::new(hybrid_cfg(false), |_| true);
    let load = || checkpoint.mapped().unwrap().0;
    let fields: [(&str, Field); 9] = [
        ("embed_tokens", |w| &mut w.embed_tokens),
        ("lm_head", |w| w.lm_head.as_mut().unwrap()),
        ("layers.0.mlp.gate_proj", |w| &mut dense(w, 0).gate_proj),
        ("layers.1.mlp.up_proj", |w| &mut dense(w, 1).up_proj),
        ("layers.3.mlp.down_proj", |w| &mut dense(w, 3).down_proj),
        ("layers.1.self_attn.q_proj", |w| &mut full(w).q_proj),
        ("layers.1.self_attn.k_proj", |w| &mut full(w).k_proj),
        ("layers.1.self_attn.v_proj", |w| &mut full(w).v_proj),
        ("layers.1.self_attn.o_proj", |w| &mut full(w).o_proj),
    ];
    for (name, field) in fields {
        let mut weights = load();
        let matrix = field(&mut weights);
        let WeightView::Bf16(bits) = matrix.view() else {
            panic!("{name} is mapped as bf16");
        };
        *matrix = ModelMatrix::Owned(WeightMatrix::Bf16(bits.to_vec()));
        let error = refusal(mapped_backing(&weights));
        assert!(error.contains(&format!("{name} is held")), "{error}");
    }
    let mut weights = load();
    weights.layers[2].0 = checkpoint.owned().0.layers.swap_remove(2).0;
    let error = refusal(mapped_backing(&weights));
    assert!(error.contains("layers.2.linear_attn is held"), "{error}");
}

#[test]
fn mapped_weights_that_share_bytes_are_refused() {
    let checkpoint = Checkpoint::new(hybrid_cfg(true), |_| true);
    let (mut weights, _) = checkpoint.mapped().unwrap();
    let gate = dense(&mut weights, 0).gate_proj.clone();
    dense(&mut weights, 2).up_proj = gate;
    let error = refusal(mapped_backing(&weights));
    assert!(
        error.contains("layers.0.mlp.gate_proj") && error.contains("layers.2.mlp.up_proj"),
        "{error}"
    );
}
