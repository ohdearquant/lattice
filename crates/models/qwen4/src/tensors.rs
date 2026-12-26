//! Every tensor a Qwen4 mixture-of-experts checkpoint stores, by name and shape.

use std::collections::BTreeSet;

use lattice_inference_core::InferenceError;

use crate::config::{
    LinearAttentionConfig, MixerKind, MoeConfig, NgramConfig, Qwen4Config, Qwen4TextConfig,
    Qwen4VisionConfig, SparseAttentionConfig,
};
use crate::ngram::NgramTable;

/// Prefix of the text decoder's tensors, except the output head.
pub(crate) const DECODER: &str = "model.language_model";
/// Names listed in one error message before the rest are only counted.
const MAX_LISTED_NAMES: usize = 8;

/// The part of the model a tensor belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelPart {
    /// The text decoder, its embedding and its output head.
    Decoder,
    /// The rows of the n-gram table. Each token reads one row per head.
    NgramTable,
    /// The multi-token-prediction layers.
    Prediction,
    /// The vision tower.
    Vision,
}

/// How a tensor's elements are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoredElement {
    /// Floating point; BF16 in the published checkpoints.
    Float,
    /// Signed 64-bit integers, which must never pass through a float.
    Int64,
}

/// One stored tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    /// Name in the checkpoint.
    pub name: String,
    /// Stored shape.
    pub shape: Vec<usize>,
    /// Element storage.
    pub element: StoredElement,
    /// Part of the model.
    pub part: ModelPart,
}

/// List every tensor a checkpoint with this configuration stores.
pub fn expected_tensors(config: &Qwen4Config) -> Vec<TensorSpec> {
    let text = &config.text;
    let mut list = TensorList {
        part: ModelPart::Decoder,
        specs: Vec::new(),
    };
    list.float("lm_head.weight", &[text.vocab_size, text.hidden_size]);
    list.float(
        format!("{DECODER}.embed_tokens.weight"),
        &[text.vocab_size, text.hidden_size],
    );
    list.residual_mixer(&format!("{DECODER}.hyper_connection_mixer"), text);
    for (index, &mixer) in text.layers.iter().enumerate() {
        list.decoder_layer(&format!("{DECODER}.layers.{index}"), mixer, text);
    }
    if let Some(ngram) = &text.ngram {
        list.ngram(
            &format!("{DECODER}.layers.{}.ple", ngram.layer),
            ngram,
            text,
        );
    }
    if let Some(prediction) = &text.prediction {
        list.part = ModelPart::Prediction;
        let width = text.hidden_size;
        list.float("mtp.fc_embedding.weight", &[width, width]);
        list.float("mtp.fc_hidden.weight", &[width, width]);
        list.float("mtp.pre_fc_norm_embedding.weight", &[width]);
        // Normalises the residual streams, so it is as wide as all of them together.
        list.float("mtp.pre_fc_norm_hidden.weight", &[text.residual_width()]);
        list.residual_mixer("mtp.hyper_connection_mixer", text);
        for (index, &mixer) in prediction.layers.iter().enumerate() {
            list.decoder_layer(&format!("mtp.layers.{index}"), mixer, text);
        }
    }
    if let Some(vision) = &config.vision {
        list.part = ModelPart::Vision;
        list.vision(vision, text.hidden_size);
    }
    list.specs
}

/// Bytes the listed tensors occupy when floats are stored in 16 bits, or `None` if the count does
/// not fit in 64 bits.
pub fn stored_bytes(specs: &[TensorSpec]) -> Option<u64> {
    specs.iter().try_fold(0u64, |total, spec| {
        let element_bytes = match spec.element {
            StoredElement::Float => 2u64,
            StoredElement::Int64 => 8,
        };
        let bytes = spec
            .shape
            .iter()
            .try_fold(element_bytes, |bytes, &dim| bytes.checked_mul(dim as u64))?;
        total.checked_add(bytes)
    })
}

/// Check that `names` holds every expected tensor exactly once and nothing else.
///
/// # Errors
///
/// Returns an error naming the missing, unknown and repeated tensors.
pub fn check_tensor_names<'a>(
    specs: &[TensorSpec],
    names: impl IntoIterator<Item = &'a str>,
) -> Result<(), InferenceError> {
    let expected: BTreeSet<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
    let mut found = BTreeSet::new();
    let mut repeated = BTreeSet::new();
    for name in names {
        if !found.insert(name) {
            repeated.insert(name);
        }
    }
    let problems: Vec<String> = [
        ("missing", expected.difference(&found).copied().collect()),
        ("unknown", found.difference(&expected).copied().collect()),
        ("repeated", repeated.into_iter().collect::<Vec<_>>()),
    ]
    .into_iter()
    .filter(|(_, names)| !names.is_empty())
    .map(|(problem, names)| {
        let listed = names[..names.len().min(MAX_LISTED_NAMES)].join(", ");
        format!("{} {problem}: {listed}", names.len())
    })
    .collect();
    if problems.is_empty() {
        return Ok(());
    }
    Err(InferenceError::InvalidSafetensors(format!(
        "Qwen4 checkpoint tensors do not match its config; {}",
        problems.join("; ")
    )))
}

struct TensorList {
    part: ModelPart,
    specs: Vec<TensorSpec>,
}

impl TensorList {
    fn push(&mut self, name: String, shape: &[usize], element: StoredElement, part: ModelPart) {
        self.specs.push(TensorSpec {
            name,
            shape: shape.to_vec(),
            element,
            part,
        });
    }

    fn float(&mut self, name: impl Into<String>, shape: &[usize]) {
        self.push(name.into(), shape, StoredElement::Float, self.part);
    }

    fn with_bias(&mut self, name: &str, shape: &[usize]) {
        self.float(format!("{name}.weight"), shape);
        self.float(format!("{name}.bias"), &shape[..1]);
    }

    fn residual_mixer(&mut self, prefix: &str, text: &Qwen4TextConfig) {
        let width = text.residual_width();
        let rank = text.residual.rank;
        self.float(format!("{prefix}.hc_norm.weight"), &[width]);
        self.float(
            format!("{prefix}.input_mix_weight_down.weight"),
            &[rank, width],
        );
        self.float(
            format!("{prefix}.input_mix_weight_up.weight"),
            &[width, rank],
        );
    }

    fn decoder_layer(&mut self, prefix: &str, mixer: MixerKind, text: &Qwen4TextConfig) {
        for block in ["attn", "mlp"] {
            let residual = format!("{prefix}.{block}_hyper_connection");
            self.residual_mixer(&residual, text);
            self.float(
                format!("{residual}.block_inject_weight.weight"),
                &[text.residual.streams, text.residual_width()],
            );
        }
        match mixer {
            MixerKind::LinearAttention => self.linear_attention(
                &format!("{prefix}.linear_attn"),
                &text.linear_attention,
                text.hidden_size,
            ),
            MixerKind::SparseAttention => self.sparse_attention(
                &format!("{prefix}.self_attn"),
                &text.sparse_attention,
                text.hidden_size,
            ),
        }
        self.moe(&format!("{prefix}.mlp"), &text.moe, text.hidden_size);
    }

    fn linear_attention(&mut self, prefix: &str, linear: &LinearAttentionConfig, hidden: usize) {
        let heads = linear.num_value_heads;
        let values = linear.value_width();
        let qkv = 2 * linear.key_width() + values;
        for (name, shape) in [
            ("in_proj_qkv.weight", vec![qkv, hidden]),
            ("in_proj_z.weight", vec![values, hidden]),
            ("in_proj_b.weight", vec![heads, hidden]),
            ("in_proj_a.weight", vec![heads, hidden]),
            ("conv1d.weight", vec![qkv, 1, linear.conv_kernel]),
            ("A_log", vec![heads]),
            ("dt_bias", vec![heads]),
            ("norm.weight", vec![linear.value_head_dim]),
            ("out_proj.weight", vec![hidden, values]),
        ] {
            self.float(format!("{prefix}.{name}"), &shape);
        }
    }

    fn sparse_attention(&mut self, prefix: &str, sparse: &SparseAttentionConfig, hidden: usize) {
        let queries = sparse.num_heads * sparse.head_dim;
        let keys = sparse.num_kv_heads * sparse.head_dim;
        // One key head follows the query heads.
        let index = (sparse.index_query_heads + 1) * sparse.index_head_dim;
        for (name, shape) in [
            // Queries and, beside them, the gate applied to the attention output.
            ("q_proj.weight", vec![2 * queries, hidden]),
            ("k_proj.weight", vec![keys, hidden]),
            ("v_proj.weight", vec![keys, hidden]),
            ("o_proj.weight", vec![hidden, queries]),
            ("q_norm.weight", vec![sparse.head_dim]),
            ("k_norm.weight", vec![sparse.head_dim]),
            ("indexer.index_qk_proj.weight", vec![index, hidden]),
            ("indexer.q_layernorm.weight", vec![sparse.index_head_dim]),
            ("indexer.k_layernorm.weight", vec![sparse.index_head_dim]),
        ] {
            self.float(format!("{prefix}.{name}"), &shape);
        }
    }

    fn moe(&mut self, prefix: &str, moe: &MoeConfig, hidden: usize) {
        let (experts, width, shared) = (moe.num_experts, moe.expert_width, moe.shared_width);
        for (name, shape) in [
            ("gate.weight", vec![experts, hidden]),
            // Gate rows, then up rows, of each expert.
            ("experts.gate_up_proj", vec![experts, 2 * width, hidden]),
            ("experts.down_proj", vec![experts, hidden, width]),
            ("shared_expert_gate.weight", vec![1, hidden]),
            ("shared_expert.gate_proj.weight", vec![shared, hidden]),
            ("shared_expert.up_proj.weight", vec![shared, hidden]),
            ("shared_expert.down_proj.weight", vec![hidden, shared]),
        ] {
            self.float(format!("{prefix}.{name}"), &shape);
        }
    }

    fn ngram(&mut self, prefix: &str, ngram: &NgramConfig, text: &Qwen4TextConfig) {
        let width = text.residual_width();
        for (name, shape) in [
            ("key_proj.weight", vec![width, ngram.embed_dim]),
            ("value_proj.weight", vec![text.hidden_size, ngram.embed_dim]),
            ("norm_key.weight", vec![width]),
            ("norm_query.weight", vec![width]),
            ("norm_conv.weight", vec![width]),
            ("conv1d.weight", vec![width, 1, ngram.conv_kernel]),
        ] {
            self.float(format!("{prefix}.{name}"), &shape);
        }
        let table = NgramTable::new(ngram, text.vocab_size);
        for (name, len) in [
            ("layer_multipliers", table.multipliers.len()),
            ("ngram_heads_vocab_sizes", table.head_rows.len()),
            ("ngram_heads_offsets", table.head_offsets.len()),
        ] {
            self.push(
                format!("{prefix}.ple_embedding.{name}"),
                &[len],
                StoredElement::Int64,
                self.part,
            );
        }
        let shard_rows = table.table_rows as usize / ngram.shards;
        for shard in 0..ngram.shards {
            self.push(
                format!("{prefix}.ple_embedding.ngram_embedding.shard_{shard}.weight"),
                &[shard_rows, ngram.head_dim()],
                StoredElement::Float,
                ModelPart::NgramTable,
            );
        }
    }

    fn vision(&mut self, vision: &Qwen4VisionConfig, text_width: usize) {
        let width = vision.hidden_size;
        let patch = vision.patch_size;
        self.with_bias(
            "model.visual.patch_embed.proj",
            &[
                width,
                vision.in_channels,
                vision.temporal_patch_size,
                patch,
                patch,
            ],
        );
        self.float(
            "model.visual.pos_embed.weight",
            &[vision.num_positions, width],
        );
        for block in 0..vision.depth {
            let prefix = format!("model.visual.blocks.{block}");
            for (name, shape) in [
                ("norm1", vec![width]),
                ("attn.qkv", vec![3 * width, width]),
                ("attn.proj", vec![width, width]),
                ("norm2", vec![width]),
                ("mlp.linear_fc1", vec![vision.intermediate_size, width]),
                ("mlp.linear_fc2", vec![width, vision.intermediate_size]),
            ] {
                self.with_bias(&format!("{prefix}.{name}"), &shape);
            }
        }
        let merged = width * vision.spatial_merge_size * vision.spatial_merge_size;
        self.with_bias("model.visual.merger.norm", &[width]);
        self.with_bias("model.visual.merger.linear_fc1", &[merged, merged]);
        self.with_bias("model.visual.merger.linear_fc2", &[text_width, merged]);
    }
}
