//! A synthetic EmbeddingGemma 2 checkpoint for tests that load a model from a directory.
//!
//! The CPU text encoder runs the published shape only, so the text layers have that shape. Their
//! matrices are zero and lie in a hole of the file, which then takes a few pages on disk. A vector
//! of this checkpoint depends on the words of its text, not on their order.
use std::fs::File;
use std::io::Write;
use std::path::Path;

const WORDS: usize = 32;
const HIDDEN: usize = 512;
const DIMENSION: usize = 768;
const LAYERS: usize = 24;

fn is_full(layer: usize) -> bool {
    layer % 6 == 5
}

fn config() -> String {
    let (mut types, mut wide) = (Vec::new(), Vec::new());
    for layer in 0..LAYERS {
        if is_full(layer) {
            types.push(r#""full_attention""#);
            wide.push(format!(
                r#""{layer}": {{"head_dim": 512, "num_key_value_heads": 1}}"#
            ));
        } else {
            types.push(r#""sliding_attention""#);
        }
    }
    format!(
        r#"{{
  "model_type": "embedding_gemma2",
  "vocab_size": {WORDS},
  "hidden_size": {HIDDEN},
  "intermediate_size": 2048,
  "num_hidden_layers": {LAYERS},
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 256,
  "hidden_size_per_layer_input": {HIDDEN},
  "embedding_dim": {DIMENSION},
  "rms_norm_eps": 1e-6,
  "sliding_window": 512,
  "layer_types": [{}],
  "hidden_activation": "gelu_pytorch_tanh",
  "per_layer_config": {{{}}},
  "rope_parameters": {{
    "full_attention": {{"rope_theta": 1000000.0, "rope_type": "default"}},
    "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}}
  }}
}}"#,
        types.join(", "),
        wide.join(", ")
    )
}

/// BF16 values of both signs with a magnitude from 1 to 2.
fn mixed(count: usize) -> Vec<u16> {
    (0..count as u32)
        .map(|i| {
            let bits = i.wrapping_mul(0x9e37_79b9) >> 16;
            0x3f80 | (bits & 0x807f) as u16
        })
        .collect()
}

/// The tensors with other values than zero. They come first in the file.
fn written() -> Vec<(String, Vec<usize>, Vec<u16>)> {
    const ONE: u16 = 0x3f80;
    let mut list = vec![
        (
            "embed_tokens.weight".to_string(),
            vec![WORDS, HIDDEN],
            mixed(WORDS * HIDDEN),
        ),
        (
            "embedding_projection.weight".to_string(),
            vec![DIMENSION, HIDDEN],
            mixed(DIMENSION * HIDDEN),
        ),
        ("norm.weight".to_string(), vec![HIDDEN], vec![ONE; HIDDEN]),
    ];
    list.extend((0..LAYERS).map(|l| (format!("layers.{l}.layer_scalar"), vec![1], vec![ONE])));
    list
}

fn zeros() -> Vec<(String, Vec<usize>)> {
    let mut list = vec![
        (
            "ple.per_layer_model_projection.weight".to_string(),
            vec![LAYERS * HIDDEN, HIDDEN],
        ),
        (
            "ple.per_layer_projection_norm.weight".to_string(),
            vec![HIDDEN],
        ),
    ];
    for layer in 0..LAYERS {
        let head = if is_full(layer) { 512 } else { 256 };
        let queries = 4 * head;
        for (name, shape) in [
            ("input_layernorm", vec![HIDDEN]),
            ("post_attention_layernorm", vec![HIDDEN]),
            ("pre_feedforward_layernorm", vec![HIDDEN]),
            ("post_feedforward_layernorm", vec![HIDDEN]),
            ("self_attn.q_proj", vec![queries, HIDDEN]),
            ("self_attn.k_proj", vec![HIDDEN, HIDDEN]),
            ("self_attn.v_proj", vec![HIDDEN, HIDDEN]),
            ("self_attn.o_proj", vec![HIDDEN, queries]),
            ("self_attn.q_norm", vec![head]),
            ("self_attn.k_norm", vec![head]),
            ("mlp.gate_proj", vec![2048, HIDDEN]),
            ("mlp.up_proj", vec![2048, HIDDEN]),
            ("mlp.down_proj", vec![HIDDEN, 2048]),
            ("ple_block.per_layer_input_gate", vec![HIDDEN, HIDDEN]),
            ("ple_block.per_layer_projection", vec![HIDDEN, HIDDEN]),
            ("ple_block.post_per_layer_input_norm", vec![HIDDEN]),
        ] {
            list.push((format!("layers.{layer}.{name}.weight"), shape));
        }
    }
    list
}

const TINY_TOKENIZER: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 4, "content": "<mask>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
  "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [{"Sequence": {"id": "A", "type_id": 0}}],
    "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
    "special_tokens": {}
  },
  "decoder": {"type": "Sequence", "decoders": [
    {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
    {"type": "ByteFallback"},
    {"type": "Fuse"}
  ]},
  "model": {
    "type": "BPE",
    "dropout": null,
    "unk_token": "<unk>",
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": true,
    "byte_fallback": true,
    "ignore_merges": false,
    "vocab": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<mask>": 4,
              "a": 5, "b": 6, "c": 7, "d": 8, "\u2581": 9, "ab": 10},
    "merges": [["a", "b"]]
  }
}"#;

/// Writes `config.json`, `tokenizer.json` and `model.safetensors`. The first value in the payload
/// of the last one is the first value of the first word.
pub fn write_checkpoint(dir: &Path) -> std::io::Result<()> {
    std::fs::write(dir.join("config.json"), config())?;
    std::fs::write(dir.join("tokenizer.json"), TINY_TOKENIZER)?;
    let (written, zeros) = (written(), zeros());
    let mut entries = Vec::new();
    let mut end = 0;
    let shapes = written
        .iter()
        .map(|(name, shape, _)| (name, shape))
        .chain(zeros.iter().map(|(name, shape)| (name, shape)));
    for (name, shape) in shapes {
        let start = end;
        end += 2 * shape.iter().product::<usize>();
        entries.push(format!(
            r#""language_model.{name}":{{"dtype":"BF16","shape":{shape:?},"data_offsets":[{start},{end}]}}"#
        ));
    }
    let header = format!("{{{}}}", entries.join(","));
    let mut file = File::create(dir.join("model.safetensors"))?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    for (_, _, values) in &written {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        file.write_all(&bytes)?;
    }
    file.set_len((8 + header.len() + end) as u64)?;
    Ok(())
}
