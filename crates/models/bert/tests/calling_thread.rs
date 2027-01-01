//! Vectors do not depend on the `parallel` feature. `scripts/check-embed-minimal.sh` runs this test in a build with
//! the feature and in one without it, and compares the printed lines.

use lattice_inference_core::pool::current_num_threads;
use lattice_model_bert::BertModel;
use sha2::{Digest, Sha256};

const HIDDEN: usize = 384;
const INNER: usize = 1536;
const POSITIONS: usize = 64;
const WORDS: [&str; 9] = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "foo", "bar",
];

/// A one-layer model with the matrix sizes of E5-small and BGE-small, so a batch reaches the split products.
fn checkpoint() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("vocab.txt"), WORDS.join("\n") + "\n").unwrap();
    let config = serde_json::json!({
        "vocab_size": WORDS.len(), "hidden_size": HIDDEN, "num_hidden_layers": 1,
        "num_attention_heads": 12, "intermediate_size": INNER,
        "max_position_embeddings": POSITIONS, "type_vocab_size": 2, "layer_norm_eps": 1e-12
    });
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();

    let layer = |name: &str| format!("encoder.layer.0.{name}");
    let mut tensors = vec![
        (
            "embeddings.word_embeddings.weight".to_owned(),
            vec![WORDS.len(), HIDDEN],
        ),
        (
            "embeddings.position_embeddings.weight".to_owned(),
            vec![POSITIONS, HIDDEN],
        ),
        (
            "embeddings.token_type_embeddings.weight".to_owned(),
            vec![2, HIDDEN],
        ),
    ];
    for (name, rows, columns) in [
        ("attention.self.query", HIDDEN, HIDDEN),
        ("attention.self.key", HIDDEN, HIDDEN),
        ("attention.self.value", HIDDEN, HIDDEN),
        ("attention.output.dense", HIDDEN, HIDDEN),
        ("intermediate.dense", INNER, HIDDEN),
        ("output.dense", HIDDEN, INNER),
    ] {
        tensors.push((layer(name) + ".weight", vec![rows, columns]));
        tensors.push((layer(name) + ".bias", vec![rows]));
    }
    for name in [
        "embeddings.LayerNorm".to_owned(),
        layer("attention.output.LayerNorm"),
        layer("output.LayerNorm"),
    ] {
        tensors.push((format!("{name}.weight"), vec![HIDDEN]));
        tensors.push((format!("{name}.bias"), vec![HIDDEN]));
    }

    let mut header = serde_json::Map::new();
    let mut payload: Vec<u8> = Vec::new();
    let mut seed = 0_u32;
    for (name, shape) in tensors {
        let start = payload.len();
        let center = if name.ends_with("LayerNorm.weight") {
            1.0
        } else {
            0.0
        };
        for _ in 0..shape.iter().product() {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let value = center + (seed >> 16) as f32 / 65_536.0 * 0.2 - 0.1;
            payload.extend(value.to_le_bytes());
        }
        let entry = serde_json::json!({
            "dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()]
        });
        header.insert(name, entry);
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
    dir
}

fn digest(vectors: &[Vec<f32>]) -> String {
    let mut hash = Sha256::new();
    for value in vectors.iter().flatten() {
        assert!(value.is_finite());
        hash.update(value.to_le_bytes());
    }
    hash.finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[test]
fn vectors_do_not_depend_on_the_parallel_feature() {
    let dir = checkpoint();
    let model = BertModel::from_directory(dir.path()).unwrap();
    // More than the 16 texts above which the tokenizer splits a batch.
    let texts: Vec<String> = (0..24)
        .map(|i| WORDS[5..].repeat(1 + i % 12)[i % 4..].join(" "))
        .collect();
    let texts: Vec<&str> = texts.iter().map(String::as_str).collect();

    let one = model.encode(texts[23]).unwrap();
    let batch = model.encode_batch(&texts).unwrap();
    assert_eq!((one.len(), batch.len()), (HIDDEN, texts.len()));
    assert_ne!(batch[0], batch[1]);
    if !cfg!(feature = "parallel") {
        assert_eq!(current_num_threads(), 1);
    }
    eprintln!("threads {}", current_num_threads());
    eprintln!("vectors {} {}", digest(&[one]), digest(&batch));
}
