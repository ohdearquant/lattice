use super::*;
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};

const HIDDEN: usize = 4;

type Tensor = (String, Vec<usize>, Vec<f32>);

fn tensor(name: impl Into<String>, shape: &[usize], values: &[f32]) -> Tensor {
    assert_eq!(shape.iter().product::<usize>(), values.len());
    (name.into(), shape.to_vec(), values.to_vec())
}

/// A poolerless BERT checkpoint where the CLS row attends to document tokens.
fn checkpoint() -> tempfile::TempDir {
    checkpoint_with_feed_forward([0.0; HIDDEN * HIDDEN])
}

/// The same checkpoint with these values in both feed-forward weights.
fn checkpoint_with_feed_forward(feed_forward: [f32; HIDDEN * HIDDEN]) -> tempfile::TempDir {
    const VOCAB: [&str; 9] = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "short", "long", "document",
    ];
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("vocab.txt"), VOCAB.join("\n")).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({
            "vocab_size": VOCAB.len(),
            "hidden_size": HIDDEN,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "intermediate_size": HIDDEN,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-5
        })
        .to_string(),
    )
    .unwrap();

    let words = VOCAB.map(|word| match word {
        "[CLS]" => [2.0, -1.0, 0.0, 0.0],
        "short" => [0.0, 1.0, -1.0, 0.0],
        "long" => [0.0, 0.0, 1.0, -1.0],
        "document" => [-1.0, 0.0, 0.0, 1.0],
        _ => [0.0; HIDDEN],
    });
    let identity: [f32; HIDDEN * HIDDEN] = std::array::from_fn(|index| {
        if index / HIDDEN == index % HIDDEN {
            1.0
        } else {
            0.0
        }
    });
    let mut tensors = vec![
        tensor(
            "embeddings.word_embeddings.weight",
            &[VOCAB.len(), HIDDEN],
            words.as_flattened(),
        ),
        tensor(
            "embeddings.position_embeddings.weight",
            &[32, HIDDEN],
            &[0.0; 128],
        ),
        tensor(
            "embeddings.token_type_embeddings.weight",
            &[2, HIDDEN],
            &[0.0; 8],
        ),
        tensor("embeddings.LayerNorm.weight", &[HIDDEN], &[1.0; HIDDEN]),
        tensor("embeddings.LayerNorm.bias", &[HIDDEN], &[0.0; HIDDEN]),
        tensor("classifier.weight", &[1, HIDDEN], &[0.8, -0.4, 0.6, -0.3]),
        tensor("classifier.bias", &[1], &[0.15]),
    ];
    for module in [
        "attention.self.query",
        "attention.self.key",
        "attention.self.value",
        "attention.output.dense",
        "intermediate.dense",
        "output.dense",
    ] {
        // Zero query and key weights give uniform attention. Identity value
        // and output weights let the document embeddings reach the CLS row.
        let weights = match module {
            "attention.self.value" | "attention.output.dense" => &identity,
            "intermediate.dense" | "output.dense" => &feed_forward,
            _ => &[0.0; HIDDEN * HIDDEN],
        };
        tensors.push(tensor(
            format!("encoder.layer.0.{module}.weight"),
            &[HIDDEN, HIDDEN],
            weights,
        ));
        tensors.push(tensor(
            format!("encoder.layer.0.{module}.bias"),
            &[HIDDEN],
            &[0.0; HIDDEN],
        ));
    }
    tensors.push(tensor(
        "encoder.layer.0.attention.output.LayerNorm.weight",
        &[HIDDEN],
        &[1.0; HIDDEN],
    ));
    tensors.push(tensor(
        "encoder.layer.0.attention.output.LayerNorm.bias",
        &[HIDDEN],
        &[0.0; HIDDEN],
    ));
    tensors.push(tensor(
        "encoder.layer.0.output.LayerNorm.weight",
        &[HIDDEN],
        &[1.0; HIDDEN],
    ));
    tensors.push(tensor(
        "encoder.layer.0.output.LayerNorm.bias",
        &[HIDDEN],
        &[0.0; HIDDEN],
    ));

    write_safetensors(dir.path(), tensors);
    dir
}

fn write_safetensors(dir: &std::path::Path, tensors: Vec<Tensor>) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, values) in tensors {
        let start = payload.len();
        payload.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        header.insert(
            name,
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

/// A checkpoint whose pair working set is over the cap at its tokenizer limit:
/// a 2048-token pair limit with a 524288-wide intermediate layer needs 4 GiB of
/// f32 intermediate activations before any other buffer.
#[test]
fn from_directory_refuses_a_pair_working_set_over_the_cap() {
    const WIDE: usize = 8;
    const INTERMEDIATE: usize = 524_288;
    const POSITIONS: usize = 2048;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("vocab.txt"),
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nquery\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({
            "vocab_size": 6,
            "hidden_size": WIDE,
            "num_hidden_layers": 1,
            "num_attention_heads": WIDE,
            "intermediate_size": INTERMEDIATE,
            "max_position_embeddings": POSITIONS,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-5
        })
        .to_string(),
    )
    .unwrap();
    let filled = |name: &str, shape: &[usize], value: f32| {
        tensor(name, shape, &vec![value; shape.iter().product()])
    };
    let mut tensors = vec![
        filled("embeddings.word_embeddings.weight", &[6, WIDE], 0.0),
        filled(
            "embeddings.position_embeddings.weight",
            &[POSITIONS, WIDE],
            0.0,
        ),
        filled("embeddings.token_type_embeddings.weight", &[2, WIDE], 0.0),
        filled("embeddings.LayerNorm.weight", &[WIDE], 1.0),
        filled("embeddings.LayerNorm.bias", &[WIDE], 0.0),
        filled("classifier.weight", &[1, WIDE], 0.0),
        filled("classifier.bias", &[1], 0.0),
    ];
    for (module, rows, cols) in [
        ("attention.self.query", WIDE, WIDE),
        ("attention.self.key", WIDE, WIDE),
        ("attention.self.value", WIDE, WIDE),
        ("attention.output.dense", WIDE, WIDE),
        ("intermediate.dense", INTERMEDIATE, WIDE),
        ("output.dense", WIDE, INTERMEDIATE),
    ] {
        tensors.push(filled(
            &format!("encoder.layer.0.{module}.weight"),
            &[rows, cols],
            0.0,
        ));
        tensors.push(filled(
            &format!("encoder.layer.0.{module}.bias"),
            &[rows],
            0.0,
        ));
    }
    for norm in ["attention.output.LayerNorm", "output.LayerNorm"] {
        tensors.push(filled(
            &format!("encoder.layer.0.{norm}.weight"),
            &[WIDE],
            1.0,
        ));
        tensors.push(filled(
            &format!("encoder.layer.0.{norm}.bias"),
            &[WIDE],
            0.0,
        ));
    }
    write_safetensors(dir.path(), tensors);

    let error = CrossEncoderModel::from_directory(dir.path())
        .err()
        .expect("a pair working set over the cap must be refused at load")
        .to_string();
    assert!(error.contains("seq_len=2048"), "{error}");
    assert!(error.contains("intermediate_size=524288"), "{error}");
    assert!(error.contains("cap_bytes=4294967296"), "{error}");
}

#[test]
fn pair_working_set_guard_refuses_before_hooked_allocation() {
    let dir = checkpoint();
    let mut model = CrossEncoderModel::from_directory(dir.path()).unwrap();
    model.bert.config_mut_for_test().intermediate_size = usize::MAX;
    let load_bound = check_pair_working_set(&model.bert).unwrap_err().to_string();
    assert!(load_bound.contains("seq_len="), "{load_bound}");
    assert!(load_bound.contains("cap_bytes=4294967296"), "{load_bound}");
    let hook = lattice_compute::lora_hook::NoopLoraHook;
    for result in [
        model
            .score_with_hook("query", "document", &hook)
            .map(|_| ()),
        model
            .score_batch_with_hook("query", &["document"], &hook)
            .map(|_| ()),
    ] {
        let error = result.unwrap_err().to_string();
        assert!(error.contains("intermediate_size="), "{error}");
        assert!(error.contains("cap_bytes=4294967296"), "{error}");
    }
}

#[test]
fn q8_feed_forward_products_move_the_scores_a_little() {
    let weights = std::array::from_fn(|index| (index * 7 % 16) as f32 / 9.0 - 0.7);
    let dir = checkpoint_with_feed_forward(weights);
    let load = || CrossEncoderModel::from_directory(dir.path()).unwrap();
    // The tests of the encoder check where the conversion is refused.
    let Ok(model) = load().with_q8_feed_forward() else {
        return;
    };
    let documents = ["short", "long document", "", "query document pair"];
    let before = load().score_batch("query", &documents);
    let after = model.score_batch("query", &documents);
    assert_ne!(before, after);
    for (before, after) in before.iter().zip(&after) {
        assert!((before - after).abs() < 0.01, "{before} {after}");
    }
    assert_eq!(after, model.score_batch_parallel("query", &documents));
    let hook = lattice_compute::lora_hook::NoopLoraHook;
    let hooked = model.score_batch_with_hook("query", &documents, &hook);
    assert_eq!(after, hooked.unwrap());
}

/// (a) score_batch must be bit-identical to N sequential score() calls.
#[test]
fn score_batch_is_bit_identical_to_sequential_score_calls() {
    let dir = checkpoint();
    let model = CrossEncoderModel::from_directory(dir.path()).unwrap();
    let documents = ["short", "long document", "", "query document pair"];

    let batch = model.score_batch("query", &documents);
    let sequential: Vec<f32> = documents
        .iter()
        .map(|doc| model.score("query", doc))
        .collect();

    assert_eq!(batch.len(), sequential.len());
    for (index, (&b, &s)) in batch.iter().zip(&sequential).enumerate() {
        assert_eq!(
            b.to_bits(),
            s.to_bits(),
            "document {index}: score_batch={b} score()={s}"
        );
    }
}

#[test]
fn parallel_scores_match_serial_bits_in_document_order() {
    let dir = checkpoint();
    let model = CrossEncoderModel::from_directory(dir.path()).unwrap();
    let long = "long document ".repeat(24);
    let documents = [
        "short",
        long.as_str(),
        "",
        "long",
        "query document pair",
        "short",
        "document",
    ];

    for width in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(width)
            .build()
            .unwrap();
        pool.install(|| {
            let expected = model.score_batch("query", &documents);
            assert_ne!(expected[0].to_bits(), expected[1].to_bits());
            for count in 0..=documents.len() {
                let scores = model.score_batch_parallel("query", &documents[..count]);
                assert_eq!(scores.len(), count);
                for (i, score) in scores.iter().enumerate() {
                    assert_eq!(
                        score.to_bits(),
                        expected[i].to_bits(),
                        "{width}/{count}/{i}"
                    );
                }
            }
        });
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_batches_bound_the_number_of_active_documents() {
    for width in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(width)
            .build()
            .unwrap();
        pool.install(|| {
            for count in 0..=65 {
                match document_chunk_size(count) {
                    None => assert!(width == 1 || count < 2),
                    Some(chunk) => {
                        assert!(width > 1 && count > 1);
                        assert!((2..=width).contains(&count.div_ceil(chunk)));
                    }
                }
            }
        });
    }
}

#[cfg(target_os = "macos")]
#[test]
fn parallel_scoring_preserves_the_callers_matrix_path_outside_rayon() {
    assert_eq!(rayon::current_thread_index(), None);
    assert_eq!(document_chunk_size(8), None);
}

/// (b) an empty document list returns an empty vec.
#[test]
fn score_batch_empty_documents_returns_empty_vec() {
    let dir = checkpoint();
    let model = CrossEncoderModel::from_directory(dir.path()).unwrap();
    let documents: [&str; 0] = [];

    let scores = model.score_batch("query", &documents);

    assert!(scores.is_empty());
}

struct RejectingGeometryHook {
    calls: std::sync::Mutex<usize>,
}

impl LoraHook for RejectingGeometryHook {
    fn apply(&self, _layer: usize, _module: &str, _input: &[f32], _output: &mut [f32]) {
        panic!("validation must reject before hooked scoring starts");
    }
    fn validate_geometry(
        &self,
        _geometry: &dyn lattice_compute::lora_hook::LoraTargetGeometry,
    ) -> Result<(), String> {
        *self.calls.lock().unwrap() += 1;
        Err("geometry rejection".to_string())
    }
}

#[test]
fn hooked_scoring_rejects_geometry_before_scoring() {
    let directory = checkpoint();
    let model = CrossEncoderModel::from_directory(directory.path()).unwrap();
    let baseline = model.score("query", "document");
    let hook = RejectingGeometryHook {
        calls: std::sync::Mutex::new(0),
    };
    for request in 0..3 {
        let result = match request {
            0 => model
                .score_with_hook("query", "document", &hook)
                .map(|_| ()),
            1 => model.score_batch_with_hook("query", &[], &hook).map(|_| ()),
            _ => model
                .score_batch_with_hook("query", &["document"], &hook)
                .map(|_| ()),
        };
        assert!(matches!(result, Err(InferenceError::InvalidInput(_))));
        assert_eq!(std::mem::take(&mut *hook.calls.lock().unwrap()), 1);
        assert_eq!(
            model.score("query", "document").to_bits(),
            baseline.to_bits()
        );
    }
}

#[derive(Default)]
struct CountingAttentionHook {
    validations: AtomicUsize,
}

impl LoraHook for CountingAttentionHook {
    fn apply(&self, layer: usize, module: &str, input: &[f32], output: &mut [f32]) {
        if layer == 0 && module == "attn_output" {
            // Rank-one adapter from the first input lane to the third output lane.
            output[2] += input[0];
        }
    }

    fn validate_geometry(
        &self,
        _geometry: &dyn lattice_compute::lora_hook::LoraTargetGeometry,
    ) -> Result<(), String> {
        self.validations.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[test]
fn hooked_scoring_validates_once_per_request() {
    let directory = checkpoint();
    let model = CrossEncoderModel::from_directory(directory.path()).unwrap();
    let documents = ["short", "long", ""];
    let individual_scores = documents.map(|document| {
        let hook = CountingAttentionHook::default();
        let score = model.score_with_hook("query", document, &hook).unwrap();
        let unhooked = model.score("query", document);
        assert!(
            (score - unhooked).abs() > 0.001,
            "the hook must change the score for {document:?}"
        );
        assert_eq!(
            hook.validations.load(Ordering::Relaxed),
            1,
            "a single score must validate the hook once"
        );
        score
    });
    for (index, &score) in individual_scores.iter().enumerate() {
        assert!(
            individual_scores[..index]
                .iter()
                .all(|other| (score - other).abs() > 0.001),
            "document {:?} must have a distinct hooked score",
            documents[index]
        );
    }

    let batch_hook = CountingAttentionHook::default();
    let batch_scores = model
        .score_batch_with_hook("query", &documents, &batch_hook)
        .unwrap();
    assert_eq!(batch_scores.len(), documents.len());
    assert_eq!(
        batch_hook.validations.load(Ordering::Relaxed),
        1,
        "the batch must validate the hook once"
    );
    for ((document, expected), actual) in documents
        .into_iter()
        .zip(individual_scores)
        .zip(batch_scores)
    {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "document {document:?}: batch score {actual}, separately scored {expected}"
        );
    }

    let empty_hook = CountingAttentionHook::default();
    assert!(
        model
            .score_batch_with_hook("query", &[], &empty_hook)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        empty_hook.validations.load(Ordering::Relaxed),
        1,
        "an empty batch must still validate the hook"
    );
}
