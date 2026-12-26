use lattice_embed::{EmbeddingModel, EmbeddingRole};
use serde::Deserialize;
use std::path::PathBuf;

/// Single (model, input) golden record as written by gen_embed_parity_goldens.py.
#[derive(Deserialize)]
pub(super) struct Golden {
    /// HuggingFace model ID recorded for provenance / human readability.
    model_id: String,
    #[serde(default)]
    source_revision: String,
    pub(super) pooling: String,
    pub(super) prompt_prefix: String,
    pub(super) input: String,
    pub(super) input_ids: Vec<u32>,
    pub(super) embedding: Vec<f64>,
    pub(super) embedding_dim: usize,
}

fn fixture_dir() -> PathBuf {
    // Resolved relative to the crate root at test time.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("embed_parity_v1")
}

pub(super) fn load_fixture(filename: &str, label: &str, expected_rows: usize) -> Vec<Golden> {
    let path = fixture_dir().join(filename);
    assert!(
        path.exists(),
        "committed fixture not found at {path} — run scripts/gen_embed_parity_goldens.py and commit the output",
        path = path.display()
    );
    let data = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let goldens: Vec<Golden> =
        serde_json::from_str(&data).unwrap_or_else(|e| panic!("bad JSON in {filename}: {e}"));
    assert_eq!(
        goldens.len(),
        expected_rows,
        "[{label}] reference row count"
    );
    let mut inputs = std::collections::HashSet::with_capacity(expected_rows);
    for golden in &goldens {
        assert!(
            inputs.insert(golden.input.as_str()),
            "[{label}] duplicate reference input: {:?}",
            golden.input
        );
    }
    goldens
}

/// Handle the no-weights case: skip locally, but FAIL CLOSED in CI.
///
/// Locally and in the workspace-wide `cargo test` job the weights are usually
/// absent, so each parity test calls this and `return`s — a clean skip. The
/// dedicated release-cadence gate (`.github/workflows/embed-parity-release.yml`)
/// provisions the weights AND sets `LATTICE_PARITY_GATE_ENFORCE=1`; there a
/// missing model means provisioning failed and a silent skip would be pure
/// theater (a green gate that verified nothing). Under the enforce flag this
/// panics instead of returning, so the gate fails loudly. Mirrors the
/// `LATTICE_DRIFT_GATE_ENFORCE` guard in `embed_drift_baseline.rs`.
fn record_vector_weight_skip(test_name: &str, model_dir: &std::path::Path) {
    if std::env::var("LATTICE_PARITY_GATE_ENFORCE").is_ok() {
        panic!(
            "parity gate weights missing despite LATTICE_PARITY_GATE_ENFORCE=1 — \
             provisioning failed for {test_name} (expected weights at {}). A silent \
             skip here would make the release parity gate verify nothing.",
            model_dir.display()
        );
    }
    eprintln!(
        "LATTICE_VECTOR_PARITY_SKIPPED test={test_name} reason=missing_weights path={}",
        model_dir.display()
    );
}

pub(super) fn model_dir(test_name: &str, model: EmbeddingModel) -> Option<PathBuf> {
    let cached = || {
        lattice_model_io::default_cache_dir()
            .expect("resolve model cache for F32 parity")
            .join(model.to_string())
    };
    let dir = match model {
        EmbeddingModel::Qwen3Embedding0_6B => PathBuf::from(std::env::var("HOME").unwrap())
            .join(".lattice/models/qwen3-embedding-0.6b"),
        EmbeddingModel::EmbeddingGemma2 => std::env::var_os("LATTICE_EMBEDDINGGEMMA2_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(cached),
        _ => cached(),
    };
    if !dir.join("model.safetensors").exists() {
        record_vector_weight_skip(test_name, &dir);
        return None;
    }
    Some(dir)
}

pub(super) fn embeddinggemma_2_rows(role: EmbeddingRole) -> Vec<Golden> {
    let model = EmbeddingModel::EmbeddingGemma2;
    let (filename, instruction) = match role {
        EmbeddingRole::Query => ("embeddinggemma_2_query.json", model.query_instruction()),
        EmbeddingRole::Passage => (
            "embeddinggemma_2_passage.json",
            model.document_instruction(),
        ),
        _ => panic!("expected a retrieval role"),
    };
    let prefix = instruction.expect("EmbeddingGemma 2 retrieval instruction");
    assert!(!prefix.is_empty());
    let rows = load_fixture(filename, filename, 5);
    for row in &rows {
        assert_eq!(row.model_id, "google/embeddinggemma-2");
        assert_eq!(
            row.source_revision,
            "914f7f89142e33e77833254d9c9b90c3cef7303b"
        );
        assert_eq!(row.pooling, "mean");
        assert_eq!(row.prompt_prefix, prefix, "[{filename}] {:?}", row.input);
        assert_eq!(row.embedding_dim, 768);
        assert_eq!(row.embedding.len(), row.embedding_dim);
        assert!(row.embedding.iter().all(|v| v.is_finite()));
        assert!(!row.input_ids.is_empty());
    }
    rows
}
