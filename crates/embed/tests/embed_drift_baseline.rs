//! Embedding-drift gate against frozen lattice baselines.
//!
//! This gate detects changes within lattice's embedding geometry across versions.
//! `embed_parity_vs_hf` separately measures divergence from the Hugging Face reference.
//!
//! The primary gate is the shared per-vector comparison in [`lattice_embed::drift`].
//! A deliberate forward-path change must regenerate the fixtures with `embed-drift
//! --update-baseline` and version the fixture directory.
//!
//! Missing checkpoints remain visible skips for ordinary workspace tests. The dedicated CI gate
//! invokes the `embed-drift` binary with `--enforce`, which turns any missing checkpoint into a
//! failure.
//!
//! Run:
//! ```bash
//! cargo test --release -p lattice-embed --test embed_drift_baseline -- --nocapture
//! ```
#![cfg(feature = "native")]

use std::path::PathBuf;

use lattice_embed::drift::{MAX_COSINE_DRIFT, ModelDriftOutcome, check_baseline, load_baselines};

fn baseline_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("embed_drift_baseline_v1")
}

#[tokio::test]
async fn embedding_drift_vs_frozen_baselines() {
    let baselines = load_baselines(&baseline_dir()).expect("failed to load drift baselines");
    assert!(!baselines.is_empty(), "no drift baseline fixtures found");
    let enforce = std::env::var("LATTICE_DRIFT_GATE_ENFORCE").is_ok();
    let mut checked = 0usize;
    let mut skipped = 0usize;

    for baseline in &baselines {
        match check_baseline(baseline)
            .await
            .unwrap_or_else(|error| panic!("drift check failed for {}: {error}", baseline.model))
        {
            ModelDriftOutcome::Checked {
                max_one_minus_cos,
                worst_index,
            } => {
                checked += 1;
                let worst_text = &baseline.texts[worst_index];
                eprintln!(
                    "[{} drift gate] max(1-cosine)={max_one_minus_cos:.4e} threshold={MAX_COSINE_DRIFT:.1e} worst_index={worst_index} text={worst_text:?}",
                    baseline.model
                );
                assert!(
                    max_one_minus_cos < MAX_COSINE_DRIFT,
                    "[{} drift gate] max 1-cosine {max_one_minus_cos:.6e} reached threshold {MAX_COSINE_DRIFT:.1e} at vector {worst_index}",
                    baseline.model
                );
            }
            ModelDriftOutcome::WeightsAbsent { model } => {
                skipped += 1;
                eprintln!("LATTICE_DRIFT_GATE_SKIPPED model={model} reason=missing_weights");
                assert!(
                    !enforce,
                    "drift gate weights missing for {model} despite LATTICE_DRIFT_GATE_ENFORCE"
                );
            }
            ModelDriftOutcome::NoBaseline { model } => {
                panic!("loaded fixture unexpectedly reported no baseline for {model}")
            }
        }
    }

    eprintln!("Embedding drift summary: checked={checked} skipped={skipped}");
}
