//! HF reference embedding parity regression test.
//!
//! Loads pre-computed golden fixtures from
//! `crates/embed/tests/fixtures/embed_parity_v1/` and compares lattice's
//! computed embeddings against them using cosine similarity and element-wise
//! max-absolute-difference.
//!
//! **Purpose**: catch regressions in pooling, tokenization, or normalization
//! paths without requiring a live HF API call. The fixtures are committed and
//! represent the HF reference at the time of generation.
//!
//! **Tolerances** (constants at top of file — adjust here if needed):
//! - BGE, E5, MiniLM, EmbeddingGemma 2 (full f32 inference): cosine ≥ 0.99999, max-abs-diff ≤ 5e-3
//! - Qwen3 (may have bf16 in path): cosine ≥ 0.9950, max-abs-diff ≤ 5e-3
//!
//! Note: max-abs-diff is observed at 1.8–3.5e-3 on current hardware (f32 → f64
//! cast noise). The threshold is set at 5e-3 to provide headroom without masking
//! regressions; the cosine guard (≥ 0.99999) is the primary quality signal. The
//! former bit-trick exponential's error varied within each power-of-two interval
//! by up to about 6%; its observed minimum BGE cosine of 0.99987 falls below this
//! bound. The current range-reduced polynomial approximations pass the f32
//! fixtures; softmax tests use a 2e-5 relative tolerance.
//!
//! **How to regenerate fixtures** (run once, then commit the output):
//!   ```bash
//!   uv run --with transformers --with torch --with numpy \
//!       scripts/gen_embed_parity_goldens.py
//!   ```
//!
//! **Run this test**:
//!   ```bash
//!   cargo test -p lattice-embed --test embed_parity_vs_hf
//!   ```
//!   (also wired into `make ci`)
//!   Run the two local EmbeddingGemma 2 cases with `-- --ignored embeddinggemma_2 --test-threads=1`.
#![cfg(feature = "native")]

// ---------------------------------------------------------------------------
// Tolerance constants — edit here to adjust thresholds
// ---------------------------------------------------------------------------

/// Minimum cosine similarity for full f32 paths; rejects the observed bit-trick error.
const COS_SIM_MIN_F32: f64 = 0.99999;

/// Minimum cosine similarity for Qwen3 (bf16 in forward pass).
const COS_SIM_MIN_QWEN: f64 = 0.9950;

/// Maximum element-wise absolute difference for full f32 paths.
const MAX_ABS_DIFF_F32: f64 = 5e-3;

/// Maximum element-wise absolute difference for Qwen3 (bf16 in forward pass).
const MAX_ABS_DIFF_QWEN: f64 = 5e-3;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

use lattice_embed::{EmbeddingModel, EmbeddingRole, EmbeddingService, NativeEmbeddingService};

#[path = "fixtures/parity.rs"]
mod parity;

/// Cosine similarity between two f32 vectors, returned as f64 for comparison.
fn cosine_sim(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y).sum();
    let norm_a: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|&y| y.powi(2)).sum::<f64>().sqrt();
    if norm_a < 1e-9 || norm_b < 1e-9 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

/// Element-wise max absolute difference between two f32 vectors.
///
/// NaN-honest: a `.fold(0.0, f64::max)` silently drops a NaN/Inf operand
/// (IEEE maxNum keeps the non-NaN side), letting a catastrophically wrong
/// output read as 0.0 and slip past a `<= tol` gate. Surface it instead.
fn max_abs_diff(a: &[f32], b: &[f64]) -> f64 {
    let mut max = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64 - y).abs();
        if !d.is_finite() {
            return d;
        }
        if d > max {
            max = d;
        }
    }
    max
}

fn observe_parity(
    min_cos: &mut f64,
    max_diff: &mut f64,
    cos: f64,
    diff: f64,
    cos_floor: f64,
    diff_ceiling: f64,
) -> bool {
    *min_cos = if min_cos.is_finite() && cos.is_finite() {
        min_cos.min(cos)
    } else {
        f64::NAN
    };
    *max_diff = if max_diff.is_finite() && diff.is_finite() {
        max_diff.max(diff)
    } else {
        f64::NAN
    };
    cos.is_finite() && diff.is_finite() && cos >= cos_floor && diff <= diff_ceiling
}

#[test]
fn parity_observation_rejects_nonfinite_values_and_keeps_aggregate_invalid() {
    let expected = [1.0, 0.0];
    let actual = [f32::NAN, 0.0];
    let mut min_cos = 1.0;
    let mut max_diff = 0.0;
    assert!(!observe_parity(
        &mut min_cos,
        &mut max_diff,
        cosine_sim(&actual, &expected),
        max_abs_diff(&actual, &expected),
        COS_SIM_MIN_F32,
        MAX_ABS_DIFF_F32,
    ));
    assert!(min_cos.is_nan());
    assert!(max_diff.is_nan());
    assert!(observe_parity(
        &mut min_cos,
        &mut max_diff,
        1.0,
        0.0,
        COS_SIM_MIN_F32,
        MAX_ABS_DIFF_F32
    ));
    assert!(min_cos.is_nan());
    assert!(max_diff.is_nan());

    for (cos, diff) in [
        (f64::NAN, 0.0),
        (1.0, f64::NAN),
        (f64::INFINITY, 0.0),
        (1.0, f64::INFINITY),
    ] {
        assert!(!observe_parity(
            &mut 1.0,
            &mut 0.0,
            cos,
            diff,
            COS_SIM_MIN_F32,
            MAX_ABS_DIFF_F32
        ));
    }
}

#[test]
fn parity_observation_keeps_thresholds_inclusive() {
    for (cos, diff, passes) in [
        (COS_SIM_MIN_F32, MAX_ABS_DIFF_F32, true),
        (COS_SIM_MIN_F32 - 1e-8, MAX_ABS_DIFF_F32, false),
        (COS_SIM_MIN_F32, MAX_ABS_DIFF_F32 + 1e-8, false),
    ] {
        assert_eq!(
            observe_parity(
                &mut 1.0,
                &mut 0.0,
                cos,
                diff,
                COS_SIM_MIN_F32,
                MAX_ABS_DIFF_F32,
            ),
            passes
        );
    }
}

// ---------------------------------------------------------------------------
// Per-model test helpers
// ---------------------------------------------------------------------------

#[tokio::test]
async fn bge_small_parity_vs_hf() {
    check_parity(
        "bge_small_parity_vs_hf",
        EmbeddingModel::BgeSmallEnV15,
        "bge_small_en_v15.json",
        "bge-small",
        5,
    )
    .await;
}

#[tokio::test]
async fn e5_small_parity_vs_hf() {
    check_parity(
        "e5_small_parity_vs_hf",
        EmbeddingModel::MultilingualE5Small,
        "multilingual_e5_small.json",
        "e5-small",
        5,
    )
    .await;
}

// XLM-RoBERTa positions start after the padding row. This fixture checks that offset.
#[tokio::test]
async fn e5_base_parity_vs_hf() {
    check_parity(
        "e5_base_parity_vs_hf",
        EmbeddingModel::MultilingualE5Base,
        "multilingual_e5_base.json",
        "e5-base",
        5,
    )
    .await;
}

#[tokio::test]
async fn all_minilm_l6_v2_parity_vs_hf() {
    check_parity(
        "all_minilm_l6_v2_parity_vs_hf",
        EmbeddingModel::AllMiniLmL6V2,
        "all_minilm_l6_v2.json",
        "all-minilm-l6",
        5,
    )
    .await;
}

// The sixth input exercises truncation to 128 tokens.
#[tokio::test]
async fn paraphrase_multilingual_minilm_l12_v2_parity_vs_hf() {
    check_parity(
        "paraphrase_multilingual_minilm_l12_v2_parity_vs_hf",
        EmbeddingModel::ParaphraseMultilingualMiniLmL12V2,
        "paraphrase_multilingual_minilm_l12_v2.json",
        "paraphrase-multilingual-minilm-l12",
        6,
    )
    .await;
}

#[tokio::test]
async fn qwen3_embedding_0_6b_parity_vs_hf() {
    check_parity(
        "qwen3_embedding_0_6b_parity_vs_hf",
        EmbeddingModel::Qwen3Embedding0_6B,
        "qwen3_embedding_0_6b.json",
        "qwen3-0.6b",
        5,
    )
    .await;
}

async fn check_parity(
    test_name: &str,
    model: EmbeddingModel,
    fixture: &str,
    label: &str,
    expected_rows: usize,
) {
    let goldens = parity::load_fixture(fixture, label, expected_rows);
    let role = match model {
        EmbeddingModel::MultilingualE5Small | EmbeddingModel::MultilingualE5Base => {
            EmbeddingRole::Passage
        }
        _ => EmbeddingRole::Generic,
    };
    compare_vectors(test_name, model, label, role, &goldens).await;
}

#[test]
fn embeddinggemma_2_fixture_roles() {
    let queries = parity::embeddinggemma_2_rows(EmbeddingRole::Query);
    let passages = parity::embeddinggemma_2_rows(EmbeddingRole::Passage);
    for query in &queries {
        let passage = passages
            .iter()
            .find(|row| row.input == query.input)
            .expect("matching passage");
        assert_ne!(
            query.input_ids, passage.input_ids,
            "identical role ids for {:?}",
            query.input
        );
    }
}

#[tokio::test]
#[ignore = "requires the local EmbeddingGemma 2 snapshot"]
async fn embeddinggemma_2_query_parity_vs_hf() {
    check_embeddinggemma_2("embeddinggemma_2_query_parity_vs_hf", EmbeddingRole::Query).await;
}

#[tokio::test]
#[ignore = "requires the local EmbeddingGemma 2 snapshot"]
async fn embeddinggemma_2_passage_parity_vs_hf() {
    check_embeddinggemma_2(
        "embeddinggemma_2_passage_parity_vs_hf",
        EmbeddingRole::Passage,
    )
    .await;
}

async fn check_embeddinggemma_2(test_name: &str, role: EmbeddingRole) {
    let goldens = parity::embeddinggemma_2_rows(role);
    compare_vectors(
        test_name,
        EmbeddingModel::EmbeddingGemma2,
        test_name,
        role,
        &goldens,
    )
    .await;
}

async fn compare_vectors(
    test_name: &str,
    model: EmbeddingModel,
    label: &str,
    role: EmbeddingRole,
    goldens: &[parity::Golden],
) {
    let Some(dir) = parity::model_dir(test_name, model) else {
        return;
    };
    let qwen = model == EmbeddingModel::Qwen3Embedding0_6B;
    let service = if qwen || model == EmbeddingModel::EmbeddingGemma2 {
        NativeEmbeddingService::with_model_directory(model, dir)
            .without_saved_embeddings()
            .expect("saved embeddings are disabled before the first load")
    } else {
        NativeEmbeddingService::with_model(model)
    };
    let (floor, ceiling) = if qwen {
        (COS_SIM_MIN_QWEN, MAX_ABS_DIFF_QWEN)
    } else {
        (COS_SIM_MIN_F32, MAX_ABS_DIFF_F32)
    };
    let mut failures = 0;
    let mut min_cos = 1.0_f64;
    let mut max_diff = 0.0_f64;

    for golden in goldens {
        if model != EmbeddingModel::EmbeddingGemma2 {
            let prefix = if role == EmbeddingRole::Passage {
                "passage: "
            } else {
                ""
            };
            assert_eq!(
                golden.prompt_prefix, prefix,
                "[{label}] prompt prefix for {:?}",
                golden.input
            );
        }
        let texts = std::slice::from_ref(&golden.input);
        let mut vectors = match role {
            EmbeddingRole::Query => service.embed_query(texts, model).await,
            EmbeddingRole::Passage => service.embed_passage(texts, model).await,
            EmbeddingRole::Generic => service.embed(texts, model).await,
            _ => panic!("unexpected parity role"),
        }
        .unwrap_or_else(|e| panic!("[{label}] embed failed for {:?}: {e}", golden.input));
        assert_eq!(vectors.len(), 1, "[{label}] vector count");
        let lattice_vec = vectors.pop().expect("one embedding");

        assert_eq!(
            lattice_vec.len(),
            golden.embedding_dim,
            "[{label}] dimension mismatch for {:?}",
            golden.input
        );

        let cos = cosine_sim(&lattice_vec, &golden.embedding);
        let diff = max_abs_diff(&lattice_vec, &golden.embedding);
        if !observe_parity(&mut min_cos, &mut max_diff, cos, diff, floor, ceiling) {
            failures += 1;
            eprintln!(
                "PARITY FAIL [{label}] input={:?}\n  cosine={:.6}  (need ≥ {floor})\n  max_abs_diff={diff:.2e}  (need ≤ {ceiling})\n  pooling={}, prompt_prefix={}",
                golden.input, cos, golden.pooling, golden.prompt_prefix,
            );
        } else {
            println!(
                "  [{label}] '{:.40}' cosine={:.6} max_diff={:.2e}",
                golden.input, cos, diff
            );
        }
    }

    println!(
        "[{label}] aggregate: min_cosine={min_cos:.6} max_abs_diff={max_diff:.2e} failures={failures}/{}",
        goldens.len()
    );

    assert_eq!(
        failures,
        0,
        "[{label}] {failures}/{} parity checks failed — see stderr",
        goldens.len()
    );
}
