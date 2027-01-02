use super::*;
use crate::model::ModelConfig;
use lattice_arch::embedding_space::{PolicyEntry, PolicyValue};
use std::io::{Read, Seek, Write};
use std::path::Path;

use lattice_model_embeddinggemma2::test_support as fixture;

/// Every load holds the text layers in their published size, so one test loads at a time.
static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// The turn of a test that embeds: a build with the GPU path computes there.
async fn turn() -> impl Sized {
    let turn = ONE_AT_A_TIME.lock().await;
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    let turn = (turn, lattice_metal_runtime::measurement::gpu_test_lock());
    turn
}

fn service(dir: &Path, width: Option<usize>, mode: IdentityMode) -> NativeEmbeddingService {
    let config = ModelConfig::try_new(EmbeddingModel::EmbeddingGemma2, width).unwrap();
    let mut service = NativeEmbeddingService::with_model_config(config)
        .unwrap()
        .with_identity_mode(mode)
        .unwrap();
    service.model_directory = Some(dir.to_path_buf());
    service
}

async fn embed(service: &NativeEmbeddingService, role: EmbeddingRole) -> IdentifiedEmbeddings {
    service
        .embed_identified(
            &["a b c".to_string()],
            EmbeddingModel::EmbeddingGemma2,
            role,
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn ordered_l2_changes_the_loaded_gemma_identity_at_the_same_width() {
    let _turn = turn().await;
    let dir = tempfile::tempdir().unwrap();
    fixture::write_checkpoint(dir.path()).unwrap();
    let fresh = || service(dir.path(), Some(32), IdentityMode::Full);
    let ordinary = embed(&fresh(), EmbeddingRole::Generic).await;
    let ordered = fresh().load_with_ordered_l2().await.unwrap();
    let changed = embed(&ordered, EmbeddingRole::Generic).await;
    assert!(matches!(
        ordinary.identity,
        EmbeddingSpaceIdentity::Known(_)
    ));
    assert!(matches!(changed.identity, EmbeddingSpaceIdentity::Known(_)));
    assert!(!ordinary.identity.known_match(&changed.identity));
    assert_eq!(changed.embeddings[0].len(), 32);
    let LoadedModel::EmbeddingGemma2 { embedder, .. } = ordered.ensure_model().await.unwrap()
    else {
        panic!("Gemma load arm required")
    };
    assert_eq!(
        embedder.model().normalization().policy_name(true),
        "l2-ordered-f64-v1-after-prefix-dimension"
    );
}

#[tokio::test]
async fn gemma_identified_vectors_bind_full_load_and_effective_width() {
    let _turn = turn().await;
    let dir = tempfile::tempdir().unwrap();
    fixture::write_checkpoint(dir.path()).unwrap();
    let model = service(dir.path(), None, IdentityMode::Full);
    let (generic, concurrent) = tokio::join!(
        embed(&model, EmbeddingRole::Generic),
        embed(&model, EmbeddingRole::Generic),
    );
    assert!(generic.identity.known_match(&concurrent.identity));
    assert_eq!(generic.embeddings, concurrent.embeddings);
    let query = embed(&model, EmbeddingRole::Query).await;
    let passage = embed(&model, EmbeddingRole::Passage).await;
    assert!(
        matches!(&generic.identity, EmbeddingSpaceIdentity::Known(id) if id.mode() == IdentityMode::Full)
    );
    assert!(generic.identity.known_match(&query.identity));
    assert!(generic.identity.known_match(&passage.identity));
    assert_eq!(generic.embeddings.len(), 1);
    assert_eq!(generic.embeddings[0].len(), 768);
    assert!(generic.embeddings[0].iter().all(|v| v.is_finite()));
    let explicit = embed(
        &service(dir.path(), Some(768), IdentityMode::Full),
        EmbeddingRole::Generic,
    )
    .await;
    assert!(generic.identity.known_match(&explicit.identity));
    assert_eq!(generic.embeddings, explicit.embeddings);
    let shorter = embed(
        &service(dir.path(), Some(32), IdentityMode::Full),
        EmbeddingRole::Generic,
    )
    .await;
    assert_eq!(shorter.embeddings[0].len(), 32);
    assert!(!generic.identity.known_match(&shorter.identity));
    let header = embed(
        &service(dir.path(), None, IdentityMode::Header),
        EmbeddingRole::Generic,
    )
    .await;
    assert!(matches!(
        header.identity,
        EmbeddingSpaceIdentity::Unavailable
    ));
    assert_eq!(header.embeddings, generic.embeddings);
}

#[tokio::test]
async fn gemma_full_identity_changes_for_each_consumed_input() {
    let _turn = turn().await;
    let baseline_dir = tempfile::tempdir().unwrap();
    fixture::write_checkpoint(baseline_dir.path()).unwrap();
    let baseline_service = service(baseline_dir.path(), None, IdentityMode::Full);
    let baseline = embed(&baseline_service, EmbeddingRole::Generic).await;
    for kind in ["config", "tokenizer", "weights"] {
        let dir = tempfile::tempdir().unwrap();
        fixture::write_checkpoint(dir.path()).unwrap();
        match kind {
            "config" | "tokenizer" => {
                let name = if kind == "config" {
                    "config.json"
                } else {
                    "tokenizer.json"
                };
                let path = dir.path().join(name);
                let mut bytes = std::fs::read(&path).unwrap();
                bytes.push(b' ');
                std::fs::write(path, bytes).unwrap();
            }
            "weights" => {
                let mut file = std::fs::File::options()
                    .read(true)
                    .write(true)
                    .open(dir.path().join("model.safetensors"))
                    .unwrap();
                let mut header_len = [0; 8];
                file.read_exact(&mut header_len).unwrap();
                file.seek_relative(u64::from_le_bytes(header_len) as i64)
                    .unwrap();
                let mut byte = [0];
                file.read_exact(&mut byte).unwrap();
                file.seek_relative(-1).unwrap();
                file.write_all(&[byte[0] ^ 1]).unwrap();
            }
            _ => unreachable!(),
        }
        let changed = embed(
            &service(dir.path(), None, IdentityMode::Full),
            EmbeddingRole::Generic,
        )
        .await;
        assert_eq!(changed.embeddings[0].len(), 768, "{kind}");
        assert!(!baseline.identity.known_match(&changed.identity), "{kind}");
    }
    let again = embed(&baseline_service, EmbeddingRole::Generic).await;
    assert!(baseline.identity.known_match(&again.identity));
    assert_eq!(baseline.embeddings, again.embeddings);
}

#[tokio::test]
async fn gemma_failed_load_returns_no_identified_batch() {
    let _turn = turn().await;
    let dir = tempfile::tempdir().unwrap();
    fixture::write_checkpoint(dir.path()).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), b"invalid").unwrap();
    let model = service(dir.path(), None, IdentityMode::Full);
    let result = model
        .embed_identified(
            &["a b c".to_string()],
            EmbeddingModel::EmbeddingGemma2,
            EmbeddingRole::Generic,
        )
        .await;
    assert!(result.is_err());
}

/// Size of `model.safetensors` and the digest over its header and its whole content.
fn weight_recipe(dir: &Path) -> (usize, [u8; 32]) {
    use sha2::{Digest, Sha256};
    let weights = std::fs::read(dir.join("model.safetensors")).unwrap();
    let header_len = u64::from_le_bytes(weights[..8].try_into().unwrap());
    let mut recipe = header_len.to_le_bytes().to_vec();
    recipe.extend_from_slice(&weights[8..8 + header_len as usize]);
    recipe.extend_from_slice(&Sha256::digest(&weights));
    (weights.len(), Sha256::digest(&recipe).into())
}

fn expected_full_digest(dir: &Path, program: &str, weights: (usize, [u8; 32])) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    fn framed(out: &mut Vec<u8>, bytes: &[u8]) {
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(bytes);
    }
    let config = std::fs::read(dir.join("config.json")).unwrap();
    let tokenizer = std::fs::read(dir.join("tokenizer.json")).unwrap();
    let mut out = b"LATTICE_EMBED_SPACE\0".to_vec();
    out.extend_from_slice(&1u16.to_le_bytes());
    out.push(1);
    framed(&mut out, b"embeddinggemma2-native-text-v2");
    framed(&mut out, b"embeddinggemma2-native-text-v2");
    out.extend_from_slice(&3u32.to_le_bytes());
    for (tag, name, size, digest) in [
        (
            0u8,
            "config.json",
            config.len(),
            Sha256::digest(&config).into(),
        ),
        (
            1u8,
            "tokenizer.json",
            tokenizer.len(),
            Sha256::digest(&tokenizer).into(),
        ),
        (2u8, "model.safetensors", weights.0, weights.1),
    ] as [(u8, &str, usize, [u8; 32]); 3]
    {
        out.push(tag);
        framed(&mut out, name.as_bytes());
        out.extend_from_slice(&(size as u64).to_le_bytes());
        out.extend_from_slice(&digest);
    }
    let mut entries: Vec<(&str, Vec<u8>)> = Vec::new();
    for (key, value) in [
        ("output.dimension", 768u64),
        ("input.max_tokens", 8192),
        ("input.bos_token_id", 2),
        ("input.eos_token_id", 1),
    ] {
        let mut encoded = vec![1];
        encoded.extend_from_slice(&value.to_le_bytes());
        entries.push((key, encoded));
    }
    for (key, value) in [
        ("pooling", "mean-all-tokens"),
        ("normalization", "l2-after-prefix-dimension"),
        ("input.truncation_side", "right-preserve-bos-eos"),
        ("input.program", program),
        ("role.generic", ""),
        ("role.query", "task: search result | query: "),
        ("role.passage", "title: none | text: "),
        (
            "role.compatibility",
            "paired-query-passage;generic-unprefixed;text-only",
        ),
        ("precision", "f32"),
        ("adapter", "none"),
        ("vision", "unsupported"),
    ] {
        let mut encoded = vec![3];
        framed(&mut encoded, value.as_bytes());
        entries.push((key, encoded));
    }
    entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (key, value) in entries {
        framed(&mut out, key.as_bytes());
        out.extend_from_slice(&value);
    }
    Sha256::digest(out).into()
}

#[tokio::test]
async fn gemma_identified_digest_matches_independent_load_recipe() {
    let _turn = turn().await;
    let dir = tempfile::tempdir().unwrap();
    fixture::write_checkpoint(dir.path()).unwrap();
    let weights = weight_recipe(dir.path());
    let expected = expected_full_digest(dir.path(), "gemma-bpe-text-bos-eos-v2", weights);
    let previous = expected_full_digest(dir.path(), "gemma-bpe-text-bos-eos-v1", weights);
    assert_ne!(expected, previous);
    let result = embed(
        &service(dir.path(), None, IdentityMode::Full),
        EmbeddingRole::Generic,
    )
    .await;
    let EmbeddingSpaceIdentity::Known(id) = result.identity else {
        panic!("expected Full identity");
    };
    assert_eq!(id.mode(), IdentityMode::Full);
    assert_eq!(id.digest(), expected);
}

#[test]
fn gemma_descriptor_rejects_backend_key_in_witness() {
    let _turn = ONE_AT_A_TIME.blocking_lock();
    let dir = tempfile::tempdir().unwrap();
    fixture::write_checkpoint(dir.path()).unwrap();
    let model = lattice_model_embeddinggemma2::model::EmbeddingGemma2Model::from_model_dir_with_full_report(dir.path(), &mut |_| {}).unwrap();
    let recipe = super::gemma::gemma_descriptor(&model, None, IdentityMode::Full)
        .unwrap()
        .expect("reported Gemma descriptor");
    assert!(recipe.canonical_bytes().is_ok());
    assert!(backend_free(&recipe));
    for key in ["backend", "backend.control"] {
        let mut mutant = recipe.clone();
        mutant.policy.push(PolicyEntry {
            key: key.into(),
            value: PolicyValue::String("control".into()),
        });
        assert!(!backend_free(&mutant), "control must reject {key}");
    }
}

/// The backend a Gemma batch runs on in this build: Metal when the build has it, else the CPU.
const GEMMA_BACKEND: EmbeddingBackend = if cfg!(all(
    any(target_os = "macos", target_os = "ios"),
    feature = "metal-gpu"
)) {
    EmbeddingBackend::Metal
} else {
    EmbeddingBackend::Cpu
};

#[tokio::test]
async fn gemma_identified_batch_reports_its_backend_per_vector() {
    use crate::service::EmbeddingService;
    let _turn = turn().await;
    let dir = tempfile::tempdir().unwrap();
    fixture::write_checkpoint(dir.path()).unwrap();
    let model = service(dir.path(), None, IdentityMode::Full);
    let texts = ["a b c".into(), "a b".into()];
    let family = EmbeddingModel::EmbeddingGemma2;
    let role = EmbeddingRole::Generic;
    let call = || model.embed_identified(&texts, family, role);
    let output = call().await.unwrap();
    assert!(matches!(output.identity, EmbeddingSpaceIdentity::Known(_)));
    assert_eq!(output.embeddings.len(), 2);
    assert!(
        output
            .embeddings
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
    assert_eq!(output.backends, vec![Some(GEMMA_BACKEND); 2]);
    let report = model.embed_with_report(&texts, family, role).await.unwrap();
    assert_eq!(report.backend, Some(GEMMA_BACKEND));
    assert_eq!(report.embeddings, output.embeddings);
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal-gpu"))]
    {
        use super::super::block_on;

        let LoadedModel::EmbeddingGemma2 { embedder, .. } = model.ensure_model().await.unwrap()
        else {
            panic!("Gemma load arm required")
        };
        let (busy, report) = std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            let work = || {
                let identified = block_on(call()).unwrap();
                let report = block_on(model.embed_with_report(&texts, family, role)).unwrap();
                (identified, report)
            };
            embedder
                .with_metal_held(|| {
                    scope.spawn(move || {
                        let _ = tx.send(work());
                    });
                    rx.recv_timeout(std::time::Duration::from_secs(30))
                })
                .unwrap()
                .unwrap()
        });
        assert_eq!(busy.backends, vec![Some(EmbeddingBackend::Cpu); 2]);
        assert!(output.identity.known_match(&busy.identity));
        assert_eq!(report.token_counts.len(), 2);
        assert_eq!(report.backend, Some(EmbeddingBackend::Cpu));
        for rows in [&busy.embeddings, &report.embeddings] {
            assert_eq!(rows.len(), output.embeddings.len());
            for (row, expected) in rows.iter().zip(&output.embeddings) {
                assert!(
                    row.iter()
                        .map(|v| v.to_bits())
                        .eq(expected.iter().map(|v| v.to_bits()))
                );
            }
        }
        assert_eq!(call().await.unwrap().backends, output.backends);
    }
    let header = service(dir.path(), None, IdentityMode::Header);
    let unavailable = embed(&header, EmbeddingRole::Generic).await;
    assert!(matches!(
        unavailable.identity,
        EmbeddingSpaceIdentity::Unavailable
    ));
    assert_eq!(unavailable.backends, vec![None]);
}
