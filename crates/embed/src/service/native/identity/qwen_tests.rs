use super::*;
use crate::model::ModelConfig;
use crate::service::EmbeddingService;
use std::path::Path;

#[path = "qwen_fixture.rs"]
mod fixture;
use fixture::{checkpoint, write_shard};

fn service(dir: &Path, mode: IdentityMode) -> NativeEmbeddingService {
    let config = ModelConfig::try_new(EmbeddingModel::Qwen3Embedding0_6B, Some(32)).unwrap();
    let mut service = NativeEmbeddingService::with_model_config(config)
        .unwrap()
        .with_identity_mode(mode)
        .unwrap();
    service.model_directory = Some(dir.to_path_buf());
    service
}

async fn result(service: &NativeEmbeddingService) -> IdentifiedEmbeddings {
    service
        .embed_identified(
            &["a".into()],
            EmbeddingModel::Qwen3Embedding0_6B,
            EmbeddingRole::Generic,
        )
        .await
        .unwrap()
}

#[cfg(feature = "serving-support")]
#[tokio::test]
async fn directory_qwen_keeps_the_native_vectors_eos_window_and_identity() {
    #[cfg(target_os = "macos")]
    let _guard = lattice_metal_runtime::measurement::gpu_test_lock();
    let root = tempfile::tempdir().unwrap();
    checkpoint(root.path(), false);
    let expected = result(
        &service(root.path(), IdentityMode::Full)
            .without_saved_embeddings()
            .unwrap(),
    )
    .await;
    for identified in [false, true] {
        let model = NativeEmbeddingService::load_directory(
            EmbeddingModel::Qwen3Embedding0_6B,
            root.path(),
            identified,
        )
        .unwrap();
        assert_eq!(model.max_context(), 8);
        assert_eq!(model.dimensions(), 32);
        let mut counts = Vec::new();
        model.count_batch(&["a".into(), "a ".repeat(9)], |c| counts.push(c));
        assert_eq!(counts[0].embedded, 3);
        assert!(counts[1].before_truncation > model.max_context());
        let got = model.encode_identified(&["a"]).unwrap();
        assert_eq!(got.embeddings, expected.embeddings);
        assert!(got.backends[0].is_some());
        assert_eq!(got.identity.known_match(&expected.identity), identified);
        if !identified {
            assert!(matches!(got.identity, EmbeddingSpaceIdentity::Unavailable));
        }
    }
}

/// The second call of each service finds the vector in the model's cache.
#[tokio::test]
async fn a_qwen_vector_with_a_nan_is_an_error_also_from_the_cache() {
    #[cfg(target_os = "macos")]
    let _guard = lattice_metal_runtime::measurement::gpu_test_lock();
    let model = EmbeddingModel::Qwen3Embedding0_6B;
    let dir = tempfile::tempdir().unwrap();
    checkpoint(dir.path(), false);
    let set = |file: &str, index: usize, value: f32| {
        let path = dir.path().join(file);
        let mut bytes = std::fs::read(&path).unwrap();
        let header = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        bytes[8 + header + 4 * index..][..4].copy_from_slice(&value.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();
    };
    // Token 3 ends every text and decides its vector. Its first value is the largest, and the
    // norm weight of that column (after the table of 6 x 32 values) makes it infinite.
    set("a.safetensors", 3 * 32, 100.0);
    set("b.safetensors", 6 * 32, f32::MAX);

    let text = ["a".to_owned()];
    for mode in [IdentityMode::Full, IdentityMode::Header] {
        let service = service(dir.path(), mode)
            .without_saved_embeddings()
            .unwrap();
        for _ in 0..2 {
            let role = EmbeddingRole::Generic;
            for error in [
                service.embed(&text, model).await.unwrap_err(),
                service
                    .embed_with_report(&text, model, role)
                    .await
                    .unwrap_err(),
                service
                    .embed_identified(&text, model, role)
                    .await
                    .unwrap_err(),
            ] {
                assert!(
                    error.to_string().contains("the vector of text 0 "),
                    "{error}"
                );
            }
        }
        assert_eq!(service.cache_size(), 1, "{mode:?}");
    }
}

#[tokio::test]
async fn ordered_l2_separates_qwen_identities_and_saved_embeddings() {
    #[cfg(target_os = "macos")]
    let _guard = lattice_metal_runtime::measurement::gpu_test_lock();
    let dir = tempfile::tempdir().unwrap();
    checkpoint(dir.path(), false);
    let fresh = || {
        service(dir.path(), IdentityMode::Full)
            .without_saved_embeddings()
            .unwrap()
    };
    let ordinary = result(&fresh()).await;
    let ordered = fresh().load_with_ordered_l2().await.unwrap();
    let changed = result(&ordered).await;
    assert!(matches!(
        ordinary.identity,
        EmbeddingSpaceIdentity::Known(_)
    ));
    assert!(matches!(changed.identity, EmbeddingSpaceIdentity::Known(_)));
    assert!(!ordinary.identity.known_match(&changed.identity));
    let path = |identity| {
        super::super::qwen::saved_embeddings_path(
            EmbeddingModel::Qwen3Embedding0_6B,
            32,
            &Ok(identity),
        )
        .unwrap()
    };
    assert_ne!(path(ordinary.identity), path(changed.identity));
}

#[tokio::test]
async fn qwen_index_mapping_and_copy_bind_identified_vectors() {
    #[cfg(target_os = "macos")]
    let _guard = lattice_metal_runtime::measurement::gpu_test_lock();
    let original = tempfile::tempdir().unwrap();
    let copy = tempfile::tempdir().unwrap();
    let swapped = tempfile::tempdir().unwrap();
    checkpoint(original.path(), false);
    checkpoint(copy.path(), false);
    checkpoint(swapped.path(), true);
    for name in ["a.safetensors", "b.safetensors"] {
        assert_eq!(
            std::fs::read(original.path().join(name)).unwrap(),
            std::fs::read(swapped.path().join(name)).unwrap()
        );
    }
    let first = result(&service(original.path(), IdentityMode::Full)).await;
    let same = result(&service(copy.path(), IdentityMode::Full)).await;
    let changed = result(&service(swapped.path(), IdentityMode::Full)).await;
    assert!(matches!(&first.identity, EmbeddingSpaceIdentity::Known(_)));
    assert!(first.identity.known_match(&same.identity));
    assert_eq!(first.embeddings, same.embeddings);
    assert!(!first.identity.known_match(&changed.identity));
    assert_eq!(first.embeddings[0].len(), 32);
    assert!(first.embeddings[0].iter().all(|value| value.is_finite()));
    assert_eq!(first.backends.len(), 1);
    assert!(first.backends[0].is_some());
    let header = result(&service(original.path(), IdentityMode::Header)).await;
    assert!(matches!(
        header.identity,
        EmbeddingSpaceIdentity::Unavailable
    ));
}

#[tokio::test]
async fn qwen_missing_shard_never_returns_identified_vector() {
    #[cfg(target_os = "macos")]
    let _guard = lattice_metal_runtime::measurement::gpu_test_lock();
    let dir = tempfile::tempdir().unwrap();
    checkpoint(dir.path(), false);
    std::fs::remove_file(dir.path().join("a.safetensors")).unwrap();
    let outcome = service(dir.path(), IdentityMode::Full)
        .embed_identified(
            &["a".into()],
            EmbeddingModel::Qwen3Embedding0_6B,
            EmbeddingRole::Generic,
        )
        .await;
    assert!(outcome.is_err());
}

#[tokio::test]
async fn qwen_single_file_takes_precedence_and_full_digest_detects_weight_changes() {
    #[cfg(target_os = "macos")]
    let _guard = lattice_metal_runtime::measurement::gpu_test_lock();
    let a = tempfile::tempdir().unwrap();
    let b = tempfile::tempdir().unwrap();
    let c = tempfile::tempdir().unwrap();
    for dir in [&a, &b, &c] {
        checkpoint(dir.path(), false);
    }
    write_shard(&a.path().join("model.safetensors"), 1.0);
    write_shard(&b.path().join("model.safetensors"), 1.0);
    write_shard(&c.path().join("model.safetensors"), 2.0);
    write_shard(&b.path().join("b.safetensors"), 7.0);
    let first = result(&service(a.path(), IdentityMode::Full)).await;
    let unused_changed = result(&service(b.path(), IdentityMode::Full)).await;
    let weights_changed = result(&service(c.path(), IdentityMode::Full)).await;
    assert!(first.identity.known_match(&unused_changed.identity));
    assert!(!first.identity.known_match(&weights_changed.identity));
}

#[tokio::test]
async fn qwen_header_identified_uses_cache_while_full_remains_uncached() {
    #[cfg(target_os = "macos")]
    let _guard = lattice_metal_runtime::measurement::gpu_test_lock();
    let dir = tempfile::tempdir().unwrap();
    checkpoint(dir.path(), false);
    for mode in [IdentityMode::Header, IdentityMode::Full] {
        let service = service(dir.path(), mode);
        let LoadedModel::Qwen { model, .. } = service.ensure_model().await.unwrap() else {
            panic!("fixture must load Qwen");
        };
        model.cache_clear();
        let first = result(&service).await;
        let expected_size = usize::from(mode == IdentityMode::Header);
        assert_eq!(model.cache_size(), expected_size);
        let second = result(&service).await;
        assert_eq!(model.cache_size(), expected_size);
        assert_eq!(first.embeddings, second.embeddings);
        if mode == IdentityMode::Header {
            assert!(matches!(
                first.identity,
                EmbeddingSpaceIdentity::Unavailable
            ));
            assert_eq!(first.backends, vec![None]);
        } else {
            assert!(matches!(first.identity, EmbeddingSpaceIdentity::Known(_)));
            assert!(first.backends[0].is_some());
        }
    }
}

#[test]
fn qwen_service_save_and_reload_share_the_loaded_config_path() {
    #[cfg(target_os = "macos")]
    let _gpu_guard = lattice_metal_runtime::measurement::gpu_test_lock();

    struct CacheDirectoryGuard(Option<std::path::PathBuf>);
    impl Drop for CacheDirectoryGuard {
        fn drop(&mut self) {
            super::super::qwen::TEST_CACHE_DIRECTORY
                .with(|directory| *directory.borrow_mut() = self.0.take());
        }
    }

    let checkpoint_dir = tempfile::tempdir().unwrap();
    let cache_dir = tempfile::tempdir().unwrap();
    checkpoint(checkpoint_dir.path(), false);
    std::fs::write(
        checkpoint_dir.path().join("inference_config.json"),
        br#"{"eos_token_id":3,"tokenizer_rev":"fixture-tokenizer"}"#,
    )
    .unwrap();
    let previous = super::super::qwen::TEST_CACHE_DIRECTORY
        .with(|directory| directory.replace(Some(cache_dir.path().to_path_buf())));
    let cache_guard = CacheDirectoryGuard(previous);
    assert!(cache_guard.0.is_none());

    let service = service(checkpoint_dir.path(), IdentityMode::Full);
    let config = service.model_config;
    let loaded = super::super::qwen::load(
        config,
        IdentityMode::Full,
        Some(checkpoint_dir.path()),
        true,
    )
    .unwrap();
    let LoadedModel::Qwen { model, .. } = &loaded else {
        panic!("fixture must load Qwen");
    };
    assert_eq!(model.cache_size(), 0);
    let expected = model.encode("a").unwrap();
    assert_eq!(model.cache_size(), 1);
    let original_model = std::sync::Arc::clone(model);
    assert!(service.model.set(Ok(loaded)).is_ok());
    assert_eq!(service.save_cache().unwrap(), 1);

    let files: Vec<_> = std::fs::read_dir(cache_dir.path()).unwrap().collect();
    assert_eq!(files.len(), 1);
    assert!(
        files[0]
            .as_ref()
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with("embed_qwen3-embedding-0.6b_32d_")
    );
    let restored = super::super::qwen::load(
        config,
        IdentityMode::Full,
        Some(checkpoint_dir.path()),
        true,
    )
    .unwrap();
    let LoadedModel::Qwen { model, .. } = restored else {
        panic!("fixture must load Qwen");
    };
    assert!(!std::sync::Arc::ptr_eq(&original_model, &model));
    assert_eq!(
        model.cache_size(),
        1,
        "reload must discover the cache saved by the service"
    );
    assert_eq!(model.encode("a").unwrap(), expected);
}
