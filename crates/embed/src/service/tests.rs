//! Tests for embedding services.

use super::*;
use crate::model::EmbeddingModel;

#[test]
fn test_max_batch_size_constant() {
    assert_eq!(DEFAULT_MAX_BATCH_SIZE, 1000);
}

/// No token of EmbeddingGemma 2 is longer than 93 bytes, so its 8,192 tokens hold
/// at most 761,856 bytes. A lower limit refuses texts that the model reads whole.
#[test]
fn the_text_limit_admits_every_text_the_longest_model_reads_whole() {
    assert!(MAX_TEXT_BYTES >= EmbeddingModel::EmbeddingGemma2.max_input_tokens() * 93);
}

#[test]
#[allow(deprecated)]
fn test_max_text_chars_deprecated_alias_matches() {
    assert_eq!(MAX_TEXT_CHARS, MAX_TEXT_BYTES);
}

#[tokio::test]
async fn identity_default_preserves_role_overrides_and_errors_on_trait_objects() {
    struct Override(std::sync::atomic::AtomicUsize, EmbeddingModel);
    use std::sync::atomic::Ordering::Relaxed;
    #[async_trait]
    impl EmbeddingService for Override {
        async fn embed(&self, _: &[String], _: EmbeddingModel) -> Result<Vec<Vec<f32>>> {
            panic!("role override was bypassed")
        }
        async fn embed_with_role(
            &self,
            texts: &[String],
            model: EmbeddingModel,
            role: EmbeddingRole,
        ) -> Result<Vec<Vec<f32>>> {
            self.0.fetch_add(1, Relaxed);
            assert_eq!(role, EmbeddingRole::Query);
            assert_eq!(model, self.1);
            validate_texts(texts)?;
            assert_eq!(texts, ["raw"]);
            Ok(vec![vec![3.]])
        }
        fn supports_model(&self, _: EmbeddingModel) -> bool {
            true
        }
        fn name(&self) -> &'static str {
            "role override"
        }
    }
    for &model in EmbeddingModel::ALL {
        let probe = Override(Default::default(), model);
        let service: &dyn EmbeddingService = &probe;
        let query = EmbeddingRole::Query;
        let batch = service
            .embed_with_identity(&["raw".into()], model, query)
            .await
            .unwrap();
        assert_eq!(batch.embeddings, [vec![3.]]);
        assert!(matches!(batch.identity, BatchIdentity::Unavailable));
        assert!(!batch.identity.known_match(&batch.identity));
        assert!(matches!(
            service.embed_with_identity(&[], model, query).await,
            Err(EmbedError::InvalidInput(_))
        ));
        assert_eq!(probe.0.load(Relaxed), 2);
    }
}

#[tokio::test]
async fn embed_one_requires_exactly_one_row() {
    const TEXT: &str = "  café  ";
    const MODEL: EmbeddingModel = EmbeddingModel::MultilingualE5Small;
    type Rows = Result<Vec<Vec<f32>>>;
    struct Reply(std::sync::Mutex<Option<Rows>>);

    #[async_trait]
    impl EmbeddingService for Reply {
        async fn embed(&self, texts: &[String], model: EmbeddingModel) -> Rows {
            assert_eq!(texts, [TEXT]);
            assert_eq!(model, MODEL);
            self.0.lock().unwrap().take().unwrap()
        }
        fn supports_model(&self, _: EmbeddingModel) -> bool {
            true
        }
        fn name(&self) -> &'static str {
            "reply"
        }
    }

    async fn one(rows: Rows) -> Result<Vec<f32>> {
        let reply = Reply(std::sync::Mutex::new(Some(rows)));
        let service: &dyn EmbeddingService = &reply;
        let result = service.embed_one(TEXT, MODEL).await;
        assert!(reply.0.into_inner().unwrap().is_none());
        result
    }

    assert_eq!(one(Ok(vec![vec![3., -1.]])).await.unwrap(), [3., -1.]);
    assert!(one(Ok(vec![vec![]])).await.unwrap().is_empty());
    let missing = one(Ok(vec![])).await;
    assert!(matches!(missing, Err(EmbedError::Internal(s)) if s == "no embedding generated"));
    let error = one(Err(EmbedError::InvalidInput("inner".into()))).await;
    assert!(matches!(error, Err(EmbedError::InvalidInput(s)) if s == "inner"));
    let got = one(Ok(vec![vec![1.], vec![9.]])).await;
    assert!(
        matches!(got, Err(EmbedError::Internal(_))),
        "two rows returned {got:?}"
    );
}

/// An implementor that overrides only the required methods.
struct PlainService;

#[async_trait]
impl EmbeddingService for PlainService {
    async fn embed(&self, texts: &[String], _model: EmbeddingModel) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|_| vec![0.0]).collect())
    }

    fn supports_model(&self, _model: EmbeddingModel) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "plain-probe"
    }
}

#[tokio::test]
async fn test_default_token_methods_return_unsupported_naming_service_and_operation() {
    let service = PlainService;
    let texts = vec!["hello".to_string()];
    let model = EmbeddingModel::BgeSmallEnV15;

    let err = service
        .count_tokens(&texts, model, EmbeddingRole::Generic)
        .await
        .expect_err("a service without an override must not invent counts");
    assert!(matches!(err, EmbedError::Unsupported(_)), "got: {err}");
    assert_eq!(
        err.to_string(),
        "operation not supported: plain-probe does not implement count_tokens"
    );

    let err = service
        .embed_with_report(&texts, model, EmbeddingRole::Query)
        .await
        .expect_err("a service without an override must not invent a report");
    assert!(matches!(err, EmbedError::Unsupported(_)), "got: {err}");
    assert_eq!(
        err.to_string(),
        "operation not supported: plain-probe does not implement embed_with_report"
    );

    // The existing methods are untouched by the new defaults.
    assert_eq!(
        service
            .embed_with_role(&texts, model, EmbeddingRole::Query)
            .await
            .expect("embed_with_role still works"),
        vec![vec![0.0]]
    );
}

#[test]
fn test_token_count_truncated_is_strict_at_the_boundary() {
    assert!(!TokenCount::new(511, 511).truncated());
    assert!(!TokenCount::new(512, 512).truncated());
    assert!(TokenCount::new(513, 512).truncated());
    assert!(TokenCount::new(8193, 8192).truncated());
}

#[test]
fn test_token_count_and_report_expose_their_fields() {
    let count = TokenCount::new(7, 5);
    assert_eq!((count.before_truncation, count.embedded), (7, 5));
    let report = EmbeddingsWithReport::new(vec![vec![1.0, 2.0]], vec![count]);
    assert_eq!(report.embeddings, vec![vec![1.0, 2.0]]);
    assert_eq!(report.token_counts, vec![count]);
    assert_eq!(report.backend, None);
}

#[cfg(feature = "native")]
mod native_tests {
    use super::*;
    use crate::{EmbeddingModel, ModelConfig};

    #[test]
    fn test_native_service_supports_only_loaded_model() {
        let service = NativeEmbeddingService::default();
        let default = EmbeddingModel::BgeSmallEnV15;
        for &model in EmbeddingModel::ALL {
            assert_eq!(service.supports_model(model), model == default, "{model:?}");
        }
    }

    #[test]
    fn test_native_service_with_model_supports_only_that_model() {
        for &configured in EmbeddingModel::ALL {
            let service = std::sync::Arc::new(NativeEmbeddingService::with_model(configured));
            let cached = CachedEmbeddingService::new(service.clone(), 1);
            for &model in EmbeddingModel::ALL {
                let expected = configured == model && !model.is_remote();
                let answers = [service.supports_model(model), cached.supports_model(model)];
                assert_eq!(answers, [expected; 2], "{configured:?} / {model:?}");
            }
        }
    }

    #[test]
    fn test_native_service_name() {
        let service = NativeEmbeddingService::default();
        assert_eq!(service.name(), "native-bert");
    }

    #[test]
    fn test_native_service_with_model_config_qwen_default() {
        use crate::model::ModelConfig;
        let cfg = ModelConfig::new(EmbeddingModel::Qwen3Embedding4B);
        let service = NativeEmbeddingService::with_model_config(cfg).unwrap();
        assert!(service.supports_model(EmbeddingModel::Qwen3Embedding4B));
        assert!(!service.supports_model(EmbeddingModel::Qwen3Embedding0_6B));
    }

    #[test]
    fn test_native_service_with_model_config_invalid_dim_rejected() {
        use crate::model::ModelConfig;
        // BgeSmallEnV15 does not support MRL — output_dim must be rejected at construction.
        let cfg = ModelConfig {
            model: EmbeddingModel::BgeSmallEnV15,
            output_dim: Some(128),
        };
        assert!(NativeEmbeddingService::with_model_config(cfg).is_err());
    }

    #[test]
    fn test_native_service_model_config_returns_configured_dim() {
        let cfg = ModelConfig::try_new(EmbeddingModel::Qwen3Embedding4B, Some(1024)).unwrap();
        let service = NativeEmbeddingService::with_model_config(cfg).unwrap();
        let returned = service.model_config(EmbeddingModel::Qwen3Embedding4B);
        assert_eq!(returned.output_dim, Some(1024));
        assert_eq!(returned.dimensions(), 1024);
    }

    #[test]
    fn test_native_service_model_config_unknown_model_returns_native() {
        let service = NativeEmbeddingService::default(); // BgeSmallEnV15
        let returned = service.model_config(EmbeddingModel::BgeBaseEnV15);
        assert_eq!(returned.output_dim, None);
        assert_eq!(returned.dimensions(), 768);
    }

    fn with_dimension(case: &str, input: Option<&str>, check: impl FnOnce()) {
        const DIM: &str = "LATTICE_EMBED_DIM";
        const CHILD: &str = "LATTICE_TEST_DIM_CASE";

        let before = std::env::var_os(DIM);
        let receipt = format!("checked {case}");
        if let Some(marker) = std::env::var_os(CHILD) {
            assert_eq!(marker.to_str(), Some(case), "wrong dimension test child");
            assert_eq!(before.as_deref(), input.map(std::ffi::OsStr::new));
            check();
            println!("\n{receipt}");
            return;
        }

        // Other threads may read the environment without taking a test lock.
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        let (_, module) = module_path!().split_once("::").unwrap();
        cmd.args(["--exact", "--nocapture"])
            .arg(format!("{module}::{case}"))
            .env(CHILD, case)
            .env_remove(DIM);
        if let Some(raw) = input {
            cmd.env(DIM, raw);
        }
        let out = cmd.output().unwrap();
        assert_eq!(std::env::var_os(DIM), before);
        assert!(out.status.success(), "{out:?}");
        // A filter that matches no tests also exits successfully.
        let stdout = String::from_utf8_lossy(&out.stdout);
        let count = stdout.lines().filter(|&line| line == receipt).count();
        assert_eq!(count, 1, "child confirmation for {case}: {out:?}");
    }

    macro_rules! dimension_test {
        ($name:ident, $raw:expr, $model:ident, $expected:pat) => {
            #[test]
            fn $name() {
                with_dimension(stringify!($name), $raw, || {
                    let model = EmbeddingModel::$model;
                    let actual =
                        NativeEmbeddingService::with_model_from_env(model).map(|service| {
                            let cfg = service.model_config(model);
                            (cfg.output_dim, cfg.dimensions())
                        });
                    assert!(matches!(actual, $expected), "{actual:?}");
                });
            }
        };
    }

    dimension_test!(
        test_with_model_from_env_absent_returns_native_dim,
        None,
        Qwen3Embedding4B,
        Ok((None, 2560))
    );
    dimension_test!(
        test_with_model_from_env_dim_1024,
        Some("1024"),
        Qwen3Embedding4B,
        Ok((Some(1024), 1024))
    );
    dimension_test!(
        test_with_model_from_env_qwen_06b_dim_512,
        Some("512"),
        Qwen3Embedding0_6B,
        Ok((Some(512), 512))
    );
    dimension_test!(
        test_with_model_from_env_invalid_value_returns_error,
        Some("not_a_number"),
        Qwen3Embedding4B,
        Err(EmbedError::InvalidInput(_))
    );
    dimension_test!(
        test_with_model_from_env_dim_below_minimum_returns_error,
        Some("16"),
        Qwen3Embedding4B,
        Err(EmbedError::InvalidInput(_))
    );
    dimension_test!(
        test_with_model_from_env_dim_above_native_returns_error,
        Some("9999"),
        Qwen3Embedding4B,
        Err(EmbedError::InvalidInput(_))
    );
    dimension_test!(
        test_with_model_from_env_empty_string_treated_as_absent,
        Some(""),
        Qwen3Embedding4B,
        Ok((None, 2560))
    );

    /// embed() must return an error when the requested model differs from the loaded one.
    #[tokio::test]
    async fn test_native_service_embed_wrong_model_returns_error() {
        let service = NativeEmbeddingService::default(); // loads BgeSmallEnV15
        let texts = vec!["hello".to_string()];
        // Requesting a different local model should fail before any IO.
        let result = service.embed(&texts, EmbeddingModel::BgeBaseEnV15).await;
        assert!(result.is_err(), "expected error for wrong model");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("BgeBaseEnV15") || err.contains("requested model"),
            "error should mention the model mismatch, got: {err}"
        );
    }

    /// #1010 repro shape 1: an all-ASCII text where char count == byte count.
    /// Rejected under either a byte or a char guard, so this alone would not
    /// have caught the bug — kept alongside the multibyte case for coverage.
    #[tokio::test]
    async fn test_native_service_ascii_text_too_long_reports_bytes() {
        let length = MAX_TEXT_BYTES + 3_788;
        let text = "a".repeat(length);

        let service = NativeEmbeddingService::default();
        let texts = vec![text];
        let err = service
            .embed(&texts, EmbeddingModel::BgeSmallEnV15)
            .await
            .expect_err("text over MAX_TEXT_BYTES must be rejected");
        let msg = err.to_string();
        assert!(msg.contains(&length.to_string()), "got: {msg}");
        assert!(msg.contains("bytes"), "got: {msg}");
    }

    /// #1010 repro shape 2 (discriminating case): as many chars as the limit has
    /// bytes, and 78 bytes more than the limit. Under char count, this is exactly at
    /// the limit and would be ADMITTED;
    /// under byte count (the guard's actual behavior), it exceeds the limit
    /// and must be REJECTED. If the guard is ever switched to `chars().count()`,
    /// this test fails.
    #[tokio::test]
    async fn test_native_service_multibyte_text_too_long_uses_byte_count() {
        let text = over_in_bytes_only();

        let service = NativeEmbeddingService::default();
        let texts = vec![text];
        let err = service
            .embed(&texts, EmbeddingModel::BgeSmallEnV15)
            .await
            .expect_err("a text over the limit in bytes must be rejected");
        assert!(
            matches!(err, EmbedError::TextTooLong { length, .. } if length == MAX_TEXT_BYTES + 78),
            "reported length must be the byte count, not the char count: {err}"
        );
    }

    /// `MAX_TEXT_BYTES` chars, 78 of them two bytes long.
    fn over_in_bytes_only() -> String {
        let text = format!("{}{}", "é".repeat(78), "a".repeat(MAX_TEXT_BYTES - 78));
        assert_eq!(text.chars().count(), MAX_TEXT_BYTES);
        text
    }

    /// Same discriminating shape, through the `CachedEmbeddingService` wrapper —
    /// a sibling invocation path with its own copy of the length guard.
    #[tokio::test]
    async fn test_cached_service_multibyte_text_too_long_uses_byte_count() {
        use crate::service::CachedEmbeddingService;
        use std::sync::Arc;

        let text = over_in_bytes_only();

        let service =
            CachedEmbeddingService::with_default_cache(Arc::new(NativeEmbeddingService::default()));
        let texts = vec![text];
        let err = service
            .embed(&texts, EmbeddingModel::BgeSmallEnV15)
            .await
            .expect_err("a text over the limit in bytes must be rejected");
        assert!(
            matches!(err, EmbedError::TextTooLong { length, .. } if length == MAX_TEXT_BYTES + 78),
            "got: {err}"
        );
    }

    fn isolated_model() -> (tempfile::TempDir, NativeEmbeddingService) {
        let dir = tempfile::tempdir().unwrap();
        let service = NativeEmbeddingService::with_bge_small_directory(dir.path());
        (dir, service)
    }

    #[track_caller]
    fn reached_loader<T: std::fmt::Debug>(result: Result<T>, dir: &tempfile::TempDir) {
        let err = result.unwrap_err();
        let path = dir.path().to_string_lossy();
        assert!(
            matches!(&err, EmbedError::ModelInitialization(m) if m.contains(path.as_ref())),
            "{err}"
        );
    }

    #[tokio::test]
    async fn native_batch_limit_precedes_loading() {
        let (dir, service) = isolated_model();
        let model = EmbeddingModel::BgeSmallEnV15;
        let texts = vec!["x".to_owned(); DEFAULT_MAX_BATCH_SIZE + 1];

        reset_validate_texts_calls();
        assert!(matches!(
            service.embed(&texts, model).await,
            Err(EmbedError::InvalidInput(_))
        ));
        assert_eq!(validate_texts_calls(), 1);
        let service = service
            .without_saved_embeddings()
            .expect("batch rejection started a model load");
        reached_loader(
            service.embed(&texts[..DEFAULT_MAX_BATCH_SIZE], model).await,
            &dir,
        );
    }

    /// #1104: the published cap covers caller text, so text sitting exactly at
    /// the cap must clear validation on a role path even though the model's
    /// query instruction makes the prepared string longer than the cap.
    ///
    /// The empty fixture must fail at load time. Rejecting the prepared
    /// text would return TextTooLong before the loader saw that directory.
    #[tokio::test]
    async fn test_role_path_validates_caller_text_not_prepared_text() {
        let model = EmbeddingModel::BgeSmallEnV15;
        assert!(
            model.max_instruction_bytes() > 0,
            "test needs a model that prepends a query instruction"
        );

        let text = "a".repeat(MAX_TEXT_BYTES);
        assert_eq!(text.len(), MAX_TEXT_BYTES);

        let (dir, service) = isolated_model();
        reached_loader(service.embed_query(&[text], model).await, &dir);
    }

    /// #1104 companion: the cap is still enforced, and the error still reports
    /// the published cap rather than the wider backstop used on prepared text.
    #[tokio::test]
    async fn test_role_path_still_rejects_caller_text_over_the_cap() {
        let text = "a".repeat(MAX_TEXT_BYTES + 1);
        let service = NativeEmbeddingService::default();
        let err = service
            .embed_query(&[text], EmbeddingModel::BgeSmallEnV15)
            .await
            .expect_err("caller text over the cap must be rejected");
        assert!(
            matches!(err, crate::error::EmbedError::TextTooLong { max, .. } if max == MAX_TEXT_BYTES),
            "must report the published cap, got: {err}"
        );
    }

    /// Sibling invocation path: the cached wrapper has its own entry point and
    /// must apply the same caller-text semantics.
    #[tokio::test]
    async fn test_cached_role_path_validates_caller_text() {
        use crate::service::CachedEmbeddingService;
        use std::sync::Arc;

        let text = "a".repeat(MAX_TEXT_BYTES);
        let (dir, inner) = isolated_model();
        let service = CachedEmbeddingService::with_default_cache(Arc::new(inner));
        let model = EmbeddingModel::BgeSmallEnV15;
        reached_loader(service.embed_query(&[text], model).await, &dir);
    }

    /// The count and report paths reject a request exactly as `embed_with_role` does, before
    /// any model is loaded: same empty-batch, length and wrong-model errors.
    #[tokio::test]
    async fn test_token_report_paths_validate_like_embed_with_role() {
        let service = NativeEmbeddingService::default();
        let model = EmbeddingModel::BgeSmallEnV15;
        let empty: Vec<String> = Vec::new();
        let too_long = vec!["a".repeat(MAX_TEXT_BYTES + 1)];
        let fine = vec!["hello".to_string()];
        let cases = [
            (&empty, model),
            (&too_long, model),
            (&fine, EmbeddingModel::BgeBaseEnV15),
        ];
        for (texts, requested) in cases {
            for role in [EmbeddingRole::Generic, EmbeddingRole::Query] {
                let expected = service
                    .embed_with_role(texts, requested, role)
                    .await
                    .expect_err("the request is invalid")
                    .to_string();
                let counted = service
                    .count_tokens(texts, requested, role)
                    .await
                    .expect_err("count_tokens must reject the same request");
                let reported = service
                    .embed_with_report(texts, requested, role)
                    .await
                    .expect_err("embed_with_report must reject the same request");
                assert_eq!(counted.to_string(), expected);
                assert_eq!(reported.to_string(), expected);
            }
        }
    }

    /// The published cap covers caller text, so text exactly at the cap must clear
    /// validation on the count and report paths even though the instruction lengthens it.
    #[tokio::test]
    async fn test_token_report_paths_validate_caller_text_not_prepared_text() {
        let model = EmbeddingModel::BgeSmallEnV15;
        assert!(model.max_instruction_bytes() > 0);
        let texts = vec!["a".repeat(MAX_TEXT_BYTES)];
        let (dir, service) = isolated_model();
        let role = EmbeddingRole::Query;
        reached_loader(service.count_tokens(&texts, model, role).await, &dir);
        reached_loader(service.embed_with_report(&texts, model, role).await, &dir);
    }
}

#[test]
fn test_max_instruction_bytes_matches_the_longest_instruction() {
    for model in [
        EmbeddingModel::BgeSmallEnV15,
        EmbeddingModel::MultilingualE5Small,
        EmbeddingModel::Qwen3Embedding0_6B,
        EmbeddingModel::AllMiniLmL6V2,
    ] {
        let q = model.query_instruction().map_or(0, str::len);
        let d = model.document_instruction().map_or(0, str::len);
        assert_eq!(
            model.max_instruction_bytes(),
            q.max(d),
            "{model:?} reports the wrong instruction bound"
        );
    }

    // Symmetric models take no instruction, so prepared text is caller text and
    // the backstop collapses onto the published cap exactly.
    assert_eq!(EmbeddingModel::AllMiniLmL6V2.max_instruction_bytes(), 0);
}

// ---------------------------------------------------------------------------
// External-implementor contract for the embed_with_role default (PR #1110)
// ---------------------------------------------------------------------------
//
// The default `embed_with_role` validates caller text, then prepends the role
// instruction and delegates to `embed`. For an out-of-tree service that enforces
// the exact `MAX_TEXT_BYTES` cap inside `embed` and does not override the default,
// that means cap-sized caller text for an instruction-bearing model reaches the
// backend already lengthened and is rejected. This is a deliberate, documented
// limitation of keeping `embed` the sole abstract method (backward compatible on
// a published crate); the escape hatch is overriding `embed_with_role`. Both in-
// crate implementors take the escape hatch. These tests pin both sides of that
// contract executably so the choice cannot regress into prose only. They use no
// model weights, so they run in every feature configuration.
mod external_impl_contract {
    use crate::error::{EmbedError, Result};
    use crate::model::EmbeddingModel;
    use crate::service::{
        EmbeddingRole, EmbeddingService, MAX_TEXT_BYTES, apply_prefix, validate_texts,
    };
    use async_trait::async_trait;

    /// Shared backend: exact published cap, no weights, one-dim stub vectors.
    fn exact_cap_embed(texts: &[String]) -> Result<Vec<Vec<f32>>> {
        for t in texts {
            if t.len() > MAX_TEXT_BYTES {
                return Err(EmbedError::TextTooLong {
                    length: t.len(),
                    max: MAX_TEXT_BYTES,
                });
            }
        }
        Ok(texts.iter().map(|_| vec![0.0]).collect())
    }

    /// External service that inherits the `embed_with_role` default unchanged.
    struct ExactCapNoOverride;

    #[async_trait]
    impl EmbeddingService for ExactCapNoOverride {
        async fn embed(&self, texts: &[String], _model: EmbeddingModel) -> Result<Vec<Vec<f32>>> {
            exact_cap_embed(texts)
        }
        fn supports_model(&self, _model: EmbeddingModel) -> bool {
            true
        }
        fn name(&self) -> &'static str {
            "exact-cap-no-override"
        }
    }

    /// External service that overrides the role method: validate caller text,
    /// then reach its own backend with a bound sized for the prepared string.
    struct ExactCapWithOverride;

    #[async_trait]
    impl EmbeddingService for ExactCapWithOverride {
        async fn embed(&self, texts: &[String], _model: EmbeddingModel) -> Result<Vec<Vec<f32>>> {
            exact_cap_embed(texts)
        }
        async fn embed_with_role(
            &self,
            texts: &[String],
            model: EmbeddingModel,
            role: EmbeddingRole,
        ) -> Result<Vec<Vec<f32>>> {
            validate_texts(texts)?;
            let prepared = apply_prefix(texts, role.instruction(model));
            let backstop = MAX_TEXT_BYTES + model.max_instruction_bytes();
            for t in &prepared {
                if t.len() > backstop {
                    return Err(EmbedError::TextTooLong {
                        length: t.len(),
                        max: MAX_TEXT_BYTES,
                    });
                }
            }
            Ok(prepared.iter().map(|_| vec![0.0]).collect())
        }
        fn supports_model(&self, _model: EmbeddingModel) -> bool {
            true
        }
        fn name(&self) -> &'static str {
            "exact-cap-with-override"
        }
    }

    /// The documented limitation, made executable: the default forwards prepared
    /// text through the exact-cap `embed`, so cap-sized caller text is rejected.
    /// Reverting the default to skip preparation would flip this, so it guards the
    /// dispatch shape rather than restating it.
    #[tokio::test]
    async fn default_role_forwards_prepared_text_to_embed() {
        let text = "a".repeat(MAX_TEXT_BYTES);
        assert_eq!(text.len(), MAX_TEXT_BYTES);
        let err = ExactCapNoOverride
            .embed_query(&[text], EmbeddingModel::BgeSmallEnV15)
            .await
            .expect_err("default forwards the lengthened string through exact-cap embed");
        assert!(
            matches!(err, EmbedError::TextTooLong { .. }),
            "expected the inherited exact-cap embed to reject prepared text, got: {err}"
        );
    }

    /// The escape hatch, made executable: overriding `embed_with_role` lets an
    /// external service enforce the cap on caller text and admit cap-sized input.
    #[tokio::test]
    async fn overriding_the_role_method_preserves_the_caller_cap() {
        let text = "a".repeat(MAX_TEXT_BYTES);
        let out = ExactCapWithOverride
            .embed_query(&[text], EmbeddingModel::BgeSmallEnV15)
            .await
            .expect("overriding embed_with_role admits cap-sized caller text");
        assert_eq!(out.len(), 1, "one embedding per input");
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn cached_wrapper_preserves_external_role_override() {
        use crate::service::CachedEmbeddingService;
        use std::sync::Arc;

        let text = "a".repeat(MAX_TEXT_BYTES);
        let service = CachedEmbeddingService::new(Arc::new(ExactCapWithOverride), 128);
        let out = service
            .embed_query(&[text], EmbeddingModel::BgeSmallEnV15)
            .await
            .expect("cached miss must preserve the inner role override");
        assert_eq!(out.len(), 1, "one embedding per input");
    }

    /// Over-cap caller text is rejected on both external shapes, and the error
    /// reports the published cap rather than any wider internal bound.
    #[tokio::test]
    async fn over_cap_caller_text_reports_published_cap_on_both_shapes() {
        let text = "a".repeat(MAX_TEXT_BYTES + 1);
        let one = std::slice::from_ref(&text);
        for res in [
            ExactCapNoOverride
                .embed_query(one, EmbeddingModel::BgeSmallEnV15)
                .await,
            ExactCapWithOverride
                .embed_query(one, EmbeddingModel::BgeSmallEnV15)
                .await,
        ] {
            let err = res.expect_err("over-cap caller text must be rejected");
            assert!(
                matches!(err, EmbedError::TextTooLong { max, .. } if max == MAX_TEXT_BYTES),
                "must report the published cap, got: {err}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Role-aware prompt tests (P0-E2)
// ---------------------------------------------------------------------------

/// E5 query_instruction returns "query: ", document_instruction returns "passage: ".
#[test]
fn test_e5_query_instruction() {
    assert_eq!(
        EmbeddingModel::MultilingualE5Small.query_instruction(),
        Some("query: "),
        "E5 small must return 'query: ' prefix"
    );
    assert_eq!(
        EmbeddingModel::MultilingualE5Base.query_instruction(),
        Some("query: "),
        "E5 base must return 'query: ' prefix"
    );
}

/// E5 document_instruction returns "passage: " (P0-E2 fix — was None before).
#[test]
fn test_e5_document_instruction() {
    assert_eq!(
        EmbeddingModel::MultilingualE5Small.document_instruction(),
        Some("passage: "),
        "E5 small must return 'passage: ' document prefix"
    );
    assert_eq!(
        EmbeddingModel::MultilingualE5Base.document_instruction(),
        Some("passage: "),
        "E5 base must return 'passage: ' document prefix"
    );
}

/// BGE-v1.5 query_instruction returns the documented retrieval instruction
/// (asymmetric retrieval — queries get the prefix, passages do not). Guards
/// against a future over-correction that adds the prefix to the passage side.
#[test]
fn test_bge_query_instruction() {
    assert_eq!(
        EmbeddingModel::BgeSmallEnV15.query_instruction(),
        Some("Represent this sentence for searching relevant passages: "),
        "BGE small must return the retrieval query instruction"
    );
    assert_eq!(
        EmbeddingModel::BgeBaseEnV15.query_instruction(),
        Some("Represent this sentence for searching relevant passages: "),
        "BGE base must return the retrieval query instruction"
    );
    assert_eq!(
        EmbeddingModel::BgeLargeEnV15.query_instruction(),
        Some("Represent this sentence for searching relevant passages: "),
        "BGE large must return the retrieval query instruction"
    );
    assert_eq!(
        EmbeddingModel::BgeSmallEnV15.document_instruction(),
        None,
        "BGE passages must stay unprefixed"
    );
}

/// BGE and MiniLM models must NOT have document_instruction (they use raw text).
#[test]
fn test_bge_minilm_no_document_instruction() {
    assert_eq!(
        EmbeddingModel::BgeSmallEnV15.document_instruction(),
        None,
        "BGE small must not have document prefix"
    );
    assert_eq!(EmbeddingModel::BgeBaseEnV15.document_instruction(), None);
    assert_eq!(EmbeddingModel::BgeLargeEnV15.document_instruction(), None);
    assert_eq!(EmbeddingModel::AllMiniLmL6V2.document_instruction(), None);
    assert_eq!(
        EmbeddingModel::ParaphraseMultilingualMiniLmL12V2.document_instruction(),
        None
    );
}

/// Qwen document_instruction returns None (raw passage, instruction only for queries).
#[test]
fn test_qwen_no_document_instruction() {
    assert_eq!(
        EmbeddingModel::Qwen3Embedding0_6B.document_instruction(),
        None,
        "Qwen document side uses raw text"
    );
}

/// apply_prefix prepends the prefix when Some, returns clone when None.
#[test]
fn test_apply_prefix_some() {
    let texts = vec!["hello".to_string(), "world".to_string()];
    let result = apply_prefix(&texts, Some("query: "));
    assert_eq!(result, vec!["query: hello", "query: world"]);
}

#[test]
fn test_apply_prefix_none() {
    let texts = vec!["hello".to_string()];
    let result = apply_prefix(&texts, None);
    assert_eq!(result, texts);
}

/// EmbeddingRole cache tags are distinct strings.
#[test]
fn test_embedding_role_cache_tags_distinct() {
    let q = EmbeddingRole::Query.cache_tag();
    let p = EmbeddingRole::Passage.cache_tag();
    let g = EmbeddingRole::Generic.cache_tag();
    assert_ne!(q, p);
    assert_ne!(q, g);
    assert_ne!(p, g);
}
