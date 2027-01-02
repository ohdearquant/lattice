use super::*;
use crate::error::EmbedError;
use crate::service::{
    DEFAULT_MAX_BATCH_SIZE, MAX_TEXT_BYTES, NativeEmbeddingService, reset_validate_texts_calls,
    validate_texts_calls,
};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct IdentityProbe {
    version: AtomicUsize,
    requests: Mutex<Vec<(EmbeddingRole, Vec<String>)>>,
    row_delta: AtomicIsize,
}

impl IdentityProbe {
    fn rows(&self, texts: &[String]) -> usize {
        texts
            .len()
            .saturating_add_signed(self.row_delta.load(Ordering::SeqCst))
    }

    fn current(&self) -> BatchIdentity {
        use lattice_arch::embedding_space::{IdentityMode, KnownEmbeddingSpaceId};
        let byte = self.version.load(Ordering::SeqCst) as u8;
        BatchIdentity::from(super::super::EmbeddingSpaceIdentity::Known(
            KnownEmbeddingSpaceId::from_digest(IdentityMode::Full, [byte; 32]),
        ))
    }
}

#[async_trait]
impl EmbeddingService for IdentityProbe {
    async fn embed(&self, texts: &[String], _: EmbeddingModel) -> Result<Vec<Vec<f32>>> {
        Ok(vec![vec![-1.]; self.rows(texts)])
    }

    async fn count_tokens(
        &self,
        texts: &[String],
        _: EmbeddingModel,
        _: EmbeddingRole,
    ) -> Result<Vec<TokenCount>> {
        Ok(vec![TokenCount::new(1, 1); self.rows(texts)])
    }

    async fn embed_with_identity(
        &self,
        texts: &[String],
        _: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<EmbeddingsWithIdentity> {
        self.requests.lock().unwrap().push((role, texts.to_vec()));
        if texts.iter().any(|t| t == "fail") {
            return Err(EmbedError::Unsupported("failure".into()));
        }
        let mut embeddings: Vec<_> = texts.iter().map(|t| vec![t.len() as f32]).collect();
        embeddings.resize_with(self.rows(texts), || vec![-1.]);
        Ok(EmbeddingsWithIdentity {
            embeddings,
            identity: self.current(),
        })
    }
    fn confirms_identity(
        &self,
        _: EmbeddingModel,
        role: EmbeddingRole,
        id: &VectorSpaceId,
    ) -> bool {
        role != EmbeddingRole::Generic
            && self
                .current()
                .known_match(&BatchIdentity::Known(id.clone()))
    }
    fn name(&self) -> &'static str {
        "identified"
    }
    fn supports_model(&self, _: EmbeddingModel) -> bool {
        true
    }
}

#[tokio::test]
async fn identity_cache_forwards_misses_and_never_relabels_hits() {
    let probe = Arc::new(IdentityProbe::default());
    let inner = Arc::new(CachedEmbeddingService::new(probe.clone(), 128));
    let outer = CachedEmbeddingService::new(inner.clone(), 128);
    let model = EmbeddingModel::MultilingualE5Small;
    let query = EmbeddingRole::Query;
    let a = ["a".into()];
    let batch = ["bb".into(), "a".into(), "ccc".into(), "a".into()];
    let first = inner.embed_with_identity(&a, model, query).await.unwrap();
    let initial = probe.current();
    assert!(initial.known_match(&first.identity));
    for _ in 0..2 {
        let output = outer
            .embed_with_identity(&batch, model, query)
            .await
            .unwrap();
        assert!(initial.known_match(&output.identity));
        assert_eq!(output.embeddings, [vec![2.], vec![1.], vec![3.], vec![1.]]);
    }
    assert_eq!(
        *probe.requests.lock().unwrap(),
        [
            (query, a.to_vec()),
            (query, vec!["bb".into(), "ccc".into()])
        ]
    );
    probe.version.store(1, Ordering::SeqCst);
    let stale = outer.embed_with_identity(&a, model, query).await.unwrap();
    assert!(matches!(stale.identity, BatchIdentity::Unavailable));
    assert_eq!(probe.requests.lock().unwrap().len(), 2);
    let mixed = ["a".into(), "new".into()];
    let output = outer
        .embed_with_identity(&mixed, model, query)
        .await
        .unwrap();
    assert!(matches!(output.identity, BatchIdentity::Unavailable));
    assert_eq!(output.embeddings, [vec![1.], vec![3.]]);
    let fresh = outer
        .embed_with_identity(&mixed[1..], model, query)
        .await
        .unwrap();
    assert!(fresh.identity.known_match(&probe.current()));
    probe.version.store(0, Ordering::SeqCst);
    let conflict = outer
        .embed_with_identity(&mixed, model, query)
        .await
        .unwrap();
    assert!(matches!(conflict.identity, BatchIdentity::Unavailable));
    let passage = outer
        .embed_with_identity(&a, model, EmbeddingRole::Passage)
        .await
        .unwrap();
    assert!(passage.identity.known_match(&initial));
    assert_eq!(
        probe.requests.lock().unwrap().last().unwrap().0,
        EmbeddingRole::Passage
    );
}

#[tokio::test]
async fn identity_cache_preserves_ordinary_rows_errors_and_disabled_behavior() {
    let probe = Arc::new(IdentityProbe::default());
    let cache = CachedEmbeddingService::new(probe.clone(), 64);
    let model = EmbeddingModel::MultilingualE5Small;
    let role = EmbeddingRole::Query;
    let texts = ["old".into(), "same".into()];
    cache
        .embed_with_role(&texts[..1], model, role)
        .await
        .unwrap();
    let output = cache
        .embed_with_identity(&texts, model, role)
        .await
        .unwrap();
    assert_eq!(output.embeddings, [vec![-1.], vec![4.]]);
    assert!(matches!(output.identity, BatchIdentity::Unavailable));
    assert!(matches!(
        cache
            .embed_with_identity(&texts[..1], model, role)
            .await
            .unwrap()
            .identity,
        BatchIdentity::Unavailable
    ));
    assert_eq!(probe.requests.lock().unwrap().len(), 1);
    assert!(cache.embed_with_identity(&[], model, role).await.is_err());
    assert!(matches!(
        cache
            .embed_with_identity(&["fail".into()], model, role)
            .await,
        Err(EmbedError::Unsupported(_))
    ));
    probe.row_delta.store(-1, Ordering::SeqCst);
    let mixed = ["same".into(), "b".into(), "c".into()];
    assert!(matches!(
        cache.embed_with_identity(&mixed, model, role).await,
        Err(EmbedError::InferenceFailed(_))
    ));
    assert_eq!(cache.cache_stats().size, 2);
    probe.row_delta.store(0, Ordering::SeqCst);
    cache.clear_cache();
    assert!(
        cache
            .embed_with_identity(&texts, model, role)
            .await
            .unwrap()
            .identity
            .known_match(&probe.current())
    );
    let disabled = CachedEmbeddingService::new(probe.clone(), 0);
    for _ in 0..2 {
        let output = disabled
            .embed_with_identity(&texts, model, role)
            .await
            .unwrap();
        assert!(output.identity.known_match(&probe.current()));
        assert_eq!(output.embeddings, [vec![3.], vec![4.]]);
    }
    assert_eq!(disabled.cache_stats().size, 0);
    assert_eq!(probe.requests.lock().unwrap().len(), 6);
}

fn assert_vector_count_error<T: std::fmt::Debug>(result: Result<T>, rows: usize) {
    let expected = format!("embedding service returned {rows} vectors for 2 inputs");
    let err = result.unwrap_err();
    assert!(
        matches!(&err, EmbedError::InferenceFailed(message) if *message == expected),
        "{err}"
    );
}

#[tokio::test]
async fn disabled_vectors_require_one_row_per_input() {
    let probe = Arc::new(IdentityProbe::default());
    let cache = CachedEmbeddingService::new(probe.clone(), 0);
    let texts = ["old".into(), "same".into()];
    let model = EmbeddingModel::MultilingualE5Small;
    for (delta, rows) in [(-1, 1), (1, 3)] {
        probe.row_delta.store(delta, Ordering::SeqCst);
        assert_vector_count_error(cache.embed(&texts, model).await, rows);
        assert_vector_count_error(
            cache
                .embed_with_report(&texts, model, EmbeddingRole::Query)
                .await,
            rows,
        );
    }
    assert_eq!(cache.cache_stats().size, 0);
}

#[tokio::test]
async fn disabled_identity_requires_one_row_per_input() {
    let probe = Arc::new(IdentityProbe::default());
    let cache = CachedEmbeddingService::new(probe.clone(), 0);
    let model = EmbeddingModel::MultilingualE5Small;
    let role = EmbeddingRole::Query;
    let texts = ["old".into(), "same".into()];
    for (delta, rows) in [(-1, 1), (1, 3)] {
        probe.row_delta.store(delta, Ordering::SeqCst);
        assert_vector_count_error(cache.embed_with_identity(&texts, model, role).await, rows);
    }
    assert!(matches!(
        cache.embed_with_identity(&["fail".into()], model, role).await,
        Err(EmbedError::Unsupported(message)) if message == "failure"
    ));
    assert_eq!(cache.cache_stats().size, 0);
    assert_eq!(probe.requests.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn identity_cache_replacement_and_modes_share_the_vector_lifetime() {
    use lattice_arch::embedding_space::{IdentityMode, KnownEmbeddingSpaceId};
    let probe = Arc::new(IdentityProbe::default());
    let wrapper = CachedEmbeddingService::new(probe.clone(), 64);
    let cache = &wrapper.cache;
    let model = EmbeddingModel::MultilingualE5Small;
    let role = EmbeddingRole::Query;
    let texts = ["first".into(), "second".into()];
    let key = |text| cache.compute_key(text, probe.model_config(model), role);
    let first = key("first");
    let second = key("second");
    let header = BatchIdentity::from(super::super::EmbeddingSpaceIdentity::Known(
        KnownEmbeddingSpaceId::from_digest(IdentityMode::Header, [0; 32]),
    ));
    assert!(!header.known_match(&probe.current()));
    cache.put_entry(first, vec![1.], probe.current());
    cache.put_entry(second, vec![2.], header);
    let read = || wrapper.embed_with_identity(&texts, model, role);
    let mixed = read().await.unwrap();
    assert_eq!(mixed.embeddings, [vec![1.], vec![2.]]);
    assert!(matches!(mixed.identity, BatchIdentity::Unavailable));
    cache.put_entry(second, vec![3.], probe.current());
    assert!(read().await.unwrap().identity.known_match(&probe.current()));
    cache.put(first, vec![4.]);
    let replaced = read().await.unwrap();
    assert_eq!(replaced.embeddings, [vec![4.], vec![3.]]);
    assert!(matches!(replaced.identity, BatchIdentity::Unavailable));
    cache.put_entry(first, vec![5.], probe.current());
    cache.put_many(vec![(second, vec![6.])]);
    let replaced = read().await.unwrap();
    assert_eq!(replaced.embeddings, [vec![5.], vec![6.]]);
    assert!(matches!(replaced.identity, BatchIdentity::Unavailable));
    assert!(probe.requests.lock().unwrap().is_empty());
}

struct DynamicDimensionProbe {
    dim: AtomicUsize,
    calls: AtomicUsize,
}

#[async_trait]
impl EmbeddingService for DynamicDimensionProbe {
    async fn embed(&self, texts: &[String], _model: EmbeddingModel) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let dim = self.dim.load(Ordering::Relaxed);
        Ok(texts.iter().map(|_| vec![dim as f32; dim]).collect())
    }

    fn model_config(&self, model: EmbeddingModel) -> crate::model::ModelConfig {
        crate::model::ModelConfig::try_new(model, Some(self.dim.load(Ordering::Relaxed))).unwrap()
    }

    fn supports_model(&self, _model: EmbeddingModel) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "dynamic-dimension-probe"
    }
}

#[test]
fn cache_wrapper_reports_native_service_effective_config() {
    let model = EmbeddingModel::Qwen3Embedding0_6B;
    let config = crate::model::ModelConfig::try_new(model, Some(256)).unwrap();
    let native = Arc::new(NativeEmbeddingService::with_model_config(config).unwrap());
    assert_eq!(native.model_config(model).dimensions(), 256);
    let cached = CachedEmbeddingService::new(native, 64);
    assert_eq!(cached.model_config(model), config);
}

#[tokio::test(flavor = "current_thread")]
async fn nested_caches_follow_changes_to_effective_config() {
    let model = EmbeddingModel::Qwen3Embedding0_6B;
    let inner = Arc::new(DynamicDimensionProbe {
        dim: AtomicUsize::new(256),
        calls: AtomicUsize::new(0),
    });
    let cached = Arc::new(CachedEmbeddingService::new(inner.clone(), 64));
    let nested = CachedEmbeddingService::new(cached, 64);
    let texts = vec!["same input".to_string()];
    assert_eq!(nested.embed(&texts, model).await.unwrap()[0].len(), 256);
    inner.dim.store(512, Ordering::Relaxed);
    assert_eq!(nested.embed(&texts, model).await.unwrap()[0].len(), 512);
    assert_eq!(inner.calls.load(Ordering::Relaxed), 2);
    for dim in [512, 256, 128] {
        inner.dim.store(dim, Ordering::Relaxed);
        let output = nested
            .embed_with_identity(&texts, model, EmbeddingRole::Generic)
            .await
            .unwrap();
        assert_eq!(output.embeddings[0].len(), dim);
        assert!(matches!(output.identity, BatchIdentity::Unavailable));
    }
    assert_eq!(inner.calls.load(Ordering::Relaxed), 3);
}

#[derive(Default)]
struct ProbeService {
    calls: AtomicUsize,
    requests: Mutex<Vec<Vec<String>>>,
    fail: bool,
}

impl ProbeService {
    fn failing() -> Self {
        Self {
            fail: true,
            ..Self::default()
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }

    fn requests(&self) -> Vec<Vec<String>> {
        self.requests.lock().unwrap().clone()
    }

    fn record(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.requests.lock().unwrap().push(texts.to_vec());
        if self.fail {
            return Err(EmbedError::InferenceFailed("probe failure".into()));
        }
        Ok(texts.iter().map(|text| vec![text.len() as f32]).collect())
    }
}

#[async_trait]
impl EmbeddingService for ProbeService {
    async fn embed(&self, texts: &[String], _model: EmbeddingModel) -> Result<Vec<Vec<f32>>> {
        self.record(texts)
    }

    async fn embed_with_role_prevalidated(
        &self,
        texts: ValidatedTextBatch<'_>,
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<Vec<Vec<f32>>> {
        let prepared = texts.to_owned_with_prefix(role.instruction(model));
        self.record(&prepared)
    }

    fn supports_model(&self, _model: EmbeddingModel) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "cache-probe"
    }
}

#[derive(Default)]
struct BorrowProbe {
    saw_borrowed: AtomicBool,
}

#[async_trait]
impl EmbeddingService for BorrowProbe {
    async fn embed(&self, _texts: &[String], _model: EmbeddingModel) -> Result<Vec<Vec<f32>>> {
        panic!("cache delegation must use the prevalidated hook")
    }

    async fn embed_with_role_prevalidated(
        &self,
        texts: ValidatedTextBatch<'_>,
        _model: EmbeddingModel,
        _role: EmbeddingRole,
    ) -> Result<Vec<Vec<f32>>> {
        self.saw_borrowed
            .store(texts.borrowed().is_some(), Ordering::Relaxed);
        Ok((0..texts.len())
            .map(|index| vec![texts.get(index).len() as f32])
            .collect())
    }

    fn supports_model(&self, _model: EmbeddingModel) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "borrow-probe"
    }
}

/// Stands in for a native service: every byte of the prepared text is one token and the
/// model keeps the first `COUNT_PROBE_LIMIT`.
const COUNT_PROBE_LIMIT: usize = 8;

#[derive(Default)]
struct CountProbe {
    embed_calls: AtomicUsize,
    count_calls: AtomicUsize,
    drop_a_count: bool,
}

#[async_trait]
impl EmbeddingService for CountProbe {
    async fn embed(&self, texts: &[String], _model: EmbeddingModel) -> Result<Vec<Vec<f32>>> {
        self.embed_calls.fetch_add(1, Ordering::Relaxed);
        Ok(texts.iter().map(|text| vec![text.len() as f32]).collect())
    }

    async fn embed_with_role_prevalidated(
        &self,
        texts: ValidatedTextBatch<'_>,
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<Vec<Vec<f32>>> {
        self.embed_calls.fetch_add(1, Ordering::Relaxed);
        let prepared = texts.to_owned_with_prefix(role.instruction(model));
        Ok(prepared
            .iter()
            .map(|text| vec![text.len() as f32])
            .collect())
    }

    async fn count_tokens(
        &self,
        texts: &[String],
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<Vec<crate::service::TokenCount>> {
        self.count_calls.fetch_add(1, Ordering::Relaxed);
        let prefix = role.instruction(model).unwrap_or("");
        let mut counts: Vec<_> = texts
            .iter()
            .map(|text| {
                let visible = prefix.len() + text.len();
                crate::service::TokenCount::new(visible, visible.min(COUNT_PROBE_LIMIT))
            })
            .collect();
        if self.drop_a_count {
            counts.pop();
        }
        Ok(counts)
    }

    fn supports_model(&self, _model: EmbeddingModel) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "count-probe"
    }
}

#[tokio::test(flavor = "current_thread")]
async fn count_tokens_forwards_to_the_wrapped_service_and_counts_the_role_instruction() {
    let inner = Arc::new(CountProbe::default());
    let service = CachedEmbeddingService::new(inner.clone(), 16);
    let model = EmbeddingModel::MultilingualE5Small;
    let texts = vec!["ab".to_string(), "abcdefghij".to_string()];

    let generic = service
        .count_tokens(&texts, model, EmbeddingRole::Generic)
        .await
        .expect("the cached wrapper must not fall through to the default error");
    assert_eq!(
        generic,
        vec![
            crate::service::TokenCount::new(2, 2),
            crate::service::TokenCount::new(10, 8)
        ]
    );
    assert!(!generic[0].truncated() && generic[1].truncated());

    let query = service
        .count_tokens(&texts, model, EmbeddingRole::Query)
        .await
        .expect("count_tokens");
    let prefix = "query: ".len();
    assert_eq!(query[0].before_truncation, 2 + prefix);
    assert_eq!(query[0].embedded, COUNT_PROBE_LIMIT);
    assert_eq!(inner.count_calls.load(Ordering::Relaxed), 2);
    assert_eq!(inner.embed_calls.load(Ordering::Relaxed), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn embed_with_report_matches_embed_with_role_and_keeps_the_vector_cache() {
    let inner = Arc::new(CountProbe::default());
    let service = CachedEmbeddingService::new(inner.clone(), 16);
    let model = EmbeddingModel::MultilingualE5Small;
    let texts = vec!["ab".to_string(), "abcdefghij".to_string()];

    let report = service
        .embed_with_report(&texts, model, EmbeddingRole::Query)
        .await
        .expect("embed_with_report");
    let plain = service
        .embed_with_role(&texts, model, EmbeddingRole::Query)
        .await
        .expect("embed_with_role");
    assert_eq!(report.embeddings, plain);
    assert_eq!(report.token_counts.len(), texts.len());
    assert_eq!(report.backend, None);
    assert_eq!(
        report.token_counts[1].before_truncation,
        10 + "query: ".len()
    );
    assert!(report.token_counts[1].truncated());
    // Vectors were computed once and the second call was served from the cache; the
    // counts are not cached, so the wrapped service was asked for them each time it was.
    assert_eq!(inner.embed_calls.load(Ordering::Relaxed), 1);
    assert_eq!(inner.count_calls.load(Ordering::Relaxed), 1);

    let again = service
        .embed_with_report(&texts, model, EmbeddingRole::Query)
        .await
        .expect("embed_with_report again");
    assert_eq!(again.embeddings, plain);
    assert_eq!(again.token_counts, report.token_counts);
    assert_eq!(again.backend, None);
    assert_eq!(inner.embed_calls.load(Ordering::Relaxed), 1);
    assert_eq!(inner.count_calls.load(Ordering::Relaxed), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn embed_with_report_rejects_a_count_per_input_mismatch() {
    let inner = Arc::new(CountProbe {
        drop_a_count: true,
        ..CountProbe::default()
    });
    let service = CachedEmbeddingService::new(inner, 16);
    let texts = vec!["ab".to_string(), "cd".to_string()];
    let err = service
        .embed_with_report(
            &texts,
            EmbeddingModel::BgeSmallEnV15,
            EmbeddingRole::Generic,
        )
        .await
        .expect_err("a short count list must not be returned as a report");
    assert!(matches!(err, EmbedError::InferenceFailed(_)), "got: {err}");
}

#[tokio::test(flavor = "current_thread")]
async fn token_methods_over_a_service_without_overrides_stay_unsupported() {
    let service = CachedEmbeddingService::new(Arc::new(ProbeService::default()), 16);
    let texts = vec!["ab".to_string()];
    let model = EmbeddingModel::BgeSmallEnV15;
    let err = service
        .count_tokens(&texts, model, EmbeddingRole::Generic)
        .await
        .expect_err("the wrapped service has no counts to forward");
    assert!(
        matches!(&err, EmbedError::Unsupported(m) if m.contains("cache-probe")),
        "got: {err}"
    );
    let err = service
        .embed_with_report(&texts, model, EmbeddingRole::Generic)
        .await
        .expect_err("no counts, no report");
    assert!(matches!(err, EmbedError::Unsupported(_)), "got: {err}");
}

#[tokio::test(flavor = "current_thread")]
async fn disabled_delegate_validates_once_and_preserves_role_preparation() {
    let inner = Arc::new(ProbeService::default());
    let service = CachedEmbeddingService::new(inner.clone(), 0);
    let texts = vec!["hello".to_string()];
    let model = EmbeddingModel::BgeSmallEnV15;

    reset_validate_texts_calls();
    let result = service.embed_query(&texts, model).await.unwrap();

    assert_eq!(validate_texts_calls(), 1);
    assert_eq!(inner.calls(), 1);
    let requests = inner.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0][0],
        format!("{}hello", model.query_instruction().unwrap())
    );
    assert_eq!(result, vec![vec![requests[0][0].len() as f32]]);
}

#[tokio::test(flavor = "current_thread")]
async fn miss_validates_once_and_delegates_only_uncached_texts() {
    let inner = Arc::new(ProbeService::default());
    let service = CachedEmbeddingService::new(inner.clone(), 128);
    let model = EmbeddingModel::AllMiniLmL6V2;

    reset_validate_texts_calls();
    service.embed(&["cached".to_string()], model).await.unwrap();
    assert_eq!(validate_texts_calls(), 1);

    let calls_before = inner.calls();
    reset_validate_texts_calls();
    let result = service
        .embed(&["cached".to_string(), "missing".to_string()], model)
        .await
        .unwrap();

    assert_eq!(validate_texts_calls(), 1);
    assert_eq!(inner.calls(), calls_before + 1);
    assert_eq!(
        inner.requests().last().unwrap(),
        &vec!["missing".to_string()]
    );
    assert_eq!(result, vec![vec![6.0], vec![7.0]]);
}

#[tokio::test(flavor = "current_thread")]
async fn miss_delegates_borrowed_text_views_after_one_validation() {
    let inner = Arc::new(BorrowProbe::default());
    let service = CachedEmbeddingService::new(inner.clone(), 128);

    reset_validate_texts_calls();
    let result = service
        .embed(&["uncached".to_string()], EmbeddingModel::AllMiniLmL6V2)
        .await
        .unwrap();

    assert_eq!(validate_texts_calls(), 1);
    assert!(inner.saw_borrowed.load(Ordering::Relaxed));
    assert_eq!(result, vec![vec![8.0]]);
}

#[tokio::test(flavor = "current_thread")]
async fn all_hit_validates_once_without_delegating() {
    let inner = Arc::new(ProbeService::default());
    let service = CachedEmbeddingService::new(inner.clone(), 128);
    let texts = vec!["cached".to_string()];
    let model = EmbeddingModel::AllMiniLmL6V2;

    service.embed(&texts, model).await.unwrap();
    let calls_before = inner.calls();

    reset_validate_texts_calls();
    let result = service.embed(&texts, model).await.unwrap();

    assert_eq!(validate_texts_calls(), 1);
    assert_eq!(inner.calls(), calls_before);
    assert_eq!(result, vec![vec![6.0]]);
}

#[tokio::test(flavor = "current_thread")]
async fn cached_batch_limit_precedes_lookup() {
    let inner = Arc::new(ProbeService::default());
    let service = CachedEmbeddingService::new(inner.clone(), 128);
    let texts = vec!["x".to_owned(); DEFAULT_MAX_BATCH_SIZE + 1];
    let model = EmbeddingModel::AllMiniLmL6V2;
    let reject = async || {
        let before = service.cache_stats();
        assert!(matches!(
            service.embed(&texts, model).await,
            Err(EmbedError::InvalidInput(_))
        ));
        let after = service.cache_stats();
        assert_eq!((before.hits, before.misses), (after.hits, after.misses));
    };

    reject().await;
    service.embed(&texts[..1], model).await.unwrap();
    let rows = service
        .embed(&texts[..DEFAULT_MAX_BATCH_SIZE], model)
        .await
        .unwrap();
    assert_eq!(rows.len(), DEFAULT_MAX_BATCH_SIZE);
    assert!(service.cache_stats().hits > 0);
    reject().await;
    assert_eq!(inner.calls(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn invalid_input_validates_once_without_delegating() {
    let inner = Arc::new(ProbeService::default());
    let service = CachedEmbeddingService::new(inner.clone(), 128);
    let texts = vec!["x".repeat(MAX_TEXT_BYTES + 1)];

    reset_validate_texts_calls();
    let error = service
        .embed(&texts, EmbeddingModel::AllMiniLmL6V2)
        .await
        .unwrap_err();

    assert_eq!(validate_texts_calls(), 1);
    assert!(matches!(
        error,
        EmbedError::TextTooLong {
            max: MAX_TEXT_BYTES,
            ..
        }
    ));
    assert_eq!(inner.calls(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn delegate_error_still_validates_once() {
    let inner = Arc::new(ProbeService::failing());
    let service = CachedEmbeddingService::new(inner.clone(), 0);

    reset_validate_texts_calls();
    let error = service
        .embed(&["valid".to_string()], EmbeddingModel::AllMiniLmL6V2)
        .await
        .unwrap_err();

    assert_eq!(validate_texts_calls(), 1);
    assert_eq!(inner.calls(), 1);
    assert!(matches!(error, EmbedError::InferenceFailed(message) if message == "probe failure"));
}

#[tokio::test(flavor = "current_thread")]
async fn nested_cache_delegate_preserves_single_validation() {
    let probe = Arc::new(ProbeService::default());
    let inner = Arc::new(CachedEmbeddingService::new(probe.clone(), 0));
    let service = CachedEmbeddingService::new(inner, 0);

    reset_validate_texts_calls();
    let result = service
        .embed_passage(&["nested".to_string()], EmbeddingModel::AllMiniLmL6V2)
        .await
        .unwrap();

    assert_eq!(validate_texts_calls(), 1);
    assert_eq!(probe.calls(), 1);
    assert_eq!(result, vec![vec![6.0]]);
}

#[tokio::test(flavor = "current_thread")]
async fn native_delegate_preserves_model_validation_without_rescanning_caller_text() {
    let inner = Arc::new(NativeEmbeddingService::default());
    let service = CachedEmbeddingService::new(inner, 0);

    reset_validate_texts_calls();
    let error = service
        .embed(&["valid".to_string()], EmbeddingModel::BgeBaseEnV15)
        .await
        .unwrap_err();

    assert_eq!(validate_texts_calls(), 1);
    assert!(matches!(error, EmbedError::InvalidInput(_)));
}
