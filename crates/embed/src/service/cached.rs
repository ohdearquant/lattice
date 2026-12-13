//! Native-only LRU wrapper for an [`EmbeddingService`].
//!
//! It preserves caller order across partial cache hits and uses role-aware keys for asymmetric
//! retrieval. See `docs/service.md` for the lookup and fill algorithm.

use super::{
    BatchIdentity, EmbeddingRole, EmbeddingService, EmbeddingsWithIdentity, EmbeddingsWithReport,
    TokenCount, ValidatedTextBatch, VectorSpaceId,
};
use crate::error::Result;
use crate::model::EmbeddingModel;
use async_trait::async_trait;
use std::sync::Arc;
use tracing::debug;

/// **Unstable**: caching strategy and constructor API may change; foundation-internal use only.
///
/// LRU-caching wrapper around an embedding service.
///
/// It preserves input order while reusing embeddings with matching model configuration and role.
/// See [`docs/service.md`](../../docs/service.md#cachedembeddingservice-cache-hit-behavior) for the lookup and fill algorithm.
pub struct CachedEmbeddingService<S> {
    inner: Arc<S>,
    cache: crate::cache::EmbeddingCache,
}

impl<S: EmbeddingService> CachedEmbeddingService<S> {
    /// **Unstable**: constructor signature may change when cache config becomes a struct.
    ///
    /// # Arguments
    ///
    /// * `inner` - The underlying embedding service
    /// * `cache_capacity` - Maximum number of embeddings to cache
    pub fn new(inner: Arc<S>, cache_capacity: usize) -> Self {
        Self {
            inner,
            cache: crate::cache::EmbeddingCache::new(cache_capacity),
        }
    }

    /// **Unstable**: constructor signature may change when cache config becomes a struct.
    pub fn with_default_cache(inner: Arc<S>) -> Self {
        Self::new(inner, crate::cache::DEFAULT_CACHE_CAPACITY)
    }

    /// **Unstable**: returns internal `CacheStats` type which is itself Unstable.
    pub fn cache_stats(&self) -> crate::cache::CacheStats {
        self.cache.stats()
    }

    /// **Unstable**: internal cache management; API subject to change.
    pub fn clear_cache(&self) {
        self.cache.clear();
    }
}

#[async_trait]
impl<S: EmbeddingService + 'static> EmbeddingService for CachedEmbeddingService<S> {
    async fn embed(&self, texts: &[String], model: EmbeddingModel) -> Result<Vec<Vec<f32>>> {
        // Generic has its own role tag — see docs/service.md.
        let texts = ValidatedTextBatch::new(texts)?;
        self.vectors(texts, model, EmbeddingRole::Generic).await
    }

    /// Override: cache under the role key rather than prefixing here.
    ///
    /// `embed_query` and `embed_passage` reach this through their trait defaults,
    /// so all three role paths share one cache-aware implementation.
    async fn embed_with_role(
        &self,
        texts: &[String],
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<Vec<Vec<f32>>> {
        self.vectors(ValidatedTextBatch::new(texts)?, model, role)
            .await
    }

    async fn embed_with_role_prevalidated(
        &self,
        texts: ValidatedTextBatch<'_>,
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<Vec<Vec<f32>>> {
        self.vectors(texts, model, role).await
    }

    async fn embed_with_identity(
        &self,
        texts: &[String],
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<EmbeddingsWithIdentity> {
        self.cache_and_embed(ValidatedTextBatch::new(texts)?, model, role, true)
            .await
    }

    async fn embed_with_identity_prevalidated(
        &self,
        texts: ValidatedTextBatch<'_>,
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<EmbeddingsWithIdentity> {
        self.cache_and_embed(texts, model, role, true).await
    }

    fn confirms_identity(
        &self,
        model: EmbeddingModel,
        role: EmbeddingRole,
        id: &VectorSpaceId,
    ) -> bool {
        self.inner.confirms_identity(model, role, id)
    }

    /// Forwarded to the wrapped service: token counts do not depend on the vector cache.
    async fn count_tokens(
        &self,
        texts: &[String],
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<Vec<TokenCount>> {
        self.inner.count_tokens(texts, model, role).await
    }

    /// Vectors come through the cache exactly as in `embed_with_role`; counts come from the
    /// wrapped service's `count_tokens`, which tokenizes the batch again. Counts are not
    /// cached, so even an all-hit request reaches the wrapped service for them.
    async fn embed_with_report(
        &self,
        texts: &[String],
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<EmbeddingsWithReport> {
        let token_counts = self.inner.count_tokens(texts, model, role).await?;
        let embeddings = self.embed_with_role(texts, model, role).await?;
        if token_counts.len() != embeddings.len() {
            return Err(crate::error::EmbedError::InferenceFailed(format!(
                "embedding service returned {} token counts for {} inputs",
                token_counts.len(),
                embeddings.len()
            )));
        }
        Ok(EmbeddingsWithReport::new(embeddings, token_counts))
    }

    fn model_config(&self, model: EmbeddingModel) -> crate::model::ModelConfig {
        self.inner.model_config(model)
    }

    fn supports_model(&self, model: EmbeddingModel) -> bool {
        self.inner.supports_model(model)
    }

    fn name(&self) -> &'static str {
        "cached-embedding"
    }
}

impl<S: EmbeddingService + 'static> CachedEmbeddingService<S> {
    async fn vectors(
        &self,
        texts: ValidatedTextBatch<'_>,
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<Vec<Vec<f32>>> {
        if !self.cache.is_enabled() {
            return self
                .inner
                .embed_with_role_prevalidated(texts, model, role)
                .await;
        }
        Ok(self
            .cache_and_embed(texts, model, role, false)
            .await?
            .embeddings)
    }

    /// Core cache-and-embed implementation shared by every entry point.
    ///
    /// `texts` is caller text. The retrieval instruction is applied by the wrapped
    /// service rather than here, so the published cap is checked against what the
    /// caller actually passed. `role` selects that instruction downstream and
    /// namespaces the cache key, so the same raw text under two roles never shares
    /// an entry; keying on caller text is equivalent to keying on prepared text
    /// because the instruction is a function of the role and model config already
    /// in the key.
    async fn cache_and_embed(
        &self,
        texts: ValidatedTextBatch<'_>,
        model: EmbeddingModel,
        role: EmbeddingRole,
        identified: bool,
    ) -> Result<EmbeddingsWithIdentity> {
        use crate::error::EmbedError;

        // Fast path: bypass cache entirely when disabled (no key computation, no locking)
        if identified && !self.cache.is_enabled() {
            return self.delegate(texts, model, role, true).await;
        }

        // Compute cache keys — include the active dimension (for MRL models) and role.
        let model_config = self.inner.model_config(model);
        let mut misses = Vec::new();
        let mut embeddings = Vec::with_capacity(texts.len());
        let mut binding: Option<BatchIdentity> = None;
        let mut include = |evidence: BatchIdentity| match &binding {
            None => binding = Some(evidence),
            Some(prior) if prior.known_match(&evidence) => {}
            _ => binding = Some(BatchIdentity::Unavailable),
        };

        for index in 0..texts.len() {
            let key = self.cache.compute_key(texts.get(index), model_config, role);
            if let Some((vector, evidence)) = self.cache.get_entry(&key) {
                embeddings.push(vector.to_vec());
                if identified {
                    include(evidence);
                }
            } else {
                misses.push((index, key));
                embeddings.push(Vec::new());
            }
        }

        let hits = texts.len() - misses.len();
        if !misses.is_empty() {
            debug!("{} texts cached, {} need embedding", hits, misses.len());
            // Embed missing texts; the wrapped service applies the role instruction.
            let subset: Vec<_> = misses.iter().map(|&(i, _)| texts.get(i)).collect();
            let fresh = self
                .delegate(texts.borrowed_subset(&subset), model, role, identified)
                .await?;

            // FP-035: validate count before zipping — a count mismatch would silently
            // drop slots via zip() and return fewer embeddings than requested.
            if fresh.embeddings.len() != misses.len() {
                return Err(EmbedError::InferenceFailed(format!(
                    "embedding service returned {} vectors for {} inputs",
                    fresh.embeddings.len(),
                    misses.len()
                )));
            }
            for ((index, key), row) in misses.into_iter().zip(fresh.embeddings) {
                self.cache
                    .put_entry(key, row.as_slice(), fresh.identity.clone());
                embeddings[index] = row;
            }
            include(fresh.identity);
        } else {
            debug!("all {} texts found in cache", hits);
        }

        // Recheck after any await. Only the producing call can supply missing evidence.
        let mut identity = binding.unwrap_or_default();
        if hits > 0
            && let BatchIdentity::Known(id) = &identity
            && !self.inner.confirms_identity(model, role, id)
        {
            identity = BatchIdentity::Unavailable;
        }
        Ok(EmbeddingsWithIdentity {
            embeddings,
            identity,
        })
    }

    async fn delegate(
        &self,
        texts: ValidatedTextBatch<'_>,
        model: EmbeddingModel,
        role: EmbeddingRole,
        identified: bool,
    ) -> Result<EmbeddingsWithIdentity> {
        if identified {
            return self
                .inner
                .embed_with_identity_prevalidated(texts, model, role)
                .await;
        }
        Ok(EmbeddingsWithIdentity {
            embeddings: self
                .inner
                .embed_with_role_prevalidated(texts, model, role)
                .await?,
            identity: BatchIdentity::Unavailable,
        })
    }
}

#[cfg(test)]
mod tests;
