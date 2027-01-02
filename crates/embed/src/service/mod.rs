//! Async embedding-service contract and native implementations.
//!
//! The trait defines generic, query, and passage embedding; native builds additionally expose
//! a lazy local-inference service and an LRU caching wrapper. See `docs/service.md` for lifecycle,
//! validation, cache, and contract boundaries.

#[cfg(feature = "service")]
mod cached;
#[cfg(any(feature = "service", feature = "qwen35-vision"))]
mod identity;
#[cfg(feature = "service")]
mod native;

#[cfg(test)]
mod tests;

use crate::error::{EmbedError, Result};
use crate::model::{EmbeddingModel, ModelConfig};
#[cfg(test)]
use async_trait::async_trait;
use std::pin::Pin;

// Keep the service and input borrows independent, as in external #[async_trait] implementations.
type ServiceFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'a>>;

#[cfg(test)]
std::thread_local! {
    static VALIDATE_TEXTS_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Re-exports
#[cfg(feature = "service")]
pub use cached::CachedEmbeddingService;
#[cfg(any(feature = "service", feature = "qwen35-vision"))]
pub use identity::{EmbeddingSpaceIdentity, IdentifiedEmbeddings, IdentityMode};
#[cfg(feature = "service")]
pub use native::NativeEmbeddingService;
#[cfg(feature = "service")]
#[doc(hidden)]
pub use native::block_on;
#[cfg(feature = "serving-support")]
#[doc(hidden)]
pub use native::directory;
#[cfg(all(feature = "wasm", target_arch = "wasm32"))]
pub(crate) use native::{check_finite, identify_bytes};

/// **Stable**: default maximum batch size to prevent OOM.
///
/// This limit prevents accidentally passing huge batches that could exhaust memory.
/// Can be overridden by using chunked calls if larger batches are needed.
pub const DEFAULT_MAX_BATCH_SIZE: usize = 1000;

/// **Stable**: maximum allowed text length in UTF-8 bytes.
///
/// EmbeddingGemma 2 reads the longest inputs, 8,192 tokens, and no token of it is
/// longer than 93 bytes, so a text that it reads whole has at most 761,856 bytes.
/// The limit is the next power of two. A longer text is refused before it is
/// tokenized.
///
/// Multibyte text can exceed this limit well before its `chars()` count does;
/// the guard checks `str::len()` (bytes), not character count.
pub const MAX_TEXT_BYTES: usize = 1 << 20;

/// Deprecated alias for [`MAX_TEXT_BYTES`] — the old name implied character
/// count, but the guard has always counted UTF-8 bytes.
#[deprecated(
    since = "0.7.0",
    note = "use MAX_TEXT_BYTES; this limit counts UTF-8 bytes, not chars"
)]
pub const MAX_TEXT_CHARS: usize = MAX_TEXT_BYTES;

/// **Stable**: role of text in asymmetric retrieval.
///
/// Selects query, passage, or generic preparation and cache-key namespace.
/// See [`docs/service.md`](../../docs/service.md#trait-api-details) for retrieval-role semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EmbeddingRole {
    /// Query / question text — may receive a query-side prompt prefix.
    Query,
    /// Document / passage text — may receive a passage-side prompt prefix.
    Passage,
    /// Generic text with no role-specific prefix (backwards-compatible default).
    Generic,
}

impl EmbeddingRole {
    /// Returns this role's short cache-key tag.
    #[inline]
    pub(crate) const fn cache_tag(self) -> &'static str {
        match self {
            EmbeddingRole::Query => "role:query",
            EmbeddingRole::Passage => "role:passage",
            EmbeddingRole::Generic => "role:generic",
        }
    }

    /// Returns the instruction this role prepends for `model`, if any.
    #[inline]
    pub(crate) const fn instruction(self, model: EmbeddingModel) -> Option<&'static str> {
        match self {
            EmbeddingRole::Query => model.query_instruction(),
            EmbeddingRole::Passage => model.document_instruction(),
            EmbeddingRole::Generic => None,
        }
    }
}

/// Enforces the published request bounds against caller-supplied text.
///
/// This is the contract check, so it runs on what the caller actually passed
/// and before any instruction is prepended. Guards that run downstream of
/// preparation are memory backstops and size themselves with
/// [`EmbeddingModel::max_instruction_bytes`]; they are not this check.
pub(crate) fn validate_texts(texts: &[String]) -> Result<()> {
    #[cfg(test)]
    VALIDATE_TEXTS_CALLS.set(VALIDATE_TEXTS_CALLS.get() + 1);
    validate_texts_bounded(texts, MAX_TEXT_BYTES)
}

#[cfg(all(test, feature = "service"))]
pub(crate) fn reset_validate_texts_calls() {
    VALIDATE_TEXTS_CALLS.set(0);
}

#[cfg(all(test, feature = "service"))]
pub(crate) fn validate_texts_calls() -> usize {
    VALIDATE_TEXTS_CALLS.get()
}

/// Shared body of the caller-text contract check and the prepared-text backstop.
///
/// `max_bytes` is [`MAX_TEXT_BYTES`] on caller text, and that value plus the
/// model's longest instruction on text that has already been prepared. The
/// reported `max` is `max_bytes` so an error names the bound that actually
/// rejected the input rather than a constant the caller cannot relate to.
pub(crate) fn validate_texts_bounded<T: AsRef<str>>(texts: &[T], max_bytes: usize) -> Result<()> {
    if texts.is_empty() {
        return Err(EmbedError::InvalidInput("no texts provided".into()));
    }
    if texts.len() > DEFAULT_MAX_BATCH_SIZE {
        return Err(EmbedError::InvalidInput(format!(
            "batch size {} exceeds maximum {}",
            texts.len(),
            DEFAULT_MAX_BATCH_SIZE
        )));
    }
    for text in texts {
        let text = text.as_ref();
        if text.len() > max_bytes {
            return Err(EmbedError::TextTooLong {
                length: text.len(),
                max: max_bytes,
            });
        }
    }
    Ok(())
}

/// **Stable**: token counts for one input text, measured on the sequence the model sees.
///
/// Special tokens and any role instruction are counted, because they occupy the model's
/// window. `before_truncation` is the length the sequence would have without a limit and
/// `embedded` is the length the model actually consumed, so `embedded` never exceeds it.
/// The limit is the one the loaded model applies, which can differ from
/// [`EmbeddingModel::max_input_tokens`].
///
/// See [`docs/service.md`](../../docs/service.md#token-counts-and-truncation-reports) for how
/// each native model family produces the counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct TokenCount {
    /// Sequence length before any length limit was applied.
    pub before_truncation: usize,
    /// Sequence length the model embedded. At most `before_truncation`.
    pub embedded: usize,
}

impl TokenCount {
    /// **Stable**: builds a count for implementations of
    /// [`EmbeddingService::count_tokens`] and [`EmbeddingService::embed_with_report`].
    ///
    /// `embedded` must not exceed `before_truncation`.
    #[inline]
    pub const fn new(before_truncation: usize, embedded: usize) -> Self {
        Self {
            before_truncation,
            embedded,
        }
    }

    /// **Stable**: whether the model embedded only a prefix of the input.
    #[inline]
    pub const fn truncated(&self) -> bool {
        self.embedded < self.before_truncation
    }
}

/// Processor that ran an embedding model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingBackend {
    /// CPU transformer forward.
    Cpu,
    /// Metal transformer forward.
    Metal,
}

/// **Stable**: embeddings returned together with a per-input token report.
///
/// See [`EmbeddingService::embed_with_report`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EmbeddingsWithReport {
    /// One embedding per input, in input order. Identical to what
    /// [`EmbeddingService::embed_with_role`] returns for the same request.
    pub embeddings: Vec<Vec<f32>>,
    /// One token count per input, in input order, same length as `embeddings`.
    pub token_counts: Vec<TokenCount>,
    /// Processor that ran this entire batch, when known. Absent for cached or unreported results.
    pub backend: Option<EmbeddingBackend>,
}

impl EmbeddingsWithReport {
    /// **Stable**: pairs embeddings with their token counts, one count per embedding.
    pub fn new(embeddings: Vec<Vec<f32>>, token_counts: Vec<TokenCount>) -> Self {
        Self {
            embeddings,
            token_counts,
            backend: None,
        }
    }
}

/// A canonical v1 vector-space ID. Header mode misses header-preserving weight edits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorSpaceId(std::sync::Arc<str>);

impl VectorSpaceId {
    /// Opaque ID including the evidence mode. Full is the default.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Evidence bound to the returned vectors and their effective output policy.
#[derive(Clone, Debug, Default)]
pub enum BatchIdentity {
    /// All rows share this known recipe. Header IDs omit weight-data digests.
    Known(VectorSpaceId),
    /// At least one row lacks evidence or the bindings disagree.
    #[default]
    Unavailable,
}

impl BatchIdentity {
    /// Two missing identities never establish compatibility.
    pub fn known_match(&self, other: &Self) -> bool {
        matches!((self, other), (Self::Known(a), Self::Known(b)) if a == b)
    }
}

/// One role-aware batch and the identity established for those exact rows.
#[derive(Clone, Debug)]
pub struct EmbeddingsWithIdentity {
    /// Vectors in input order.
    pub embeddings: Vec<Vec<f32>>,
    /// Empty batches and unproven producers have no known identity.
    pub identity: BatchIdentity,
}

enum ValidatedTextBatchInner<'a> {
    // Only native services construct these; the public delegation hook retains their readers.
    #[cfg_attr(not(feature = "service"), allow(dead_code))]
    Contiguous(&'a [String]),
    #[cfg_attr(not(feature = "service"), allow(dead_code))]
    Borrowed(&'a [&'a str]),
}

/// Internal capability proving the caller-text request bounds were checked.
///
/// The constructors are crate-private, so external callers cannot manufacture
/// this capability to bypass [`EmbeddingService`] input validation.
#[doc(hidden)]
pub struct ValidatedTextBatch<'a> {
    inner: ValidatedTextBatchInner<'a>,
}

impl<'a> ValidatedTextBatch<'a> {
    #[cfg(feature = "service")]
    pub(in crate::service) fn new(texts: &'a [String]) -> Result<Self> {
        validate_texts(texts)?;
        Ok(Self {
            inner: ValidatedTextBatchInner::Contiguous(texts),
        })
    }

    #[cfg(feature = "service")]
    pub(in crate::service) fn borrowed_subset<'b>(
        &'b self,
        texts: &'b [&'b str],
    ) -> ValidatedTextBatch<'b> {
        ValidatedTextBatch {
            inner: ValidatedTextBatchInner::Borrowed(texts),
        }
    }

    pub(in crate::service) fn len(&self) -> usize {
        match self.inner {
            ValidatedTextBatchInner::Contiguous(texts) => texts.len(),
            ValidatedTextBatchInner::Borrowed(texts) => texts.len(),
        }
    }

    pub(in crate::service) fn get(&self, index: usize) -> &str {
        match self.inner {
            ValidatedTextBatchInner::Contiguous(texts) => texts[index].as_str(),
            ValidatedTextBatchInner::Borrowed(texts) => texts[index],
        }
    }

    fn strings(&self) -> std::borrow::Cow<'a, [String]> {
        match self.inner {
            ValidatedTextBatchInner::Contiguous(texts) => std::borrow::Cow::Borrowed(texts),
            ValidatedTextBatchInner::Borrowed(_) => {
                std::borrow::Cow::Owned(self.to_owned_with_prefix(None))
            }
        }
    }

    #[cfg(feature = "service")]
    pub(in crate::service) fn borrowed(&self) -> Option<&'a [&'a str]> {
        match self.inner {
            ValidatedTextBatchInner::Contiguous(_) => None,
            ValidatedTextBatchInner::Borrowed(texts) => Some(texts),
        }
    }

    pub(in crate::service) fn to_owned_with_prefix(&self, prefix: Option<&str>) -> Vec<String> {
        (0..self.len())
            .map(|index| {
                let text = self.get(index);
                match prefix {
                    None => text.to_owned(),
                    Some(prefix) => {
                        let mut prepared = String::with_capacity(prefix.len() + text.len());
                        prepared.push_str(prefix);
                        prepared.push_str(text);
                        prepared
                    }
                }
            })
            .collect()
    }
}

/// **Stable**: external consumers may depend on this; breaking changes require a SemVer bump.
///
/// Async interface for producing one embedding per input text.
///
/// See [`docs/service.md`](../../docs/service.md#trait-api-details) for role handling and implementation requirements.
pub trait EmbeddingService: Send + Sync {
    /// **Stable**: generate embeddings for multiple texts.
    ///
    /// Returns a vector of embeddings, one for each input text, in the same order.
    /// Applies no role-specific prompt prefix (equivalent to `Generic` role).
    /// Use [`EmbeddingService::embed_query`] / [`EmbeddingService::embed_passage`]
    /// for asymmetric retrieval models.
    fn embed<'s: 'f, 't: 'f, 'f>(
        &'s self,
        texts: &'t [String],
        model: EmbeddingModel,
    ) -> ServiceFuture<'f, Vec<Vec<f32>>>
    where
        Self: 'f;

    /// **Stable**: generate an embedding for a single text.
    ///
    /// This is a convenience method that calls `embed` with a single-element slice.
    fn embed_one<'s: 'f, 't: 'f, 'f>(
        &'s self,
        text: &'t str,
        model: EmbeddingModel,
    ) -> ServiceFuture<'f, Vec<f32>>
    where
        Self: 'f,
    {
        Box::pin(async move {
            let mut rows = self.embed(&[text.to_owned()], model).await?;
            if rows.len() > 1 {
                return Err(EmbedError::Internal("expected one embedding".into()));
            }
            rows.pop()
                .ok_or_else(|| EmbedError::Internal("no embedding generated".into()))
        })
    }

    /// **Stable**: embed texts under a retrieval role, applying that role's instruction.
    ///
    /// The published length cap applies to the text the caller supplies, so this
    /// validates first and prepends the instruction second. Doing it the other
    /// way round charges the caller for bytes the service itself added, which
    /// rejects text that is within the documented limit.
    ///
    /// Implementors that enforce a text-length cap inside [`EmbeddingService::embed`]
    /// receive prepared text here, which is longer than the caller's by up to
    /// [`EmbeddingModel::max_instruction_bytes`]. Size that guard accordingly, or
    /// override this method to reach the backend without passing through it.
    ///
    /// See [`docs/service.md`](../../docs/service.md#trait-api-details) for role and cache behavior.
    fn embed_with_role<'s: 'f, 't: 'f, 'f>(
        &'s self,
        texts: &'t [String],
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> ServiceFuture<'f, Vec<Vec<f32>>>
    where
        Self: 'f,
    {
        Box::pin(async move {
            validate_texts(texts)?;
            let prepared = apply_prefix(texts, role.instruction(model));
            self.embed(&prepared, model).await
        })
    }

    /// Embed with the identity of this batch. Existing role overrides run once
    /// and require no identity support. Full is the native default. Explicit
    /// Header mode cannot detect header-preserving weight changes.
    fn embed_with_identity<'s: 'f, 't: 'f, 'f>(
        &'s self,
        texts: &'t [String],
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> ServiceFuture<'f, EmbeddingsWithIdentity>
    where
        Self: 'f,
    {
        Box::pin(async move {
            Ok(EmbeddingsWithIdentity {
                embeddings: self.embed_with_role(texts, model, role).await?,
                identity: BatchIdentity::Unavailable,
            })
        })
    }

    /// Delegate a validated subset without requiring a second caller-text scan.
    #[doc(hidden)]
    fn embed_with_identity_prevalidated<'s: 'f, 't: 'f, 'f>(
        &'s self,
        texts: ValidatedTextBatch<'t>,
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> ServiceFuture<'f, EmbeddingsWithIdentity>
    where
        Self: 'f,
    {
        Box::pin(async move {
            self.embed_with_identity(&texts.strings(), model, role)
                .await
        })
    }

    /// Reject cached evidence unless this producer can confirm the same policy.
    /// Never use a current identity to label an earlier, unproven embedding.
    #[doc(hidden)]
    fn confirms_identity(
        &self,
        _model: EmbeddingModel,
        _role: EmbeddingRole,
        _id: &VectorSpaceId,
    ) -> bool {
        false
    }

    /// Internal delegation hook for caller text already checked against the public bounds.
    ///
    /// External callers cannot construct [`ValidatedTextBatch`]. The default
    /// preserves external implementors' role overrides by delegating through
    /// [`EmbeddingService::embed_with_role`].
    #[doc(hidden)]
    fn embed_with_role_prevalidated<'s: 'f, 't: 'f, 'f>(
        &'s self,
        texts: ValidatedTextBatch<'t>,
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> ServiceFuture<'f, Vec<Vec<f32>>>
    where
        Self: 'f,
    {
        Box::pin(async move { self.embed_with_role(&texts.strings(), model, role).await })
    }

    /// **Stable**: count the tokens each text occupies in `model`, without embedding it.
    ///
    /// Validation and the role instruction match [`EmbeddingService::embed_with_role`], so
    /// the counts describe the sequence that call would embed. [`EmbeddingRole::Generic`]
    /// adds no instruction and counts the same text [`EmbeddingService::embed`] sees. Use it
    /// to chunk text before submitting it. The default returns [`EmbedError::Unsupported`].
    ///
    /// See [`docs/service.md`](../../docs/service.md#token-counts-and-truncation-reports) for the count definition.
    fn count_tokens<'s: 'f, 't: 'f, 'f>(
        &'s self,
        texts: &'t [String],
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> ServiceFuture<'f, Vec<TokenCount>>
    where
        Self: 'f,
    {
        Box::pin(async move {
            let _ = (texts, model, role);
            Err(EmbedError::Unsupported(format!(
                "{} does not implement count_tokens",
                self.name()
            )))
        })
    }

    /// **Stable**: embed texts under a retrieval role and report, per input, how many tokens
    /// the model saw.
    ///
    /// The embeddings are identical to those of [`EmbeddingService::embed_with_role`] for the
    /// same request. A caller that bounds input by bytes can read
    /// [`TokenCount::truncated`] to learn that only a prefix was embedded. The default
    /// returns [`EmbedError::Unsupported`].
    ///
    /// See [`docs/service.md`](../../docs/service.md#token-counts-and-truncation-reports) for the count definition.
    fn embed_with_report<'s: 'f, 't: 'f, 'f>(
        &'s self,
        texts: &'t [String],
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> ServiceFuture<'f, EmbeddingsWithReport>
    where
        Self: 'f,
    {
        Box::pin(async move {
            let _ = (texts, model, role);
            Err(EmbedError::Unsupported(format!(
                "{} does not implement embed_with_report",
                self.name()
            )))
        })
    }

    /// **Stable**: embed query texts after applying the model's query instruction.
    ///
    /// See [`docs/service.md`](../../docs/service.md#trait-api-details) for role and cache behavior.
    fn embed_query<'s: 'f, 't: 'f, 'f>(
        &'s self,
        texts: &'t [String],
        model: EmbeddingModel,
    ) -> ServiceFuture<'f, Vec<Vec<f32>>>
    where
        Self: 'f,
    {
        Box::pin(async move {
            self.embed_with_role(texts, model, EmbeddingRole::Query)
                .await
        })
    }

    /// **Stable**: embed passages after applying the model's document instruction.
    ///
    /// See [`docs/service.md`](../../docs/service.md#trait-api-details) for role and cache behavior.
    fn embed_passage<'s: 'f, 't: 'f, 'f>(
        &'s self,
        texts: &'t [String],
        model: EmbeddingModel,
    ) -> ServiceFuture<'f, Vec<Vec<f32>>>
    where
        Self: 'f,
    {
        Box::pin(async move {
            self.embed_with_role(texts, model, EmbeddingRole::Passage)
                .await
        })
    }

    /// **Unstable**: returns the effective configuration used for this model's cache keys.
    ///
    /// See [`docs/service.md`](../../docs/service.md#trait-api-details) for output-dimension behavior.
    fn model_config(&self, model: EmbeddingModel) -> ModelConfig {
        ModelConfig::new(model)
    }

    /// **Stable**: check if the service supports a given model.
    fn supports_model(&self, model: EmbeddingModel) -> bool;

    /// **Stable**: get the name/identifier of this service.
    fn name(&self) -> &'static str;
}

/// Prepends an optional prompt prefix to each text, cloning unchanged inputs when absent.
pub(crate) fn apply_prefix(texts: &[String], prefix: Option<&str>) -> Vec<String> {
    match prefix {
        None => texts.to_vec(),
        Some(p) => texts.iter().map(|t| format!("{p}{t}")).collect(),
    }
}
