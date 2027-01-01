//! Native, pure-Rust embedding service backed by the lattice model-family crates.
//!
//! Model loading is lazy and cancellation-safe; BERT-family and Qwen models take different
//! loading and batching paths. See `docs/service.md` for lifecycle and persistence details.

use super::{
    EmbeddingRole, EmbeddingService, EmbeddingsWithIdentity, EmbeddingsWithReport, MAX_TEXT_BYTES,
    ServiceFuture, TokenCount, ValidatedTextBatch, VectorSpaceId,
};
use crate::error::{EmbedError, Result};
use crate::model::{EmbeddingModel, ModelConfig};
use lattice_inference_core::{info, warn};
use lattice_model_bert::BertModel;
use lattice_model_embeddinggemma2::metal::MetalEmbeddingGemma2State;
use lattice_model_embeddinggemma2::model::EmbeddingGemma2Model;
use lattice_model_qwen3_embedding::QwenModel;
use lattice_tokenizer::EmbeddingTokenCounts;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

mod identity;
mod loading;
#[cfg(all(feature = "wasm", target_arch = "wasm32"))]
pub(crate) use identity::identify_bytes;
pub use identity::{EmbeddingBackend, EmbeddingSpaceIdentity, IdentifiedEmbeddings, IdentityMode};
#[doc(hidden)]
pub use loading::block_on;

#[derive(Clone, Copy)]
struct LoadPolicy {
    mode: IdentityMode,
    ordered_l2: bool,
}

impl From<IdentityMode> for LoadPolicy {
    fn from(mode: IdentityMode) -> Self {
        Self {
            mode,
            ordered_l2: false,
        }
    }
}

/// Loaded model: BERT-family (encoder), Qwen (decoder) or EmbeddingGemma 2 (bidirectional Gemma encoder).
enum LoadedModel {
    Bert {
        model: Arc<BertModel>,
        identity: std::result::Result<EmbeddingSpaceIdentity, String>,
    },
    Qwen {
        model: Arc<QwenModel>,
        identity: std::result::Result<EmbeddingSpaceIdentity, String>,
    },
    EmbeddingGemma2 {
        model: Arc<EmbeddingGemma2Model>,
        output_dim: Option<usize>,
        identity: std::result::Result<EmbeddingSpaceIdentity, String>,
        /// Metal text forward, present when this build has Metal and the state built at load.
        metal: Option<Box<Mutex<MetalEmbeddingGemma2State>>>,
    },
}

// Wrapped model types provide the required thread-safety — see docs/service.md.

impl LoadedModel {
    fn encode_batch(&self, texts: &[&str]) -> std::result::Result<Vec<Vec<f32>>, String> {
        self.encode_batch_on(texts)
            .map(|(embeddings, _)| embeddings)
    }

    /// As [`LoadedModel::encode_batch`], with the backend that ran the transformer forward
    /// for the whole batch, or None when the model does not report it.
    fn encode_batch_on(
        &self,
        texts: &[&str],
    ) -> std::result::Result<(Vec<Vec<f32>>, Option<EmbeddingBackend>), String> {
        match self {
            LoadedModel::Bert { model, .. } => Ok((
                model.encode_batch(texts).map_err(|e| e.to_string())?,
                Some(EmbeddingBackend::Cpu),
            )),
            // Cache-aware; on CPU the cache misses run as packed forwards.
            LoadedModel::Qwen { model: m, .. } => {
                Ok((m.encode_batch(texts).map_err(|e| e.to_string())?, None))
            }
            LoadedModel::EmbeddingGemma2 {
                model,
                output_dim,
                metal,
                ..
            } => {
                let ids = texts
                    .iter()
                    .map(|text| model.tokenize(text))
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?;
                let width = output_dim.unwrap_or_else(|| model.dimensions());
                let (embeddings, backend) = gemma_encode_ids(model, metal.as_deref(), &ids, width)?;
                Ok((embeddings, Some(backend)))
            }
        }
    }

    /// Token counts per text, from the tokenizer's own pre-truncation length.
    fn count_batch(&self, texts: &[&str]) -> std::result::Result<Vec<TokenCount>, String> {
        match self {
            LoadedModel::Bert { model, .. } => Ok(texts
                .iter()
                .map(|text| token_count(model.embedding_token_counts(text)))
                .collect()),
            LoadedModel::Qwen { model: m, .. } => Ok(texts
                .iter()
                .map(|text| token_count(m.embedding_token_counts(text)))
                .collect()),
            LoadedModel::EmbeddingGemma2 { model, .. } => texts
                .iter()
                .map(|text| {
                    model
                        .tokenize_with_counts(text)
                        .map(|(_, counts)| token_count(counts))
                        .map_err(|e| e.to_string())
                })
                .collect(),
        }
    }

    /// Embeddings from the same computation as [`LoadedModel::encode_batch`], plus counts.
    ///
    /// BERT and EmbeddingGemma 2 report counts from the inputs they encode.
    /// Qwen still counts separately because its cache accepts text.
    fn encode_batch_with_report(
        &self,
        texts: &[&str],
    ) -> std::result::Result<(Vec<Vec<f32>>, Vec<TokenCount>), String> {
        match self {
            LoadedModel::Bert { model, .. } => {
                let mut counts = Vec::with_capacity(texts.len());
                let vectors = model
                    .encode_batch_reporting(texts, |input| {
                        counts.push(token_count(input));
                        Ok(())
                    })
                    .map_err(|e| e.to_string())?;
                Ok((vectors, counts))
            }
            LoadedModel::Qwen { .. } => {
                let counts = self.count_batch(texts)?;
                Ok((self.encode_batch(texts)?, counts))
            }
            LoadedModel::EmbeddingGemma2 {
                model,
                output_dim,
                metal,
                ..
            } => {
                let mut batch = Vec::with_capacity(texts.len());
                let mut counts = Vec::with_capacity(texts.len());
                for text in texts {
                    let (ids, text_counts) = model
                        .tokenize_with_counts(text)
                        .map_err(|e| e.to_string())?;
                    batch.push(ids);
                    counts.push(token_count(text_counts));
                }
                let width = output_dim.unwrap_or_else(|| model.dimensions());
                let (embeddings, _) = gemma_encode_ids(model, metal.as_deref(), &batch, width)?;
                Ok((embeddings, counts))
            }
        }
    }

    fn cache_size(&self) -> usize {
        match self {
            LoadedModel::Qwen { model: m, .. } => m.cache_size(),
            _ => 0,
        }
    }
}

/// Embeds the tokenized `batch` at `width` through packed forward passes: on Metal when `metal`
/// is present, otherwise on the CPU. A failed Metal batch is logged and the whole batch runs
/// again on the CPU, so the returned backend names the one that produced every vector.
fn gemma_encode_ids(
    model: &EmbeddingGemma2Model,
    metal: Option<&Mutex<MetalEmbeddingGemma2State>>,
    batch: &[Vec<u32>],
    width: usize,
) -> std::result::Result<(Vec<Vec<f32>>, EmbeddingBackend), String> {
    if let Some(metal) = metal {
        let mut state = metal
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match model.encode_ids_batch_metal(&mut state, batch, width) {
            Ok(embeddings) => return Ok((embeddings, EmbeddingBackend::Metal)),
            Err(e) => warn!("EmbeddingGemma 2 Metal batch failed, running it on the CPU: {e}"),
        }
    }
    model
        .encode_ids_batch(batch, width)
        .map(|embeddings| (embeddings, EmbeddingBackend::Cpu))
        .map_err(|e| e.to_string())
}

/// The Metal text state for `model`, or None when it does not build; the CPU then serves
/// every request.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn gemma_metal_state(
    model: &EmbeddingGemma2Model,
) -> Option<Box<Mutex<MetalEmbeddingGemma2State>>> {
    match MetalEmbeddingGemma2State::new(model) {
        Ok(state) => Some(Box::new(Mutex::new(state))),
        Err(e) => {
            warn!("EmbeddingGemma 2 Metal state unavailable, using the CPU: {e}");
            None
        }
    }
}

/// Without macOS and the `metal-gpu` feature there is no Metal state; the CPU serves every
/// request.
#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
fn gemma_metal_state(
    _model: &EmbeddingGemma2Model,
) -> Option<Box<Mutex<MetalEmbeddingGemma2State>>> {
    None
}

fn token_count(counts: EmbeddingTokenCounts) -> TokenCount {
    TokenCount::new(counts.before_truncation, counts.embedded)
}

/// Borrowed views of the prepared texts: the instruction-prefixed copies when a role added
/// one, otherwise the caller's own text.
fn prepared_views<'a>(
    texts: &'a ValidatedTextBatch<'_>,
    prefixed: Option<&'a [String]>,
) -> Vec<&'a str> {
    match prefixed {
        Some(prefixed) => prefixed.iter().map(String::as_str).collect(),
        None => (0..texts.len()).map(|index| texts.get(index)).collect(),
    }
}

/// **Unstable**: model-loading API still evolving; signature may change as lattice-inference matures.
///
/// Pure-Rust local embedding service for one BERT-family or Qwen model configuration.
///
/// It memoizes the load result independently of cancellation.
/// See [`docs/service.md`](../../docs/service.md#nativeembeddingservice-implementation-notes) for loading and architecture details.
pub struct NativeEmbeddingService {
    model: Arc<OnceLock<std::result::Result<LoadedModel, String>>>,
    model_config: ModelConfig,
    identity_mode: IdentityMode,
    initialization_started: AtomicBool,
    loading: loading::Loading,
    model_directory: Option<std::path::PathBuf>,
    restore_saved_embeddings: bool,
}

impl Default for NativeEmbeddingService {
    fn default() -> Self {
        Self::new()
    }
}

const LATTICE_EMBED_DIM: &str = "LATTICE_EMBED_DIM";

fn model_config_from_env(model: EmbeddingModel) -> Result<ModelConfig> {
    let output_dim = match std::env::var(LATTICE_EMBED_DIM) {
        Ok(raw) if raw.trim().is_empty() => None,
        Ok(raw) => {
            let dim = raw.trim().parse::<usize>().map_err(|e| {
                EmbedError::InvalidInput(format!("invalid {LATTICE_EMBED_DIM}={raw:?}: {e}"))
            })?;
            Some(dim)
        }
        Err(std::env::VarError::NotPresent) => None,
        Err(e) => {
            return Err(EmbedError::InvalidInput(format!(
                "invalid {LATTICE_EMBED_DIM}: {e}"
            )));
        }
    };
    ModelConfig::try_new(model, output_dim)
}

impl NativeEmbeddingService {
    /// **Unstable**: constructor signature may change; use `EmbeddingService` trait for stable API.
    pub fn new() -> Self {
        Self::with_model(EmbeddingModel::default())
    }

    /// **Unstable**: constructor signature may change; use `EmbeddingService` trait for stable API.
    pub fn with_model(model_type: EmbeddingModel) -> Self {
        Self::from_config(ModelConfig::new(model_type))
    }

    /// **Unstable**: lazily load the requested model from this exact directory.
    ///
    /// Construction skips environment lookup. Qwen can still restore embeddings
    /// that [`Self::save_cache`] wrote for the same files and settings.
    pub fn with_model_directory(
        model: EmbeddingModel,
        directory: impl Into<std::path::PathBuf>,
    ) -> Self {
        Self {
            model_directory: Some(directory.into()),
            ..Self::with_model(model)
        }
    }

    /// **Unstable**: skip persistent Qwen cache restoration on load.
    ///
    /// In-memory reuse and explicit [`Self::save_cache`] remain available.
    /// Returns [`EmbedError::InvalidInput`] if loading has started, even if
    /// the caller cancelled its wait or loading failed.
    pub fn without_saved_embeddings(mut self) -> Result<Self> {
        if self.initialization_started.load(Ordering::Acquire) || self.model.get().is_some() {
            return Err(EmbedError::InvalidInput(
                "saved embeddings must be disabled before loading".into(),
            ));
        }
        self.restore_saved_embeddings = false;
        Ok(self)
    }

    fn from_config(model_config: ModelConfig) -> Self {
        Self {
            model: Arc::new(OnceLock::new()),
            model_config,
            identity_mode: IdentityMode::Full,
            initialization_started: AtomicBool::new(false),
            loading: loading::Loading::default(),
            model_directory: None,
            restore_saved_embeddings: true,
        }
    }

    /// **Unstable**: create with explicit model config (model + optional MRL truncation dim).
    pub fn with_model_config(model_config: ModelConfig) -> Result<Self> {
        model_config.validate()?;
        Ok(Self::from_config(model_config))
    }

    /// **Unstable**: create with model config read from `LATTICE_EMBED_DIM` env var.
    pub fn with_model_from_env(model_type: EmbeddingModel) -> Result<Self> {
        model_config_from_env(model_type).map(Self::from_config)
    }

    /// **Unstable**: persistence API may be moved to a separate manager type.
    ///
    /// Writes the embeddings that the loaded Qwen model holds and returns their
    /// count. Only a model with the same [`IdentityMode::Full`] identity reads
    /// them back. Returns `0` if nothing is loaded or the model has no such identity.
    pub fn save_cache(&self) -> Result<usize> {
        let Some(Ok(model)) = self.model.get() else {
            return Ok(0);
        };
        match model {
            LoadedModel::Qwen { model: m, identity } => {
                let Some(path) =
                    saved_embeddings_path(self.model_config.model, m.dimensions(), identity)
                else {
                    warn!(
                        "Qwen embeddings not saved: the model was loaded without a full identity"
                    );
                    return Ok(0);
                };
                m.cache_save(&path)
                    .map_err(|e| EmbedError::InferenceFailed(e.to_string()))
            }
            _ => Ok(0),
        }
    }

    /// **Unstable**: internal diagnostic; may be removed or moved to metrics.
    pub fn cache_size(&self) -> usize {
        self.model
            .get()
            .and_then(|r| r.as_ref().ok())
            .map(LoadedModel::cache_size)
            .unwrap_or(0)
    }

    /// Loads this service with ordered binary64 L2 normalization.
    ///
    /// Set the directory, output width and identity mode before calling this method.
    /// Recreate any stored embeddings when changing normalization. The forward pass
    /// can still depend on the backend and CPU instruction set.
    ///
    /// # Errors
    ///
    /// Rejects an earlier load attempt, including a cancelled or failed one, and
    /// propagates model loading errors.
    pub async fn load_with_ordered_l2(self) -> Result<Self> {
        if self.initialization_started.load(Ordering::Acquire) || self.model.get().is_some() {
            return Err(EmbedError::InvalidInput(
                "normalization must be selected before loading".into(),
            ));
        }
        self.load(LoadPolicy {
            mode: self.identity_mode,
            ordered_l2: true,
        })
        .await?;
        Ok(self)
    }

    /// **Unstable**: preload the model without performing an encode pass.
    ///
    /// Returns the same loading errors as the first `embed` call.
    /// See [`docs/service.md`](../../docs/service.md#nativeembeddingservice-implementation-notes) for preload behavior.
    pub async fn ensure_loaded(&self) -> Result<()> {
        self.ensure_model().await.map(|_| ())
    }

    async fn ensure_model(&self) -> Result<&LoadedModel> {
        self.load(self.identity_mode.into()).await
    }

    /// Ensures the shared model load has completed.
    ///
    /// See [`docs/service.md`](../../docs/service.md#nativeembeddingservice-implementation-notes) for the cancellation invariant.
    async fn load(&self, policy: LoadPolicy) -> Result<&LoadedModel> {
        loop {
            if let Some(result) = self.model.get() {
                return result
                    .as_ref()
                    .map_err(|e| EmbedError::ModelInitialization(e.clone()));
            }

            // The shared lock outlives a cancelled caller — see docs/service.md.
            self.initialization_started.store(true, Ordering::Release);
            let model_lock = self.model.clone();
            let model_config = self.model_config;
            let model_directory = self.model_directory.clone();
            let restore_saved_embeddings = self.restore_saved_embeddings;

            self.loading
                .run(move || {
                    model_lock.get_or_init(|| {
                        load_model_sync(
                            model_config,
                            policy,
                            model_directory.as_deref(),
                            restore_saved_embeddings,
                        )
                    });
                })
                .await
                .map_err(EmbedError::ModelInitialization)?;
        }
    }

    /// Encodes text that has already been prepared, meaning any retrieval
    /// instruction is applied and the caller-facing contract is checked.
    ///
    /// The length bound here is a memory backstop, not the published cap: it
    /// admits the caller's allowance plus whatever instruction this model
    /// prepends, which is zero bytes for symmetric models.
    async fn encode_prepared(
        &self,
        texts: &[&str],
        model: EmbeddingModel,
    ) -> Result<Vec<Vec<f32>>> {
        self.check_prepared(texts, model)?;

        let loaded = self.ensure_model().await?;
        loaded
            .encode_batch(texts)
            .map_err(EmbedError::InferenceFailed)
    }

    /// The checks `encode_prepared` makes before it touches the model, for the count and
    /// report paths.
    fn check_prepared(&self, texts: &[&str], model: EmbeddingModel) -> Result<()> {
        if model != self.model_config.model {
            return Err(EmbedError::InvalidInput(format!(
                "requested model {:?} but this service is loaded with {:?}",
                model, self.model_config.model
            )));
        }
        super::validate_texts_bounded(
            texts,
            MAX_TEXT_BYTES.saturating_add(model.max_instruction_bytes()),
        )
    }

    async fn with_prepared<T>(
        &self,
        texts: ValidatedTextBatch<'_>,
        model: EmbeddingModel,
        role: EmbeddingRole,
        run: impl FnOnce(&LoadedModel, &[&str]) -> Result<T>,
    ) -> Result<T> {
        let prefixed = role
            .instruction(model)
            .map(|prefix| texts.to_owned_with_prefix(Some(prefix)));
        let views = prepared_views(&texts, prefixed.as_deref());
        self.check_prepared(&views, model)?;
        run(self.ensure_model().await?, &views)
    }

    async fn encode_prevalidated_with_role(
        &self,
        texts: ValidatedTextBatch<'_>,
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> Result<Vec<Vec<f32>>> {
        let prefix = role.instruction(model);
        if prefix.is_none()
            && let Some(borrowed) = texts.borrowed()
        {
            return self.encode_prepared(borrowed, model).await;
        }

        let prepared = prefix.map(|prefix| texts.to_owned_with_prefix(Some(prefix)));
        self.encode_prepared(&prepared_views(&texts, prepared.as_deref()), model)
            .await
    }
}

/// Synchronous model loading (runs on blocking thread pool).
fn load_model_sync(
    model_config: ModelConfig,
    policy: LoadPolicy,
    directory: Option<&std::path::Path>,
    restore_saved_embeddings: bool,
) -> std::result::Result<LoadedModel, String> {
    if matches!(
        model_config.model,
        EmbeddingModel::Qwen3Embedding0_6B | EmbeddingModel::Qwen3Embedding4B
    ) {
        return load_qwen_model(model_config, policy, directory, restore_saved_embeddings);
    }
    let mode = policy.mode;
    load_model_sync_with_bert_acquisition(
        model_config,
        policy,
        directory,
        |model_name| {
            if identity::identity_family(model_config.model) == identity::IdentityFamily::BertSmall
            {
                let mode = identity::weight_mode(mode);
                match directory {
                    Some(dir) => BertModel::from_directory_with_digest_mode(dir, mode, &mut |_| {}),
                    None => BertModel::from_pretrained_with_digest_mode(model_name, mode),
                }
                .map_err(|e| e.to_string())
            } else if identity::identity_family(model_config.model)
                == identity::IdentityFamily::BertFull
            {
                match (mode, directory) {
                    (IdentityMode::Full, Some(dir)) => BertModel::from_directory_with_digest_mode(
                        dir,
                        identity::weight_mode(mode),
                        &mut |_| {},
                    ),
                    (IdentityMode::Full, None) => BertModel::from_pretrained_with_digest_mode(
                        model_name,
                        identity::weight_mode(mode),
                    ),
                    (IdentityMode::Header, Some(dir)) => BertModel::from_directory(dir),
                    (IdentityMode::Header, None) => BertModel::from_pretrained(model_name),
                }
                .map_err(|e| e.to_string())
            } else {
                BertModel::from_pretrained(model_name).map_err(|e| e.to_string())
            }
        },
        identity::identify,
    )
}

/// `max_seq_length` of the paraphrase-multilingual-MiniLM-L12-v2 sentence-transformers
/// configuration. Its native identity names vectors of inputs truncated at this length, so
/// a change here changes the vectors and needs a new identity version.
const PARAPHRASE_MULTILINGUAL_REFERENCE_INPUT_LIMIT: usize = 128;

/// `max_seq_length` of the all-MiniLM-L6-v2 sentence-transformers configuration, below the
/// model's 512 positions. Its native identity names vectors of inputs truncated at this
/// length, so a change here changes the vectors and needs a new identity version.
const ALL_MINILM_L6_V2_REFERENCE_INPUT_LIMIT: usize = 256;

/// Input length limit of the model's reference implementation where it is below the
/// limit the native tokenizer loads with. A longer input is truncated to it.
fn reference_input_limit(model: EmbeddingModel) -> Option<usize> {
    match model {
        EmbeddingModel::ParaphraseMultilingualMiniLmL12V2 => {
            Some(PARAPHRASE_MULTILINGUAL_REFERENCE_INPUT_LIMIT)
        }
        EmbeddingModel::AllMiniLmL6V2 => Some(ALL_MINILM_L6_V2_REFERENCE_INPUT_LIMIT),
        _ => None,
    }
}

fn load_model_sync_with_bert_acquisition(
    model_config: ModelConfig,
    policy: impl Into<LoadPolicy>,
    directory: Option<&std::path::Path>,
    acquire_bert: impl FnOnce(&str) -> std::result::Result<BertModel, String>,
    identify: impl FnOnce(
        &BertModel,
        IdentityMode,
    ) -> std::result::Result<EmbeddingSpaceIdentity, String>,
) -> std::result::Result<LoadedModel, String> {
    let policy = policy.into();
    let mode = policy.mode;
    match model_config.model {
        EmbeddingModel::BgeSmallEnV15
        | EmbeddingModel::BgeBaseEnV15
        | EmbeddingModel::BgeLargeEnV15
        | EmbeddingModel::MultilingualE5Small
        | EmbeddingModel::MultilingualE5Base
        | EmbeddingModel::AllMiniLmL6V2
        | EmbeddingModel::ParaphraseMultilingualMiniLmL12V2 => {
            let model_name = model_config.model.to_string();
            info!(model = %model_name, "loading native BERT embedding model");
            let mut bert = acquire_bert(&model_name)?;
            if policy.ordered_l2 {
                bert = bert.with_ordered_l2();
            }
            // Route each model family through its correct pooling strategy.
            // BGE uses CLS pooling; E5 and MiniLM use mean pooling.
            if let Some(pooling) = model_config.model.bert_pooling() {
                bert.set_pooling(pooling);
            }
            if let Some(limit) = reference_input_limit(model_config.model) {
                bert.limit_input_tokens(limit).map_err(|e| e.to_string())?;
            }
            let identity = match model_config.model {
                EmbeddingModel::BgeSmallEnV15 => identify(&bert, mode),
                EmbeddingModel::BgeBaseEnV15 | EmbeddingModel::BgeLargeEnV15 => {
                    identity::identify_bge_variant(&bert, mode, model_config.model)
                }
                EmbeddingModel::MultilingualE5Small | EmbeddingModel::MultilingualE5Base => {
                    identity::identify_e5(&bert, mode, model_config.model)
                }
                EmbeddingModel::AllMiniLmL6V2
                | EmbeddingModel::ParaphraseMultilingualMiniLmL12V2 => {
                    identity::identify_minilm(&bert, mode, model_config.model)
                }
                _ => Ok(EmbeddingSpaceIdentity::Unavailable),
            };
            Ok(LoadedModel::Bert {
                model: Arc::new(bert),
                identity,
            })
        }
        EmbeddingModel::EmbeddingGemma2 => {
            load_embeddinggemma2_model(model_config, policy, directory)
        }
        other => Err(format!("unsupported model: {other:?}")),
    }
}

fn load_qwen_model(
    model_config: ModelConfig,
    policy: impl Into<LoadPolicy>,
    directory: Option<&std::path::Path>,
    restore_saved_embeddings: bool,
) -> std::result::Result<LoadedModel, String> {
    model_config.validate().map_err(|e| e.to_string())?;
    let policy = policy.into();
    let mode = policy.mode;
    let model_type = model_config.model;
    let model_name = model_type.to_string();
    info!(
        model = %model_name,
        output_dim = ?model_config.output_dim,
        "loading Qwen embedding model"
    );
    let model_dir = match directory {
        Some(directory) => directory.to_path_buf(),
        None => snapshot_model_dir(model_type)?,
    };
    let mut model = if mode == IdentityMode::Full {
        QwenModel::from_directory_with_full_report(&model_dir)
    } else {
        QwenModel::from_directory(&model_dir)
    }
    .map_err(|e| e.to_string())?;
    let hidden = model.config().hidden_size;
    if let Some(width) = model_config.output_dim
        && width > hidden
    {
        return Err(format!(
            "embedding output dimension {width} exceeds checkpoint hidden size {hidden} for {model_name}"
        ));
    }
    model.set_output_dim(model_config.output_dim);
    if policy.ordered_l2 {
        model = model.with_ordered_l2();
    }
    let identity = identity::identify_qwen(&model, model_type, mode);
    if restore_saved_embeddings {
        restore_qwen_cache(&model, model_type, &identity);
    }
    Ok(LoadedModel::Qwen {
        model: Arc::new(model),
        identity,
    })
}

fn restore_qwen_cache(
    model: &QwenModel,
    model_type: EmbeddingModel,
    identity: &std::result::Result<EmbeddingSpaceIdentity, String>,
) {
    let Some(path) = saved_embeddings_path(model_type, model.dimensions(), identity) else {
        return;
    };
    match model.cache_load(&path) {
        Ok(0) => {}
        Ok(n) => info!(entries = n, path = %path.display(), "loaded embedding cache"),
        Err(e) => {
            warn!(path = %path.display(), error = %e, "embedding cache failed integrity check, ignoring (will regenerate on next save)");
        }
    }
}

fn load_embeddinggemma2_model(
    model_config: ModelConfig,
    policy: LoadPolicy,
    directory: Option<&std::path::Path>,
) -> std::result::Result<LoadedModel, String> {
    model_config.validate().map_err(|e| e.to_string())?;
    info!(
        output_dim = ?model_config.output_dim,
        "loading EmbeddingGemma 2 embedding model"
    );
    let model_dir = match directory {
        Some(directory) => directory.to_path_buf(),
        None => snapshot_model_dir(EmbeddingModel::EmbeddingGemma2)?,
    };
    let mode = policy.mode;
    let mut model = if mode == IdentityMode::Full {
        EmbeddingGemma2Model::from_model_dir_with_full_report(&model_dir, &mut |_| {})
    } else {
        EmbeddingGemma2Model::from_model_dir(&model_dir)
    }
    .map_err(|e| e.to_string())?;
    if policy.ordered_l2 {
        model = model.with_ordered_l2();
    }
    let identity = identity::identify_gemma(&model, model_config.output_dim, mode);
    let metal = gemma_metal_state(&model);
    Ok(LoadedModel::EmbeddingGemma2 {
        model: Arc::new(model),
        output_dim: model_config.output_dim,
        identity,
        metal,
    })
}

/// Locate an encoder without installing through a user override.
fn snapshot_model_dir(model: EmbeddingModel) -> std::result::Result<std::path::PathBuf, String> {
    let key = match model {
        EmbeddingModel::Qwen3Embedding0_6B | EmbeddingModel::Qwen3Embedding4B => {
            "LATTICE_QWEN_MODEL_DIR"
        }
        EmbeddingModel::EmbeddingGemma2 => "LATTICE_EMBEDDINGGEMMA2_MODEL_DIR",
        _ => return Err(format!("no snapshot directory for {model}")),
    };
    if let Ok(directory) = std::env::var(key) {
        return Ok(directory.into());
    }

    let root = match std::env::var("LATTICE_MODEL_CACHE") {
        Ok(path) => path.into(),
        Err(_) => lattice_model_io::default_cache_dir().map_err(|e| e.to_string())?,
    };
    let dir = root.join(model.to_string());
    if dir.join("model.safetensors").exists()
        || (model != EmbeddingModel::EmbeddingGemma2
            && dir.join("model.safetensors.index.json").exists())
    {
        Ok(dir)
    } else {
        Err(format!(
            "{model} not found at {}. Download it with:\n  embed --model {model} --download-only",
            dir.display(),
        ))
    }
}

#[cfg(test)]
thread_local! {
    static TEST_CACHE_DIRECTORY: std::cell::RefCell<Option<std::path::PathBuf>> = const { std::cell::RefCell::new(None) };
}

fn saved_embeddings_directory() -> std::path::PathBuf {
    #[cfg(test)]
    if let Some(directory) = TEST_CACHE_DIRECTORY.with(|value| value.borrow().clone()) {
        return directory;
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    std::path::PathBuf::from(home)
        .join(".lattice")
        .join("cache")
}

/// The file for the saved embeddings of one loaded model. Its name carries the
/// identity of everything that decides a vector: all bytes of the weights, the
/// tokenizer and the settings. A revision label does not prove any of them.
fn saved_embeddings_path(
    model: EmbeddingModel,
    dimensions: usize,
    identity: &std::result::Result<EmbeddingSpaceIdentity, String>,
) -> Option<std::path::PathBuf> {
    let Ok(EmbeddingSpaceIdentity::Known(id)) = identity else {
        return None;
    };
    if id.mode() != IdentityMode::Full {
        return None;
    }
    let digest = lattice_inference_core::hex_lower(&id.digest());
    Some(saved_embeddings_directory().join(format!("embed_{model}_{dimensions}d_{digest}.bin")))
}

impl EmbeddingService for NativeEmbeddingService {
    fn embed<'s: 'f, 't: 'f, 'f>(
        &'s self,
        texts: &'t [String],
        model: EmbeddingModel,
    ) -> ServiceFuture<'f, Vec<Vec<f32>>>
    where
        Self: 'f,
    {
        Box::pin(async move {
            let texts = ValidatedTextBatch::new(texts)?;
            self.encode_prevalidated_with_role(texts, model, EmbeddingRole::Generic)
                .await
        })
    }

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
            let texts = ValidatedTextBatch::new(texts)?;
            self.encode_prevalidated_with_role(texts, model, role).await
        })
    }

    fn embed_with_role_prevalidated<'s: 'f, 't: 'f, 'f>(
        &'s self,
        texts: ValidatedTextBatch<'t>,
        model: EmbeddingModel,
        role: EmbeddingRole,
    ) -> ServiceFuture<'f, Vec<Vec<f32>>>
    where
        Self: 'f,
    {
        Box::pin(async move { self.encode_prevalidated_with_role(texts, model, role).await })
    }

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
            self.embed_with_identity_prevalidated(ValidatedTextBatch::new(texts)?, model, role)
                .await
        })
    }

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
            let batch = self.identified_batch(texts, model, role).await?;
            Ok(EmbeddingsWithIdentity {
                embeddings: batch.embeddings,
                identity: batch.identity.into(),
            })
        })
    }

    fn confirms_identity(
        &self,
        model: EmbeddingModel,
        _role: EmbeddingRole,
        id: &VectorSpaceId,
    ) -> bool {
        // The immutable load owns one recipe covering all three roles.
        if self.supports_model(model)
            && let Some(Ok(loaded)) = self.model.get()
            && let Ok(EmbeddingSpaceIdentity::Known(known)) = loaded.space_identity(model)
        {
            return id.as_str().parse().ok() == Some(known);
        }
        false
    }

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
            let texts = ValidatedTextBatch::new(texts)?;
            self.with_prepared(texts, model, role, |loaded, views| {
                loaded
                    .count_batch(views)
                    .map_err(EmbedError::InferenceFailed)
            })
            .await
        })
    }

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
            let texts = ValidatedTextBatch::new(texts)?;
            self.with_prepared(texts, model, role, |loaded, views| {
                let (embeddings, token_counts) = loaded
                    .encode_batch_with_report(views)
                    .map_err(EmbedError::InferenceFailed)?;
                Ok(EmbeddingsWithReport::new(embeddings, token_counts))
            })
            .await
        })
    }

    fn model_config(&self, model: EmbeddingModel) -> ModelConfig {
        if model == self.model_config.model {
            self.model_config
        } else {
            ModelConfig::new(model)
        }
    }

    fn supports_model(&self, model: EmbeddingModel) -> bool {
        model == self.model_config.model && model.is_local()
    }

    fn name(&self) -> &'static str {
        "native-bert"
    }
}

#[cfg(test)]
#[path = "native_pooling_tests.rs"]
mod pooling_tests;

#[cfg(test)]
mod tests {
    use super::*;

    mod qwen_fixture {
        include!("native/identity/qwen_fixture.rs");
    }

    fn assert_restore_frozen(service: NativeEmbeddingService) {
        assert!(matches!(
            service.without_saved_embeddings(),
            Err(EmbedError::InvalidInput(message)) if message == "saved embeddings must be disabled before loading"
        ));
    }

    #[tokio::test]
    async fn qwen_width_is_checked_against_the_loaded_checkpoint() {
        #[cfg(target_os = "macos")]
        let _guard = lattice_metal_runtime::measurement::gpu_test_lock();
        let dir = tempfile::tempdir().unwrap();
        qwen_fixture::checkpoint(dir.path(), false);

        for model in [
            EmbeddingModel::Qwen3Embedding0_6B,
            EmbeddingModel::Qwen3Embedding4B,
        ] {
            for mode in [IdentityMode::Full, IdentityMode::Header] {
                let build = |width| {
                    let config = ModelConfig::try_new(model, width).unwrap();
                    let mut service = NativeEmbeddingService::with_model_config(config)
                        .unwrap()
                        .without_saved_embeddings()
                        .unwrap()
                        .with_identity_mode(mode)
                        .unwrap();
                    service.model_directory = Some(dir.path().to_path_buf());
                    service
                };
                for width in [None, Some(32)] {
                    build(width).ensure_loaded().await.unwrap();
                }
                let service = build(Some(33));
                for _ in 0..2 {
                    let result = service.ensure_loaded().await;
                    assert!(
                        matches!(&result, Err(EmbedError::ModelInitialization(reason))
                            if reason.contains("embedding output dimension 33 exceeds checkpoint hidden size 32")),
                        "{model} {mode:?} accepted or misreported an oversized width: {result:?}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn saved_qwen_embeddings_return_only_to_the_same_files() {
        const CHILD: &str = "LATTICE_SAVED_EMBEDDINGS_TEST_HOME";
        let Some(home) = std::env::var_os(CHILD) else {
            let root = tempfile::tempdir().unwrap();
            let home = root.path().to_str().unwrap();
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("saved_qwen_embeddings_return_only_to_the_same_files")
                .env(CHILD, home)
                .env("HOME", home)
                .env("LATTICE_NO_GPU", "1")
                .env("LATTICE_QWEN_MODEL_DIR", root.path().join("missing"))
                .env("LATTICE_MODEL_CACHE", root.path().join("unrelated"))
                .env(LATTICE_EMBED_DIM, "invalid")
                .output()
                .unwrap();
            assert!(
                result.status.success()
                    && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
                "{result:?}"
            );
            return;
        };
        assert_eq!(std::env::var_os("HOME"), Some(home));

        let model = EmbeddingModel::Qwen3Embedding0_6B;
        let original = tempfile::tempdir().unwrap();
        let copy = tempfile::tempdir().unwrap();
        let swapped = tempfile::tempdir().unwrap();
        // The revisions say that all three are the same checkpoint. Only the weights differ.
        for (dir, swap) in [(&original, false), (&copy, false), (&swapped, true)] {
            qwen_fixture::checkpoint(dir.path(), swap);
            std::fs::write(
                dir.path().join("inference_config.json"),
                br#"{"eos_token_id":3,"base_model_rev":"fixture","tokenizer_rev":"fixture"}"#,
            )
            .unwrap();
        }
        let input = ["a".to_owned()];
        let open = |dir: &tempfile::TempDir| {
            NativeEmbeddingService::with_model_directory(model, dir.path())
        };
        let first = open(&original);
        let saved = first.embed(&input, model).await.unwrap();
        assert_eq!(first.save_cache().unwrap(), 1);

        let same = open(&copy);
        same.ensure_loaded().await.unwrap();
        assert_eq!(same.cache_size(), 1);
        assert_eq!(same.embed(&input, model).await.unwrap(), saved);
        assert_restore_frozen(same);

        let other = open(&swapped);
        other.ensure_loaded().await.unwrap();
        assert_eq!(other.cache_size(), 0);
        let computed = other.embed(&input, model).await.unwrap();
        assert_eq!(computed[0].len(), 32);
        assert!(computed[0].iter().all(|x| x.is_finite()));
        assert_ne!(computed, saved);
        assert_eq!(other.save_cache().unwrap(), 1);
        let files = std::fs::read_dir(saved_embeddings_directory()).unwrap();
        assert_eq!(files.count(), 2);

        let fresh = open(&copy).without_saved_embeddings().unwrap();
        fresh.ensure_loaded().await.unwrap();
        assert_eq!(fresh.cache_size(), 0);

        // Without the full identity nothing says which files made a vector.
        let header = open(&copy)
            .with_identity_mode(IdentityMode::Header)
            .unwrap();
        header.ensure_loaded().await.unwrap();
        assert_eq!(header.cache_size(), 0);
        assert_eq!(header.embed(&input, model).await.unwrap(), saved);
        assert_eq!(header.save_cache().unwrap(), 0);
    }

    #[test]
    fn saved_embeddings_freeze_after_cancelled_load() {
        let empty = tempfile::tempdir().unwrap();
        let service = NativeEmbeddingService::with_model_directory(
            EmbeddingModel::Qwen3Embedding0_6B,
            empty.path(),
        );
        let (release, wait) = std::sync::mpsc::channel::<()>();
        let blocker = service.loading.run(move || wait.recv().unwrap());
        {
            let mut load = std::pin::pin!(service.ensure_loaded());
            let mut context = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(load.as_mut().poll(&mut context).is_pending());
        }
        assert!(service.model.get().is_none());
        assert_restore_frozen(service);
        release.send(()).unwrap();
        block_on(blocker).unwrap();
    }

    #[tokio::test]
    async fn saved_embeddings_freeze_after_load_failure_or_a_filled_cell() {
        let empty = tempfile::tempdir().unwrap();
        let failed = NativeEmbeddingService::with_model_directory(
            EmbeddingModel::Qwen3Embedding0_6B,
            empty.path(),
        );
        assert!(matches!(
            failed.ensure_loaded().await,
            Err(EmbedError::ModelInitialization(_))
        ));
        assert_restore_frozen(failed);

        let service = NativeEmbeddingService::new();
        assert!(service.model.set(Err("failed load".into())).is_ok());
        assert_restore_frozen(service);
    }

    #[test]
    fn snapshot_paths_prefer_explicit_directories_over_the_cache() {
        const CHILD: &str = "LATTICE_SNAPSHOT_PATH_TEST";
        let Some(mode) = std::env::var_os(CHILD) else {
            for mode in ["decoy", "cache", "zero", "override"] {
                let root = tempfile::tempdir().unwrap();
                let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
                cmd.arg("snapshot_paths_prefer_explicit_directories_over_the_cache")
                    .env(CHILD, mode)
                    .env_remove("HOME")
                    .env("LATTICE_MODEL_CACHE", root.path())
                    .env_remove("LATTICE_QWEN_MODEL_DIR")
                    .env_remove("LATTICE_EMBEDDINGGEMMA2_MODEL_DIR");
                if mode == "decoy" {
                    cmd.env("HOME", root.path().join("decoy"));
                } else if mode == "zero" {
                    cmd.current_dir(root.path()).env("LATTICE_MODEL_CACHE", "0");
                } else if mode == "override" {
                    cmd.env("LATTICE_QWEN_MODEL_DIR", "custom-qwen")
                        .env("LATTICE_EMBEDDINGGEMMA2_MODEL_DIR", "custom-gemma");
                }
                let result = cmd.output().unwrap();
                assert!(
                    result.status.success()
                        && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
                    "{result:?}"
                );
            }
            return;
        };
        for (model, custom, file) in [
            (
                EmbeddingModel::Qwen3Embedding0_6B,
                "custom-qwen",
                "model.safetensors",
            ),
            (
                EmbeddingModel::Qwen3Embedding4B,
                "custom-qwen",
                "model.safetensors.index.json",
            ),
            (
                EmbeddingModel::EmbeddingGemma2,
                "custom-gemma",
                "model.safetensors",
            ),
        ] {
            let expected = if mode == "override" {
                std::path::PathBuf::from(custom)
            } else {
                let populate = |root: std::path::PathBuf| {
                    let dir = root.join(model.to_string());
                    std::fs::create_dir_all(&dir).unwrap();
                    std::fs::write(dir.join(file), []).unwrap();
                    dir
                };
                if mode == "decoy" {
                    let home = std::path::PathBuf::from(std::env::var_os("HOME").unwrap());
                    populate(home.join(".lattice/models"));
                }
                populate(std::env::var_os("LATTICE_MODEL_CACHE").unwrap().into())
            };
            assert_eq!(snapshot_model_dir(model).unwrap(), expected);
        }
    }

    #[test]
    fn saved_embeddings_path_needs_a_full_identity_and_names_all_that_decides_a_vector() {
        use lattice_arch::embedding_space::KnownEmbeddingSpaceId;
        let model = EmbeddingModel::Qwen3Embedding4B;
        let path = |model, dimensions, mode, digest| {
            let id = KnownEmbeddingSpaceId::from_digest(mode, digest);
            saved_embeddings_path(model, dimensions, &Ok(EmbeddingSpaceIdentity::Known(id)))
        };
        let first = path(model, 1024, IdentityMode::Full, [1; 32]).unwrap();
        let name = first.file_name().unwrap().to_str().unwrap();
        assert_eq!(
            name,
            format!("embed_qwen3-embedding-4b_1024d_{}.bin", "01".repeat(32))
        );
        for other in [
            path(
                EmbeddingModel::Qwen3Embedding0_6B,
                1024,
                IdentityMode::Full,
                [1; 32],
            ),
            path(model, 2560, IdentityMode::Full, [1; 32]),
            path(model, 1024, IdentityMode::Full, [2; 32]),
        ] {
            assert_ne!(other.unwrap(), first);
        }
        assert!(path(model, 1024, IdentityMode::Header, [1; 32]).is_none());
        assert!(
            saved_embeddings_path(model, 1024, &Ok(EmbeddingSpaceIdentity::Unavailable)).is_none()
        );
        assert!(saved_embeddings_path(model, 1024, &Err("failed".into())).is_none());
    }
}
