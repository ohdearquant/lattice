//! Pooled Qwen vision-language embedding model, served through the
//! `lattice` binary's `/v1/embeddings` route.
//!
//! The shared Qwen3.5 loader binds the decoder and visual weights to one
//! checkpoint for this provider and the embed library. The provider keeps
//! the serving limits, error contract and best-effort Metal dispatch.

use std::path::Path;

use lattice_arch::embedding_space::EmbeddingSpaceIdentity;
use lattice_arch::family::Backend;
use lattice_inference::error::InferenceError;
use lattice_inference::forward::cpu_f16::PoolingStrategy;
use lattice_inference::model::qwen35_config::Qwen35Config;
use lattice_inference::vision::checkpoint::Qwen35VisionWeights;
use lattice_inference::vision::qwen35_vit::{
    preprocess_qwen35_image, preprocess_qwen35_image_for_embedding_serve,
};
use lattice_model_qwen35::vision::pooled_embed::LoadedPooledModel;
use lattice_tokenizer::BpeTokenizer;
use lattice_tokenizer::Tokenizer as _;
use lattice_weights::f16_weights::F16ModelWeights;
use sha2::{Digest, Sha256};

/// How a loader reads a checkpoint, recorded in a router artifact's
/// representation so a gate cannot be served by a loader it was not trained
/// through. Two names exist because this workspace ships two serving binaries
/// whose embedders really do read the bytes differently: one shared constant
/// would make every cross-binary comparison pass by construction, which is
/// the one way this check can be wrong without ever failing.
///
/// `EmbeddingModel::from_directory` in this module -- a Qwen3.5 f16 decoder.
/// The `lattice` binary reads this one; it is the only binary that checks a
/// router gate.
pub const QWEN35_F16_DECODER_LOADER: &str = "qwen35-f16-decoder";

/// A loaded Qwen3.5 vision-language model for pooled text and image embeddings.
pub struct EmbeddingModel {
    loaded: LoadedPooledModel,
}

impl EmbeddingModel {
    /// Compose a model from already-loaded components (no I/O). Used by
    /// tests and by callers that share components with another in-process
    /// model instance.
    ///
    /// Raises `tokenizer`'s own truncation cap to this checkpoint's
    /// [`Self::max_context`] window when it sits below it, giving the same guarantee
    /// [`Self::from_directory`] does: no `EmbeddingModel`, however
    /// constructed, can have a tokenizer cap below its own `max_context()`.
    /// Without this, a caller passing a default `BpeTokenizer` (whose
    /// constructors cap at 4096) alongside a checkpoint config whose
    /// `max_position_embeddings.min(8192)` exceeds 4096 would reproduce
    /// the same cap mismatch through this constructor instead of the loader.
    pub fn new(
        weights: F16ModelWeights,
        config: Qwen35Config,
        vision_weights: Qwen35VisionWeights,
        tokenizer: BpeTokenizer,
    ) -> Self {
        Self {
            loaded: LoadedPooledModel::new(weights, config, vision_weights, tokenizer),
        }
    }

    /// Load a Qwen3.5 vision-language checkpoint directory for embedding
    /// service. Same layout and error conditions as `lattice-embed`'s
    /// `VisionEmbeddingModel::from_directory`: `config.json` must declare a
    /// `vision_config`, the directory must resolve to exactly one decoder
    /// safetensors shard, and a `quantize_index.json` (native Q4) checkpoint
    /// is rejected -- this loader only understands the f16 decoder format.
    pub fn from_directory(dir: &Path) -> Result<Self, String> {
        Self::load(dir, false)
    }

    /// Capture Full evidence for identified calls, including all weight bytes.
    pub fn from_directory_identified(dir: &Path) -> Result<Self, String> {
        Self::load(dir, true)
    }

    fn load(dir: &Path, identified: bool) -> Result<Self, String> {
        let quantized_index = dir.join("quantize_index.json");
        if quantized_index.exists() {
            return Err(format!(
                "{} is present, but quantized checkpoints are not supported by the embeddings \
                 f16 decoder loader",
                quantized_index.display()
            ));
        }

        let loaded = LoadedPooledModel::from_directory(dir, identified, || {})?;
        Ok(Self { loaded })
    }

    /// Output embedding dimension (the checkpoint's decoder hidden size).
    pub fn dimensions(&self) -> usize {
        self.loaded.config().hidden_size
    }

    /// Real (possibly truncated) tokenized length of `text`, used for
    /// `usage.prompt_tokens` -- this must report what the pooled forward
    /// pass actually consumes, not what the caller sent. Never use this for
    /// a context-window admission check: see `Self::tokenize_lengths`.
    pub fn tokenize_len(&self, text: &str) -> usize {
        self.loaded.tokenizer().tokenize(text).real_length
    }

    /// Tokenizes `text` once, returning `(pre_truncation_len, real_length)`
    /// -- the count the context-window admission guard
    /// (`check_item_fits_window` in the pooled wire contract) must compare against, and the count the
    /// forward pass actually consumes for `usage.prompt_tokens`,
    /// respectively. Exists so a caller that needs both counts (the
    /// pooled wire contract's text branch) tokenizes once instead of twice;
    /// [`Self::tokenize_len`] above remains the single-value accessor for a
    /// caller (e.g. [`Self::image_scaffold_token_count`]) that only needs
    /// the real, post-truncation count.
    ///
    /// `pre_truncation_len` must be used for admission, never `real_length`:
    /// `real_length` can never exceed the tokenizer's `max_seq_len`, so
    /// comparing it against `max_context()` can never observe an
    /// over-window input once `max_seq_len <= max_context()` -- the
    /// rejection becomes unreachable and an over-long input is silently
    /// embedded from a truncated prefix instead. See
    /// `TokenizedInput::pre_truncation_len`'s doc for the same reasoning
    /// applied to the sibling `lattice_serve` text-embeddings route.
    fn tokenize_lengths(&self, text: &str) -> (usize, usize) {
        let tokenized = self.loaded.tokenizer().tokenize(text);
        (tokenized.pre_truncation_len, tokenized.real_length)
    }

    /// Maximum decoder scaffold length this checkpoint can process in one
    /// pooled prefill: `config.max_position_embeddings.min(8192)`, the same
    /// window `lattice-embed`'s vision-language embedding model applies to its
    /// tokenizer cap and admission checks. The chat routes size their window
    /// separately (`--max-context`). Used as the source of truth for
    /// `check_item_fits_window`.
    pub fn max_context(&self) -> usize {
        self.loaded.max_context()
    }

    /// Real scaffold token count an image item consumes: one
    /// `vision_start_token_id`, one `vision_end_token_id`, the checkpoint's
    /// per-image pad-token count derived from the patch grid (mirroring
    /// `pooled_embed.rs`'s own `image_pad_positions`/`num_pads` arithmetic,
    /// via a separate, cheap preprocessing call rather than by reaching into
    /// that module's internals), and `prompt`'s tokenized length. Used both
    /// for `usage.prompt_tokens` accounting and (via the returned count) can
    /// be compared against [`Self::max_context`] the same way a text item is.
    ///
    /// Uses [`Self::tokenize_len`] (the real, possibly-truncated count), not
    /// the pre-truncation count `Self::tokenize_lengths` also exposes, for
    /// the `prompt` component -- unlike the text item guard, this is not a
    /// live gap today: this
    /// method's production call site (the pooled wire contract's image branch)
    /// always passes `prompt = ""`, whose tokenized length is `0` either
    /// way, so no input can currently exercise the truncation-vs-window
    /// mismatch through this path. A future caller that passes a real
    /// `prompt` here would need the same admission/usage split the text
    /// branch got; left as real-length-only for now rather than adding an
    /// unexercised second accessor for a code path with no non-empty-prompt
    /// caller.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidInput`] if the checkpoint has no
    /// `vision_config`, or if the image cannot be decoded/preprocessed (see
    /// [`preprocess_qwen35_image`]'s error conditions).
    pub fn image_scaffold_token_count(
        &self,
        image_bytes: &[u8],
        prompt: &str,
    ) -> Result<usize, InferenceError> {
        self.scaffold_token_count_with(image_bytes, prompt, false)
    }

    /// [`Self::image_scaffold_token_count`], preprocessing under the
    /// embeddings route's own image budget when `serve_budget` is set.
    fn scaffold_token_count_with(
        &self,
        image_bytes: &[u8],
        prompt: &str,
        serve_budget: bool,
    ) -> Result<usize, InferenceError> {
        let vision_cfg = self.loaded.config().vision_config.as_ref().ok_or_else(|| {
            InferenceError::InvalidInput(
                "checkpoint has no vision_config; cannot count image scaffold tokens".to_string(),
            )
        })?;
        let preprocess = if serve_budget {
            preprocess_qwen35_image_for_embedding_serve
        } else {
            preprocess_qwen35_image
        };
        let (_pixel_values, grid) = preprocess(image_bytes, vision_cfg).map_err(|e| {
            InferenceError::InvalidInput(format!("image preprocessing failed: {e}"))
        })?;
        let merge_sq = vision_cfg.spatial_merge_size * vision_cfg.spatial_merge_size;
        if merge_sq == 0 || !grid.num_patches().is_multiple_of(merge_sq) {
            return Err(InferenceError::InvalidInput(format!(
                "image grid {grid:?} patch count is not a multiple of spatial_merge_size^2"
            )));
        }
        let pads = grid.num_patches() / merge_sq;
        // vision_start + pads + vision_end + prompt tokens.
        Ok(2 + pads + self.tokenize_len(prompt))
    }

    /// Pool a text-only prompt through the same decoder + pooling path used
    /// for images. The declared text and image recipes remain distinct.
    pub fn embed_text(
        &self,
        prompt: &str,
        pooling: PoolingStrategy,
    ) -> Result<Vec<f32>, InferenceError> {
        self.loaded.embed_text(prompt, pooling)
    }

    /// Pool an image into a single L2-normalized embedding vector, running
    /// the ViT forward pass on the CPU.
    pub fn embed_image(
        &self,
        image_bytes: &[u8],
        prompt: &str,
        pooling: PoolingStrategy,
    ) -> Result<Vec<f32>, InferenceError> {
        self.loaded
            .embed_image(image_bytes, prompt, pooling, Backend::Cpu)
    }

    /// Metal-dispatching sibling of [`Self::embed_image`]: runs the ViT
    /// forward pass on the Metal GPU. Returns
    /// [`InferenceError::UnsupportedModel`] when no Metal device is
    /// available (build-level or runtime) rather than silently falling back
    /// -- see [`Self::embed_image_best_effort`] for the fallback policy this
    /// module actually serves requests through.
    pub fn embed_image_metal(
        &self,
        image_bytes: &[u8],
        prompt: &str,
        pooling: PoolingStrategy,
    ) -> Result<Vec<f32>, InferenceError> {
        self.loaded
            .embed_image(image_bytes, prompt, pooling, Backend::Metal)
    }

    /// Serving policy for image items: try the Metal ViT dispatch first,
    /// falling back to the CPU ViT forward only when Metal is unavailable
    /// (build-level or runtime) rather than for every error -- a real
    /// inference failure (bad image, invalid assembled request) must still
    /// surface as such, not retry silently on the CPU path and mask it.
    pub fn embed_image_best_effort(
        &self,
        image_bytes: &[u8],
        prompt: &str,
        pooling: PoolingStrategy,
    ) -> Result<Vec<f32>, InferenceError> {
        self.image_with_backend(image_bytes, prompt, pooling)
            .map(|(vector, _)| vector)
    }

    fn image_with_backend(
        &self,
        bytes: &[u8],
        prompt: &str,
        pooling: PoolingStrategy,
    ) -> Result<(Vec<f32>, Backend), InferenceError> {
        match self.embed_image_metal(bytes, prompt, pooling) {
            Err(InferenceError::UnsupportedModel(_)) => self
                .embed_image(bytes, prompt, pooling)
                .map(|v| (v, Backend::Cpu)),
            other => other.map(|v| (v, Backend::Metal)),
        }
    }

    /// Reject overflow before token truncation and report the text space.
    pub fn embed_text_identified(
        &self,
        prompt: &str,
        pooling: PoolingStrategy,
    ) -> Result<(Vec<f32>, EmbeddingSpaceIdentity, Backend), InferenceError> {
        self.admit(self.tokenize_lengths(prompt).0)?;
        let vector = self.embed_text(prompt, pooling)?;
        let identity = self
            .loaded
            .identity(false, pooling, |bytes| Sha256::digest(bytes).into())?;
        Ok((vector, identity, Backend::Cpu))
    }

    /// Admit one image under the serving pixel and context limits, with the
    /// route's empty prompt. Report the ViT backend used after any CPU retry.
    pub fn embed_image_best_effort_identified(
        &self,
        bytes: &[u8],
        pooling: PoolingStrategy,
    ) -> Result<(Vec<f32>, EmbeddingSpaceIdentity, Backend), InferenceError> {
        self.admit(self.scaffold_token_count_with(bytes, "", true)?)?;
        let (vector, backend) = self.image_with_backend(bytes, "", pooling)?;
        let identity = self
            .loaded
            .identity(true, pooling, |bytes| Sha256::digest(bytes).into())?;
        Ok((vector, identity, backend))
    }

    fn admit(&self, tokens: usize) -> Result<(), InferenceError> {
        let limit = self.max_context();
        if tokens > limit {
            return Err(InferenceError::InvalidInput(format!(
                "input requires {tokens} tokens before truncation, exceeding the model's context window of {limit} tokens"
            )));
        }
        Ok(())
    }
}

impl crate::serving_embeddings::PooledEmbeddingService for EmbeddingModel {
    fn representation(&self) -> crate::serving_embeddings::EmbeddingRepresentation {
        crate::serving_embeddings::EmbeddingRepresentation {
            loader_format: QWEN35_F16_DECODER_LOADER,
            dimensions: self.dimensions(),
        }
    }

    fn max_context(&self) -> usize {
        EmbeddingModel::max_context(self)
    }

    fn text_counts(&self, text: &str) -> crate::serving_embeddings::TokenCounts {
        let (pre_truncation, embedded) = self.tokenize_lengths(text);
        crate::serving_embeddings::TokenCounts {
            pre_truncation,
            embedded,
        }
    }

    /// Counts through the serving image budget, so an image over it is refused
    /// with `HTTP 400` before the route embeds anything.
    fn image_scaffold_len(&self, image: &[u8]) -> Result<usize, InferenceError> {
        self.scaffold_token_count_with(image, "", true)
    }

    fn embed_text(&self, text: &str, pooling: PoolingStrategy) -> Result<Vec<f32>, InferenceError> {
        EmbeddingModel::embed_text(self, text, pooling)
    }

    fn embed_image(
        &self,
        image: &[u8],
        pooling: PoolingStrategy,
    ) -> Result<Vec<f32>, InferenceError> {
        self.embed_image_best_effort(image, "", pooling)
    }

    fn embed_text_identified(
        &self,
        text: &str,
        pooling: PoolingStrategy,
    ) -> Result<(Vec<f32>, EmbeddingSpaceIdentity, Backend), InferenceError> {
        EmbeddingModel::embed_text_identified(self, text, pooling)
    }

    fn embed_image_identified(
        &self,
        image: &[u8],
        pooling: PoolingStrategy,
    ) -> Result<(Vec<f32>, EmbeddingSpaceIdentity, Backend), InferenceError> {
        self.embed_image_best_effort_identified(image, pooling)
    }
}

#[cfg(test)]
mod service_tests;

#[cfg(test)]
mod route_tests;
