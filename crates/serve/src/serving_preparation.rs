use std::sync::Arc;

use crate::serve::ApiError;
use crate::serve::contract::{ChatRequest, GenerationDefaults, ValidatedChatRequest};
use crate::serve::prepare::PreparedChatRequest;
use lattice_inference::generation::GenerateConfig;
use lattice_inference::tokenizer::bpe::BpeTokenizer;

/// Prepared CPU request data and the selected provider's generation config.
#[doc(hidden)]
pub struct PreparedCpuChat {
    /// The validated request consumed by the HTTP response path.
    pub prepared: PreparedChatRequest,
    /// The full config produced during provider preparation.
    pub config: GenerateConfig,
}

/// Opaque, model-bound preparation for the serving binaries.
#[doc(hidden)]
#[derive(Clone)]
pub struct PreparationHandle {
    inner: Arc<dyn RequestPreparation>,
}

pub(crate) trait RequestPreparation: Send + Sync {
    fn tokenize_len(&self, prompt: &str) -> usize;

    fn max_context(&self) -> usize;

    fn tokenizer(&self) -> Option<&BpeTokenizer>;

    /// Opt into text Messages with the loaded worker's history setting.
    fn messages_history(&self) -> Option<bool> {
        None
    }

    fn prepare_cpu(
        &self,
        req: &ChatRequest,
        model_id: &str,
        defaults: GenerationDefaults,
        max_tokens_cap: usize,
    ) -> Result<PreparedCpuChat, ApiError> {
        self.prepare_lattice_with_config(req, model_id, defaults, max_tokens_cap, false)
    }

    fn prepare_lattice_with_thinking(
        &self,
        req: &ChatRequest,
        model_id: &str,
        defaults: GenerationDefaults,
        max_tokens_cap: usize,
        vision_supported: bool,
    ) -> Result<(PreparedChatRequest, bool), ApiError>;

    fn prepare_lattice_with_config(
        &self,
        req: &ChatRequest,
        model_id: &str,
        defaults: GenerationDefaults,
        max_tokens_cap: usize,
        vision_supported: bool,
    ) -> Result<PreparedCpuChat, ApiError> {
        let (prepared, enable_thinking) = self.prepare_lattice_with_thinking(
            req,
            model_id,
            defaults,
            max_tokens_cap,
            vision_supported,
        )?;
        Ok(self.configure_lattice(prepared, enable_thinking))
    }

    fn configure_lattice(
        &self,
        mut prepared: PreparedChatRequest,
        enable_thinking: bool,
    ) -> PreparedCpuChat {
        let stop_strings = std::mem::take(&mut prepared.stop_strings);
        let mut config = self.lattice_generate_config(
            prepared.max_tokens,
            prepared.temperature,
            prepared.top_p,
            prepared.seed,
            stop_strings,
            prepared.reasoning_budget,
            prepared.logprobs,
            enable_thinking,
        );
        config.total_token_cap = prepared.total_token_cap;
        PreparedCpuChat { prepared, config }
    }

    fn normalize_standalone(
        &self,
        req: &ChatRequest,
        defaults: GenerationDefaults,
        model_id: &str,
        vision_supported: bool,
    ) -> Result<ValidatedChatRequest, ApiError>;

    fn standalone_generate_config(&self, req: &ValidatedChatRequest) -> GenerateConfig;

    fn prepare_standalone(
        &self,
        req: &ChatRequest,
        defaults: GenerationDefaults,
        model_id: &str,
        vision_supported: bool,
    ) -> Result<(ValidatedChatRequest, GenerateConfig), ApiError> {
        let validated = self.normalize_standalone(req, defaults, model_id, vision_supported)?;
        let config = self.standalone_generate_config(&validated);
        Ok((validated, config))
    }

    fn lattice_generate_config(
        &self,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: Option<u64>,
        stop_strings: Vec<String>,
        reasoning_budget: Option<usize>,
        logprobs: Option<usize>,
        enable_thinking: bool,
    ) -> GenerateConfig;

    fn refuse_standalone_unsupported(&self, req: &ChatRequest) -> Result<(), ApiError>;

    fn supports_adapters(&self) -> bool;
}

impl std::fmt::Debug for PreparationHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparationHandle").finish_non_exhaustive()
    }
}

impl PreparationHandle {
    pub(crate) fn messages_stop<'s>(
        &self,
        output: &lattice_inference::generation::GenerateOutput,
        stops: &'s [String],
    ) -> Result<Option<&'s str>, ApiError> {
        use lattice_arch::__internal::earliest_stop_match;
        use lattice_tokenizer::__internal::{
            incremental_detokenizer_finish, incremental_detokenizer_new,
            incremental_detokenizer_push_into,
        };

        if stops.is_empty() {
            return Ok(None);
        }
        let mismatch = || ApiError::Internal {
            message: "inconsistent stop replay".into(),
        };
        let tokenizer = self.tokenizer().ok_or_else(mismatch)?;
        let mut detok = incremental_detokenizer_new();
        let mut text = String::with_capacity(output.text.len());
        for &id in &output.token_ids {
            incremental_detokenizer_push_into(&mut detok, tokenizer, id, &mut text);
        }
        // Flushing an unfinished character can introduce a different earlier stop (ADR-063).
        let hit = earliest_stop_match(&text, stops).or_else(|| {
            text.push_str(&incremental_detokenizer_finish(&mut detok));
            earliest_stop_match(&text, stops)
        });
        if text[..hit.unwrap_or(text.len())] != output.text {
            return Err(mismatch());
        }
        Ok(hit.and_then(|offset| {
            stops
                .iter()
                .find(|s| text[offset..].starts_with(s.as_str()))
                .map(String::as_str)
        }))
    }

    pub(crate) fn new(inner: Arc<dyn RequestPreparation>) -> Self {
        Self { inner }
    }

    pub(crate) fn provider(&self) -> &dyn RequestPreparation {
        self.inner.as_ref()
    }

    /// Tokenize with the same tokenizer used by worker execution.
    pub fn tokenize_len(&self, prompt: &str) -> usize {
        self.inner.tokenize_len(prompt)
    }

    /// The context window the loaded model serves, in tokens.
    pub fn max_context(&self) -> usize {
        self.inner.max_context()
    }

    /// The loaded model tokenizer used for token display, when available.
    pub fn tokenizer(&self) -> Option<&BpeTokenizer> {
        self.inner.tokenizer()
    }

    /// Prepare a request for the selected CPU route and retain its full config.
    pub fn prepare_cpu(
        &self,
        req: &ChatRequest,
        model_id: &str,
        default_max_tokens: usize,
        max_tokens_cap: usize,
    ) -> Result<PreparedCpuChat, ApiError> {
        self.inner.prepare_cpu(
            req,
            model_id,
            GenerationDefaults::standard(default_max_tokens),
            max_tokens_cap,
        )
    }

    /// Run the CLI's render, tokenize and context check before stop parsing.
    pub fn prepare_lattice(
        &self,
        req: &ChatRequest,
        model_id: &str,
        default_max_tokens: usize,
        max_tokens_cap: usize,
        vision_supported: bool,
    ) -> Result<PreparedChatRequest, ApiError> {
        self.inner
            .prepare_lattice_with_thinking(
                req,
                model_id,
                GenerationDefaults::standard(default_max_tokens),
                max_tokens_cap,
                vision_supported,
            )
            .map(|(prepared, _)| prepared)
    }

    /// Retain the provider's effective template mode in its generation config.
    #[doc(hidden)]
    pub fn prepare_lattice_with_config(
        &self,
        req: &ChatRequest,
        model_id: &str,
        default_max_tokens: usize,
        max_tokens_cap: usize,
        vision_supported: bool,
    ) -> Result<PreparedCpuChat, ApiError> {
        self.inner.prepare_lattice_with_config(
            req,
            model_id,
            GenerationDefaults::standard(default_max_tokens),
            max_tokens_cap,
            vision_supported,
        )
    }

    /// Apply the standalone server's existing normalization profile.
    pub fn normalize_standalone(
        &self,
        req: &ChatRequest,
        defaults: GenerationDefaults,
        model_id: &str,
        vision_supported: bool,
    ) -> Result<ValidatedChatRequest, ApiError> {
        self.inner
            .normalize_standalone(req, defaults, model_id, vision_supported)
    }

    /// Map validated standalone options through the model's prompt adapter.
    pub fn standalone_generate_config(&self, req: &ValidatedChatRequest) -> GenerateConfig {
        self.inner.standalone_generate_config(req)
    }

    /// Keep wire template options and the selected model's config in one preparation step.
    #[doc(hidden)]
    pub fn prepare_standalone(
        &self,
        req: &ChatRequest,
        defaults: GenerationDefaults,
        model_id: &str,
        vision_supported: bool,
    ) -> Result<(ValidatedChatRequest, GenerateConfig), ApiError> {
        self.inner
            .prepare_standalone(req, defaults, model_id, vision_supported)
    }

    /// Map prepared CLI sampling options through the model's prompt adapter.
    #[allow(clippy::too_many_arguments)]
    pub fn lattice_generate_config(
        &self,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: Option<u64>,
        stop_strings: Vec<String>,
        reasoning_budget: Option<usize>,
        logprobs: Option<usize>,
    ) -> GenerateConfig {
        self.lattice_generate_config_with_thinking(
            max_tokens,
            temperature,
            top_p,
            seed,
            stop_strings,
            reasoning_budget,
            logprobs,
            true,
        )
    }

    /// Map prepared CLI options using the request's effective thinking mode.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn lattice_generate_config_with_thinking(
        &self,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: Option<u64>,
        stop_strings: Vec<String>,
        reasoning_budget: Option<usize>,
        logprobs: Option<usize>,
        enable_thinking: bool,
    ) -> GenerateConfig {
        self.inner.lattice_generate_config(
            max_tokens,
            temperature,
            top_p,
            seed,
            stop_strings,
            reasoning_budget,
            logprobs,
            enable_thinking,
        )
    }

    /// Refuse the standalone-server features this model cannot serve.
    ///
    /// Qwen3.5 serves all of them, so it never refuses here. Gemma 4 text on
    /// the CPU has no adapter support and no grammar-constrained decoding:
    /// a request that selects a LoRA adapter is refused with
    /// `lora_unsupported_backend`, the code `lattice serve` answers with on a
    /// backend without adapters, and a `response_format` of type
    /// `json_schema` with `unsupported_feature`. Image content, stop strings,
    /// `logprobs`, a reasoning budget and typed content parts are refused by
    /// [`Self::normalize_standalone`].
    pub fn refuse_standalone_unsupported(&self, req: &ChatRequest) -> Result<(), ApiError> {
        self.inner.refuse_standalone_unsupported(req)
    }

    /// Whether this model accepts runtime LoRA adapters.
    pub fn supports_adapters(&self) -> bool {
        self.inner.supports_adapters()
    }
}
