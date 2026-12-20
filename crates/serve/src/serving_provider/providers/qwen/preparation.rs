use crate::serve::ApiError;
use crate::serve::contract::{
    ChatRequest, GenerationDefaults, MaxTokensPolicy, NormalizedChatMessage, RequestedChatOptions,
    ServeProfile, ValidatedChatRequest, apply_max_tokens_policy, normalize_request,
    normalize_request_with_context_and_thinking, validate_temperature, validate_top_p,
};
use crate::serve::into_engine_chat_messages;
use crate::serve::prepare::PreparedChatRequest;
use crate::serve::prompt_adapter::PromptAdapter;
use crate::serving_host::LatticeExecutionRequest;
use crate::serving_preparation::{PreparationHandle, RequestPreparation};
use crate::serving_provider::providers::framed_prompt::refuse_reserved_characters;
use lattice_inference::generation::GenerateConfig;
use lattice_inference::model::qwen35_config::QWEN_CHAT_IM_END_TOKEN_ID;
use lattice_inference::tokenizer::bpe::BpeTokenizer;
use std::sync::Arc;

use super::cpu::QwenCpuSource;

#[derive(Debug, Clone, Copy)]
pub(crate) struct QwenPromptAdapter;

impl QwenPromptAdapter {
    const STOP_TOKEN_IDS: [u32; 1] = [QWEN_CHAT_IM_END_TOKEN_ID];

    #[allow(clippy::field_reassign_with_default)]
    pub(crate) fn lattice_generate_config(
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
        let mut cfg = self.generate_config_base();
        cfg.max_new_tokens = max_tokens;
        cfg.temperature = temperature;
        cfg.top_p = top_p;
        cfg.seed = seed;
        cfg.stop_strings = stop_strings;
        cfg.enable_thinking = enable_thinking;
        cfg.reasoning_budget = reasoning_budget.filter(|_| enable_thinking);
        cfg.logprobs = logprobs;
        cfg
    }

    #[allow(clippy::field_reassign_with_default)]
    fn generate_config_base(&self) -> GenerateConfig {
        let mut cfg = GenerateConfig::default();
        cfg.stop_token_ids = self.stop_token_ids().to_vec();
        cfg.enable_thinking = true;
        cfg
    }
}

impl PromptAdapter for QwenPromptAdapter {
    /// The prompt with each template marker framed, so message text never becomes a marker;
    /// [`super::framed::framed_prompt_ids`] tokenizes it. An image part is not placed: the
    /// vision route renders the image message itself.
    ///
    /// # Errors
    /// `invalid_messages` when a message's content holds U+FDD0 or U+FDD1.
    fn render(&self, messages: &[NormalizedChatMessage]) -> Result<String, ApiError> {
        super::framed::render_framed(
            messages
                .iter()
                .map(|message| (message.role.as_str(), message.content.as_str())),
        )
    }

    fn render_with_thinking(
        &self,
        messages: &[NormalizedChatMessage],
        enable_thinking: bool,
    ) -> Result<String, ApiError> {
        super::framed::render_framed_with_thinking(
            messages
                .iter()
                .map(|message| (message.role.as_str(), message.content.as_str())),
            enable_thinking,
        )
    }

    fn stop_token_ids(&self) -> &[u32] {
        &Self::STOP_TOKEN_IDS
    }

    fn apply_defaults(
        &self,
        generation: GenerationDefaults,
        options: RequestedChatOptions,
    ) -> Result<ValidatedChatRequest, ApiError> {
        QwenChatDefaults::new(generation).apply(options)
    }

    #[allow(clippy::field_reassign_with_default)]
    fn generate_config(&self, req: &ValidatedChatRequest) -> GenerateConfig {
        let mut cfg = self.generate_config_base();
        cfg.max_new_tokens = req.max_tokens;
        cfg.total_token_cap = req.total_token_cap;
        cfg.temperature = req.temperature;
        cfg.top_k = req.top_k;
        cfg.top_p = req.top_p;
        if let Some(min_p) = req.min_p {
            cfg.min_p = min_p;
        }
        cfg.repetition_penalty = req.repetition_penalty;
        cfg.seed = req.seed;
        cfg.enable_mtp = None;
        cfg.grammar = None;
        cfg.stop_strings = req.stop_strings.clone();
        cfg.reasoning_budget = req.reasoning_budget;
        cfg.logprobs = req.logprobs;
        cfg
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct QwenChatDefaults {
    generation: GenerationDefaults,
}

impl QwenChatDefaults {
    pub(crate) const fn new(generation: GenerationDefaults) -> Self {
        Self { generation }
    }

    pub(crate) fn max_tokens(
        &self,
        requested: Option<usize>,
        policy: MaxTokensPolicy,
    ) -> Result<usize, ApiError> {
        apply_max_tokens_policy(requested.unwrap_or(self.generation.max_tokens), policy)
    }

    pub(crate) fn temperature(&self, requested: Option<f32>) -> Result<f32, ApiError> {
        validate_temperature(requested.unwrap_or(self.generation.temperature))
    }

    pub(crate) fn top_p(&self, requested: Option<f32>) -> Result<f32, ApiError> {
        validate_top_p(requested.unwrap_or(self.generation.top_p))
    }

    pub(crate) fn enable_thinking(
        &self,
        requested: Option<bool>,
        request_reasoning_budget: Option<usize>,
    ) -> bool {
        requested.unwrap_or(request_reasoning_budget.is_some_and(|budget| budget > 0))
    }

    pub(crate) fn reasoning_budget(
        &self,
        requested: Option<usize>,
        supported: bool,
        policy: MaxTokensPolicy,
        max_tokens: usize,
        enable_thinking: bool,
        has_total_cap: bool,
    ) -> Option<usize> {
        let mut reasoning_budget = if supported && enable_thinking {
            requested
                .filter(|&value| value > 0)
                .or(self.generation.reasoning_budget)
        } else {
            None
        };
        if let MaxTokensPolicy::ClampToContext { context } = policy
            && !has_total_cap
        {
            let reasoning_room = context.saturating_sub(max_tokens).saturating_sub(1);
            reasoning_budget = reasoning_budget
                .map(|value| value.min(reasoning_room))
                .filter(|&value| value > 0);
        }
        reasoning_budget
    }

    pub(crate) fn apply(
        &self,
        options: RequestedChatOptions,
    ) -> Result<ValidatedChatRequest, ApiError> {
        let max_tokens = self.max_tokens(options.max_tokens, options.max_tokens_policy)?;
        let enable_thinking =
            self.enable_thinking(options.enable_thinking, options.reasoning_budget);
        let reasoning_budget = self.reasoning_budget(
            options.reasoning_budget,
            options.reasoning_budget_supported,
            options.max_tokens_policy,
            max_tokens,
            enable_thinking,
            options.total_token_cap_requested,
        );
        let logprobs = if options.logprobs.unwrap_or(false) {
            Some(options.top_logprobs.unwrap_or(0))
        } else {
            None
        };
        Ok(ValidatedChatRequest {
            messages: options.messages,
            max_tokens,
            total_token_cap: options.total_token_cap_requested.then_some(max_tokens),
            temperature: self.temperature(options.temperature)?,
            top_k: options.top_k.unwrap_or(self.generation.top_k),
            top_p: self.top_p(options.top_p)?,
            min_p: options.min_p,
            repetition_penalty: options
                .repetition_penalty
                .unwrap_or(self.generation.repetition_penalty),
            seed: options.seed,
            stream: options.stream.unwrap_or(false),
            stop_strings: options.stop_strings,
            reasoning_budget,
            logprobs,
        })
    }
}

enum QwenPreparation {
    Cpu(QwenCpuSource),
    #[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
    Worker {
        tokenizer: Arc<BpeTokenizer>,
        model_max_context: usize,
        restore_empty_reasoning: bool,
    },
}

impl QwenPreparation {
    fn bpe_tokenizer(&self) -> &BpeTokenizer {
        match self {
            Self::Cpu(source) => source.tokenizer(),
            #[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
            Self::Worker { tokenizer, .. } => tokenizer,
        }
    }
}

impl RequestPreparation for QwenPreparation {
    fn tokenize_len(&self, prompt: &str) -> usize {
        super::framed::framed_prompt_ids(self.bpe_tokenizer(), prompt).len()
    }

    fn max_context(&self) -> usize {
        match self {
            Self::Cpu(source) => source.max_context(),
            #[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
            Self::Worker {
                model_max_context, ..
            } => *model_max_context,
        }
    }

    fn tokenizer(&self) -> Option<&BpeTokenizer> {
        Some(self.bpe_tokenizer())
    }

    fn messages_history(&self) -> Option<bool> {
        Some(match self {
            Self::Cpu(_) => false,
            #[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
            Self::Worker {
                restore_empty_reasoning,
                ..
            } => *restore_empty_reasoning,
        })
    }

    fn prepare_lattice_with_thinking(
        &self,
        req: &ChatRequest,
        model_id: &str,
        defaults: GenerationDefaults,
        max_tokens_cap: usize,
        vision_supported: bool,
    ) -> Result<(PreparedChatRequest, bool), ApiError> {
        let profile = ServeProfile::lattice(model_id, max_tokens_cap);
        let profile = match (self, vision_supported) {
            (Self::Cpu(_), _) => profile.with_vision_support(false),
            #[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
            (Self::Worker { .. }, vision) => profile
                .with_vision_support(vision)
                .with_logprobs_support(false),
        };
        prepare_chat_request_with_profile(
            req,
            defaults,
            profile,
            |prompt| self.tokenize_len(prompt),
            || self.max_context(),
        )
    }

    fn normalize_standalone(
        &self,
        req: &ChatRequest,
        defaults: GenerationDefaults,
        model_id: &str,
        vision_supported: bool,
    ) -> Result<ValidatedChatRequest, ApiError> {
        normalize_request(
            req,
            defaults,
            ServeProfile::lattice_serve(model_id, self.max_context())
                .with_vision_support(vision_supported),
        )
    }

    fn standalone_generate_config(&self, req: &ValidatedChatRequest) -> GenerateConfig {
        build_cfg(req)
    }

    fn prepare_standalone(
        &self,
        req: &ChatRequest,
        defaults: GenerationDefaults,
        model_id: &str,
        vision_supported: bool,
    ) -> Result<(ValidatedChatRequest, GenerateConfig), ApiError> {
        prepare_standalone_chat_request(
            req,
            defaults,
            ServeProfile::lattice_serve(model_id, self.max_context())
                .with_vision_support(vision_supported),
        )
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
    ) -> GenerateConfig {
        lattice_gen_cfg(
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

    fn refuse_standalone_unsupported(&self, _req: &ChatRequest) -> Result<(), ApiError> {
        Ok(())
    }

    fn supports_adapters(&self) -> bool {
        !matches!(self, Self::Cpu(_))
    }
}

impl PreparationHandle {
    pub(super) fn qwen_cpu(source: QwenCpuSource) -> Self {
        Self::new(Arc::new(QwenPreparation::Cpu(source)))
    }

    #[cfg(test)]
    pub(crate) fn qwen(tokenizer: Arc<BpeTokenizer>, model_max_context: usize) -> Self {
        Self::qwen_with_history(tokenizer, model_max_context, false)
    }

    #[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
    pub(crate) fn qwen_with_history(
        tokenizer: Arc<BpeTokenizer>,
        model_max_context: usize,
        restore_empty_reasoning: bool,
    ) -> Self {
        Self::new(Arc::new(QwenPreparation::Worker {
            tokenizer,
            model_max_context,
            restore_empty_reasoning,
        }))
    }

    pub(crate) fn prepare_messages(
        &self,
        req: &ChatRequest,
        model_id: &str,
        max_tokens_cap: usize,
        top_k: Option<usize>,
    ) -> Result<(LatticeExecutionRequest, usize), ApiError> {
        let restore = self
            .provider()
            .messages_history()
            .ok_or_else(|| ApiError::BadRequest {
                code: "unsupported_provider",
                message: "provider does not support Messages".into(),
            })?;
        let mut count = 0;
        let (prepared, thinking) = prepare_chat_with_history(
            req,
            GenerationDefaults::standard(max_tokens_cap),
            ServeProfile::lattice(model_id, max_tokens_cap),
            restore,
            |prompt| {
                count = self.tokenize_len(prompt);
                count
            },
            || self.max_context(),
        )?;
        let chat = self.provider().configure_lattice(prepared, thinking);
        let mut config = chat.config;
        if let Some(k) = top_k {
            config.top_k = k;
        }
        Ok((
            LatticeExecutionRequest {
                prompt: chat.prepared.prompt,
                config,
                messages: Some(chat.prepared.messages),
                selection: Vec::new(),
                explicitly_thinking: false,
            },
            count,
        ))
    }
}

pub(crate) fn prepare_chat_request(
    req: &ChatRequest,
    model_id: &str,
    defaults: GenerationDefaults,
    max_tokens_cap: usize,
    vision_supported: bool,
    tokenize_len: impl FnOnce(&str) -> usize,
    max_context: impl FnOnce() -> usize,
) -> Result<(PreparedChatRequest, bool), ApiError> {
    prepare_chat_request_with_profile(
        req,
        defaults,
        ServeProfile::lattice(model_id, max_tokens_cap).with_vision_support(vision_supported),
        tokenize_len,
        max_context,
    )
}

fn prepare_chat_request_with_profile(
    req: &ChatRequest,
    defaults: GenerationDefaults,
    profile: ServeProfile<'_>,
    tokenize_len: impl FnOnce(&str) -> usize,
    max_context: impl FnOnce() -> usize,
) -> Result<(PreparedChatRequest, bool), ApiError> {
    prepare_chat_with_history(req, defaults, profile, false, tokenize_len, max_context)
}

fn prepare_chat_with_history(
    req: &ChatRequest,
    defaults: GenerationDefaults,
    profile: ServeProfile<'_>,
    restore_empty_reasoning: bool,
    tokenize_len: impl FnOnce(&str) -> usize,
    max_context: impl FnOnce() -> usize,
) -> Result<(PreparedChatRequest, bool), ApiError> {
    let (validated, prompt, enable_thinking) = normalize_request_with_context_and_thinking(
        req,
        defaults,
        profile,
        |messages, max_tokens, reasoning_budget, enable_thinking, total_cap| {
            refuse_reserved_characters(messages)?;
            let prompt = if restore_empty_reasoning {
                super::framed::render_framed_with_thinking_and_history(
                    messages
                        .iter()
                        .map(|m| (m.role.as_str(), m.content.as_str())),
                    enable_thinking,
                    true,
                )
            } else {
                QwenPromptAdapter.render_with_thinking(messages, enable_thinking)
            }?;
            let prompt_token_count = tokenize_len(&prompt);
            crate::serve::contract::validate_context_window_with_total_cap(
                prompt_token_count,
                max_tokens,
                reasoning_budget,
                total_cap,
                max_context(),
            )?;
            Ok(prompt)
        },
    )?;
    let ValidatedChatRequest {
        messages,
        max_tokens,
        total_token_cap,
        temperature,
        top_p,
        logprobs,
        stop_strings,
        reasoning_budget,
        seed,
        stream,
        ..
    } = validated;
    let messages = into_engine_chat_messages(messages)?;

    Ok((
        PreparedChatRequest {
            messages,
            max_tokens,
            total_token_cap,
            temperature,
            top_p,
            logprobs,
            prompt,
            stop_strings,
            reasoning_budget,
            seed,
            stream,
        },
        enable_thinking,
    ))
}

pub(crate) fn lattice_gen_cfg(
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: Option<u64>,
    stop_strings: Vec<String>,
    reasoning_budget: Option<usize>,
    logprobs: Option<usize>,
    enable_thinking: bool,
) -> GenerateConfig {
    QwenPromptAdapter.lattice_generate_config(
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

pub(crate) fn build_cfg(req: &ValidatedChatRequest) -> GenerateConfig {
    QwenPromptAdapter.generate_config(req)
}

pub(crate) fn prepare_standalone_chat_request(
    req: &ChatRequest,
    defaults: GenerationDefaults,
    profile: ServeProfile<'_>,
) -> Result<(ValidatedChatRequest, GenerateConfig), ApiError> {
    let (validated, _, enable_thinking) =
        normalize_request_with_context_and_thinking(req, defaults, profile, |_, _, _, _, _| {
            Ok(String::new())
        })?;
    let mut config = build_cfg(&validated);
    config.enable_thinking = enable_thinking;
    config.reasoning_budget = config.reasoning_budget.filter(|_| enable_thinking);
    Ok((validated, config))
}

#[cfg(test)]
mod tests;
