use crate::serve::ApiError;
use crate::serve::contract::{
    ChatRequest, GenerationDefaults, MessageContent, NormalizedChatMessage, NormalizedChatRole,
    RequestedChatOptions, ServeProfile, ValidatedChatRequest, normalize_requested_options,
};
use crate::serve::prepare::PreparedChatRequest;
use crate::serve::prepare::PreparedGemmaChatRequest;
use crate::serve::prompt_adapter::{GemmaPromptAdapter, PromptAdapter};
use crate::serving_cpu::GemmaCpuServing;
use crate::serving_preparation::{PreparationHandle, PreparedCpuChat, RequestPreparation};
use crate::serving_provider::providers::framed_prompt::{
    PromptBuilder, PromptMarker, PromptPiece, prompt_pieces, refuse_reserved_characters,
};
use lattice_inference::error::InferenceError;
use lattice_inference::generation::GenerateConfig;
use lattice_inference::model::gemma4_config::Gemma4Config;
use lattice_inference::serving_support::resolve_stop_token_ids;
use lattice_inference::tokenizer::Tokenizer;
use lattice_inference::tokenizer::bpe::BpeTokenizer;
use lattice_inference::tokenizer::gemma_bpe::GemmaBpeTokenizer;
use std::path::Path;
use std::sync::Arc;

const GEMMA_THOUGHT_OPEN: &str = "<|channel>";
const GEMMA_THOUGHT_CLOSE: &str = "<channel|>";

/// A marker the Gemma chat template writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GemmaMarker {
    Bos,
    TurnOpen,
    TurnClose,
}

impl GemmaMarker {
    /// Every marker, in declaration order.
    pub(crate) const ALL: [Self; 3] = [Self::Bos, Self::TurnOpen, Self::TurnClose];
}

impl PromptMarker for GemmaMarker {
    const MARKERS: &'static [Self] = &Self::ALL;

    fn spelling(self) -> &'static str {
        match self {
            Self::Bos => "<bos>",
            Self::TurnOpen => "<|turn>",
            Self::TurnClose => "<turn|>",
        }
    }
}

impl GemmaPromptAdapter {
    /// Read the adapter from a Gemma 4 checkpoint directory: `config.json`
    /// (admitted as the supported E2B text configuration), the
    /// `generation_config.json` / `config.json` end-of-sequence ids, and the
    /// BOS and end-of-turn spellings in `tokenizer_config.json`. Message text
    /// is encoded with no added token matched.
    ///
    /// # Errors
    /// Fails when a file is missing or malformed, when the BOS or end-of-turn
    /// token is not the one the template writes, when a template marker is
    /// not a single token of `tokenizer`, or when the checkpoint's stop ids do
    /// not include the end-of-turn token the template writes.
    pub fn from_model_dir(
        dir: &Path,
        tokenizer: &GemmaBpeTokenizer,
    ) -> Result<Self, InferenceError> {
        let config = Gemma4Config::from_model_dir(dir)?;
        let stop_token_ids = resolve_stop_token_ids(dir, config.eos_token_id);

        let path = dir.join("tokenizer_config.json");
        let text = lattice_weights::bounded_config::read_config_json_bounded(
            &path,
            "tokenizer_config.json",
        )?;
        let tokenizer_config: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| InferenceError::Inference(format!("invalid {}: {e}", path.display())))?;
        let token_field = |field: &str| -> Result<String, InferenceError> {
            tokenizer_config
                .get(field)
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| {
                    InferenceError::Inference(format!(
                        "{} has no string field '{field}'",
                        path.display()
                    ))
                })
        };
        for (field, marker, name) in [
            ("bos_token", GemmaMarker::Bos, "BOS"),
            ("eot_token", GemmaMarker::TurnClose, "end-of-turn"),
        ] {
            let token = token_field(field)?;
            if token != marker.spelling() {
                return Err(InferenceError::Inference(format!(
                    "tokenizer_config.json {name} token {token:?} is not the template's {:?}",
                    marker.spelling()
                )));
            }
        }
        let mut marker_ids = [0; GemmaMarker::ALL.len()];
        for marker in GemmaMarker::ALL {
            marker_ids[marker as usize] = single_token_id(tokenizer, marker.spelling())?;
        }
        let end_of_turn_id = marker_ids[GemmaMarker::TurnClose as usize];
        if !stop_token_ids.contains(&end_of_turn_id) {
            return Err(InferenceError::Inference(format!(
                "checkpoint stop ids {stop_token_ids:?} omit the end-of-turn token \
                 {:?} (id {end_of_turn_id})",
                GemmaMarker::TurnClose.spelling()
            )));
        }
        Ok(Self {
            marker_ids,
            stop_token_ids,
        })
    }

    /// The token ids of a prompt this adapter rendered: each template marker
    /// as its id, the text between with no added-token matching, so a token's
    /// spelling inside a message stays text. Nothing is added or truncated.
    #[doc(hidden)]
    pub fn prompt_token_ids(&self, tokenizer: &GemmaBpeTokenizer, prompt: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for piece in prompt_pieces::<GemmaMarker>(prompt) {
            match piece {
                PromptPiece::Marker(marker) => ids.push(self.marker_ids[marker as usize]),
                PromptPiece::Text(text) => ids.extend(
                    lattice_tokenizer::__internal::encode_gemma_text_without_added_tokens(
                        tokenizer, text,
                    ),
                ),
            }
        }
        ids
    }
}

fn single_token_id(tokenizer: &GemmaBpeTokenizer, token: &str) -> Result<u32, InferenceError> {
    let tokenized = tokenizer.tokenize(token);
    match tokenized.input_ids.get(..tokenized.real_length) {
        Some([id]) => Ok(*id),
        _ => Err(InferenceError::Inference(format!(
            "{token:?} is not a single tokenizer token"
        ))),
    }
}

pub(crate) fn template_trim(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

fn strip_thinking(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for part in text.split(GEMMA_THOUGHT_CLOSE) {
        match part.split_once(GEMMA_THOUGHT_OPEN) {
            Some((kept, _)) => out.push_str(kept),
            None => out.push_str(part),
        }
    }
    template_trim(&out).to_owned()
}

fn gemma_role(role: NormalizedChatRole) -> &'static str {
    match role {
        NormalizedChatRole::System => "system",
        NormalizedChatRole::User => "user",
        NormalizedChatRole::Assistant => "model",
    }
}

fn push_turn_open(prompt: &mut PromptBuilder<GemmaMarker>, role: &str) -> Result<(), ApiError> {
    prompt.marker(GemmaMarker::TurnOpen);
    prompt.text(role)?;
    prompt.text("\n")
}

fn push_turn_close(prompt: &mut PromptBuilder<GemmaMarker>) -> Result<(), ApiError> {
    prompt.marker(GemmaMarker::TurnClose);
    prompt.text("\n")
}

impl PromptAdapter for GemmaPromptAdapter {
    /// The prompt with each template marker framed, so message text never
    /// becomes a marker; [`GemmaPromptAdapter::prompt_token_ids`] tokenizes it.
    ///
    /// # Errors
    /// `invalid_messages` when a message's content holds U+FDD0 or U+FDD1.
    fn render(&self, messages: &[NormalizedChatMessage]) -> Result<String, ApiError> {
        let mut prompt = PromptBuilder::new();
        prompt.marker(GemmaMarker::Bos);
        let mut turns = messages;
        if let Some((first, rest)) = messages.split_first()
            && first.role == NormalizedChatRole::System
        {
            push_turn_open(&mut prompt, "system")?;
            prompt.text(template_trim(&first.content))?;
            push_turn_close(&mut prompt)?;
            turns = rest;
        }
        let mut continues_model_turn = false;
        for (index, message) in turns.iter().enumerate() {
            if !continues_model_turn {
                push_turn_open(&mut prompt, gemma_role(message.role))?;
            }
            let is_assistant = message.role == NormalizedChatRole::Assistant;
            if is_assistant {
                prompt.text(&strip_thinking(&message.content))?;
            } else {
                prompt.text(template_trim(&message.content))?;
            }
            continues_model_turn = is_assistant
                && turns
                    .get(index + 1)
                    .is_some_and(|next| next.role == NormalizedChatRole::Assistant);
            if !continues_model_turn {
                push_turn_close(&mut prompt)?;
            }
        }
        push_turn_open(&mut prompt, "model")?;
        Ok(prompt.finish().into_framed())
    }

    fn stop_token_ids(&self) -> &[u32] {
        &self.stop_token_ids
    }

    fn apply_defaults(
        &self,
        generation: GenerationDefaults,
        options: RequestedChatOptions,
    ) -> Result<ValidatedChatRequest, ApiError> {
        if options.enable_thinking == Some(true) {
            return Err(unsupported(
                "enable_thinking is not supported for this model",
            ));
        }
        if options
            .messages
            .iter()
            .any(|message| message.image.is_some())
        {
            return Err(ApiError::BadRequest {
                message: "image input requires a vision-capable model".to_owned(),
                code: "vision_unsupported",
            });
        }
        if options.logprobs == Some(true) {
            return Err(unsupported("logprobs are not supported for this model"));
        }
        if !options.stop_strings.is_empty() {
            return Err(unsupported("stop is not supported for this model"));
        }
        if options.reasoning_budget.is_some_and(|budget| budget > 0) {
            return Err(unsupported(
                "reasoning_budget is not supported for this model",
            ));
        }
        let max_tokens = crate::serve::contract::apply_max_tokens_policy(
            options.max_tokens.unwrap_or(generation.max_tokens),
            options.max_tokens_policy,
        )?;
        Ok(ValidatedChatRequest {
            messages: options.messages,
            max_tokens,
            total_token_cap: options.total_token_cap_requested.then_some(max_tokens),
            temperature: crate::serve::contract::validate_temperature(
                options.temperature.unwrap_or(generation.temperature),
            )?,
            top_k: options.top_k.unwrap_or(generation.top_k),
            top_p: crate::serve::contract::validate_top_p(
                options.top_p.unwrap_or(generation.top_p),
            )?,
            min_p: options.min_p,
            repetition_penalty: options
                .repetition_penalty
                .unwrap_or(generation.repetition_penalty),
            seed: options.seed,
            stream: options.stream.unwrap_or(false),
            stop_strings: options.stop_strings,
            reasoning_budget: None,
            logprobs: None,
        })
    }

    fn generate_config(&self, req: &ValidatedChatRequest) -> GenerateConfig {
        let mut c = GenerateConfig::default();
        c.max_new_tokens = req.max_tokens;
        c.total_token_cap = req.total_token_cap;
        c.temperature = req.temperature;
        c.top_k = req.top_k;
        c.top_p = req.top_p;
        if let Some(min_p) = req.min_p {
            c.min_p = min_p;
        }
        c.repetition_penalty = req.repetition_penalty;
        c.seed = req.seed;
        c.stop_token_ids = self.stop_token_ids.clone();
        c.enable_thinking = false;
        c.enable_mtp = None;
        c.grammar = None;
        c.stop_strings = req.stop_strings.clone();
        c.reasoning_budget = req.reasoning_budget;
        c.logprobs = req.logprobs;
        c
    }
}

fn unsupported(message: &str) -> ApiError {
    ApiError::BadRequest {
        message: message.to_owned(),
        code: "unsupported_feature",
    }
}

struct GemmaPreparation {
    serving: Arc<GemmaCpuServing>,
}

impl RequestPreparation for GemmaPreparation {
    fn tokenize_len(&self, prompt: &str) -> usize {
        self.serving.tokenize_len(prompt)
    }

    fn max_context(&self) -> usize {
        self.serving.max_context()
    }

    fn tokenizer(&self) -> Option<&BpeTokenizer> {
        None
    }

    fn prepare_cpu(
        &self,
        req: &ChatRequest,
        model_id: &str,
        defaults: GenerationDefaults,
        max_tokens_cap: usize,
    ) -> Result<PreparedCpuChat, ApiError> {
        let (prepared, config) =
            self.serving
                .prepare(req, model_id, defaults.max_tokens, max_tokens_cap)?;
        Ok(PreparedCpuChat { prepared, config })
    }

    fn prepare_lattice_with_thinking(
        &self,
        req: &ChatRequest,
        model_id: &str,
        defaults: GenerationDefaults,
        max_tokens_cap: usize,
        _vision_supported: bool,
    ) -> Result<(PreparedChatRequest, bool), ApiError> {
        self.serving
            .prepare(req, model_id, defaults.max_tokens, max_tokens_cap)
            .map(|(prepared, config)| (prepared, config.enable_thinking))
    }

    fn normalize_standalone(
        &self,
        req: &ChatRequest,
        defaults: GenerationDefaults,
        model_id: &str,
        _vision_supported: bool,
    ) -> Result<ValidatedChatRequest, ApiError> {
        self.serving.normalize_standalone(req, defaults, model_id)
    }

    fn standalone_generate_config(&self, req: &ValidatedChatRequest) -> GenerateConfig {
        self.serving.standalone_generate_config(req)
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
        _enable_thinking: bool,
    ) -> GenerateConfig {
        self.serving.lattice_generate_config(
            max_tokens,
            temperature,
            top_p,
            seed,
            stop_strings,
            reasoning_budget,
            logprobs,
        )
    }

    fn refuse_standalone_unsupported(&self, req: &ChatRequest) -> Result<(), ApiError> {
        if req
            .lora
            .as_ref()
            .is_some_and(|selection| !selection.is_empty())
        {
            return Err(lora_unsupported_backend());
        }
        if req
            .response_format
            .as_ref()
            .is_some_and(|format| format.r#type == "json_schema")
        {
            return Err(ApiError::BadRequest {
                message: "response_format.type 'json_schema' is not supported for this \
                          model; use 'text'"
                    .to_string(),
                code: "unsupported_feature",
            });
        }
        Ok(())
    }

    fn supports_adapters(&self) -> bool {
        false
    }
}

impl PreparationHandle {
    pub(crate) fn gemma(serving: Arc<GemmaCpuServing>) -> Self {
        Self::new(Arc::new(GemmaPreparation { serving }))
    }
}

pub(crate) fn prepare_gemma_chat_request(
    adapter: &GemmaPromptAdapter,
    req: &ChatRequest,
    model_id: &str,
    default_max_tokens: usize,
    max_tokens_cap: usize,
    tokenize_len: impl FnOnce(&str) -> usize,
    max_context: impl FnOnce() -> usize,
) -> Result<PreparedGemmaChatRequest, ApiError> {
    let options =
        normalize_requested_options(req, ServeProfile::lattice(model_id, max_tokens_cap))?;
    if req
        .messages
        .iter()
        .any(|message| matches!(message.content, MessageContent::Parts(_)))
    {
        return Err(ApiError::BadRequest {
            message: "typed content parts are not supported for this model; send message \
                      content as a string"
                .to_string(),
            code: "unsupported_feature",
        });
    }
    refuse_reserved_characters(&options.messages)?;
    let validated =
        adapter.apply_defaults(GenerationDefaults::standard(default_max_tokens), options)?;
    let prompt = adapter.render(&validated.messages)?;
    crate::serve::contract::validate_context_window_with_total_cap(
        tokenize_len(&prompt),
        validated.max_tokens,
        validated.reasoning_budget,
        validated.total_token_cap,
        max_context(),
    )?;
    Ok(PreparedGemmaChatRequest {
        gen_cfg: adapter.generate_config(&validated),
        stream: validated.stream,
        prompt,
    })
}

pub(crate) fn lora_unsupported_backend() -> ApiError {
    ApiError::BadRequest {
        message: "runtime LoRA adapters are not supported for this model".to_string(),
        code: "lora_unsupported_backend",
    }
}
