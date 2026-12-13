//! Shared OpenAI chat-completions request parsing and normalization.

use base64::Engine as _;
use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;

use super::prompt_adapter::QwenChatDefaults;
use super::{ApiError, REQUEST_BODY_LIMIT_BYTES};

/// Maximum number of messages accepted in a single chat request, enforced
/// before per-message engine allocation (`normalize_messages`), chat-template
/// formatting, or tokenization runs. [`REQUEST_BODY_LIMIT_BYTES`] bounds the
/// wire size of a request but not the CPU/memory cost of processing it:
/// a request built from many tiny (even empty) messages pays the per-message
/// cost — a normalized-message allocation, a chat-template formatting pass,
/// and a share of tokenization — `messages.len()` times regardless of how
/// little content each message carries. 4096 is generous headroom over any
/// real chat history (a long-running multi-turn agent conversation runs to
/// low hundreds of turns) while closing that amplification.
pub const MAX_MESSAGE_COUNT: usize = 4096;

/// Maximum summed byte length of all message content in a single chat
/// request, enforced at the same point as [`MAX_MESSAGE_COUNT`]. Content is
/// a strict subset of the request body, so this can never exceed
/// [`REQUEST_BODY_LIMIT_BYTES`] in practice — the shared contract still
/// states it as its own explicit invariant so the bound holds independent of
/// the current body-size cap and of which content encoding (a plain string
/// vs. typed content parts) a client uses.
pub const MAX_CUMULATIVE_CONTENT_BYTES: usize = REQUEST_BODY_LIMIT_BYTES;

/// Maximum decoded bytes accepted for one inline chat image.
///
/// The daemon's existing validate-before-materialize preflight limits any
/// content-part string to 65,536 bytes. A 48,000-byte binary payload expands
/// to exactly 64,000 base64 bytes, leaving room for the longest accepted
/// `data:image/*;base64,` prefix while keeping both HTTP binaries on the same
/// effective image limit.
pub const MAX_DECODED_IMAGE_BYTES: usize = 48_000;

/// Maximum base64 payload length corresponding to
/// [`MAX_DECODED_IMAGE_BYTES`].
const MAX_ENCODED_IMAGE_BYTES: usize = 4 * MAX_DECODED_IMAGE_BYTES.div_ceil(3);

/// Maximum byte length of a single stop string, enforced in
/// [`parse_stop_strings`] before the string is stored in a
/// `StopStringMatcher`. `StopStringMatcher` rescans a `max_stop`-byte window
/// of the accumulated decode text on every generated token
/// (`crates/arch/src/stop_strings.rs`), where `max_stop` is
/// the longest configured stop string — so an unbounded stop string turns
/// every decode step for the rest of generation into a scan proportional to
/// that string's length, and the matcher also retains that many bytes of
/// held-back output. 4096 bytes is generous headroom over any real stop
/// delimiter (a handful of characters up to a full chat-template turn
/// marker) while closing that amplification.
pub const MAX_STOP_STRING_BYTES: usize = 4096;

pub(super) const MAX_STOPS: usize = 4;

/// Maximum summed byte length across all stop strings in one request,
/// enforced at the same point as [`MAX_STOP_STRING_BYTES`]. Deliberately set
/// below `4 * MAX_STOP_STRING_BYTES` (the max the 4-element array-length cap
/// combined with the per-string cap could otherwise reach,
/// [`parse_stop_strings`]) so this is a genuine, independently reachable
/// bound rather than one implied away by the other two caps.
pub const MAX_CUMULATIVE_STOP_BYTES: usize = 2 * MAX_STOP_STRING_BYTES;

/// Superset of the chat-completions request fields accepted by either HTTP server.
///
/// Top-level fields not modeled here (e.g. `presence_penalty`, `frequency_penalty`,
/// `logit_bias`, `user`) are ignored rather than rejected, matching standard
/// OpenAI-compatible client behavior on both serving endpoints.
#[derive(Debug, Deserialize)]
#[non_exhaustive]
pub struct ChatRequest {
    /// Ordered resident adapters to apply, in three distinguishable states
    /// (ADR-094, amended 2026-09-21). `None` when the field is omitted: route,
    /// when routing is enabled, and the base model when it is not, which is what
    /// omitting it does today. `Some(vec![])` when the client sends an explicit
    /// `[]`: the base model, pinned, never routed. `Some(list)`: that list,
    /// never routed.
    ///
    /// `Option` rather than a bare `Vec` for the same reason `model` below is
    /// `Option<String>` — under `#[serde(default)]` an absent `Vec` and an
    /// explicit `[]` deserialize to the identical value, and these three are
    /// resolved differently, so the distinction must survive deserialization.
    /// Classify it with [`super::lora::requested_adapters`] rather than matching
    /// on the shape here.
    #[serde(default)]
    pub lora: Option<Vec<super::lora::LoraSelection>>,
    /// Requested model identifier. `None` when the field is omitted; `Some("")`
    /// when the client sends an explicit empty string — these are validated
    /// differently, so the distinction must survive deserialization.
    #[serde(default)]
    pub model: Option<String>,
    /// Conversation messages. Deserialization itself enforces
    /// [`MAX_MESSAGE_COUNT`] (see `deserialize_bounded_messages`), so the
    /// single authoritative `ChatRequest` parse both counts and materializes
    /// the array in one traversal.
    #[serde(default, deserialize_with = "deserialize_bounded_messages")]
    pub messages: Vec<Message>,
    /// Legacy generation-token budget.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Total generated-token limit, including reasoning and forced delimiters.
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus-sampling probability mass.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-k sampling limit. Kept as a raw, unparsed [`RawValue`] rather
    /// than `Option<usize>` or `Option<Value>`: on profiles that don't
    /// honor this field (it is accepted-and-ignored) a type-mismatched
    /// value must not hard-fail deserialization of the whole request, and
    /// `RawValue` -- unlike `Value` -- does not materialize a parsed tree
    /// at all, so an ignored field submitted as a huge nested payload costs
    /// nothing but the byte span it already occupies in `body`.
    /// [`normalize_request`] parses it strictly only on profiles that
    /// actually use it.
    #[serde(default)]
    pub top_k: Option<Box<RawValue>>,
    /// Min-p relative-probability threshold. See `top_k` for profile-specific parsing.
    #[serde(default)]
    pub min_p: Option<Box<RawValue>>,
    /// Repetition penalty. See `top_k` for why this is a raw [`RawValue`].
    #[serde(default)]
    pub repetition_penalty: Option<Box<RawValue>>,
    /// Deterministic sampling seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Whether to stream the response as SSE.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Options applying only to a streaming response.
    #[serde(default)]
    pub stream_options: Option<ChatStreamOptions>,
    /// String-level stop condition in OpenAI string-or-array form.
    #[serde(default)]
    pub stop: Option<Value>,
    /// Daemon reasoning-token budget extension. See `top_k` for why this is
    /// a raw [`RawValue`].
    #[serde(default)]
    pub reasoning_budget: Option<Box<RawValue>>,
    /// Template options remain raw so shape refusals use the shared API error
    /// before model preparation. Only boolean `enable_thinking` is accepted.
    #[serde(default, deserialize_with = "deserialize_chat_template_kwargs")]
    pub chat_template_kwargs: Option<Box<RawValue>>,
    /// Thinking effort, the OpenAI Chat Completions `reasoning_effort` string. Raw for the reason
    /// given at `top_k`: only the Inkling 2 provider reads it, and every other route accepts and
    /// ignores it whatever its type, as it did before the field was modeled.
    #[serde(default)]
    pub reasoning_effort: Option<Box<RawValue>>,
    /// Response-format constraint.
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    /// Tool definitions.
    #[serde(default)]
    pub tools: Option<Value>,
    /// Tool-selection policy.
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Whether to return sampled-token log probabilities.
    #[serde(default)]
    pub logprobs: Option<bool>,
    /// Number of alternative-token log probabilities to return.
    #[serde(default)]
    pub top_logprobs: Option<usize>,
    /// Number of completions to generate.
    #[serde(default)]
    pub n: Option<usize>,
}

/// Options controlling the streaming response.
#[derive(Debug, Deserialize)]
#[non_exhaustive]
pub struct ChatStreamOptions {
    /// Whether to include final token usage in the stream.
    #[serde(default)]
    pub include_usage: Option<bool>,
}

/// One input chat message.
#[derive(Debug)]
#[non_exhaustive]
pub struct Message {
    /// OpenAI message role.
    pub role: String,
    /// Plain text or typed content parts.
    pub content: MessageContent,
    /// Raw tool-call history, retained for unsupported-feature admission.
    pub tool_calls: Option<Box<RawValue>>,
}

fn tool_history_field(role: &str, calls: Option<&RawValue>) -> Option<&'static str> {
    if role == "tool" {
        return Some("role");
    }
    if let Some(raw) = calls {
        let value = raw.get().trim();
        if value != "null"
            && !value
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .is_some_and(|s| s.trim().is_empty())
        {
            return Some("tool_calls");
        }
    }
    None
}

const TOOL_HISTORY_ROLE_SENTINEL: &str = "lattice_tool_history_role";
const TOOL_HISTORY_CALLS_SENTINEL: &str = "lattice_tool_history_calls";

impl<'de> Deserialize<'de> for Message {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RawMessage {
            role: String,
            #[serde(default)]
            content: Option<Box<RawValue>>,
            #[serde(default)]
            tool_calls: Option<Box<RawValue>>,
        }
        let raw = RawMessage::deserialize(deserializer)?;
        let content = raw
            .content
            .as_ref()
            .and_then(|v| serde_json::from_str::<MessageContent>(v.get()).ok());
        let Some(content) = content else {
            if let Some(field) = tool_history_field(&raw.role, raw.tool_calls.as_deref()) {
                let marker = if field == "role" {
                    TOOL_HISTORY_ROLE_SENTINEL
                } else {
                    TOOL_HISTORY_CALLS_SENTINEL
                };
                return Err(serde::de::Error::custom(marker));
            }
            return Err(serde::de::Error::custom("invalid message content"));
        };
        Ok(Self {
            role: raw.role,
            content,
            tool_calls: raw.tool_calls,
        })
    }
}

/// Returns the tool-history refusal message encountered while decoding invalid content.
pub fn tool_history_parse_error(err: &serde_json::Error) -> Option<&'static str> {
    let text = err.to_string();
    if text.contains(TOOL_HISTORY_ROLE_SENTINEL) {
        Some("role 'tool' is not supported by this server")
    } else if text.contains(TOOL_HISTORY_CALLS_SENTINEL) {
        Some("messages[].tool_calls is not supported by this server")
    } else {
        None
    }
}

fn reject_tool_history(message: &Message) -> Result<(), ApiError> {
    if let Some(field) = tool_history_field(&message.role, message.tool_calls.as_deref()) {
        return Err(ApiError::BadRequest {
            message: if field == "role" {
                "role 'tool' is not supported by this server"
            } else {
                "messages[].tool_calls is not supported by this server"
            }
            .to_string(),
            code: "unsupported_feature",
        });
    }
    Ok(())
}

/// Validated role carried by a normalized serving-contract message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NormalizedChatRole {
    /// System instruction.
    System,
    /// User input.
    User,
    /// Assistant response included in the request history.
    Assistant,
}

impl NormalizedChatRole {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// Backend-independent chat message produced by request normalization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedChatMessage {
    /// Validated conversation role.
    pub role: NormalizedChatRole,
    /// Plain text content after typed text parts are concatenated.
    pub content: String,
    /// One inline image, preserving its position among the concatenated text
    /// parts. Only user messages may carry an image.
    pub image: Option<NormalizedChatImage>,
}

/// Validated inline image carried across the shared request contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedChatImage {
    /// Base64-decoded PNG or JPEG file bytes after strict data-URI validation.
    pub bytes: Vec<u8>,
    /// UTF-8 byte offset into [`NormalizedChatMessage::content`] where the
    /// image part appeared.
    pub text_offset: usize,
}

/// Message content represented as a string or a list of typed parts.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
#[non_exhaustive]
pub enum MessageContent {
    /// Plain text content.
    Text(String),
    /// OpenAI typed content parts.
    Parts(Vec<ContentPart>),
}

/// One typed OpenAI message-content part.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ContentPart {
    /// A text content part.
    Text { text: String },
    /// An image URL content part.
    ImageUrl { image_url: ImageUrl },
    /// A recognized wire part whose type is not supported by the engine.
    Unsupported { kind: String },
}

/// Image URL payload carried by an image content part.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImageUrl {
    /// Image URL or data URL.
    pub url: String,
    /// Optional OpenAI image-detail hint.
    #[serde(default)]
    pub detail: Option<String>,
}

#[derive(Deserialize)]
struct RawContentPart {
    #[serde(rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_url: Option<ImageUrl>,
}

impl<'de> Deserialize<'de> for ContentPart {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawContentPart::deserialize(deserializer)?;
        match raw.kind.as_deref() {
            Some("text") => raw.text.map(|text| Self::Text { text }).ok_or_else(|| {
                serde::de::Error::custom("text content part must include string field 'text'")
            }),
            Some("image_url") => raw
                .image_url
                .map(|image_url| Self::ImageUrl { image_url })
                .ok_or_else(|| {
                    serde::de::Error::custom(
                        "image_url content part must include object field 'image_url'",
                    )
                }),
            Some(kind) => Ok(Self::Unsupported {
                kind: kind.to_string(),
            }),
            None => Ok(Self::Unsupported {
                kind: "<missing>".to_string(),
            }),
        }
    }
}

/// OpenAI response-format request.
#[derive(Debug, Deserialize)]
#[non_exhaustive]
pub struct ResponseFormat {
    /// Requested response format name.
    pub r#type: String,
    /// Strict JSON Schema definition used by the daemon profile.
    #[serde(default)]
    pub json_schema: Option<JsonSchemaFormat>,
}

/// Strict JSON Schema response-format payload.
#[derive(Debug, Deserialize)]
#[non_exhaustive]
pub struct JsonSchemaFormat {
    /// Client-visible schema name.
    #[serde(default)]
    pub name: Option<String>,
    /// Whether strict schema enforcement is requested.
    #[serde(default)]
    pub strict: Option<bool>,
    /// JSON Schema document, kept as a raw, unparsed [`RawValue`] rather
    /// than `Value`: the `lattice` profile rejects `json_schema` outright
    /// (`structured_output_supported` is `false`), so materializing a full
    /// `Value` tree for this field during the outer `ChatRequest`
    /// deserialization would pay parse/allocation cost for every request on
    /// that profile before `reject_unsupported` ever runs -- a client can
    /// submit an arbitrarily large schema to force that cost repeatedly.
    /// The daemon profile, which does support `json_schema`, parses this
    /// span into a `Value` itself once admission has cheaply passed the
    /// type/name/strict checks (`admit_structured_request`).
    #[serde(default)]
    pub schema: Option<Box<RawValue>>,
}

/// Server sampling defaults used when a request omits a generation field.
#[derive(Debug, Clone, Copy)]
pub struct GenerationDefaults {
    /// Default generation-token budget.
    pub max_tokens: usize,
    /// Default temperature.
    pub temperature: f32,
    /// Default top-k limit.
    pub top_k: usize,
    /// Default nucleus-sampling mass.
    pub top_p: f32,
    /// Default repetition penalty.
    pub repetition_penalty: f32,
    /// Default reasoning budget.
    pub reasoning_budget: Option<usize>,
}

impl GenerationDefaults {
    /// Standard serving defaults with a caller-selected generation-token budget.
    pub const fn standard(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            temperature: 0.7,
            top_k: 50,
            top_p: 0.9,
            repetition_penalty: 1.1,
            reasoning_budget: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum ModelNamePolicy<'a> {
    RequiredExact(&'a str),
    OptionalExact(&'a str),
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum MaxTokensPolicy {
    RejectAbove { limit: usize },
    ClampToContext { context: usize },
}

/// Request-policy differences between the two server binaries.
#[derive(Debug, Clone, Copy)]
pub struct ServeProfile<'a> {
    model_name: ModelNamePolicy<'a>,
    max_tokens: MaxTokensPolicy,
    require_last_user: bool,
    stop_supported: bool,
    sampling_extensions_supported: bool,
    reasoning_budget_supported: bool,
    structured_output_supported: bool,
    logprobs_supported: bool,
    vision_supported: bool,
    /// Whether a conflicting `max_tokens`/`max_completion_tokens` pair is
    /// rejected ahead of the served-model check (matching each binary's
    /// pre-shared-contract precedence for this one check): `true` on the
    /// daemon profile, `false` on the `lattice` profile, where it is
    /// checked after the model check instead (see [`requested_max_tokens`]).
    max_tokens_conflict_checked_early: bool,
}

impl<'a> ServeProfile<'a> {
    /// Profile for the unified `lattice serve` route.
    pub fn lattice(model_id: &'a str, max_tokens_cap: usize) -> Self {
        Self {
            model_name: ModelNamePolicy::RequiredExact(model_id),
            max_tokens: MaxTokensPolicy::RejectAbove {
                limit: max_tokens_cap,
            },
            require_last_user: true,
            stop_supported: true,
            sampling_extensions_supported: false,
            reasoning_budget_supported: true,
            structured_output_supported: false,
            logprobs_supported: true,
            vision_supported: false,
            max_tokens_conflict_checked_early: false,
        }
    }

    /// Profile for the standalone `lattice_serve` daemon route.
    pub fn lattice_serve(model_id: &'a str, model_max_context: usize) -> Self {
        Self {
            model_name: ModelNamePolicy::OptionalExact(model_id),
            max_tokens: MaxTokensPolicy::ClampToContext {
                context: model_max_context,
            },
            require_last_user: false,
            stop_supported: true,
            sampling_extensions_supported: true,
            reasoning_budget_supported: true,
            structured_output_supported: true,
            logprobs_supported: false,
            vision_supported: false,
            max_tokens_conflict_checked_early: true,
        }
    }

    /// Declare whether the loaded checkpoint can execute the vision path.
    ///
    /// Profiles default to text-only so callers must opt in from concrete
    /// loaded-model metadata rather than from the requested model name.
    pub const fn with_vision_support(mut self, supported: bool) -> Self {
        self.vision_supported = supported;
        self
    }

    #[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
    pub(crate) const fn with_logprobs_support(mut self, supported: bool) -> Self {
        self.logprobs_supported = supported;
        self
    }
}

/// Fully normalized request fields consumed by generation adapters.
#[derive(Debug)]
pub struct ValidatedChatRequest {
    /// Validated backend-independent chat messages.
    pub messages: Vec<NormalizedChatMessage>,
    /// Effective generation-token budget after profile policy.
    pub max_tokens: usize,
    /// Optional total generated-token cap requested through `max_completion_tokens`.
    pub total_token_cap: Option<usize>,
    /// Validated temperature in `[0.0, 2.0]`.
    pub temperature: f32,
    /// Effective top-k sampling limit.
    pub top_k: usize,
    /// Validated top-p mass in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Validated min-p threshold, or none when omitted or ignored.
    pub min_p: Option<f32>,
    /// Effective repetition penalty.
    pub repetition_penalty: f32,
    /// Deterministic sampling seed.
    pub seed: Option<u64>,
    /// Whether to stream the response.
    pub stream: bool,
    /// Parsed string-level stop conditions.
    pub stop_strings: Vec<String>,
    /// Effective reasoning-token budget.
    pub reasoning_budget: Option<usize>,
    /// Number of alternative log probabilities to capture when enabled.
    pub logprobs: Option<usize>,
}

/// Validated chat options exactly as the request specified them, before any
/// model's defaults are applied.
///
/// Every option a request may omit is `None` when it was omitted (or sent as
/// JSON `null` where accepted), so an omitted option stays distinguishable
/// from one sent with the same value a default would have supplied. Values are kept as
/// sent: `max_tokens` is not yet clamped by the profile, and a
/// `reasoning_budget` of `0` is kept as `Some(0)`. Options a profile accepts
/// but ignores (`top_k` and `repetition_penalty` on the `lattice` profile)
/// are `None`. An explicit template thinking switch stays distinguishable
/// from the model's default. The model's stop tokens are supplied by its
/// defaults step.
///
/// Not a stable API. `#[doc(hidden)]` is a convention, not a semver
/// guarantee: this type may be reshaped, or folded into the worker-local
/// model factory, when that factory lands (rollout row R07 in
/// `docs/adr/R00-ROLLOUT.md`).
#[doc(hidden)]
#[derive(Debug)]
pub struct RequestedChatOptions {
    /// Validated backend-independent chat messages.
    pub messages: Vec<NormalizedChatMessage>,
    /// Requested generation limit, after resolving the two wire fields.
    pub max_tokens: Option<usize>,
    /// Whether the request supplied a non-null `max_completion_tokens`.
    pub total_token_cap_requested: bool,
    /// Temperature, validated in `[0.0, 2.0]`.
    pub temperature: Option<f32>,
    /// Top-k limit, when the profile applies it.
    pub top_k: Option<usize>,
    /// Top-p mass, validated in `(0.0, 1.0]`.
    pub top_p: Option<f32>,
    /// Min-p threshold, when the profile applies it.
    pub min_p: Option<f32>,
    /// Repetition penalty, when the profile applies it.
    pub repetition_penalty: Option<f32>,
    /// Deterministic sampling seed.
    pub seed: Option<u64>,
    /// Whether to stream the response.
    pub stream: Option<bool>,
    /// Parsed string-level stop conditions.
    pub stop_strings: Vec<String>,
    /// Reasoning-token budget, when the profile applies it.
    pub reasoning_budget: Option<usize>,
    /// Explicit `chat_template_kwargs.enable_thinking`, when supplied.
    pub enable_thinking: Option<bool>,
    /// Whether log probabilities were requested.
    pub logprobs: Option<bool>,
    /// Number of alternative log probabilities, validated at most 20.
    pub top_logprobs: Option<usize>,
    pub(crate) max_tokens_policy: MaxTokensPolicy,
    pub(crate) reasoning_budget_supported: bool,
}

/// Validate a request according to a named server profile without applying
/// any model defaults.
///
/// Runs the same validation as [`normalize_request`] in the same order and
/// makes every refusal that cannot depend on a default. Refusals that can
/// (an omitted option whose default is out of range, a reasoning budget on
/// an image request, the context window) belong to the model's defaults
/// step. Not a stable API; see [`RequestedChatOptions`].
#[doc(hidden)]
pub fn normalize_requested_options(
    req: &ChatRequest,
    profile: ServeProfile<'_>,
) -> Result<RequestedChatOptions, ApiError> {
    type NoContextCheck = fn(
        &[NormalizedChatMessage],
        usize,
        Option<usize>,
        bool,
        Option<usize>,
    ) -> Result<(), ApiError>;
    requested_options_inner::<(), NoContextCheck>(req, profile, None).map(|(options, _)| options)
}

/// Normalize one shared wire request according to a named server profile.
pub fn normalize_request(
    req: &ChatRequest,
    defaults: GenerationDefaults,
    profile: ServeProfile<'_>,
) -> Result<ValidatedChatRequest, ApiError> {
    normalize_request_inner(req, defaults, profile, |_, _, _, _, _| Ok(()))
        .map(|(validated, (), _)| validated)
}

/// Normalize a request while preserving the unified server's context-check precedence.
///
/// `check_context` runs after message and sampling validation (including the
/// resolved `reasoning_budget`, #831) but before stop parsing. It receives
/// the effective reasoning budget and optional total cap so it can apply the
/// appropriate full-window formula. Its returned
/// prompt is paired with the normalized request so the unified server
/// renders and tokenizes exactly once. The standalone daemon uses
/// [`normalize_request`] because its worker performs the prompt-aware
/// context check after tokenization.
pub fn normalize_request_with_context_and_budget(
    req: &ChatRequest,
    defaults: GenerationDefaults,
    profile: ServeProfile<'_>,
    check_context: impl FnOnce(
        &[NormalizedChatMessage],
        usize,
        Option<usize>,
        Option<usize>,
    ) -> Result<String, ApiError>,
) -> Result<(ValidatedChatRequest, String), ApiError> {
    normalize_request_inner(
        req,
        defaults,
        profile,
        |messages, max_tokens, budget, _, total| check_context(messages, max_tokens, budget, total),
    )
    .map(|(validated, prompt, _)| (validated, prompt))
}

/// Keep prompt rendering and context accounting on the same effective template mode.
pub(crate) fn normalize_request_with_context_and_thinking(
    req: &ChatRequest,
    defaults: GenerationDefaults,
    profile: ServeProfile<'_>,
    check_context: impl FnOnce(
        &[NormalizedChatMessage],
        usize,
        Option<usize>,
        bool,
        Option<usize>,
    ) -> Result<String, ApiError>,
) -> Result<(ValidatedChatRequest, String, bool), ApiError> {
    normalize_request_inner(req, defaults, profile, check_context)
}

/// No-reasoning-budget form of [`normalize_request_with_context_and_budget`].
///
/// Delegates with the reasoning-budget argument dropped from the callback,
/// preserving the published 2-arg-callback signature.
pub fn normalize_request_with_context(
    req: &ChatRequest,
    defaults: GenerationDefaults,
    profile: ServeProfile<'_>,
    check_context: impl FnOnce(&[NormalizedChatMessage], usize) -> Result<String, ApiError>,
) -> Result<(ValidatedChatRequest, String), ApiError> {
    normalize_request_with_context_and_budget(
        req,
        defaults,
        profile,
        |messages, max_tokens, _reasoning_budget, _total| check_context(messages, max_tokens),
    )
}

fn normalize_request_inner<C>(
    req: &ChatRequest,
    defaults: GenerationDefaults,
    profile: ServeProfile<'_>,
    check_context: impl FnOnce(
        &[NormalizedChatMessage],
        usize,
        Option<usize>,
        bool,
        Option<usize>,
    ) -> Result<C, ApiError>,
) -> Result<(ValidatedChatRequest, C, bool), ApiError> {
    let step = QwenChatDefaults::new(defaults);
    let (options, context) = requested_options_inner(req, profile, Some((&step, check_context)))?;
    let enable_thinking = step.enable_thinking(options.enable_thinking, options.reasoning_budget);
    let validated = step.apply(options)?;
    match context {
        Some(context) => Ok((validated, context, enable_thinking)),
        None => Err(ApiError::Internal {
            message: "chat request preparation skipped its context check".to_string(),
        }),
    }
}

/// The shared validation cascade. With a defaults step, the step resolves
/// each defaulted option at the position the cascade has always resolved
/// it, so a refusal caused by a default keeps its precedence, and the
/// context check runs on the effective values; without one, only refusals
/// that cannot depend on a default are made.
fn requested_options_inner<C, F>(
    req: &ChatRequest,
    profile: ServeProfile<'_>,
    step: Option<(&QwenChatDefaults, F)>,
) -> Result<(RequestedChatOptions, Option<C>), ApiError>
where
    F: FnOnce(
        &[NormalizedChatMessage],
        usize,
        Option<usize>,
        bool,
        Option<usize>,
    ) -> Result<C, ApiError>,
{
    reject_unsupported(req, profile)?;
    let enable_thinking = parse_chat_template_kwargs(&req.chat_template_kwargs)?;
    validate_model_name(req.model.as_deref(), profile.model_name)?;

    if req.messages.is_empty() {
        return Err(ApiError::BadRequest {
            message: "messages must not be empty".to_string(),
            code: "invalid_messages",
        });
    }
    check_message_bounds(&req.messages)?;
    if profile.require_last_user
        && req.messages.last().map(|message| message.role.as_str()) != Some("user")
    {
        return Err(ApiError::BadRequest {
            message: "the last message must have role 'user'".to_string(),
            code: "invalid_messages",
        });
    }

    let max_tokens = requested_max_tokens(req, profile.max_tokens_conflict_checked_early)?;
    if let Some(requested) = max_tokens {
        apply_max_tokens_policy(requested, profile.max_tokens)?;
    }
    let effective_max_tokens = match &step {
        Some((defaults, _)) => Some(defaults.max_tokens(max_tokens, profile.max_tokens)?),
        None => None,
    };
    let temperature = req.temperature.map(validate_temperature).transpose()?;
    if let Some((defaults, _)) = &step {
        defaults.temperature(temperature)?;
    }
    let top_p = req.top_p.map(validate_top_p).transpose()?;
    if let Some((defaults, _)) = &step {
        defaults.top_p(top_p)?;
    }
    let logprobs_enabled = normalize_logprobs(req)?.is_some();
    let messages = normalize_messages_with_vision(&req.messages, profile.vision_supported)?;
    let has_image = messages.iter().any(|message| message.image.is_some());
    if has_image && logprobs_enabled {
        unsupported("logprobs are not supported for image requests")?;
    }
    if has_image && req.stream.unwrap_or(false) {
        unsupported("streaming is not supported for image requests")?;
    }
    if has_image
        && req
            .response_format
            .as_ref()
            .is_some_and(|format| format.r#type == "json_schema")
    {
        image_unsupported_combination(
            "json_schema response format is not supported for image requests",
        )?;
    }
    // Parsed ahead of the context check (rather than in its pre-refactor spot
    // after the context check and `stop`) so the shared full-window formula
    // (`prompt + max_new_tokens + reasoning_budget + 1 <= max_context`, #831)
    // has the effective reasoning budget in hand when it runs -- the window
    // cannot be validated against a value that has not been parsed yet.
    let reasoning_budget = if profile.reasoning_budget_supported {
        parse_ignorable_field::<usize>(&req.reasoning_budget, "reasoning_budget")?
    } else {
        None
    };

    let context = match (step, effective_max_tokens) {
        (Some((defaults, check_context)), Some(effective_max_tokens)) => {
            let effective_enable_thinking =
                defaults.enable_thinking(enable_thinking, reasoning_budget);
            let effective_reasoning_budget = defaults.reasoning_budget(
                reasoning_budget,
                profile.reasoning_budget_supported,
                profile.max_tokens,
                effective_max_tokens,
                effective_enable_thinking,
                req.max_completion_tokens.is_some(),
            );
            if has_image && effective_reasoning_budget.is_some() {
                image_unsupported_combination(
                    "reasoning_budget is not supported for image requests",
                )?;
            }
            Some(check_context(
                &messages,
                effective_max_tokens,
                effective_reasoning_budget,
                effective_enable_thinking,
                req.max_completion_tokens.map(|_| effective_max_tokens),
            )?)
        }
        _ => None,
    };
    let stop_strings = if profile.stop_supported {
        parse_stop_strings(&req.stop)?
    } else {
        Vec::new()
    };

    let top_k = if profile.sampling_extensions_supported {
        parse_ignorable_field::<usize>(&req.top_k, "top_k")?
    } else {
        None
    };
    let repetition_penalty = if profile.sampling_extensions_supported {
        parse_ignorable_field::<f32>(&req.repetition_penalty, "repetition_penalty")?
    } else {
        None
    };

    let min_p = if profile.sampling_extensions_supported {
        let parsed =
            parse_ignorable_field::<f64>(&req.min_p, "min_p").map_err(|_| invalid_min_p())?;
        match (parsed, &req.min_p) {
            (Some(value), Some(raw)) => Some(validate_min_p(value, raw.get())?),
            (None, _) => None,
            (Some(_), None) => return Err(invalid_min_p()),
        }
    } else {
        None
    };

    Ok((
        RequestedChatOptions {
            messages,
            max_tokens,
            total_token_cap_requested: req.max_completion_tokens.is_some(),
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            seed: req.seed,
            stream: req.stream,
            stop_strings,
            reasoning_budget,
            enable_thinking,
            logprobs: req.logprobs,
            top_logprobs: req.top_logprobs,
            max_tokens_policy: profile.max_tokens,
            reasoning_budget_supported: profile.reasoning_budget_supported,
        },
        context,
    ))
}

/// Hard capability/shape checks that both pre-shared-contract binaries ran
/// *before* the served-model check, so a request combining a wrong model
/// with one of these violations gets the more specific rejection rather
/// than `model_not_found`. This grouping restores that precedence (B3):
/// pre-refactor, `lattice.rs`'s own `reject_unsupported` rejected
/// `stream: true` + `logprobs: true` here, and the standalone daemon's own
/// `reject_unsupported` rejected `logprobs`/`top_logprobs` outright (it
/// never supported them), ahead of the model-id match. The shared
/// `normalize_request` cascade had moved those two checks into
/// `normalize_logprobs`, which runs after `validate_model_name` -- silently
/// reordering client-observable first-error precedence. `top_logprobs`-
/// without-`logprobs` and `top_logprobs > 20` stay in `normalize_logprobs`
/// on logprobs-capable profiles, retaining their post-model-check position.
/// Profiles without logprobs support reject either field at the capability
/// check, including the unified server's Metal provider. The conflicting
/// `max_tokens`/`max_completion_tokens` check is
/// profile-gated (`ServeProfile::max_tokens_conflict_checked_early`)
/// instead of unconditionally grouped here: the daemon profile checked it
/// ahead of the model-id match pre-refactor, but the `lattice` profile
/// checked it after (inside its `validate_max_tokens`), so it runs from
/// [`requested_max_tokens`] on that profile instead.
fn reject_unsupported(req: &ChatRequest, profile: ServeProfile<'_>) -> Result<(), ApiError> {
    if req.stream_options.is_some() && req.stream != Some(true) {
        return unsupported("stream_options requires stream: true");
    }
    if req.tools.is_some() || req.tool_choice.is_some() {
        return unsupported("tools and tool_choice are not supported by this server");
    }
    if req.n == Some(0) {
        return unsupported("n must be at least 1");
    }
    if req.n.unwrap_or(1) > 1 {
        return unsupported("n > 1 is not supported");
    }
    if req.stop.is_some() && !profile.stop_supported {
        return unsupported("stop is not supported by this server");
    }
    if !profile.logprobs_supported && (req.logprobs.unwrap_or(false) || req.top_logprobs.is_some())
    {
        return unsupported("logprobs/top_logprobs are not supported by this server");
    }
    if req.stream == Some(true) && req.logprobs.unwrap_or(false) {
        return unsupported("logprobs is not supported together with stream: true");
    }
    if profile.max_tokens_conflict_checked_early {
        reject_conflicting_max_tokens(req)?;
    }
    // top_k and repetition_penalty are accepted-and-ignored (not rejected) on
    // profiles that don't support them, matching each server's
    // pre-shared-contract tolerance for these fields. reasoning_budget is
    // supported (applied, and strictly validated) on both profiles as of
    // #831 -- it no longer belongs in this ignore list.
    if let Some(format) = &req.response_format
        && format.r#type != "text"
        && !(profile.structured_output_supported && format.r#type == "json_schema")
    {
        return unsupported(format!(
            "response_format.type '{}' is not supported; use 'text'",
            format.r#type
        ));
    }
    Ok(())
}

/// Rejects a present-but-disagreeing `max_tokens`/`max_completion_tokens`
/// pair. Called from [`reject_unsupported`] (ahead of the model check) or
/// [`requested_max_tokens`] (after it), depending on
/// `ServeProfile::max_tokens_conflict_checked_early`.
fn reject_conflicting_max_tokens(req: &ChatRequest) -> Result<(), ApiError> {
    if let (Some(max_tokens), Some(max_completion_tokens)) =
        (req.max_tokens, req.max_completion_tokens)
        && max_tokens != max_completion_tokens
    {
        return Err(ApiError::BadRequest {
            message: format!(
                "max_tokens ({max_tokens}) and max_completion_tokens ({max_completion_tokens}) differ; supply only one"
            ),
            code: "invalid_request",
        });
    }
    Ok(())
}

/// Sentinel embedded in [`deserialize_bounded_messages`]'s error so callers
/// can distinguish "the array exceeded [`MAX_MESSAGE_COUNT`]" from any
/// other deserialization failure and surface the specific over-limit
/// message instead of a generic invalid-body error.
const MESSAGE_FLOOD_SENTINEL: &str = "lattice_message_flood_exceeded";

/// Deserializes `messages` while bailing the instant its element count
/// exceeds [`MAX_MESSAGE_COUNT`], instead of materializing an unbounded
/// `Vec<Message>` and checking its length afterward. The bail is
/// structural: `visit_seq` returns `Err` from inside its `next_element`
/// loop on the (`MAX_MESSAGE_COUNT` + 1)-th element, so an over-limit array
/// of any size N costs exactly `MAX_MESSAGE_COUNT` + 1 element-visits,
/// never N. This runs inline as part of the single authoritative
/// `ChatRequest` deserialization -- there is no separate raw-bytes preflight
/// pass over the same array.
fn deserialize_bounded_messages<'de, D>(deserializer: D) -> Result<Vec<Message>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    bounded::<_, _, MAX_MESSAGE_COUNT>(deserializer)
}

pub(super) fn bounded<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>, const LIMIT: usize>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    struct Visitor<T, const N: usize>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>, const N: usize> serde::de::Visitor<'de> for Visitor<T, N> {
        type Value = Vec<T>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an array of messages")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut messages = Vec::new();
            while let Some(message) = seq.next_element::<T>()? {
                messages.push(message);
                if messages.len() > N {
                    return Err(serde::de::Error::custom(MESSAGE_FLOOD_SENTINEL));
                }
            }
            Ok(messages)
        }
    }
    deserializer.deserialize_seq(Visitor::<T, LIMIT>(std::marker::PhantomData))
}

/// True when a `ChatRequest` deserialization failure was raised by
/// `deserialize_bounded_messages`'s count bound, so callers can surface
/// [`message_flood_text`] instead of a generic invalid-JSON-body error.
pub fn is_message_flood_error(err: &serde_json::Error) -> bool {
    err.to_string().contains(MESSAGE_FLOOD_SENTINEL)
}

/// Client-facing text for a message-flood rejection, shared so both server
/// binaries surface identical wording.
pub fn message_flood_text() -> String {
    format!("messages has more than {MAX_MESSAGE_COUNT} entries; maximum is {MAX_MESSAGE_COUNT}")
}

/// Reject requests whose message count or cumulative content size exceeds
/// [`MAX_MESSAGE_COUNT`] / [`MAX_CUMULATIVE_CONTENT_BYTES`], before any
/// per-message engine allocation, chat-template formatting, or tokenization
/// runs: a sub-body-cap request built from tens of thousands of tiny
/// messages must not reach those expensive stages before being rejected.
/// The message-count bound is already enforced during `ChatRequest`
/// deserialization ([`deserialize_bounded_messages`]) for both server
/// binaries, which build every `ChatRequest` that way; the check here
/// stays as defense-in-depth for any caller that constructs `messages`
/// directly. The cumulative-content-bytes bound has no earlier check.
fn check_message_bounds(messages: &[Message]) -> Result<(), ApiError> {
    if messages.len() > MAX_MESSAGE_COUNT {
        return Err(ApiError::BadRequest {
            message: format!(
                "messages has {} entries; maximum is {MAX_MESSAGE_COUNT}",
                messages.len()
            ),
            code: "invalid_request_body",
        });
    }
    let cumulative: usize = messages
        .iter()
        .map(|message| content_byte_len(&message.content))
        .sum();
    if cumulative > MAX_CUMULATIVE_CONTENT_BYTES {
        return Err(ApiError::BadRequest {
            message: format!(
                "messages content totals {cumulative} bytes; maximum is {MAX_CUMULATIVE_CONTENT_BYTES}"
            ),
            code: "invalid_request_body",
        });
    }
    Ok(())
}

fn content_byte_len(content: &MessageContent) -> usize {
    match content {
        MessageContent::Text(text) => text.len(),
        MessageContent::Parts(parts) => parts
            .iter()
            .map(|part| match part {
                ContentPart::Text { text } => text.len(),
                ContentPart::ImageUrl { image_url } => image_url.url.len(),
                ContentPart::Unsupported { kind } => kind.len(),
            })
            .sum(),
    }
}

fn deserialize_chat_template_kwargs<'de, D>(
    deserializer: D,
) -> Result<Option<Box<RawValue>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    // Preserve a present null for strict object validation instead of treating it as omitted.
    Box::<RawValue>::deserialize(deserializer).map(Some)
}

pub(crate) fn parse_chat_template_kwargs(
    value: &Option<Box<RawValue>>,
) -> Result<Option<bool>, ApiError> {
    let Some(value) = value else {
        return Ok(None);
    };
    struct Visitor;
    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = Option<bool>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an object containing only boolean field 'enable_thinking'")
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut enable_thinking = None;
            while let Some(key) = map.next_key::<String>()? {
                if key != "enable_thinking" {
                    return Err(serde::de::Error::unknown_field(&key, &["enable_thinking"]));
                }
                if enable_thinking.is_some() {
                    return Err(serde::de::Error::duplicate_field("enable_thinking"));
                }
                enable_thinking = Some(map.next_value::<bool>()?);
            }
            Ok(enable_thinking)
        }
    }
    let mut deserializer = serde_json::Deserializer::from_str(value.get());
    serde::Deserializer::deserialize_map(&mut deserializer, Visitor)
        .and_then(|option| {
            deserializer.end()?;
            Ok(option)
        })
        .map_err(|err| ApiError::BadRequest {
            message: format!("chat_template_kwargs is invalid: {err}"),
            code: "invalid_request_body",
        })
}

/// Parse a raw, unparsed [`RawValue`]-typed field that is only honored on
/// profiles that support it, and accepted-and-ignored otherwise. Called
/// only when the caller's profile honors the field, so a type-mismatched
/// value here (e.g. a string where a number is expected) is a genuine
/// client error, not a value this server would ignore anyway.
///
/// Never materializes a `Value` tree: `value` is the exact, unparsed byte
/// span serde captured for the field during the outer `ChatRequest`
/// deserialization (`Deserialize` for `RawValue` never recurses into the
/// span -- it just records where it starts and ends), so a malformed
/// extension field submitted as a near-body-sized nested array/object costs
/// nothing beyond that capture. Non-scalar values are rejected by
/// inspecting only the first non-whitespace byte of the span (`{` or `[`)
/// before any parse is attempted; scalars (string/number/bool/null) are
/// cheap by construction, so only they reach `from_str`.
///
/// An explicit JSON `null` is treated as an absent field (`None`), matching
/// what an omitted field would do -- serde's `Option<T>` handling already
/// maps a `null` field value to `None` at the outer `ChatRequest` level
/// before this function ever runs, so `value` is `None` here for a
/// `"field": null` request in practice; the `"null"` span check below is a
/// second line of defense in case `value` is ever produced some other way.
fn parse_ignorable_field<T: serde::de::DeserializeOwned>(
    value: &Option<Box<RawValue>>,
    field_name: &str,
) -> Result<Option<T>, ApiError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let text = value.get().trim();
    if text == "null" {
        return Ok(None);
    }
    if text.starts_with('{') || text.starts_with('[') {
        return Err(ApiError::BadRequest {
            message: format!("{field_name} must be a scalar value"),
            code: "invalid_request_body",
        });
    }
    serde_json::from_str(text)
        .map(Some)
        .map_err(|err| ApiError::BadRequest {
            message: format!("{field_name} is invalid: {err}"),
            code: "invalid_request_body",
        })
}

fn unsupported(message: impl Into<String>) -> Result<(), ApiError> {
    Err(ApiError::BadRequest {
        message: message.into(),
        code: "unsupported_feature",
    })
}

/// Rejects an image combined with a specific incompatible request feature
/// (`response_format.json_schema`, a nonzero `reasoning_budget`) with a
/// stable, distinct code from the generic [`unsupported`] path, so a client
/// can branch on "this combination is unsupported" without string-matching
/// the message. Runs from [`normalize_request_inner`], ahead of worker
/// dispatch on both server binaries -- a request that cannot be served never
/// reaches the shared Metal worker.
fn image_unsupported_combination(message: impl Into<String>) -> Result<(), ApiError> {
    Err(ApiError::BadRequest {
        message: message.into(),
        code: "image_unsupported_combination",
    })
}

fn validate_model_name(
    requested: Option<&str>,
    policy: ModelNamePolicy<'_>,
) -> Result<(), ApiError> {
    let expected = match policy {
        ModelNamePolicy::RequiredExact(expected) => match requested {
            None | Some("") => {
                return Err(ApiError::BadRequest {
                    message: "model is required".to_string(),
                    code: "invalid_request",
                });
            }
            Some(requested) if requested == expected => return Ok(()),
            Some(_) => expected,
        },
        ModelNamePolicy::OptionalExact(_) if requested.is_none() => return Ok(()),
        ModelNamePolicy::OptionalExact(expected) if requested == Some(expected) => return Ok(()),
        ModelNamePolicy::OptionalExact(expected) => expected,
    };
    let requested = requested.unwrap_or_default();
    Err(ApiError::BadRequest {
        message: format!("model '{requested}' is not loaded; this server serves '{expected}'"),
        code: "model_not_found",
    })
}

/// Reads the requested `max_tokens`, `None` when omitted. When
/// `conflict_checked_early` is `true`, `reject_unsupported` has already
/// rejected a conflicting `max_tokens`/`max_completion_tokens` pair (B3:
/// restores the daemon profile's original first-error precedence over the
/// served-model check), so a `Some, Some` pair reaching here is guaranteed
/// equal. When it is `false` (the `lattice` profile), that check has not
/// run yet -- it runs here instead, after the model check, matching that
/// profile's original `validate_max_tokens` position.
fn requested_max_tokens(
    req: &ChatRequest,
    conflict_checked_early: bool,
) -> Result<Option<usize>, ApiError> {
    if !conflict_checked_early {
        reject_conflicting_max_tokens(req)?;
    }
    Ok(match (req.max_tokens, req.max_completion_tokens) {
        (None, None) => None,
        (Some(value), None) | (None, Some(value)) => Some(value),
        (Some(left), Some(_right)) => Some(left),
    })
}

/// Apply the profile's generation-token policy to a requested or defaulted
/// budget: zero is refused, then the budget is refused above the server
/// limit or clamped to the context.
pub(crate) fn apply_max_tokens_policy(
    requested: usize,
    policy: MaxTokensPolicy,
) -> Result<usize, ApiError> {
    super::reject_zero_max_tokens(requested)?;
    match policy {
        MaxTokensPolicy::RejectAbove { limit } if requested > limit => Err(ApiError::BadRequest {
            message: format!("max_tokens {requested} exceeds server limit {limit}"),
            code: "max_tokens_exceeds_limit",
        }),
        MaxTokensPolicy::RejectAbove { .. } => Ok(requested),
        MaxTokensPolicy::ClampToContext { context } => Ok(requested.min(context.saturating_sub(1))),
    }
}

/// Validate a temperature value against the shared `[0.0, 2.0]` contract.
pub fn validate_temperature(temperature: f32) -> Result<f32, ApiError> {
    if !(0.0..=2.0).contains(&temperature) {
        return Err(ApiError::BadRequest {
            message: "temperature must be between 0 and 2".to_string(),
            code: "invalid_temperature",
        });
    }
    Ok(temperature)
}

fn invalid_min_p() -> ApiError {
    ApiError::BadRequest {
        message: "min_p must be between 0 and 1".to_string(),
        code: "invalid_min_p",
    }
}

fn validate_min_p(value: f64, raw: &str) -> Result<f32, ApiError> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) || !decimal_in_unit_range(raw) {
        return Err(invalid_min_p());
    }
    Ok(value as f32)
}

// Check the decimal token as well: f64 rounding can turn a value just outside
// the interval into 1.0 or negative zero before the range check sees it.
fn decimal_in_unit_range(raw: &str) -> bool {
    let raw = raw.trim();
    let (mantissa, exponent) = raw.split_once(['e', 'E']).unwrap_or((raw, "0"));
    let negative = mantissa.starts_with('-');
    let mantissa = mantissa.strip_prefix('-').unwrap_or(mantissa);
    let before_decimal = mantissa.find('.').unwrap_or(mantissa.len());
    let mut first_nonzero = None;
    let mut following_nonzero = false;
    for (digits_seen, byte) in mantissa.bytes().filter(|&byte| byte != b'.').enumerate() {
        if byte != b'0' {
            if first_nonzero.is_none() {
                first_nonzero = Some((digits_seen, byte));
            } else {
                following_nonzero = true;
            }
        }
    }
    let Some((first, digit)) = first_nonzero else {
        return true;
    };
    if negative {
        return false;
    }
    let exponent = exponent.parse::<i64>().unwrap_or_else(|_| {
        if exponent.starts_with('-') {
            i64::MIN
        } else {
            i64::MAX
        }
    });
    let order = (before_decimal as i64)
        .saturating_sub(first as i64)
        .saturating_sub(1)
        .saturating_add(exponent);
    order < 0 || (order == 0 && digit == b'1' && !following_nonzero)
}

/// Validate a top-p value against the shared `(0.0, 1.0]` contract.
pub fn validate_top_p(top_p: f32) -> Result<f32, ApiError> {
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err(ApiError::BadRequest {
            message: "top_p must be greater than 0 and at most 1".to_string(),
            code: "invalid_top_p",
        });
    }
    Ok(top_p)
}

/// Validates `top_logprobs` given an already-admitted `logprobs` request.
/// Whether `logprobs` is supported at all, and the `stream` + `logprobs`
/// conflict, are rejected earlier by `reject_unsupported` (B3: restores
/// original first-error precedence over the served-model check).
fn normalize_logprobs(req: &ChatRequest) -> Result<Option<usize>, ApiError> {
    if !req.logprobs.unwrap_or(false) {
        if req.top_logprobs.is_some() {
            return Err(ApiError::BadRequest {
                message: "top_logprobs requires logprobs: true".to_string(),
                code: "invalid_request",
            });
        }
        return Ok(None);
    }
    let top_logprobs = req.top_logprobs.unwrap_or(0);
    if top_logprobs > 20 {
        return Err(ApiError::BadRequest {
            message: format!("top_logprobs {top_logprobs} exceeds the maximum of 20"),
            code: "invalid_top_logprobs",
        });
    }
    Ok(Some(top_logprobs))
}

/// Validate and convert wire messages into backend-independent chat messages.
pub fn normalize_messages(messages: &[Message]) -> Result<Vec<NormalizedChatMessage>, ApiError> {
    normalize_messages_with_vision(messages, false)
}

fn normalize_messages_with_vision(
    messages: &[Message],
    vision_supported: bool,
) -> Result<Vec<NormalizedChatMessage>, ApiError> {
    let mut normalized = Vec::with_capacity(messages.len());
    let mut request_has_image = false;
    for message in messages {
        let (content, image) =
            normalize_message_content(&message.content, vision_supported, &mut request_has_image)?;
        reject_tool_history(message)?;
        let role = match message.role.as_str() {
            "system" => NormalizedChatRole::System,
            "user" => NormalizedChatRole::User,
            "assistant" => NormalizedChatRole::Assistant,
            "tool" | "developer" => {
                return Err(ApiError::BadRequest {
                    message: format!("role '{}' is not supported by this server", message.role),
                    code: "unsupported_feature",
                });
            }
            role => {
                return Err(ApiError::BadRequest {
                    message: format!(
                        "unsupported role '{role}'; must be 'system', 'user', or 'assistant'"
                    ),
                    code: "invalid_role",
                });
            }
        };
        if image.is_some() && role != NormalizedChatRole::User {
            return Err(ApiError::BadRequest {
                message: "image content parts are supported only on user messages".to_string(),
                code: "invalid_image_role",
            });
        }
        normalized.push(NormalizedChatMessage {
            role,
            content,
            image,
        });
    }
    Ok(normalized)
}

fn normalize_message_content(
    content: &MessageContent,
    vision_supported: bool,
    request_has_image: &mut bool,
) -> Result<(String, Option<NormalizedChatImage>), ApiError> {
    match content {
        MessageContent::Text(text) => Ok((text.clone(), None)),
        MessageContent::Parts(parts) => {
            let mut output = String::new();
            let mut image = None;
            for part in parts {
                match part {
                    ContentPart::Text { text } => output.push_str(text),
                    ContentPart::ImageUrl { image_url } => {
                        if !vision_supported {
                            return Err(ApiError::BadRequest {
                                message: "image input requires a vision-capable model".to_string(),
                                code: "vision_unsupported",
                            });
                        }
                        if *request_has_image {
                            return Err(ApiError::BadRequest {
                                message: "only one image is supported per request".to_string(),
                                code: "multiple_images_unsupported",
                            });
                        }
                        let bytes = decode_inline_image(&image_url.url)?;
                        *request_has_image = true;
                        image = Some(NormalizedChatImage {
                            bytes,
                            text_offset: output.len(),
                        });
                    }
                    ContentPart::Unsupported { kind } => {
                        return Err(ApiError::BadRequest {
                            message: format!(
                                "content part type '{kind}' is not supported; only 'text' and \
                                 'image_url' parts are accepted"
                            ),
                            code: "unsupported_feature",
                        });
                    }
                }
            }
            Ok((output, image))
        }
    }
}

/// Decodes an inline `data:image/png;base64,...` or
/// `data:image/jpeg;base64,...` URI to raw file bytes, enforcing
/// `MAX_ENCODED_IMAGE_BYTES` / [`MAX_DECODED_IMAGE_BYTES`] and that the
/// decoded payload actually is the declared format. Shared with
/// [`super::embeddings`]'s `/v1/embeddings` image items so both entry points
/// that accept an inline data URI validate it identically.
///
/// # Errors
///
/// Returns [`ApiError::BadRequest`] (`unsupported_image_url_scheme`) for a
/// non-`data:` URL (remote `http(s)` URLs are not accepted), or
/// [`ApiError::BadRequest`] (`invalid_image`, via `invalid_image`) for a
/// malformed data URI, an oversized payload, invalid base64, or a payload
/// whose sniffed format does not match its declared media type.
pub fn decode_inline_image(url: &str) -> Result<Vec<u8>, ApiError> {
    let Some(data) = url.strip_prefix("data:") else {
        return Err(ApiError::BadRequest {
            message: "image_url.url must be an inline data URI; remote URLs are not accepted"
                .to_string(),
            code: "unsupported_image_url_scheme",
        });
    };
    let Some((metadata, payload)) = data.split_once(',') else {
        return Err(invalid_image(
            "image data URI is missing its comma separator",
        ));
    };
    let Some(media_type) = metadata.strip_suffix(";base64") else {
        return Err(invalid_image(
            "image data URI must use the ';base64' encoding marker",
        ));
    };
    let expected_format = match media_type {
        "image/png" => image::ImageFormat::Png,
        "image/jpeg" => image::ImageFormat::Jpeg,
        _ => {
            return Err(invalid_image(
                "image data URI media type must be 'image/png' or 'image/jpeg'",
            ));
        }
    };
    if payload.is_empty() {
        return Err(invalid_image("image data URI payload must not be empty"));
    }
    if payload.len() > MAX_ENCODED_IMAGE_BYTES {
        return Err(invalid_image(format!(
            "image data URI payload has {} base64 bytes; maximum is {MAX_ENCODED_IMAGE_BYTES}",
            payload.len()
        )));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|_| invalid_image("image data URI contains invalid base64"))?;
    if bytes.is_empty() {
        return Err(invalid_image("decoded image must not be empty"));
    }
    if bytes.len() > MAX_DECODED_IMAGE_BYTES {
        return Err(invalid_image(format!(
            "decoded image has {} bytes; maximum is {MAX_DECODED_IMAGE_BYTES}",
            bytes.len()
        )));
    }
    let actual_format = image::guess_format(&bytes)
        .map_err(|_| invalid_image("decoded payload is not a recognized PNG or JPEG image"))?;
    if actual_format != expected_format {
        return Err(invalid_image(format!(
            "image data URI declares {media_type} but payload is {actual_format:?}"
        )));
    }
    Ok(bytes)
}

fn invalid_image(message: impl Into<String>) -> ApiError {
    ApiError::BadRequest {
        message: message.into(),
        code: "invalid_image",
    }
}

/// Reject a stop string over [`MAX_STOP_STRING_BYTES`], before it reaches
/// `StopStringMatcher` storage/use. See [`MAX_STOP_STRING_BYTES`] for why.
fn check_stop_string_bytes(value: &str) -> Result<(), ApiError> {
    if value.len() > MAX_STOP_STRING_BYTES {
        return Err(ApiError::BadRequest {
            message: format!(
                "stop string has {} bytes; maximum is {MAX_STOP_STRING_BYTES}",
                value.len()
            ),
            code: "invalid_request_body",
        });
    }
    Ok(())
}

/// Parse an OpenAI stop field into at most four non-empty strings, each
/// bounded by [`MAX_STOP_STRING_BYTES`] and summing to at most
/// [`MAX_CUMULATIVE_STOP_BYTES`].
pub fn parse_stop_strings(stop: &Option<Value>) -> Result<Vec<String>, ApiError> {
    match stop {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(value)) if value.is_empty() => Err(ApiError::BadRequest {
            message: "stop string must not be empty".to_string(),
            code: "invalid_stop",
        }),
        Some(Value::String(value)) => {
            check_stop_string_bytes(value)?;
            Ok(vec![value.clone()])
        }
        Some(Value::Array(values)) if values.is_empty() => Err(ApiError::BadRequest {
            message: "stop array must not be empty".to_string(),
            code: "invalid_stop",
        }),
        Some(Value::Array(values)) if values.len() > MAX_STOPS => Err(ApiError::BadRequest {
            message: format!("stop array has {} elements; maximum is 4", values.len()),
            code: "invalid_stop",
        }),
        Some(Value::Array(values)) => {
            let stops: Vec<String> = values
                .iter()
                .map(|value| match value {
                    Value::String(value) if value.is_empty() => Err(ApiError::BadRequest {
                        message: "stop string must not be empty".to_string(),
                        code: "invalid_stop",
                    }),
                    Value::String(value) => {
                        check_stop_string_bytes(value)?;
                        Ok(value.clone())
                    }
                    _ => Err(ApiError::BadRequest {
                        message: "each element of stop must be a string".to_string(),
                        code: "invalid_stop",
                    }),
                })
                .collect::<Result<_, _>>()?;
            let cumulative: usize = stops.iter().map(String::len).sum();
            if cumulative > MAX_CUMULATIVE_STOP_BYTES {
                return Err(ApiError::BadRequest {
                    message: format!(
                        "stop strings total {cumulative} bytes; maximum is {MAX_CUMULATIVE_STOP_BYTES}"
                    ),
                    code: "invalid_request_body",
                });
            }
            Ok(stops)
        }
        Some(_) => Err(ApiError::BadRequest {
            message: "stop must be a string or array of strings".to_string(),
            code: "invalid_stop",
        }),
    }
}

/// Reject prompt plus decode budgets that exceed a model context window.
///
/// Shared saturating full-window formula (#831):
/// `prompt + max_new_tokens + reasoning_budget + 1 <= max_context`. The `+1`
/// reserves the generation-turn delimiter token, matching
/// `check_prompt_fits_window`'s `PromptAndDecodeWithDelimiter` policy in
/// `crates/serve/src/serving_worker.rs` -- this is the one shared
/// formula both `lattice serve`'s HTTP preflight (below) and that worker-side
/// invariant compute, so neither binary can drift back to separate
/// accounting.
pub fn validate_context_window_with_budget(
    prompt_tokens: usize,
    max_tokens: usize,
    reasoning_budget: Option<usize>,
    max_context: usize,
) -> Result<(), ApiError> {
    let reasoning_budget = reasoning_budget.unwrap_or(0);
    let decode_budget = max_tokens.saturating_add(reasoning_budget);
    let required = prompt_tokens
        .saturating_add(decode_budget)
        .saturating_add(1);
    if prompt_tokens == 0 || required > max_context {
        return Err(ApiError::BadRequest {
            message: format!(
                "prompt ({prompt_tokens} tokens) plus max_tokens ({max_tokens}) plus reasoning_budget ({reasoning_budget}) exceeds model context window ({max_context}): {required} tokens required"
            ),
            code: "context_length_exceeded",
        });
    }
    Ok(())
}

/// Check context using a total generated-token cap when supplied.
pub fn validate_context_window_with_total_cap(
    prompt_tokens: usize,
    max_tokens: usize,
    reasoning_budget: Option<usize>,
    total_cap: Option<usize>,
    max_context: usize,
) -> Result<(), ApiError> {
    let Some(total) = total_cap else {
        return validate_context_window_with_budget(
            prompt_tokens,
            max_tokens,
            reasoning_budget,
            max_context,
        );
    };
    let required = prompt_tokens.saturating_add(total);
    if prompt_tokens == 0 || required > max_context {
        return Err(ApiError::BadRequest {
            message: format!(
                "prompt ({prompt_tokens} tokens) plus max_completion_tokens ({total}) exceeds model context window ({max_context}): {required} tokens required"
            ),
            code: "context_length_exceeded",
        });
    }
    Ok(())
}

/// No-reasoning-budget form of [`validate_context_window_with_budget`].
///
/// Delegates with `reasoning_budget = None`.
pub fn validate_context_window(
    prompt_tokens: usize,
    max_tokens: usize,
    max_context: usize,
) -> Result<(), ApiError> {
    validate_context_window_with_budget(prompt_tokens, max_tokens, None, max_context)
}

#[cfg(test)]
mod tests;
