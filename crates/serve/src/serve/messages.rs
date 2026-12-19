//! ADR-063 D6. Only the wire format differs from the shared Qwen text path.
use super::contract::{self, ChatRequest, MAX_MESSAGE_COUNT, MAX_STOPS, Message, MessageContent};
use super::metrics::{ServeMetrics, emit_serve_event};
use super::prepare::PreparationHandle;
use super::{ApiError, REQUEST_BODY_LIMIT_BYTES, cancel_pair, require_json_content_type};
use crate::serving_host::ServingHandle;
use axum::Json;
use axum::body::to_bytes;
use axum::extract::Request;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use futures::{StreamExt, channel::mpsc, stream};
use lattice_inference::StopReason;
use lattice_inference::generation::GenerateOutput;
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json, value::RawValue};
use std::convert::Infallible;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Debug)]
struct Failure(StatusCode, &'static str, &'static str);

const UNAVAILABLE: Failure = Failure(
    StatusCode::SERVICE_UNAVAILABLE,
    "api_error",
    "Generation unavailable",
);

fn invalid(message: &'static str) -> Failure {
    Failure(StatusCode::BAD_REQUEST, "invalid_request_error", message)
}

impl Failure {
    fn body(&self) -> Value {
        json!({"type":"error","error":{"type":self.1,"message":self.2}})
    }
}

impl From<ApiError> for Failure {
    fn from(error: ApiError) -> Self {
        match error {
            ApiError::BadRequest {
                code: "model_not_found",
                ..
            } => Self(StatusCode::NOT_FOUND, "not_found_error", "Model not found"),
            ApiError::BadRequest {
                code: "unsupported_provider",
                ..
            } => invalid("This provider does not support Messages"),
            ApiError::BadRequest { .. } => invalid("Invalid Messages request"),
            ApiError::ServiceUnavailable { .. } => Self(
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                "Service unavailable",
            ),
            _ => UNAVAILABLE,
        }
    }
}

// Serde also accepts structs encoded as positional arrays. The wire requires objects.
fn object<'a, T: Deserialize<'a>>(s: &'a str) -> Result<T, Failure> {
    let bad = || invalid("Expected a valid Messages object with supported fields");
    if !s.trim_start().starts_with('{') {
        return Err(bad());
    }
    serde_json::from_str(s).map_err(|_| bad())
}

// Distinguish omission from an explicit null.
fn present<'de, T: Deserialize<'de>, D: Deserializer<'de>>(d: D) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input<'a> {
    model: String,
    max_tokens: Option<usize>,
    #[serde(
        borrow,
        deserialize_with = "contract::bounded::<_, _, MAX_MESSAGE_COUNT>"
    )]
    messages: Vec<&'a RawValue>,
    #[serde(default, borrow, deserialize_with = "present")]
    system: Option<&'a RawValue>,
    #[serde(default, borrow, deserialize_with = "present")]
    thinking: Option<&'a RawValue>,
    #[serde(default, borrow, deserialize_with = "present")]
    metadata: Option<&'a RawValue>,
    #[serde(default)]
    stream: bool,
    #[serde(default, deserialize_with = "present")]
    temperature: Option<f64>,
    #[serde(default, deserialize_with = "present")]
    top_p: Option<f64>,
    #[serde(default, deserialize_with = "present")]
    top_k: Option<NonZeroUsize>,
    #[serde(default, deserialize_with = "contract::bounded::<_, _, MAX_STOPS>")]
    stop_sequences: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Turn<'a> {
    role: String,
    #[serde(borrow)]
    content: &'a RawValue,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Block {
    #[serde(rename = "type")]
    kind: String,
    text: String,
}

#[derive(Deserialize)]
struct Blocks<'a>(
    #[serde(borrow, deserialize_with = "contract::bounded::<_, _, 64>")] Vec<&'a RawValue>,
);

fn message(role: String, raw: &RawValue) -> Result<Message, Failure> {
    // Match the standalone per-part limits before joining the text.
    let bad = || invalid("Expected text or an array of text blocks");
    let content = if raw.get().starts_with('[') {
        let Blocks(parts) = serde_json::from_str(raw.get()).map_err(|_| bad())?;
        let mut text = String::new();
        for part in parts {
            let block: Block = object(part.get())?;
            if block.kind != "text" || block.text.len() > 65_536 {
                return Err(bad());
            }
            text.push_str(&block.text);
        }
        text
    } else {
        let text: String = serde_json::from_str(raw.get()).map_err(|_| bad())?;
        if text.len() > 65_536 {
            return Err(bad());
        }
        text
    };
    Ok(Message {
        role,
        content: MessageContent::Text(content),
        tool_calls: None,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Thinking {
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    user_id: Option<String>,
}

fn parse(body: &[u8]) -> Result<(ChatRequest, Option<usize>), Failure> {
    let input: Input<'_> =
        object(std::str::from_utf8(body).map_err(|_| invalid("Expected UTF-8 JSON"))?)?;
    if let Some(mode) = input.thinking
        && !matches!(object::<Thinking>(mode.get()), Ok(t) if t.kind == "disabled")
    {
        return Err(invalid("Only disabled thinking is supported"));
    }
    if let Some(meta) = input.metadata {
        let Metadata { user_id } = object(meta.get())?;
        tracing::debug!(has_user_id = user_id.is_some(), "Messages metadata");
    }
    let cap = input
        .max_tokens
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("A positive max_tokens is required"))?;
    let count = input.messages.len() + usize::from(input.system.is_some());
    if input.messages.is_empty() || count > MAX_MESSAGE_COUNT {
        return Err(invalid(
            "Expected a nonempty messages list within the turn limit",
        ));
    }
    let temperature = input.temperature.unwrap_or(1.0);
    if !(0.0..=1.0).contains(&temperature) || input.top_p.is_some_and(|p| p <= 0.0 || p > 1.0) {
        return Err(invalid("Invalid temperature or top_p"));
    }
    let mut messages = Vec::with_capacity(count);
    if let Some(system) = input.system {
        messages.push(message("system".into(), system)?);
    }
    for raw in input.messages {
        let turn: Turn<'_> = object(raw.get())?;
        if !matches!(turn.role.as_str(), "user" | "assistant") {
            return Err(invalid("Expected a user or assistant turn"));
        }
        messages.push(message(turn.role, turn.content)?);
    }
    let stop = (!input.stop_sequences.is_empty()).then(|| {
        Value::Array(
            input
                .stop_sequences
                .into_iter()
                .map(Value::String)
                .collect(),
        )
    });
    let chat = ChatRequest {
        model: Some(input.model),
        messages,
        max_completion_tokens: Some(cap),
        temperature: Some(temperature as f32),
        top_p: input.top_p.map(|p| p as f32),
        stream: Some(input.stream),
        stop,
        max_tokens: None,
        lora: None,
        top_k: None,
        min_p: None,
        repetition_penalty: None,
        seed: None,
        stream_options: None,
        reasoning_budget: None,
        chat_template_kwargs: None,
        reasoning_effort: None,
        response_format: None,
        tools: None,
        tool_choice: None,
        logprobs: None,
        top_logprobs: None,
        n: None,
    };
    Ok((chat, input.top_k.map(NonZeroUsize::get)))
}

struct Completion {
    text: String,
    tokens: usize,
    reason: &'static str,
    sequence: Option<String>,
}

fn complete(
    preparation: &PreparationHandle,
    output: GenerateOutput,
    input: usize,
    cap: usize,
    stops: &[String],
) -> Result<Completion, Failure> {
    let tokens = output.generated_tokens;
    if output.prompt_tokens != input || tokens != output.token_ids.len() || tokens > cap {
        return Err(UNAVAILABLE);
    }
    let reason = match (output.stop_reason, output.stopped) {
        (Some(StopReason::Eos), true) => "end_turn",
        (Some(StopReason::Length), false) if tokens == cap => "max_tokens",
        _ => return Err(UNAVAILABLE),
    };
    let sequence = preparation
        .messages_stop(&output, stops)?
        .map(str::to_owned);
    Ok(Completion {
        text: output.text,
        tokens,
        reason: if sequence.is_some() {
            "stop_sequence"
        } else {
            reason
        },
        sequence,
    })
}

enum Part {
    Text(String),
    End(Completion),
}

#[derive(Clone)]
struct RequestLog {
    metrics: Option<Arc<ServeMetrics>>,
    start: Instant,
}

impl RequestLog {
    fn record(&self, status: StatusCode, stream: bool, usage: Result<(usize, usize), &Failure>) {
        if let Some(metrics) = &self.metrics {
            let (input, output) = usage.ok().unzip();
            emit_serve_event(
                metrics,
                "POST",
                "/v1/messages",
                status.as_u16(),
                input,
                output,
                self.start.elapsed().as_secs_f64() * 1000.0,
                stream,
                usage.err().map(|failure| failure.1),
            );
        }
    }
}

/// Serve one text-only Messages request using the listener's existing model and limits.
#[doc(hidden)]
pub async fn messages(
    request: Request,
    host: &ServingHandle,
    model: &str,
    max_tokens_cap: usize,
    automatic_routing: bool,
    metrics: Option<Arc<ServeMetrics>>,
) -> Response {
    let log = RequestLog {
        metrics,
        start: Instant::now(),
    };
    match run(
        request,
        host,
        model,
        max_tokens_cap,
        automatic_routing,
        &log,
    )
    .await
    {
        Ok(response) => response,
        Err(error) => {
            log.record(error.0, false, Err(&error));
            (error.0, Json(error.body())).into_response()
        }
    }
}

async fn run(
    request: Request,
    host: &ServingHandle,
    model: &str,
    max_tokens_cap: usize,
    automatic_routing: bool,
    log: &RequestLog,
) -> Result<Response, Failure> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    if automatic_routing {
        return Err(invalid("Messages does not support automatic routing"));
    }
    require_json_content_type(request.headers())
        .map_err(|_| invalid("Expected application/json"))?;
    let body = to_bytes(request.into_body(), REQUEST_BODY_LIMIT_BYTES)
        .await
        .map_err(|_| invalid("Unreadable or oversized request body"))?;
    let (chat, top_k) = parse(&body)?;
    drop(body);
    let streaming = chat.stream == Some(true);
    let provider = host
        .preparation()
        .ok_or_else(|| invalid("This provider does not support Messages"))?;
    let (request, input) = provider.prepare_messages(&chat, model, max_tokens_cap, top_k)?;
    drop(chat);
    let cap = request.config.max_new_tokens;
    let stops = request.config.stop_strings.clone();
    let provider = provider.clone();
    let (guard, cancel) = cancel_pair();
    // The CPU callback cannot await and the affine worker cannot block. One delta
    // per generated token bounds the queue by the admitted output budget.
    let (tx, mut rx) = mpsc::unbounded();
    let deltas = tx.clone();
    host.start_lattice(
        request,
        cancel,
        streaming,
        move |s| {
            !streaming || s.is_empty() || deltas.unbounded_send(Ok(Part::Text(s.into()))).is_ok()
        },
        |_| false,
        move |result| {
            let part = result
                .map_err(Failure::from)
                .and_then(|output| complete(&provider, output, input, cap, &stops))
                .map(Part::End);
            let _ = tx.unbounded_send(part);
        },
    )
    .await?;

    // The worker can still reject a queued request. Commit SSE only after admission.
    let first = rx.next().await.ok_or(UNAVAILABLE)??;
    let id = format!("msg_{}", NEXT.fetch_add(1, Ordering::Relaxed));
    let mut message = json!({
        "id":id, "type":"message", "role":"assistant", "model":model, "content":[],
        "stop_reason":null, "stop_sequence":null, "usage":{"input_tokens":input,"output_tokens":0}
    });
    if !streaming {
        let Part::End(end) = first else {
            return Err(UNAVAILABLE);
        };
        log.record(StatusCode::OK, false, Ok((input, end.tokens)));
        message["content"] = json!([{"type":"text","text":end.text}]);
        message["stop_reason"] = json!(end.reason);
        message["stop_sequence"] = json!(end.sequence);
        message["usage"]["output_tokens"] = json!(end.tokens);
        return Ok(Json(message).into_response());
    }
    if matches!(&first, Part::End(end) if !end.text.is_empty()) {
        return Err(UNAVAILABLE);
    }
    Ok(events(message, input, first, rx, guard, log.clone()))
}

fn event(kind: &'static str, mut body: Value) -> Event {
    body["type"] = json!(kind);
    Event::default().event(kind).data(body.to_string())
}

fn events(
    message: Value,
    input: usize,
    first: Part,
    rx: mpsc::UnboundedReceiver<Result<Part, Failure>>,
    guard: super::CancelOnDrop,
    log: RequestLog,
) -> Response {
    let prefix = stream::iter([
        event("message_start", json!({"message":message})),
        event(
            "content_block_start",
            json!({"index":0,"content_block":{"type":"text","text":""}}),
        ),
    ]);
    let pending = stream::iter([Ok(first)]).chain(rx);
    let body = stream::unfold(
        Some((pending, String::new(), log)),
        move |state| async move {
            let (mut pending, mut text, log) = state?;
            let error = match pending.next().await.unwrap_or(Err(UNAVAILABLE)) {
                Ok(Part::Text(delta)) => {
                    text.push_str(&delta);
                    let chunk = event(
                        "content_block_delta",
                        json!({
                            "index":0,"delta":{"type":"text_delta","text":delta}
                        }),
                    );
                    return Some((
                        stream::iter([chunk]).left_stream(),
                        Some((pending, text, log)),
                    ));
                }
                Ok(Part::End(end)) if end.text == text => {
                    log.record(StatusCode::OK, true, Ok((input, end.tokens)));
                    let tail = [
                        event("content_block_stop", json!({"index":0})),
                        event(
                            "message_delta",
                            json!({
                                "delta":{"stop_reason":end.reason,"stop_sequence":end.sequence},
                                "usage":{"output_tokens":end.tokens}
                            }),
                        ),
                        event("message_stop", json!({})),
                    ];
                    return Some((stream::iter(tail).right_stream(), None));
                }
                Ok(Part::End(_)) => UNAVAILABLE,
                Err(error) => error,
            };
            log.record(StatusCode::OK, true, Err(&error));
            Some((
                stream::iter([event("error", error.body())]).left_stream(),
                None,
            ))
        },
    );
    Sse::new(prefix.chain(body.flatten()).map(move |frame| {
        let _keep_alive = &guard;
        Ok::<_, Infallible>(frame)
    }))
    .into_response()
}

#[cfg(test)]
mod tests;
