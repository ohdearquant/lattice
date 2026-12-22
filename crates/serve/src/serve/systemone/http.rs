//! The `/v1/systemone` HTTP route.
//!
//! The route is served only when the loaded checkpoint directory carries a
//! `decider_config.json`; [`DeciderServing::load`] reads that file, the
//! checkpoint's `tokenizer.json` and its label table at startup, so a
//! checkpoint whose config or labels are refused stops the server before it
//! listens. A request takes a preparation slot, is parsed, rendered and
//! assembled on a blocking thread, and its rows are submitted to the serving
//! host as one scoring job: a worker-backed host scores them in one queued
//! request, the shared CPU host on a blocking task. Either stops once the
//! caller hangs up or once the job has scored for longer than the route's
//! time limit. The route builds answers directly from the returned logits.
//!
//! Refusals follow the reference server: HTTP 422 with a `detail` message. A
//! row whose assembled prompt is longer than the context window the model
//! serves is refused before anything is scored. A scorer failure is a server
//! error; a full preparation cap or worker queue, and a job stopped at the
//! time limit, are a 503.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use lattice_inference::option_scoring::DecisionLabelTable;
use lattice_inference::tokenizer::bpe::BpeTokenizer;
use lattice_tokenizer::Tokenizer;

use super::score::{ScoreFailure, response_from_logits, row_labels};
use super::{DeciderConfig, SystemOneError, load_decider_config, prepare_request, resolve_labels};
use crate::serve::ApiError;
use crate::serving_host::ServingHandle;
use crate::serving_worker::{ScoreError, ScoreRow};

/// The checkpoint-bound pieces the route needs: its tokenizer, its resolved
/// label table and its config, and the time limit on scoring one request.
pub struct DeciderServing {
    tokenizer: Arc<dyn Tokenizer + Send + Sync>,
    labels: DecisionLabelTable,
    config: DeciderConfig,
    time_limit: Option<Duration>,
}

impl DeciderServing {
    /// Build from parts. The tokenizer must encode without truncation: the
    /// prompt layer slices the state itself and refuses a truncated encode.
    pub fn from_parts(
        tokenizer: Arc<dyn Tokenizer + Send + Sync>,
        labels: DecisionLabelTable,
        config: DeciderConfig,
    ) -> Self {
        Self {
            tokenizer,
            labels,
            config,
            time_limit: None,
        }
    }

    /// Stop scoring a request once it has scored for `time_limit` and answer
    /// it with HTTP 503. The time counts from when the serving backend starts
    /// scoring the request, not from its arrival. `None`, the default, sets no
    /// limit.
    #[must_use]
    pub fn with_time_limit(mut self, time_limit: Option<Duration>) -> Self {
        self.time_limit = time_limit;
        self
    }

    /// Load the decider pieces of a checkpoint directory, or `None` when it
    /// has no `decider_config.json`.
    ///
    /// # Errors
    ///
    /// Refuses a config the port does not accept, an unreadable
    /// `tokenizer.json`, and a label table that does not resolve to single,
    /// distinct tokens.
    pub fn load(checkpoint_dir: &Path) -> Result<Option<Self>, SystemOneError> {
        if !checkpoint_dir.join("decider_config.json").is_file() {
            return Ok(None);
        }
        let config = load_decider_config(checkpoint_dir)?;
        let path = checkpoint_dir.join("tokenizer.json");
        // The window only bounds truncation: batch encodes pad to their own
        // length, and the request body limit bounds the input.
        let tokenizer = BpeTokenizer::from_tokenizer_json(&path)
            .map_err(|error| {
                SystemOneError::Refused(format!("could not load {}: {error}", path.display()))
            })?
            .with_max_seq_len(usize::MAX);
        let labels = resolve_labels(&tokenizer, config.max_options)?;
        eprintln!(
            "[systemone] temperature={} from decider_config.json",
            config.temperature
        );
        Ok(Some(Self::from_parts(Arc::new(tokenizer), labels, config)))
    }

    /// The response `model` string, `decider-<version>`.
    pub fn model_name(&self) -> String {
        super::SystemOneResponse::keyword_for(&self.config)
    }
}

/// The most `/v1/systemone` requests preparing at once. Preparation
/// tokenizes the state and assembles every row before the scoring admission
/// check, so a request takes one of these slots first and is refused with
/// 503 when none is free.
pub const MAX_CONCURRENT_PREPARATIONS: usize = 4;

#[derive(Clone)]
struct RouteState {
    model: ServingHandle,
    decider: Arc<DeciderServing>,
    preparation: Arc<tokio::sync::Semaphore>,
}

/// The `/v1/systemone` router, to merge into a server's router.
pub fn router(model: ServingHandle, decider: Arc<DeciderServing>) -> Router {
    router_with_preparation(
        model,
        decider,
        Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_PREPARATIONS)),
    )
}

fn router_with_preparation(
    model: ServingHandle,
    decider: Arc<DeciderServing>,
    preparation: Arc<tokio::sync::Semaphore>,
) -> Router {
    Router::new()
        .route("/v1/systemone", post(systemone))
        .with_state(RouteState {
            model,
            decider,
            preparation,
        })
}

fn refused(error: SystemOneError) -> Response {
    let SystemOneError::Refused(detail) = error;
    (
        StatusCode::UNPROCESSABLE_ENTITY,
        Json(serde_json::json!({ "detail": detail })),
    )
        .into_response()
}

fn internal(message: impl Into<String>) -> Response {
    ApiError::Internal {
        message: message.into(),
    }
    .into_response()
}

async fn systemone(State(state): State<RouteState>, body: Bytes) -> Response {
    let Ok(permit) = Arc::clone(&state.preparation).try_acquire_owned() else {
        return ApiError::ServiceUnavailable {
            message: "too many /v1/systemone requests are being prepared; retry shortly"
                .to_string(),
        }
        .into_response();
    };
    let decider = Arc::clone(&state.decider);
    let mut prepared = match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let text = std::str::from_utf8(&body)
            .map_err(|_| SystemOneError::Refused("the request body is not UTF-8".to_string()))?;
        prepare_request(
            decider.tokenizer.as_ref(),
            &decider.labels,
            &decider.config,
            text,
        )
    })
    .await
    {
        Ok(Ok(prepared)) => prepared,
        Ok(Err(error)) => return refused(error),
        Err(error) => return internal(format!("request preparation failed: {error}")),
    };

    // The same window the model's scoring path checks, so a row it would
    // reject is refused here as input instead of failing as a scorer error.
    let window = state.model.preparation().map(|p| p.max_context());
    let mut rows = Vec::with_capacity(prepared.prompt.rows.len());
    for (index, row) in prepared.prompt.rows.iter_mut().enumerate() {
        if let Some(window) = window.filter(|&window| row.ids.len() > window) {
            return refused(SystemOneError::Refused(format!(
                "row {index} assembles {} prompt tokens, more than the {window} token context window this server serves",
                row.ids.len()
            )));
        }
        let labels = match row_labels(&prepared.label_ids, index, row.nopts) {
            Ok(labels) => labels,
            Err(error) => return refused(error),
        };
        // The worker can take the ids. Preparation saved the token count, and reply
        // validation only needs the option count from each row.
        rows.push(ScoreRow {
            ids: std::mem::take(&mut row.ids),
            labels: labels.to_vec(),
        });
    }

    let receiver = match state.model.submit_score(rows, state.decider.time_limit) {
        Ok(receiver) => receiver,
        Err(error) => return error.into_response(),
    };
    let logits = match receiver.await {
        Ok(Ok(logits)) => logits,
        Ok(Err(ScoreError::Failed(message))) => {
            eprintln!("[systemone] scoring failed: {message}");
            return internal("scoring failed");
        }
        Ok(Err(ScoreError::TimeLimit(limit))) => {
            return ApiError::ServiceUnavailable {
                message: format!(
                    "scoring stopped at the server's {} time limit \
                     (--systemone-time-limit-secs); send fewer or shorter rows",
                    crate::serving_runtime::time_limit_text(limit)
                ),
            }
            .into_response();
        }
        Err(_) => return internal("the inference worker stopped before replying"),
    };

    // Malformed worker replies are server errors. Check each width before
    // calibration, and report surplus rows only after the expected rows pass.
    let mut rows = logits.into_iter();
    let prompts = prepared.prompt.rows.iter().enumerate();
    let checked = prompts.map(|(row, prompt)| {
        let failed = |error| ScoreFailure::Scorer { row, error };
        let logits = rows
            .next()
            .ok_or_else(|| failed("the worker returned fewer rows than were sent".to_string()))?;
        if logits.len() != prompt.nopts {
            return Err(failed(format!(
                "the worker returned {} logits for a row with {} options",
                logits.len(),
                prompt.nopts
            )));
        }
        if let Some(value) = logits.iter().find(|value| !value.is_finite()) {
            return Err(failed(format!(
                "the worker returned a non-finite logit ({value})"
            )));
        }
        Ok(logits)
    });
    match response_from_logits(&prepared, checked) {
        Ok(_) if rows.next().is_some() => internal("the worker returned more rows than were sent"),
        Ok(response) => Json(response.to_serde_json()).into_response(),
        Err(ScoreFailure::Refused(error)) => refused(error),
        Err(ScoreFailure::Scorer { row, error }) => internal(format!("row {row}: {error}")),
    }
}

/// Use the existing route with an observed admission limit and a model-free scorer.
#[cfg(feature = "test-utils")]
#[doc(hidden)]
pub fn preparation_probe(
    decider: Arc<DeciderServing>,
    slots: Arc<tokio::sync::Semaphore>,
    admission: Arc<tokio::sync::Semaphore>,
    mut score: impl FnMut(&[ScoreRow]) -> crate::serving_worker::ScoreOutcome + Send + 'static,
) -> (Router, std::thread::JoinHandle<()>) {
    use crate::serving_runtime::ScoreEnd;
    use crate::serving_runtime_contract::WorkerFailure;
    use crate::serving_worker::{WorkerClient, control_unsupported, run_worker_loop_with_lora};

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || {
        run_worker_loop_with_lora(
            rx,
            |_, _, _, _, _, _, _| Err(WorkerFailure::Failed("scoring only".into())),
            control_unsupported,
            move |rows, _, _| ScoreEnd::Scored(score(rows)),
        );
    });
    let client = WorkerClient::unattached_for_test(tx, admission);
    let model = ServingHandle::affine_standalone(client);
    (router_with_preparation(model, decider, slots), worker)
}

#[cfg(test)]
mod tests;
