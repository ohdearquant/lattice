use super::*;
use crate::serve::systemone::MAX_ROWS_PER_REQUEST;
use crate::serving_runtime::ScoreEnd;
use crate::serving_runtime_contract::WorkerFailure;
use crate::serving_worker::{
    ScoreOutcome, WorkerClient, WorkerMessage, control_unsupported, run_worker_loop_with_lora,
};
use axum::body::Body;
use axum::http::Request;
use lattice_inference::generation::GenerateOutput;
use lattice_tokenizer::TokenizedInput;
use tokio::sync::{Semaphore, mpsc};
use tower::ServiceExt as _;

/// A byte-level tokenizer, so the route runs without a checkpoint.
struct ByteTokenizer;

impl Tokenizer for ByteTokenizer {
    fn tokenize(&self, text: &str) -> TokenizedInput {
        let ids: Vec<u32> = text.bytes().map(u32::from).collect();
        let length = ids.len();
        TokenizedInput {
            input_ids: ids,
            attention_mask: vec![1; length],
            token_type_ids: vec![0; length],
            real_length: length,
            pre_truncation_len: length,
        }
    }

    fn tokenize_batch(&self, texts: &[&str]) -> Vec<TokenizedInput> {
        texts.iter().map(|text| self.tokenize(text)).collect()
    }

    fn vocab_size(&self) -> usize {
        4096
    }

    fn max_seq_len(&self) -> usize {
        usize::MAX
    }
}

fn decider() -> Arc<DeciderServing> {
    Arc::new(unshared_decider())
}

fn unshared_decider() -> DeciderServing {
    DeciderServing::from_parts(
        Arc::new(ByteTokenizer),
        DecisionLabelTable {
            labels: (0..255).map(|index| format!("L{index}")).collect(),
            ids: (0..255).map(|index| 1000 + index as u32).collect(),
            open_ids: vec![10, 40],
        },
        DeciderConfig {
            version: "0.8b-v1".to_string(),
            temperature: 1.0,
            max_state_tokens: 32768,
            max_options: 255,
            isolated_levels: true,
        },
    )
}

/// A served route whose worker answers every row with `logits(row)`.
fn served(
    max_pending: usize,
    score: impl FnMut(&[ScoreRow]) -> ScoreOutcome + Send + 'static,
) -> (Router, std::thread::JoinHandle<()>) {
    served_with_preparation(
        max_pending,
        Arc::new(Semaphore::new(MAX_CONCURRENT_PREPARATIONS)),
        score,
    )
}

fn served_with_preparation(
    max_pending: usize,
    preparation: Arc<Semaphore>,
    score: impl FnMut(&[ScoreRow]) -> ScoreOutcome + Send + 'static,
) -> (Router, std::thread::JoinHandle<()>) {
    served_with(max_pending, preparation, None, score)
}

/// A served route whose model serves a `window` token context, when given.
fn served_with(
    max_pending: usize,
    preparation: Arc<Semaphore>,
    window: Option<usize>,
    mut score: impl FnMut(&[ScoreRow]) -> ScoreOutcome + Send + 'static,
) -> (Router, std::thread::JoinHandle<()>) {
    served_by(
        max_pending,
        preparation,
        window,
        decider(),
        move |rows, _time_limit, _hung_up| ScoreEnd::Scored(score(rows)),
    )
}

/// A served route whose worker ends each request as `score` says.
fn served_by(
    max_pending: usize,
    preparation: Arc<Semaphore>,
    window: Option<usize>,
    decider: Arc<DeciderServing>,
    score: impl FnMut(&[ScoreRow], Option<Duration>, &mut dyn FnMut() -> bool) -> ScoreEnd
    + Send
    + 'static,
) -> (Router, std::thread::JoinHandle<()>) {
    let (tx, rx) = mpsc::unbounded_channel::<WorkerMessage>();
    let worker = std::thread::spawn(move || {
        run_worker_loop_with_lora(
            rx,
            |_, _, _, _, _, _, _| -> Result<GenerateOutput, WorkerFailure> {
                panic!("no generation is submitted in these tests")
            },
            control_unsupported,
            score,
        );
    });
    let mut client = WorkerClient::unattached_for_test(tx, Arc::new(Semaphore::new(max_pending)));
    if let Some(window) = window {
        let tokenizer = BpeTokenizer::from_vocab_and_merges(
            std::collections::HashMap::from([("a".to_string(), 0)]),
            vec![],
        )
        .expect("tokenizer constructs");
        client = client.with_preparation_for_test(
            crate::serving_preparation::PreparationHandle::qwen(Arc::new(tokenizer), window),
        );
    }
    (
        router_with_preparation(
            ServingHandle::affine_standalone(client),
            decider,
            preparation,
        ),
        worker,
    )
}

async fn post_body(app: Router, body: &str) -> (StatusCode, serde_json::Value) {
    let response = app
        .oneshot(
            Request::post("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(body.to_owned()))
                .expect("request"),
        )
        .await
        .expect("served");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    (status, serde_json::from_slice(&bytes).expect("json body"))
}

const ONE_CHOICE: &str = r#"{"state": "The sky is clear.", "questions": {"colour": {"type": "choice", "instructions": "Pick the colour.", "criteria": ["red", "green", "blue"]}}}"#;

#[tokio::test]
async fn a_request_is_scored_by_the_worker_and_answered() {
    let (app, _worker) = served(4, |rows| {
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].labels, vec![1000, 1001, 1002]);
        Ok(vec![vec![0.0, 3.0, 1.0]])
    });
    let (status, body) = post_body(app, ONE_CHOICE).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["model"], "decider-0.8b-v1");
    assert_eq!(body["answers"]["colour"]["choice"], "green", "{body}");
    let usage = &body["usage"];
    assert!(usage["input_tokens"].as_u64().expect("usage.input_tokens") > 0);
    assert_eq!(usage["output_tokens"], 0, "usage.output_tokens");
    assert_eq!(usage.as_object().expect("usage").len(), 2, "{body}");
    assert_eq!(body.as_object().expect("response").len(), 3, "{body}");
}

#[tokio::test]
async fn a_malformed_request_is_refused_with_422_and_a_detail() {
    let (app, _worker) = served(4, |_| panic!("a refused request is never scored"));
    let (status, body) = post_body(app, r#"{"state": "x"}"#).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(body["detail"].is_string(), "{body}");
}

const DIAGNOSTIC: &str = "prefill_scoring_prefix: id 19 outside vocabulary";

#[test]
fn a_scorer_failure_reports_the_diagnostic_on_stderr() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "serve::systemone::http::tests::a_scorer_failure_is_a_server_error_without_the_worker_diagnostic",
            "--nocapture",
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{stderr}");
    let expected = format!("[systemone] scoring failed: {DIAGNOSTIC}");
    assert_eq!(
        stderr.lines().filter(|line| *line == expected).count(),
        1,
        "{stderr}"
    );
}

#[tokio::test]
async fn a_scorer_failure_is_a_server_error_without_the_worker_diagnostic() {
    let (app, _worker) = served(4, |_| Err(DIAGNOSTIC.into()));
    let (status, body) = post_body(app, ONE_CHOICE).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert_eq!(
        body,
        serde_json::json!({
            "error": {
                "message": "scoring failed",
                "type": "server_error",
                "code": "internal_error",
                "param": null
            }
        })
    );
}

#[tokio::test]
async fn a_stop_at_the_time_limit_is_unavailable_and_names_the_limit_and_its_flag() {
    let limits = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = Arc::clone(&limits);
    let decider = Arc::new(unshared_decider().with_time_limit(Some(Duration::from_secs(7))));
    let (app, _worker) = served_by(
        4,
        Arc::new(Semaphore::new(MAX_CONCURRENT_PREPARATIONS)),
        None,
        decider,
        move |_rows, time_limit, _hung_up| {
            seen.lock().expect("limits lock").push(time_limit);
            ScoreEnd::TimeLimit(time_limit.expect("the decider's limit"))
        },
    );
    let (status, body) = post_body(app, ONE_CHOICE).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    let text = body.to_string();
    assert!(text.contains("7-second"), "{text}");
    assert!(text.contains("--systemone-time-limit-secs"), "{text}");
    assert_eq!(
        *limits.lock().expect("limits lock"),
        vec![Some(Duration::from_secs(7))]
    );
}

#[tokio::test]
async fn a_short_worker_reply_is_a_server_error() {
    let (app, _worker) = served(4, |_| Ok(Vec::new()));
    let (status, body) = post_body(app, ONE_CHOICE).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
}

#[tokio::test]
async fn a_worker_row_of_the_wrong_length_is_a_server_error() {
    let (app, _worker) = served(4, |_| Ok(vec![vec![0.0, 1.0]]));
    let (status, body) = post_body(app, ONE_CHOICE).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["code"], "internal_error", "{body}");
}

#[tokio::test]
async fn worker_width_error_precedes_non_finite_logits_and_extra_rows() {
    const TWO_CHOICES: &str = r#"{"state": "The sky is clear.", "questions": {"colour": {"type": "choice", "instructions": "Pick the colour.", "criteria": ["red", "green", "blue"]}, "size": {"type": "choice", "instructions": "Pick the size.", "criteria": ["small", "large"]}}}"#;
    let (app, _worker) = served(4, |rows| {
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|row| !row.ids.is_empty()));
        assert_eq!(rows[0].labels, [1000, 1001, 1002]);
        assert_eq!(rows[1].labels, [1000, 1001]);
        Ok(vec![vec![0.0, 3.0, 1.0], vec![f32::NAN], vec![0.0]])
    });
    let (status, body) = post_body(app, TWO_CHOICES).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["code"], "internal_error", "{body}");
    assert_eq!(
        body["error"]["message"],
        "row 1: the worker returned 1 logits for a row with 2 options"
    );
}

#[tokio::test]
async fn a_non_finite_worker_logit_is_a_server_error() {
    let (app, _worker) = served(4, |_| Ok(vec![vec![0.0, f32::NAN, 1.0]]));
    let (status, body) = post_body(app, ONE_CHOICE).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert_eq!(body["error"]["code"], "internal_error", "{body}");
}

#[tokio::test]
async fn more_worker_rows_than_were_sent_is_a_server_error() {
    let (app, _worker) = served(4, |rows| {
        let mut reply: Vec<Vec<f32>> = rows.iter().map(|row| vec![0.0; row.labels.len()]).collect();
        reply.push(vec![0.0; 3]);
        Ok(reply)
    });
    let (status, body) = post_body(app, ONE_CHOICE).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert_eq!(body["error"]["code"], "internal_error", "{body}");
}

#[tokio::test]
async fn a_body_that_is_not_utf8_is_refused_with_422_and_a_detail() {
    let (app, _worker) = served(4, |_| panic!("a refused request is never scored"));
    let response = app
        .oneshot(
            Request::post("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(vec![b'{', 0xff, 0xfe, b'}']))
                .expect("request"),
        )
        .await
        .expect("served");
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
    let detail = body["detail"].as_str().expect("a detail");
    assert!(detail.contains("UTF-8"), "{detail}");
}

#[test]
fn a_directory_without_a_decider_config_serves_no_route() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(
        DeciderServing::load(dir.path())
            .expect("not an error")
            .is_none()
    );
}

#[test]
fn a_decider_config_without_a_tokenizer_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("decider_config.json"),
        r#"{"temperature": 1.03, "temperature_schema_first": 1.03, "neutralize_none": false, "version": "0.8b-v1", "base": "b", "max_options": 255, "max_state_tokens": 32768, "schema_first": false, "schema_first_trained": true, "isolated_levels": true, "recipe": "r", "release_date": "2026-09-19"}"#,
    )
    .expect("write config");
    assert!(DeciderServing::load(dir.path()).is_err());
}

fn choices(count: usize) -> String {
    let questions: Vec<String> = (0..count)
        .map(|index| {
            format!(
                r#""q{index}": {{"type": "choice", "instructions": "Pick.", "criteria": ["a", "b"]}}"#
            )
        })
        .collect();
    format!(
        r#"{{"state": "s", "questions": {{{}}}}}"#,
        questions.join(", ")
    )
}

#[tokio::test]
async fn a_request_planning_more_rows_than_the_cap_is_refused_before_scoring() {
    let (app, _worker) = served(4, |_| panic!("a refused request is never scored"));
    let (status, body) = post_body(app, &choices(MAX_ROWS_PER_REQUEST + 1)).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    let detail = body["detail"].as_str().expect("detail");
    assert!(
        detail.contains(&MAX_ROWS_PER_REQUEST.to_string()),
        "{detail}"
    );
}

#[test]
fn a_request_at_the_row_cap_is_prepared() {
    let decider = decider();
    let prepared = prepare_request(
        decider.tokenizer.as_ref(),
        &decider.labels,
        &decider.config,
        &choices(MAX_ROWS_PER_REQUEST),
    )
    .expect("a request at the cap is accepted");
    assert_eq!(prepared.prompt.rows.len(), MAX_ROWS_PER_REQUEST);
}

#[tokio::test]
async fn a_request_is_refused_while_every_preparation_slot_is_held() {
    let scored = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = Arc::clone(&scored);
    let preparation = Arc::new(Semaphore::new(1));
    let (app, _worker) = served_with_preparation(4, Arc::clone(&preparation), move |rows| {
        counter.fetch_add(rows.len(), std::sync::atomic::Ordering::SeqCst);
        Ok(rows.iter().map(|row| vec![0.0; row.labels.len()]).collect())
    });
    let held = Arc::clone(&preparation).try_acquire_owned().expect("slot");
    let (status, body) = post_body(app.clone(), ONE_CHOICE).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(scored.load(std::sync::atomic::Ordering::SeqCst), 0);
    drop(held);
    let (status, body) = post_body(app, ONE_CHOICE).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(preparation.available_permits(), 1, "the slot is returned");
}

/// The token count of `ONE_CHOICE`'s one row, read off what the worker is sent.
async fn one_choice_row_len() -> usize {
    let seen = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let recorder = Arc::clone(&seen);
    let (app, _worker) = served(4, move |rows| {
        recorder.store(rows[0].ids.len(), std::sync::atomic::Ordering::SeqCst);
        Ok(vec![vec![0.0; rows[0].labels.len()]])
    });
    let (status, body) = post_body(app, ONE_CHOICE).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    seen.load(std::sync::atomic::Ordering::SeqCst)
}

#[tokio::test]
async fn a_row_longer_than_the_served_window_is_refused_before_scoring() {
    let len = one_choice_row_len().await;
    assert!(len > 1, "the row holds the state and the question");
    let (app, _worker) = served_with(
        4,
        Arc::new(Semaphore::new(MAX_CONCURRENT_PREPARATIONS)),
        Some(len - 1),
        |_| panic!("a row longer than the window is never scored"),
    );
    let (status, body) = post_body(app, ONE_CHOICE).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    let detail = body["detail"].as_str().expect("a detail");
    assert!(
        detail.contains(&format!("{} token context window", len - 1)),
        "{detail}"
    );
}

#[tokio::test]
async fn a_row_exactly_filling_the_served_window_is_scored() {
    let len = one_choice_row_len().await;
    let (app, _worker) = served_with(
        4,
        Arc::new(Semaphore::new(MAX_CONCURRENT_PREPARATIONS)),
        Some(len),
        |rows| Ok(rows.iter().map(|row| vec![0.0; row.labels.len()]).collect()),
    );
    let (status, body) = post_body(app, ONE_CHOICE).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}
