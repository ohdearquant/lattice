use super::*;
use lattice_tokenizer::bpe::BpeTokenizer;

fn request() -> Value {
    json!({"model":"local", "messages":[{"role":"user", "content":"hello"}], "max_tokens":7})
}

fn prepare(raw: &Value) -> (ChatRequest, Option<usize>) {
    parse(&serde_json::to_vec(raw).unwrap()).unwrap()
}

fn output(text: &str, ids: &[u32], reason: StopReason) -> GenerateOutput {
    GenerateOutput {
        text: text.into(),
        token_ids: ids.to_vec(),
        prompt_tokens: 5,
        generated_tokens: ids.len(),
        stopped: reason == StopReason::Eos,
        stop_reason: Some(reason),
        token_logprobs: vec![],
    }
}

fn tokenizer() -> PreparationHandle {
    // The first token decodes to 61 c3. The second supplies a9.
    let vocabulary = [
        ("aÃ".into(), 0),
        ("©".into(), 1),
        ("tail".into(), 2),
        ("h".into(), 3),
    ]
    .into();
    let tokenizer = BpeTokenizer::from_vocab_and_merges(vocabulary, vec![]).unwrap();
    PreparationHandle::qwen(Arc::new(tokenizer), 512)
}

#[test]
fn stop_identity_precedes_utf8_flush_then_uses_the_tail() {
    use StopReason::{Eos, Length};
    let provider = tokenizer();
    for (ids, text, reason, stops, found) in [
        (&[0][..], "", Eos, &["a�", "a"][..], Some("a")),
        (&[0], "a", Length, &["�"], Some("�")),
        (&[0, 1], "a", Eos, &["é"], Some("é")),
        (&[0, 1, 2], "a", Eos, &["tail", "ét", "é"], Some("ét")),
        (&[0, 1, 2], "a", Eos, &["tail", "é", "ét"], Some("é")),
        (&[0], "a�", Length, &["x"], None),
        (&[0, 1], "aé", Eos, &["a�"], None),
    ] {
        let stops: Vec<_> = stops.iter().map(|s| s.to_string()).collect();
        let end = complete(&provider, output(text, ids, reason), 5, ids.len(), &stops).unwrap();
        assert_eq!(end.sequence.as_deref(), found);
        assert_eq!(
            end.reason,
            match (found, reason) {
                (Some(_), _) => "stop_sequence",
                (_, Eos) => "end_turn",
                _ => "max_tokens",
            }
        );
        assert!(
            complete(
                &provider,
                output("wrong", ids, reason),
                5,
                ids.len(),
                &stops
            )
            .is_err()
        );
    }
    assert!(complete(&provider, output("no replay", &[0], Eos), 5, 2, &[]).is_ok());
}

#[test]
fn inconsistent_counts_and_unexpected_exits_never_report_success() {
    let p = tokenizer();
    let ok = || output("tail", &[2], StopReason::Length);
    let fail = |o| assert!(complete(&p, o, 5, 1, &[]).is_err());
    fail(GenerateOutput {
        generated_tokens: 2,
        ..ok()
    });
    fail(GenerateOutput {
        token_ids: vec![],
        ..ok()
    });
    fail(GenerateOutput {
        prompt_tokens: 4,
        ..ok()
    });
    fail(GenerateOutput {
        stopped: true,
        ..ok()
    });
    fail(output("", &[0, 1], StopReason::Eos));
    assert!(complete(&p, ok(), 5, 2, &[]).is_err());
    for reason in [
        None,
        Some(StopReason::Interrupt),
        Some(StopReason::KvFull),
        Some(StopReason::Grammar),
    ] {
        fail(GenerateOutput {
            stop_reason: reason,
            ..ok()
        });
    }
}

#[test]
fn text_blocks_are_joined_and_system_is_prepended_once() {
    let mut req = request();
    req["system"] = json!([{"type":"text","text":"a"},{"type":"text","text":"β"}]);
    req["messages"][0]["content"] = json!([{"type":"text","text":"c"},{"type":"text","text":"d"}]);
    req["metadata"] = json!({"user_id":"discard"});
    req["thinking"] = json!({"type":"disabled"});
    req["stop_sequences"] = json!([]);
    req["top_k"] = json!(19);
    let (chat, k) = prepare(&req);
    assert_eq!(k, Some(19));
    assert_eq!(chat.max_completion_tokens, Some(7));
    assert_eq!(chat.temperature, Some(1.0));
    assert_eq!(chat.stream, Some(false));
    assert!(chat.stop.is_none());
    assert_eq!(chat.messages.len(), 2);
    for (message, (role, content)) in chat.messages.iter().zip([("system", "aβ"), ("user", "cd")])
    {
        assert_eq!(message.role, role);
        assert!(matches!(&message.content, MessageContent::Text(s) if s == content));
    }
}

#[test]
fn duplicate_unknown_and_positional_forms_are_refused() {
    let invalid_body = |s: &str| assert!(parse(s.as_bytes()).is_err(), "{s}");
    let valid = request().to_string();
    for extra in [
        r#""model":"local""#,
        r#""max_tokens":7"#,
        r#""tools":[]"#,
        r#""future":false"#,
        r#""metadata":{"user_id":"a","user_id":"b"}"#,
        r#""metadata":{"id":"x"}"#,
        r#""metadata":["userid"]"#,
        r#""system":null"#,
        r#""system":[{"type":"text","text":"a","text":"b"}]"#,
    ] {
        invalid_body(&format!("{{{extra},{}", &valid[1..]));
    }
    for turn in [
        r#"{"role":"user","role":"user","content":"hi"}"#,
        r#"{"role":"user","content":"hi","content":"hi"}"#,
        r#"["user","hi"]"#,
        r#"{"role":"user","content":[["text","hi"]]}"#,
        r#"{"role":"user","content":[{"type":"image","text":"hi"}]}"#,
        r#"{"role":"user","content":[{"type":"text","text":"hi","id":"x"}]}"#,
        r#"{"role":"user","content":"hi","tool_calls":[]}"#,
        r#"{"role":"system","content":"hi"}"#,
        r#"{"role":"tool","content":"hi"}"#,
    ] {
        invalid_body(&format!(
            r#"{{"messages":[{turn}],"model":"local","max_tokens":7}}"#
        ));
    }
    invalid_body(r#"["local",7,[{"role":"user","content":"hi"}]]"#);
}

#[test]
fn bounds_include_system_and_all_content_parts() {
    let mut r = request();
    let turn = r["messages"][0].clone();
    r["messages"] = Value::Array(vec![turn; MAX_MESSAGE_COUNT]);
    assert_eq!(prepare(&r).0.messages.len(), MAX_MESSAGE_COUNT);
    r["system"] = json!("hi");
    assert!(parse(&serde_json::to_vec(&r).unwrap()).is_err());
    r["messages"].as_array_mut().unwrap().pop();
    assert_eq!(prepare(&r).0.messages.len(), MAX_MESSAGE_COUNT);
    for pieces in [64, 65] {
        let mut r = request();
        r["system"] = Value::Array(vec![json!({"type":"text","text":"a"}); pieces]);
        assert_eq!(
            parse(&serde_json::to_vec(&r).unwrap()).is_ok(),
            pieces == 64
        );
    }
    for n in [65536, 65537] {
        let mut r = request();
        r["messages"][0]["content"] = json!("a".repeat(n));
        assert_eq!(parse(&serde_json::to_vec(&r).unwrap()).is_ok(), n == 65536);
    }
}

use crate::serving_worker::{WorkerEvent, WorkerMessage, test_client_and_jobs_with_cap};
use axum::body::Body;
use tokio::sync::mpsc::UnboundedReceiver;

fn affine() -> (ServingHandle, UnboundedReceiver<WorkerMessage>) {
    let (client, jobs) = test_client_and_jobs_with_cap(1);
    let client = client.with_preparation_for_test(tokenizer());
    (ServingHandle::affine_standalone(client), jobs)
}

fn post(raw: impl Into<Body>) -> Request {
    Request::post("/v1/messages")
        .header("content-type", "application/json")
        .body(raw.into())
        .unwrap()
}

async fn body(response: Response) -> String {
    String::from_utf8(
        to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap()
}

async fn refusal(response: Response, status: u16, kind: &str) -> String {
    let got = response.status().as_u16();
    let text = body(response).await;
    assert_eq!(got, status, "{text}");
    let data: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(data["type"], "error");
    assert_eq!(data["error"]["type"], kind);
    assert!(!text.contains("canary"));
    data["error"]["message"].as_str().unwrap().to_string()
}

#[tokio::test]
async fn invalid_inputs_fail_before_admission() {
    tokio::time::timeout(std::time::Duration::from_secs(5), invalid_inputs())
        .await
        .expect("an invalid request reached the worker");
}

async fn invalid_inputs() {
    let (host, mut jobs) = affine();
    let req = request();
    let mut bad = vec![
        json!({}),
        json!({"messages":[],"model":"local","max_tokens":1}),
    ];
    for (key, values) in [
        (
            "max_tokens",
            vec![json!(0), json!(-1), json!(8.0), json!(9)],
        ),
        ("temperature", vec![json!(1.01), json!(-1), Value::Null]),
        ("top_p", vec![json!(0), json!(1.01), Value::Null]),
        ("top_k", vec![json!(0), json!(-1), json!(1.1), Value::Null]),
        (
            "messages",
            vec![json!([{"role":"assistant","content":"hi"}])],
        ),
        (
            "stop_sequences",
            vec![
                json!("x"),
                json!([""]),
                json!(["a", "b", "c", "d", "e"]),
                json!(["a".repeat(4097)]),
                json!(["a".repeat(4096), "b".repeat(4096), "c"]),
            ],
        ),
    ] {
        for value in values {
            let mut r = req.clone();
            r[key] = value;
            bad.push(r);
        }
    }
    for stream in [false, true] {
        let mut r = req.clone();
        r["stream"] = json!(stream);
        r["messages"] = json!([
            {"role":"user","content":"hello"},
            {"role":"assistant","content":"hi"}
        ]);
        bad.push(r);
    }
    for key in ["model", "messages", "max_tokens"] {
        let mut r = req.clone();
        r.as_object_mut().unwrap().remove(key);
        bad.push(r);
    }
    let mut no_type = post(req.to_string());
    no_type.headers_mut().clear();
    let mut invalid = vec![no_type, post(vec![b' '; REQUEST_BODY_LIMIT_BYTES + 1])];
    invalid.extend(bad.into_iter().map(|v| post(v.to_string())));
    for r in invalid {
        refusal(
            messages(r, &host, "local", 8, false, None).await,
            400,
            "invalid_request_error",
        )
        .await;
    }
    for mode in [
        json!({"type":"enabled"}),
        json!({"type":"disabled","budget_tokens":1}),
        Value::Null,
        json!(["disabled"]),
        json!("disabled"),
        json!({"type":"canary"}),
    ] {
        let mut r = req.clone();
        r["thinking"] = mode;
        let res = messages(post(r.to_string()), &host, "local", 8, false, None).await;
        assert!(
            refusal(res, 400, "invalid_request_error")
                .await
                .contains("thinking")
        );
    }
    let res = messages(post(req.to_string()), &host, "other", 8, false, None).await;
    refusal(res, 404, "not_found_error").await;
    let res = messages(post(req.to_string()), &host, "local", 8, true, None).await;
    assert!(
        refusal(res, 400, "invalid_request_error")
            .await
            .contains("routing")
    );
    assert!(jobs.try_recv().is_err());
    let (client, mut jobs) = test_client_and_jobs_with_cap(1);
    let host = ServingHandle::affine_standalone(client);
    let res = messages(post(req.to_string()), &host, "local", 8, false, None).await;
    assert!(
        refusal(res, 400, "invalid_request_error")
            .await
            .contains("provider")
    );
    assert!(jobs.try_recv().is_err());
}

async fn admitted(
    streaming: bool,
    metrics: Option<Arc<ServeMetrics>>,
) -> (
    ServingHandle,
    crate::serving_worker::WorkerJob,
    tokio::task::JoinHandle<Response>,
) {
    let (host, mut jobs) = affine();
    let serving = host.clone();
    let (chat, k) = prepare(&request());
    let (_, prompt_len) = host
        .preparation()
        .unwrap()
        .prepare_messages(&chat, "local", 8, k)
        .unwrap();
    assert!(prompt_len > 0);
    let mut r = request();
    r["stream"] = json!(streaming);
    r["metadata"] = json!({"user_id":"canary"});
    let mut response = tokio::spawn(async move {
        messages(post(r.to_string()), &serving, "local", 8, false, metrics).await
    });
    let job = tokio::select! {
        pending = jobs.recv() => match pending {
            Some(WorkerMessage::Generate(job)) => job,
            _ => panic!("expected generation"),
        },
        early = &mut response => panic!("premature HTTP response: {:?}",early.unwrap().status()),
    };
    assert_eq!(job.is_streamed(), streaming);
    assert!(!job.cfg.enable_thinking);
    assert_eq!(job.cfg.total_token_cap, Some(7));
    (host, job, response)
}

fn assert_failed_request(metrics: &ServeMetrics, status: u16, kind: &str) {
    let report = metrics.render("local", 0);
    assert!(report.contains(&format!(
        "method=\"POST\",route=\"/v1/messages\",status=\"{status}\",model=\"local\"}} 1\n"
    )));
    assert!(report.contains(&format!(
        "lattice_errors_total{{code=\"{kind}\",model=\"local\"}} 1\n"
    )));
}

#[test]
fn only_observed_failures_print_a_messages_request() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact", "--nocapture", "--test-threads=1",
            "serve::messages::tests::errors_before_any_text_stay_http_in_both_modes",
            "serve::messages::tests::streaming_failure_has_one_terminal_error_and_no_success",
            "serve::messages::tests::cancelled_request_and_dropped_stream_both_notify_the_worker",
            "serve::messages::tests::overloaded_worker_rejects_before_headers_and_empty_success_has_no_delta",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        output.status.success() && stdout.contains("4 passed"),
        "{stdout}"
    );
    let mut statuses = Vec::new();
    for (_, row) in stdout
        .lines()
        .filter_map(|line| line.split_once("@@lattice "))
    {
        let event: Value = serde_json::from_str(row).unwrap();
        let status = event["status"].as_u64().unwrap();
        assert!(event["dur_ms"].as_f64().unwrap() >= 0.0);
        assert_eq!(
            event,
            json!({
                "ev":"http_request", "method":"POST", "route":"/v1/messages",
                "status":status, "stream":status == 200, "tokens":null, "prompt_tokens":null,
                "dur_ms": event["dur_ms"]
            })
        );
        statuses.push(status);
    }
    statuses.sort_unstable();
    assert_eq!(statuses, [200, 400, 400, 503, 503, 503, 503, 503, 503]);
}

#[tokio::test]
async fn errors_before_any_text_stay_http_in_both_modes() {
    for streaming in [false, true] {
        for (event, status, kind) in [
            (
                WorkerEvent::Rejected(ApiError::BadRequest {
                    message: "canary".into(),
                    code: "invalid_request",
                }),
                400,
                "invalid_request_error",
            ),
            (
                WorkerEvent::Rejected(ApiError::ServiceUnavailable {
                    message: "canary".into(),
                }),
                503,
                "overloaded_error",
            ),
            (WorkerEvent::Failed("canary".into()), 503, "api_error"),
            (
                WorkerEvent::Complete(output("canary", &[], StopReason::Interrupt)),
                503,
                "api_error",
            ),
        ] {
            let metrics = Arc::new(ServeMetrics::default());
            let (_host, job, response) = admitted(streaming, Some(metrics.clone())).await;
            assert!(job.reply(event));
            refusal(response.await.unwrap(), status, kind).await;
            assert_failed_request(&metrics, status, kind);
        }
    }
}

#[tokio::test]
async fn streaming_failure_has_one_terminal_error_and_no_success() {
    let metrics = Arc::new(ServeMetrics::default());
    let (_host, job, response) = admitted(true, Some(metrics.clone())).await;
    assert!(job.reply(WorkerEvent::Delta("partial".into())));
    let response = response.await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(job.reply(WorkerEvent::Failed("canary".into())));
    let wire = body(response).await;
    assert!(wire.contains("partial"));
    assert_eq!(wire.matches("event: error").count(), 1);
    assert!(!wire.contains("message_delta") && !wire.contains("message_stop"));
    assert!(!wire.contains("canary") && !wire.contains("[DONE]"));
    let last: Value = serde_json::from_str(
        wire.trim()
            .lines()
            .last()
            .unwrap()
            .strip_prefix("data: ")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(last["type"], "error");
    assert_eq!(last["error"]["type"], "api_error");
    assert_failed_request(&metrics, 200, "api_error");
}

#[tokio::test]
async fn cancelled_request_and_dropped_stream_both_notify_the_worker() {
    for streaming in [false, true] {
        let metrics = Arc::new(ServeMetrics::default());
        let (_host, mut job, response) = admitted(streaming, Some(metrics.clone())).await;
        if streaming {
            assert!(job.reply(WorkerEvent::Delta("partial".into())));
            let stream = response.await.unwrap();
            assert!(!*job.cancel.borrow());
            drop(stream);
        } else {
            response.abort();
            assert!(response.await.unwrap_err().is_cancelled());
        }
        assert!(*job.cancel.borrow_and_update());
        assert!(
            !metrics
                .render("local", 0)
                .contains("route=\"/v1/messages\"")
        );
    }
}

#[test]
fn admitted_history_and_counts_equal_the_workers_for_both_templates() {
    use crate::serving_runtime_contract::ContextWindowPolicy;
    use crate::serving_worker::render_text_prompt_within_window;
    let vocabulary = Arc::new(tokenizer().tokenizer().unwrap().clone());
    let mut raw = request();
    raw["system"] = json!("hello");
    raw["messages"] = json!([
        {"role":"user","content":"hello"},
        {"role":"assistant","content":"hi"},
        {"role":"user","content":"how?"}
    ]);
    raw["stop_sequences"] = json!(["a", "ab"]);
    raw["top_p"] = json!(0.75);
    let (chat, k) = prepare(&raw);
    let mut prompts = vec![];
    for restore in [false, true] {
        let prepare_at = |context| {
            PreparationHandle::qwen_with_history(vocabulary.clone(), context, restore)
                .prepare_messages(&chat, "local", 64, k)
        };
        let (job, n) = prepare_at(512).unwrap();
        assert_eq!(job.config.top_p, 0.75);
        assert_eq!(job.config.stop_strings, ["a", "ab"]);
        let (rendered, ids) = render_text_prompt_within_window(
            &vocabulary,
            job.messages.as_ref().unwrap(),
            ContextWindowPolicy::PromptAndDecodeWithDelimiter,
            512,
            &job.config,
            job.explicitly_thinking,
            restore,
        )
        .unwrap();
        assert_eq!(job.prompt, rendered);
        assert_eq!(n, ids.len());
        assert!(prepare_at(n + 7).is_ok());
        assert!(prepare_at(n + 6).is_err());
        prompts.push(rendered);
    }
    assert_ne!(prompts[0], prompts[1]);
}

#[test]
fn replay_agrees_with_engine_before_and_during_final_flush() {
    use lattice_arch::__internal::StopStringMatcher;
    use lattice_tokenizer::__internal::{
        incremental_detokenizer_finish, incremental_detokenizer_new, incremental_detokenizer_push,
    };
    let provider = tokenizer();
    for (before, stops, expected) in [(true, vec!["a�", "a"], "a"), (false, vec!["�"], "�")] {
        let stops: Vec<_> = stops.into_iter().map(str::to_owned).collect();
        let mut matcher = StopStringMatcher::new(&stops);
        let mut detok = incremental_detokenizer_new();
        let delta = incremental_detokenizer_push(&mut detok, provider.tokenizer().unwrap(), 0);
        let mut wire = String::new();
        let mut emit = |s: &str| wire.push_str(s);
        let stopped = matcher.push(&delta, &mut emit);
        assert_eq!(stopped, before);
        if !stopped {
            matcher.finish(&incremental_detokenizer_finish(&mut detok), &mut emit);
        }
        assert!(matcher.stopped());
        assert_eq!(wire, matcher.into_text());
        let reason = if stopped {
            StopReason::Eos
        } else {
            StopReason::Length
        };
        let end = complete(&provider, output(&wire, &[0], reason), 5, 1, &stops).unwrap();
        assert_eq!(end.sequence.as_deref(), Some(expected));
    }
}

#[tokio::test]
async fn overloaded_worker_rejects_before_headers_and_empty_success_has_no_delta() {
    let (host, job, response) = admitted(true, None).await;
    let mut r = request();
    let (chat, k) = prepare(&r);
    let (_, count) = host
        .preparation()
        .unwrap()
        .prepare_messages(&chat, "local", 8, k)
        .unwrap();
    r["stream"] = json!(true);
    let busy = messages(post(r.to_string()), &host, "local", 8, false, None).await;
    refusal(busy, 503, "overloaded_error").await;
    let mut summary = output("", &[], StopReason::Eos);
    summary.prompt_tokens = count;
    assert!(job.reply(WorkerEvent::Complete(summary)));
    let response = response.await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let frames = body(response).await;
    assert!(
        frames.contains("event: content_block_start") && frames.contains("event: message_stop")
    );
    assert!(!frames.contains("content_block_delta"));
}
