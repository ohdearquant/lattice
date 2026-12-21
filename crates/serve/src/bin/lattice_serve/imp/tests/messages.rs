use super::{router, test_app_state};
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use lattice_inference::model::qwen35::test_support::tiny_zero_model;
use lattice_inference::{GenerateOutput, StopReason};
use lattice_serve::serving_cpu_host::SharedCpuHandle;
use lattice_serve::serving_host::ServingHandle;
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::sync::Semaphore;
use tower::ServiceExt as _;

#[tokio::test]
async fn messages_share_the_router_and_metrics_with_optional_headers() {
    let mut state = test_app_state().into_serving_host();
    let fixture = SharedCpuHandle::from_qwen_model_for_test(tiny_zero_model());
    let cpu = SharedCpuHandle::with_qwen_generator_for_test(
        Arc::new(tiny_zero_model()),
        move |prompt, config, emit, _| {
            assert!(!config.enable_thinking);
            assert_eq!(config.total_token_cap, Some(3));
            assert!(emit("ok"));
            Ok(GenerateOutput {
                text: "ok".into(),
                token_ids: vec![1],
                prompt_tokens: fixture.preparation().tokenize_len(prompt),
                generated_tokens: 1,
                stopped: true,
                stop_reason: Some(StopReason::Eos),
                token_logprobs: vec![],
            })
        },
    );
    state.jobs = ServingHandle::shared_cpu(cpu, Arc::new(Semaphore::new(2)));
    let app = router(state);
    let mut prompt_total = 0;
    for stream in [false, true] {
        let bytes = serde_json::to_vec(&json!({
            "model":"test-model","messages":[{"role":"user","content":"hi"}],
            "max_tokens":3, "stream":stream
        }))
        .unwrap();
        for flags in 0..4 {
            let mut post = Request::post("/v1/messages").header("content-type", "application/json");
            if flags & 1 != 0 {
                post = post.header("x-api-key", "not-needed");
            }
            if flags & 2 != 0 {
                post = post.header("anthropic-version", "2023-06-01");
            }
            let response = app
                .clone()
                .oneshot(post.body(Body::from(bytes.clone())).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            if stream {
                let s = std::str::from_utf8(&body).unwrap();
                assert!(s.starts_with("event: message_start\n"));
                assert!(s.contains(r#""text":"ok""#));
                assert!(s.contains(r#""stop_reason":"end_turn""#));
                assert!(s.contains("event: message_stop\n") && !s.contains("[DONE]"));
            } else {
                let m: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(m["content"][0]["text"], "ok");
                assert_eq!(m["stop_reason"], "end_turn");
                assert_eq!(m["usage"]["output_tokens"], 1);
                // Streaming and JSON requests use the same prompt.
                prompt_total += 2 * m["usage"]["input_tokens"].as_u64().unwrap();
            }
        }
    }
    let bad = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from("{}"))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(bad).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );
    let scrape = Request::get("/metrics").body(Body::empty()).unwrap();
    let response = app.oneshot(scrape).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let metrics = std::str::from_utf8(&bytes).unwrap();
    println!("{metrics}");
    assert!(metrics.contains(r#"route="/v1/messages",status="400",model="test-model"} 1"#));
    assert!(
        metrics
            .contains(r#"lattice_errors_total{code="invalid_request_error",model="test-model"} 1"#)
    );
    assert!(metrics.contains(&format!(
        "lattice_prompt_tokens_total{{model=\"test-model\"}} {prompt_total}\n"
    )));
    assert!(
        metrics.contains(r#"route="/v1/messages",status="200",model="test-model"} 8"#),
        "{metrics}"
    );
    assert!(metrics.contains(r#"lattice_completion_tokens_total{model="test-model"} 8"#));
}

#[test]
fn messages_emit_one_request_per_response_and_none_for_a_scrape() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "--nocapture",
            "imp::tests::messages::messages_share_the_router_and_metrics_with_optional_headers",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success(), "{stdout}");
    let events: Vec<Value> = stdout
        .lines()
        .filter_map(|line| line.split_once("@@lattice "))
        .map(|(_, row)| serde_json::from_str(row).unwrap())
        .collect();
    assert_eq!(events.len(), 9, "{stdout}");
    let input = events[0]["prompt_tokens"].as_u64().unwrap();
    assert!(input > 0);
    assert!(stdout.contains(&format!(
        "lattice_prompt_tokens_total{{model=\"test-model\"}} {}\n",
        input * 8
    )));
    for (i, event) in events.iter().enumerate() {
        assert!(event["dur_ms"].as_f64().unwrap() >= 0.0);
        assert_eq!(
            *event,
            json!({
                "ev":"http_request", "method":"POST", "route":"/v1/messages",
                "status":if i < 8 { 200 } else { 400 }, "stream":(4..8).contains(&i),
                "tokens":(i < 8).then_some(1), "prompt_tokens":(i < 8).then_some(input),
                "dur_ms": event["dur_ms"]
            })
        );
    }
}
