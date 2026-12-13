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
    let metrics = state.metrics.clone();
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
            }
        }
    }
    let metrics = metrics.render("test-model", 0);
    assert!(
        metrics.contains(r#"route="/v1/messages",status="200",model="test-model"} 8"#),
        "{metrics}"
    );
    assert!(metrics.contains(r#"lattice_completion_tokens_total{model="test-model"} 8"#));
}
