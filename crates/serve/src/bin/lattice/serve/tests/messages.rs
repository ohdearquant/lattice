use super::*;
use axum::body::{Body, to_bytes};
use lattice_inference::StopReason;
use serde_json::{Value, json};
use tower::ServiceExt as _;

fn post(stream: bool, flags: u8) -> axum::extract::Request {
    let mut request =
        axum::http::Request::post("/v1/messages").header("content-type", "application/json");
    if flags & 1 != 0 {
        request = request.header("x-api-key", "not-needed");
    }
    if flags & 2 != 0 {
        request = request.header("anthropic-version", "2023-06-01");
    }
    let body = json!({
        "model":"test-model","system":"base-only","max_tokens":2,"top_k":17,
        "messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],
        "metadata":{"user_id":"private-canary"},"stream":stream
    });
    request
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap()
}

#[tokio::test]
async fn messages_and_stream_agree_for_all_header_combinations() {
    let state = tiny_state(64).into_serving_handle();
    let prep = state.model.preparation().unwrap().clone();
    let state = tiny_state_with_test_generator(64, move |prompt, cfg, emit, _| {
        assert_eq!(prompt.matches("base-only").count(), 1);
        assert!(!prompt.contains("private-canary"));
        assert_eq!(cfg.top_k, 17);
        assert_eq!(cfg.temperature, 1.0);
        assert_eq!(cfg.max_new_tokens, 2);
        assert_eq!(cfg.total_token_cap, Some(2));
        assert!(!cfg.enable_thinking);
        assert!(cfg.reasoning_budget.is_none());
        assert!(emit("é"));
        assert!(emit("\n猫"));
        Ok(GenerateOutput {
            text: "é\n猫".into(),
            token_ids: vec![1, 2],
            prompt_tokens: prep.tokenize_len(prompt),
            generated_tokens: 2,
            stopped: false,
            stop_reason: Some(StopReason::Length),
            token_logprobs: vec![],
        })
    });
    let app = router(state);
    for flags in 0..4 {
        let mut input = 0;
        for streaming in [false, true] {
            let response = app.clone().oneshot(post(streaming, flags)).await.unwrap();
            let status = response.status();
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let body = std::str::from_utf8(&bytes).unwrap();
            assert_eq!(status, StatusCode::OK, "{body}");
            assert!(!body.contains("private-canary") && !body.contains("not-needed"));
            if !streaming {
                let message: Value = serde_json::from_str(body).unwrap();
                assert_eq!(message["content"], json!([{"type":"text","text":"é\n猫"}]));
                assert_eq!(message["stop_reason"], "max_tokens");
                assert_eq!(message["usage"]["output_tokens"], 2);
                input = message["usage"]["input_tokens"].as_u64().unwrap();
                assert!(input > 0);
                continue;
            }
            let frames: Vec<Value> = body
                .trim_end()
                .split("\n\n")
                .map(|frame| {
                    let (event, data) = frame.split_once('\n').unwrap();
                    let data: Value =
                        serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
                    assert_eq!(event.strip_prefix("event: ").unwrap(), data["type"]);
                    data
                })
                .collect();
            assert_eq!(
                frames
                    .iter()
                    .map(|f| f["type"].as_str().unwrap())
                    .collect::<Vec<_>>(),
                [
                    "message_start",
                    "content_block_start",
                    "content_block_delta",
                    "content_block_delta",
                    "content_block_stop",
                    "message_delta",
                    "message_stop"
                ]
            );
            assert_eq!(
                frames[0]["message"]["usage"],
                json!({"input_tokens":input,"output_tokens":0})
            );
            assert_eq!(frames[1]["content_block"], json!({"type":"text","text":""}));
            for (f, s) in frames[2..4].iter().zip(["é", "\n猫"]) {
                assert_eq!(f["index"], 0);
                assert_eq!(f["delta"], json!({"type":"text_delta","text":s}));
            }
            assert_eq!(
                frames[5]["delta"],
                json!({"stop_reason":"max_tokens","stop_sequence":null})
            );
            assert_eq!(frames[5]["usage"]["output_tokens"], 2);
        }
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu", feature = "mixture"))]
#[tokio::test]
async fn messages_refuse_automatic_routing_before_generation() {
    let response = router(tiny_state_with_router(64))
        .oneshot(post(false, 0))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .contains("automatic routing")
    );
}
