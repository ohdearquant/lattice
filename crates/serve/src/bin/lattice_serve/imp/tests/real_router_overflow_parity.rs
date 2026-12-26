use super::*;
use lattice_serve::serve::{OVERFLOW_PARITY_CONTEXT_WINDOW, OVERFLOW_PARITY_REQUEST_BODY};
use tower::ServiceExt as _;

/// A real worker thread running the actual `run_worker_loop` +
/// `check_prompt_fits_window` production code (via
/// `metal_worker::spawn_fake`, issue #832's cross-binary test
/// seam), with a real (tiny) tokenizer and NO Metal engine --
/// the generate closure is never reached by an overflowing
/// request, so it only needs a trivial success stand-in for a
/// non-overflowing one.
fn real_worker_state(model_max_context: usize) -> AppState {
    let tokenizer = lattice_inference::model::qwen35::test_support::tiny_zero_model()
        .tokenizer()
        .clone();
    let jobs = spawn_fake(
        ContextWindowPolicy::PromptAndDecodeWithDelimiter,
        model_max_context,
        tokenizer,
        |_messages, _cfg, prompt_tokens, _on_token, _should_cancel| {
            Ok(GenerateOutput {
                text: String::new(),
                token_ids: vec![],
                prompt_tokens,
                generated_tokens: 0,
                stopped: true,
                stop_reason: None,
                token_logprobs: vec![],
            })
        },
    );
    AppState {
        jobs,
        model_id: Arc::from("test-model"),
        defaults: GenerationDefaults::standard(100),
        model_max_context,
        max_pending: 1_000_000,
        metrics: Arc::new(ServeMetrics::default()),
        vocab_bytes: Arc::new(vec![]),
        grammar_cache: Arc::new(GrammarCache::new(GRAMMAR_CACHE_CAPACITY)),
        embedding: None,
    }
}

#[tokio::test]
async fn chat_completions_streaming_context_overflow_matches_lattice_real_router() {
    let body = Body::from(OVERFLOW_PARITY_REQUEST_BODY.to_string());
    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(body)
        .expect("fixture request must build");
    let response = router(real_worker_state(OVERFLOW_PARITY_CONTEXT_WINDOW))
        .oneshot(request)
        .await
        .expect("router must produce a response, not a transport error");
    assert_eq!(
        response.status(),
        StatusCode::BAD_REQUEST,
        "the shared overflow-parity request, driven through the real \
                 worker's production enforce_prompt_window check, must be \
                 rejected with HTTP 400 before any SSE stream is committed -- \
                 matching lattice.rs's real-router result for the identical \
                 request body and effective context limit"
    );
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("error response body must be readable");
    let value: serde_json::Value =
        serde_json::from_slice(&bytes).expect("error response must be JSON");
    assert_eq!(value["error"]["code"], "context_length_exceeded");
}
