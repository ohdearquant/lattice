use super::*;
use crate::serve::route::ServedRoute;
use serde_json::json;

fn serving() -> GemmaCpuServing {
    tiny_zero_serving()
}

fn request(extra: serde_json::Value) -> ChatRequest {
    let mut body = json!({
        "model": "served-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 5,
    });
    if let (Some(body), Some(extra)) = (body.as_object_mut(), extra.as_object()) {
        body.extend(extra.clone());
    }
    serde_json::from_value(body).expect("chat request body")
}

#[test]
fn prepare_renders_the_gemma_template_and_builds_the_gemma_config() {
    let serving = serving();
    let (prepared, gen_cfg) = serving
        .prepare(&request(json!({"stream": true})), "served-model", 64, 4096)
        .expect("a plain chat request is admitted");
    let prompt = crate::serving_provider::providers::framed_prompt::template_text(&prepared.prompt);
    assert!(prompt.starts_with("<bos><|turn>user\nhello<turn|>\n"));
    assert!(prompt.ends_with("<|turn>model\n"));
    assert!(prepared.stream);
    assert!(prepared.messages.is_empty());
    assert_eq!(prepared.max_tokens, 5);
    assert_eq!(gen_cfg.max_new_tokens, 5);
    assert!(
        gen_cfg.stop_token_ids.contains(&106),
        "the checkpoint's end-of-turn id stops the turn: {:?}",
        gen_cfg.stop_token_ids
    );
    assert!(!gen_cfg.enable_thinking);
}

#[test]
fn prepare_refuses_the_controls_gemma_cannot_serve_with_the_contract_codes() {
    let serving = serving();
    for (extra, code) in [
        (json!({"stop": ["x"]}), "unsupported_feature"),
        (json!({"logprobs": true}), "unsupported_feature"),
        (json!({"reasoning_budget": 8}), "unsupported_feature"),
    ] {
        match serving.prepare(&request(extra.clone()), "served-model", 64, 4096) {
            Err(ApiError::BadRequest { code: got, .. }) => {
                assert_eq!(got, code, "{extra}");
            }
            other => panic!("{extra}: expected a BadRequest refusal, got {other:?}"),
        }
    }
}

#[test]
fn prepare_checks_the_prompt_against_the_checkpoint_context_window() {
    let serving = serving();
    let long = "word ".repeat(serving.max_context() + 8);
    let req: ChatRequest = serde_json::from_value(json!({
        "model": "served-model",
        "messages": [{"role": "user", "content": long}],
        "max_tokens": 5,
    }))
    .expect("chat request body");
    match serving.prepare(&req, "served-model", 64, 4096) {
        Err(ApiError::BadRequest { code, .. }) => assert_eq!(code, "context_length_exceeded"),
        other => panic!("expected context_length_exceeded, got {other:?}"),
    }
}

#[test]
fn generation_runs_under_the_shared_driver_and_says_so() {
    let serving = serving();
    let cfg = {
        let mut c = GenerateConfig::default();
        c.max_new_tokens = 3;
        c.temperature = 0.0;
        c.repetition_penalty = 1.0;
        c.stop_token_ids = vec![];
        c
    };
    let (output, evidence) = serving
        .generate_ids(&[2, 3], &cfg)
        .expect("generation over the tiny model must succeed");
    assert_eq!(output.token_ids.len(), 3);
    assert_eq!(
        evidence,
        DriverEvidence {
            opened: 3,
            consumed: 2
        }
    );
    assert!(evidence.went_through_driver());
}

fn greedy_cfg() -> GenerateConfig {
    let mut c = GenerateConfig::default();
    c.max_new_tokens = 3;
    c.temperature = 0.0;
    c.repetition_penalty = 1.0;
    c.stop_token_ids = vec![];
    c
}

#[test]
fn qwen_traced_generation_reports_the_drivers_own_counters() {
    let model = lattice_inference::model::qwen35::test_support::tiny_zero_model();
    let cfg = greedy_cfg();
    let reference = model
        .generate("a", &cfg)
        .expect("tiny model generates")
        .token_ids;
    let (output, evidence) =
        qwen_generate_traced(&model, "a", &cfg).expect("traced generation succeeds");
    assert_eq!(output.token_ids, reference);
    assert!(evidence.went_through_driver(), "{evidence:?}");
    assert_eq!(evidence.consumed + 1, evidence.opened, "{evidence:?}");
}

#[test]
fn qwen_traced_streaming_reports_the_drivers_own_counters() {
    let model = lattice_inference::model::qwen35::test_support::tiny_zero_model();
    let cfg = greedy_cfg();
    let reference = model
        .generate("a", &cfg)
        .expect("tiny model generates")
        .token_ids;
    let mut deltas = 0usize;
    let (output, evidence) = qwen_generate_streaming_traced(
        &model,
        "a",
        &cfg,
        |_| {
            deltas += 1;
            true
        },
        || false,
    )
    .expect("traced streaming succeeds");
    assert_eq!(output.token_ids, reference);
    assert!(evidence.went_through_driver(), "{evidence:?}");
    assert_eq!(evidence.consumed + 1, evidence.opened, "{evidence:?}");
    assert!(deltas <= output.generated_tokens);
}

#[test]
fn gemma_score_choices_tokenizes_each_choice_alone_and_sums_its_tokens() {
    // Zero weights give zero logits over the model's vocabulary, so every
    // token scores -ln(vocab) and a choice scores that times its token count.
    let serving = serving();
    let per_token = -(serving.model.config().vocab_size as f64).ln();
    let prompt = serving.render_user("Capital of France?").expect("render");
    let choices = vec!["Paris".to_owned(), " Lyon is far".to_owned()];
    let result = serving
        .score_choices(&prompt, &choices)
        .expect("valid request");
    assert_eq!(
        result.prompt_tokens,
        serving
            .adapter
            .prompt_token_ids(&serving.tokenizer, &prompt)
            .len()
    );
    assert_eq!(result.scores.len(), choices.len());
    for (choice, &score) in choices.iter().zip(&result.scores) {
        let tokens = lattice_tokenizer::__internal::encode_gemma_text_without_added_tokens(
            &serving.tokenizer,
            choice,
        )
        .len();
        assert!(tokens > 0, "{choice:?}");
        let expected = per_token * tokens as f64;
        assert!(
            (score - expected).abs() < 1e-6 * tokens as f64,
            "{choice:?}: {score} vs {expected}"
        );
    }
}

#[test]
fn qwen_score_choices_refuses_text_the_tokenizer_would_truncate() {
    use lattice_inference::Tokenizer as _;
    let text = QwenCpuText::from_model(
        lattice_inference::model::qwen35::test_support::tiny_zero_model_with_context(64),
    );
    let long = "a ".repeat(100_000);
    let tokenized = text.model.tokenizer().tokenize(&long);
    assert!(
        tokenized.pre_truncation_len > tokenized.real_length,
        "the fixture must exceed the tokenizer window"
    );
    for (prompt, choices) in [
        (long.as_str(), vec!["a".to_owned(), "b".to_owned()]),
        ("a", vec!["b".to_owned(), long.clone()]),
    ] {
        match text.score_choices(prompt, &choices) {
            Err(InferenceError::InvalidInput(message)) => {
                assert!(
                    message.contains("exceeds the tokenizer window"),
                    "{message}"
                );
            }
            other => panic!("expected a truncation refusal, got {other:?}"),
        }
    }
    let scored = text
        .score_choices("ab", &["c".to_owned(), "de".to_owned()])
        .expect("a short request scores");
    assert_eq!(scored.prompt_tokens, 2);
}

fn shared_route_assertion(marker: &str) -> Result<(), &'static str> {
    if marker.contains(" driver=shared ") {
        Ok(())
    } else if marker.contains(" driver=bypassed ") {
        Err("driver=bypassed")
    } else {
        Err("missing driver disposition")
    }
}

#[test]
fn supported_route_marker_rejects_a_test_bypassing_adapter() {
    let model = lattice_inference::model::qwen35::test_support::tiny_zero_model();
    let cfg = {
        let mut c = lattice_inference::generation::GenerateConfig::default();
        c.max_new_tokens = 2;
        c.temperature = 0.0;
        c
    };
    let (output, evidence) =
        qwen_generate_traced(&model, "a", &cfg).expect("the supported CPU route generates");
    assert!(output.generated_tokens > 0);
    let supported = ServedRoute::QWEN35_CPU.request_marker(false, evidence);
    assert_eq!(shared_route_assertion(&supported), Ok(()), "{supported}");
    eprintln!("R00-CONTROL supported marker accepted: {supported}");

    struct BypassingAdapter;

    impl BypassingAdapter {
        fn request_marker(&self) -> String {
            ServedRoute::QWEN35_CPU.request_marker(false, DriverEvidence::default())
        }
    }

    let bypassed = BypassingAdapter.request_marker();
    eprintln!("R00-CONTROL bypass adapter rejected as driver=bypassed: {bypassed}");
    assert_eq!(
        shared_route_assertion(&bypassed),
        Err("driver=bypassed"),
        "{bypassed}"
    );
}
