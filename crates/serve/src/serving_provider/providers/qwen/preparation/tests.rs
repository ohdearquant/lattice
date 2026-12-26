use super::*;
use axum::http::StatusCode;
use axum::response::IntoResponse as _;
use serde_json::json;

fn request(extra: serde_json::Value) -> ChatRequest {
    let mut body = json!({
        "model": "served-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 5,
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).expect("chat request")
}

fn metal_preparation() -> PreparationHandle {
    let model = lattice_inference::model::qwen35::test_support::tiny_zero_model_with_context(4096);
    PreparationHandle::qwen(Arc::new(model.tokenizer().clone()), model.max_context())
}

fn assert_logprobs_refusal(error: ApiError) {
    match &error {
        ApiError::BadRequest { code, message } => {
            assert_eq!(*code, "unsupported_feature");
            assert_eq!(
                message,
                "logprobs/top_logprobs are not supported by this server"
            );
        }
        other => panic!("expected logprobs refusal, got {other:?}"),
    }
    assert_eq!(error.into_response().status(), StatusCode::BAD_REQUEST);
}

#[test]
fn metal_lattice_logprobs_are_refused_before_generation_config() {
    let preparation = metal_preparation();
    for extra in [
        json!({"logprobs": true}),
        json!({"logprobs": true, "top_logprobs": 0}),
        json!({"logprobs": true, "top_logprobs": 2}),
        json!({"logprobs": true, "top_logprobs": 20}),
        json!({"top_logprobs": 0}),
        json!({"logprobs": false, "top_logprobs": 2}),
        json!({"logprobs": true, "stream": true}),
    ] {
        let req = request(extra);
        for vision_supported in [false, true] {
            let error = preparation
                .prepare_lattice_with_config(&req, "served-model", 64, 4096, vision_supported)
                .err()
                .expect("Metal preparation must refuse logprobs");
            assert_logprobs_refusal(error);
            assert_logprobs_refusal(
                preparation
                    .prepare_lattice(&req, "served-model", 64, 4096, vision_supported)
                    .unwrap_err(),
            );
        }
    }
}

#[test]
fn metal_lattice_disabled_logprobs_preserve_request_preparation() {
    let preparation = metal_preparation();
    for logprobs in [None, Some(false)] {
        for enable_thinking in [true, false] {
            let mut req = request(json!({
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
                "stop": ["stop-here"],
                "seed": 42,
            }));
            req.logprobs = logprobs;
            let prepared = preparation
                .prepare_lattice_with_config(&req, "served-model", 64, 4096, false)
                .expect("disabled logprobs must remain supported");
            assert_eq!(prepared.prepared.logprobs, None);
            assert_eq!(prepared.config.logprobs, None);
            assert_eq!(prepared.config.enable_thinking, enable_thinking);
            assert_eq!(prepared.config.seed, Some(42));
            assert_eq!(prepared.config.stop_strings, ["stop-here"]);
        }
    }
}

#[test]
fn metal_logprobs_refusal_precedes_prompt_and_context_work() {
    for model in ["served-model", "wrong-model"] {
        let req = request(json!({"model": model, "logprobs": true}));
        let error = prepare_chat_with_history(
            &req,
            GenerationDefaults::standard(64),
            ServeProfile::lattice("served-model", 4096).with_logprobs_support(false),
            false,
            |_| panic!("unsupported logprobs must not tokenize"),
            || panic!("unsupported logprobs must not inspect context"),
        )
        .unwrap_err();
        assert_logprobs_refusal(error);
    }
}

#[test]
fn metal_logprobs_refusal_preserves_other_capability_precedence() {
    let preparation = metal_preparation();
    let req = request(json!({"logprobs": true, "tools": []}));
    let error = preparation
        .prepare_lattice(&req, "served-model", 64, 4096, false)
        .unwrap_err();
    match error {
        ApiError::BadRequest { code, message } => {
            assert_eq!(code, "unsupported_feature");
            assert_eq!(
                message,
                "tools and tool_choice are not supported by this server"
            );
        }
        other => panic!("expected tools refusal, got {other:?}"),
    }
}

#[test]
fn standalone_preparation_preserves_min_p_and_unified_ignores_it() {
    for (value, expected) in [
        (serde_json::Value::Null, 0.0),
        (json!(0.0), 0.0),
        (json!(0.5), 0.5),
        (json!(1.0), 1.0),
    ] {
        let req = request(json!({"min_p": value}));
        let (validated, cfg) = prepare_standalone_chat_request(
            &req,
            GenerationDefaults::standard(16),
            ServeProfile::lattice_serve("served-model", 4096),
        )
        .unwrap();
        assert_eq!(cfg.min_p, expected);
        assert_eq!(validated.min_p.unwrap_or(0.0), expected);
        let lattice = crate::serve::prepare::prepare_chat_request_with_config(
            &req,
            "served-model",
            16,
            4096,
            false,
            |_| 1,
            || 4096,
        )
        .unwrap();
        assert_eq!(lattice.config.min_p, 0.0);
    }
}

#[test]
fn lattice_reasoning_budget_follows_request_precedence_and_total_cap() {
    let source = super::super::cpu::from_model(
        lattice_inference::model::qwen35::test_support::tiny_zero_model_with_context(4096),
    );
    let mut host = crate::serving_host::ServingHandle::shared_cpu(
        source,
        Arc::new(tokio::sync::Semaphore::new(1)),
    );
    let affine = metal_preparation();
    let defaults = GenerationDefaults {
        reasoning_budget: Some(9),
        ..GenerationDefaults::standard(64)
    };
    host.default_reasoning_budget = defaults.reasoning_budget;
    let on = json!({"enable_thinking":true});
    let off = json!({"enable_thinking":false});
    for (params, expected) in [
        (json!({}), None),
        (json!({"reasoning_budget":0}), None),
        (json!({"reasoning_budget":3}), Some(3)),
        (json!({"chat_template_kwargs":on}), Some(9)),
        (
            json!({"chat_template_kwargs":on,"reasoning_budget":0}),
            Some(9),
        ),
        (
            json!({"chat_template_kwargs":on,"reasoning_budget":2}),
            Some(2),
        ),
        (
            json!({"chat_template_kwargs":off,"reasoning_budget":3}),
            None,
        ),
        (
            json!({"chat_template_kwargs":on,"max_completion_tokens":5}),
            Some(9),
        ),
    ] {
        let req = request(params);
        let normalized =
            normalize_request(&req, defaults, ServeProfile::lattice("served-model", 4096)).unwrap();
        assert_eq!(normalized.reasoning_budget, expected);
        let old = affine
            .prepare_lattice(&req, "served-model", 64, 4096, false)
            .unwrap();
        let fallback = crate::serve::prepare::prepare_chat_request_with_defaults(
            &req,
            "served-model",
            defaults,
            4096,
            false,
            str::len,
            || 4096,
        )
        .unwrap();
        let metal = affine
            .provider()
            .prepare_lattice_with_config(&req, "served-model", defaults, 4096, false)
            .unwrap();
        for (prepared, config) in [
            host.prepare_lattice_chat_request(&req, "served-model", 64, 4096)
                .unwrap(),
            (metal.prepared, metal.config),
            (fallback.prepared, fallback.config),
        ] {
            assert_eq!(prepared.prompt, old.prompt);
            assert_eq!(prepared.reasoning_budget, expected);
            assert_eq!(config.enable_thinking, expected.is_some());
            assert_eq!(config.effective_reasoning_budget(), expected);
            assert_eq!(config.max_new_tokens, 5);
            assert_eq!(config.total_token_cap, req.max_completion_tokens);
            assert_eq!(
                config.effective_decode_cap(),
                req.max_completion_tokens
                    .unwrap_or(expected.map_or(5, |n| n + 6))
            );
        }
    }
}

#[test]
fn lattice_reasoning_budget_fits_exact_context_and_rejects_overflow() {
    let req = request(json!({"chat_template_kwargs":{"enable_thinking":true}}));
    for (budget, fits) in [(9, true), (10, false), (usize::MAX, false)] {
        let defaults = GenerationDefaults {
            reasoning_budget: Some(budget),
            ..GenerationDefaults::standard(64)
        };
        let result = crate::serve::prepare::prepare_chat_request_with_defaults(
            &req,
            "served-model",
            defaults,
            4096,
            false,
            |_| 17,
            || 32,
        );
        if fits {
            assert_eq!(result.unwrap().config.reasoning_budget, Some(9));
        } else {
            assert!(matches!(
                result,
                Err(ApiError::BadRequest {
                    code: "context_length_exceeded",
                    ..
                })
            ));
        }
    }
}

#[test]
fn total_completion_cap_survives_public_preparation_paths() {
    let preparation = metal_preparation();
    let req = request(json!({"max_completion_tokens":5,"reasoning_budget":3}));
    let rendered = preparation
        .prepare_lattice(&req, "served-model", 64, 4096, false)
        .unwrap();
    assert_eq!(rendered.total_token_cap, Some(5));
    let cpu = preparation
        .prepare_cpu(&req, "served-model", 64, 4096)
        .unwrap();
    assert_eq!(cpu.config.total_token_cap, Some(5));
    let lattice = preparation
        .prepare_lattice_with_config(&req, "served-model", 64, 4096, false)
        .unwrap();
    assert_eq!(lattice.config.total_token_cap, Some(5));
    let defaults = GenerationDefaults::standard(64);
    let (validated, standalone) = preparation
        .prepare_standalone(&req, defaults, "served-model", false)
        .unwrap();
    assert_eq!(validated.total_token_cap, Some(5));
    assert_eq!(standalone.total_token_cap, Some(5));
    assert_eq!(
        preparation
            .standalone_generate_config(&validated)
            .total_token_cap,
        Some(5)
    );
}

#[test]
fn metal_lattice_preflight_counts_the_worker_history() {
    use crate::serving_worker::{ContextWindowPolicy, render_text_prompt_within_window};

    let vocab = ('!'..='~')
        .chain(['Ċ', 'Ġ'])
        .enumerate()
        .map(|(id, c)| (c.to_string(), u32::try_from(id).unwrap()))
        .collect();
    let tokenizer = Arc::new(BpeTokenizer::from_vocab_and_merges(vocab, vec![]).unwrap());
    let prepare = |req: &ChatRequest, window, restore| {
        PreparationHandle::qwen_with_history(Arc::clone(&tokenizer), window, restore)
            .prepare_lattice_with_config(req, "served-model", 64, 4096, true)
    };
    let chat = |reply: &str, thinking, last: serde_json::Value| {
        request(json!({
            "messages": [
                {"role":"user","content":"a"},
                {"role":"assistant","content":reply},
                {"role":"user","content":last}
            ],
            "chat_template_kwargs":{"enable_thinking":thinking},
            "max_tokens":null,
            "max_completion_tokens":5,
        }))
    };
    let admit =
        |req: &ChatRequest, window, restore| prepare(req, window, restore).unwrap().prepared;
    let reject = |req: &ChatRequest, window| {
        assert_eq!(
            prepare(req, window, true).err().map(|e| e.code()),
            Some("context_length_exceeded")
        );
    };
    for (reply, thinking, changes) in [
        ("answer", false, true),
        ("answer", true, false),
        ("<think>\nreason\n</think>\n\nanswer", false, false),
    ] {
        let mut req = chat(reply, thinking, json!("b"));
        let base = prepare(&req, 4096, false).unwrap();
        assert_eq!(base.config.enable_thinking, thinking);
        let cap = base.config.total_token_cap.unwrap();
        let worker = |restore| {
            render_text_prompt_within_window(
                &tokenizer,
                &base.prepared.messages,
                ContextWindowPolicy::PromptAndMaxTokens,
                4096,
                &base.config,
                thinking,
                restore,
            )
            .unwrap()
        };
        let (template, plain) = worker(false);
        let (restored, ids) = worker(true);
        assert_eq!(base.prepared.prompt, template);
        let plain_window = plain.len() + cap;
        let window = ids.len() + cap;
        assert_eq!(admit(&req, plain_window, false).prompt, template);
        if changes {
            assert!(window > plain_window);
            reject(&req, plain_window);
        } else {
            assert_eq!(ids, plain);
        }
        assert_eq!(admit(&req, window, true).prompt, restored);
        reject(&req, window - 1);

        req.max_completion_tokens = None;
        req.max_tokens = Some(cap);
        reject(&req, window);
        assert_eq!(admit(&req, window + 1, true).prompt, restored);
    }

    let url = crate::serve::embeddings::test_support::tiny_png_data_uri(0);
    let req = chat(
        "answer",
        false,
        json!([
            {"type":"text","text":"b"},
            {"type":"image_url","image_url":{"url":url}}
        ]),
    );
    let image = admit(&req, 4096, true);
    assert_eq!(image.messages[2].image.as_ref().unwrap().text_offset, 1);
    assert_eq!(image.prompt, admit(&req, 4096, false).prompt);
}
