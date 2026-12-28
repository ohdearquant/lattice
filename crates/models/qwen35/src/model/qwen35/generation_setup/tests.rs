use super::*;
use lattice_grammar::{GrammarEngine, GrammarSpec};
use std::collections::HashMap;
use std::sync::Arc;

fn tokenizer(entries: &[(&str, u32)]) -> BpeTokenizer {
    let vocab = entries
        .iter()
        .map(|(token, id)| ((*token).to_string(), *id))
        .collect::<HashMap<_, _>>();
    BpeTokenizer::from_vocab_and_merges(vocab, Vec::new()).expect("test tokenizer constructs")
}

fn prepare(
    tokenizer: &BpeTokenizer,
    prompt: &str,
    gen_cfg: &GenerateConfig,
    vocab_size: usize,
    max_context: usize,
) -> Result<GenerationPreparation, InferenceError> {
    prepare_generation(
        tokenizer,
        prompt,
        gen_cfg,
        vocab_size,
        max_context,
        GenerationEntryContract::StandaloneCpu,
    )
}

fn prepare_with_contract(
    tokenizer: &BpeTokenizer,
    prompt: &str,
    gen_cfg: &GenerateConfig,
    vocab_size: usize,
    max_context: usize,
    contract: GenerationEntryContract,
) -> Result<GenerationPreparation, InferenceError> {
    prepare_generation(
        tokenizer,
        prompt,
        gen_cfg,
        vocab_size,
        max_context,
        contract,
    )
}

#[test]
fn seed_normalization_preserves_nonzero_and_repairs_zero() {
    assert_eq!(
        normalize_seed(Some(7), || panic!("fallback must not run")),
        7
    );
    assert_eq!(
        normalize_seed(Some(0), || panic!("fallback must not run")),
        1
    );
    assert_eq!(normalize_seed(None, || 0), 1);
    assert_eq!(normalize_seed(None, || 9), 9);
}

#[test]
fn preparation_applies_seed_normalization_to_the_returned_plan() {
    let tokenizer = tokenizer(&[("a", 0)]);
    let gen_cfg = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 1;
        config.seed = Some(0);
        config
    };
    let result = prepare(&tokenizer, "a", &gen_cfg, 1, 2).expect("preparation succeeds");
    let GenerationPreparation::Ready(plan) = result else {
        panic!("nonzero budget must return a ready plan");
    };

    assert_eq!(plan.rng_state, 1);
}

#[test]
fn ready_plan_owns_prompt_seed_and_capacity_and_preserves_mtp_contract() {
    let tokenizer = tokenizer(&[("a", 0), ("b", 1)]);
    let gen_cfg = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 3;
        config.seed = Some(17);
        config.enable_mtp = Some(true);
        config
    };
    let result = prepare(&tokenizer, "ab", &gen_cfg, 2, 5).expect("preparation succeeds");
    let GenerationPreparation::Ready(plan) = result else {
        panic!("nonzero budget must return a ready plan");
    };

    assert_eq!(plan.rng_state, 17);
    assert_eq!(plan.prompt_ids, vec![0, 1]);
    assert_eq!(plan.prompt_len, 2);
    assert_eq!(plan.required_capacity, 6);
}

#[test]
fn empty_prompt_precedes_zero_budget_and_capability_checks() {
    let tokenizer = tokenizer(&[("a", 0)]);
    let gen_cfg = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 0;
        config.stop_strings = vec!["stop".to_string()];
        config
    };
    let err = prepare(&tokenizer, "", &gen_cfg, 1, 0)
        .expect_err("empty prompt must reject before every later branch");

    assert!(matches!(
        err,
        InferenceError::Inference(ref message) if message == "empty prompt"
    ));
}

#[test]
fn prompt_id_admission_precedes_zero_budget() {
    let tokenizer = tokenizer(&[("z", 2)]);
    let gen_cfg = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 0;
        config
    };
    let err = prepare(&tokenizer, "z", &gen_cfg, 2, usize::MAX)
        .expect_err("out-of-vocabulary prompt must reject before zero-budget completion");

    assert!(matches!(err, InferenceError::InvalidInput(_)));
}

#[test]
fn zero_budget_precedes_capabilities_and_context() {
    let tokenizer = tokenizer(&[("a", 0)]);
    let gen_cfg = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 0;
        config.stop_strings = vec!["stop".to_string()];
        config
    };
    let result = prepare(&tokenizer, "a", &gen_cfg, 1, 0)
        .expect("zero budget must complete before unsupported features and context");
    let GenerationPreparation::Complete(output) = result else {
        panic!("zero budget must return an early completion");
    };

    assert!(output.text.is_empty());
    assert!(output.token_ids.is_empty());
    assert_eq!(output.prompt_tokens, 1);
    assert_eq!(output.generated_tokens, 0);
    assert!(!output.stopped);
    assert_eq!(output.stop_reason, Some(StopReason::Length));
    assert!(output.token_logprobs.is_empty());
}

#[test]
fn standalone_cpu_contract_rejects_every_unwired_feature() {
    let tokenizer = tokenizer(&[("a", 0)]);
    let grammar = GrammarEngine::new(
        &GrammarSpec::Gbnf("root ::= \"a\"\n".to_string()),
        vec![b"a".to_vec()],
    )
    .expect("test grammar compiles");
    let configs = [
        {
            let mut config = GenerateConfig::default();
            config.grammar = Some(Arc::new(grammar));
            config
        },
        {
            let mut config = GenerateConfig::default();
            config.logprobs = Some(0);
            config
        },
        {
            let mut config = GenerateConfig::default();
            config.stop_strings = vec!["stop".to_string()];
            config
        },
        {
            let mut config = GenerateConfig::default();
            config.reasoning_budget = Some(1);
            config
        },
    ];

    for gen_cfg in &configs {
        let err = prepare(&tokenizer, "a", gen_cfg, 1, 0)
            .expect_err("standalone CPU contract must reject unwired features");
        assert!(matches!(err, InferenceError::InvalidInput(_)));
    }
}

#[test]
fn metal_direct_contract_preserves_its_capability_set_and_guard_order() {
    let tokenizer = tokenizer(&[("a", 0)]);
    let grammar = GrammarEngine::new(
        &GrammarSpec::Gbnf("root ::= \"a\"\n".to_string()),
        vec![b"a".to_vec()],
    )
    .expect("test grammar compiles");
    let supported = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 1;
        config.grammar = Some(Arc::new(grammar));
        config.stop_strings = vec!["stop".to_string()];
        config.enable_mtp = Some(true);
        config
    };
    let result = prepare_with_contract(
        &tokenizer,
        "a",
        &supported,
        1,
        2,
        GenerationEntryContract::MetalDirect,
    )
    .expect("Metal direct supports grammar, stop strings, and MTP routing");
    assert!(matches!(result, GenerationPreparation::Ready(_)));

    let rejected = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 1;
        config.reasoning_budget = Some(1);
        config.logprobs = Some(0);
        config
    };
    let err = prepare_with_contract(
        &tokenizer,
        "a",
        &rejected,
        1,
        usize::MAX,
        GenerationEntryContract::MetalDirect,
    )
    .expect_err("Metal direct must reject reasoning before logprobs");
    assert!(matches!(
        err,
        InferenceError::InvalidInput(ref message)
            if message.starts_with("reasoning_budget is not yet supported")
    ));
}

#[test]
fn metal_streaming_contract_accepts_its_wired_features() {
    let tokenizer = tokenizer(&[("a", 0)]);
    let grammar = GrammarEngine::new(
        &GrammarSpec::Gbnf("root ::= \"a\"\n".to_string()),
        vec![b"a".to_vec()],
    )
    .expect("test grammar compiles");
    let gen_cfg = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 1;
        config.grammar = Some(Arc::new(grammar));
        config.logprobs = Some(0);
        config.stop_strings = vec!["stop".to_string()];
        config.reasoning_budget = Some(1);
        config.enable_mtp = Some(true);
        config
    };
    let result = prepare_with_contract(
        &tokenizer,
        "a",
        &gen_cfg,
        1,
        4,
        GenerationEntryContract::MetalStreaming,
    )
    .expect("Metal streaming supports the wired feature set and leaves MTP inert");
    let GenerationPreparation::Ready(plan) = result else {
        panic!("nonzero budget must return a ready plan");
    };

    assert_eq!(plan.required_capacity, 5);
}

#[test]
fn metal_contracts_preserve_no_prompt_id_admission() {
    let tokenizer = tokenizer(&[("z", 2)]);
    let gen_cfg = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 1;
        config
    };

    for contract in [
        GenerationEntryContract::MetalDirect,
        GenerationEntryContract::MetalStreaming,
        GenerationEntryContract::MetalPrefixCacheStreaming,
    ] {
        let result = prepare_with_contract(&tokenizer, "z", &gen_cfg, 2, 2, contract)
            .expect("Metal preparation must preserve its existing admission ordering");
        assert!(matches!(result, GenerationPreparation::Ready(_)));
    }
}

#[test]
fn metal_prefix_cache_streaming_contract_accepts_unset_capabilities() {
    let tokenizer = tokenizer(&[("a", 0)]);
    let gen_cfg = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 1;
        config
    };
    let result = prepare_with_contract(
        &tokenizer,
        "a",
        &gen_cfg,
        1,
        2,
        GenerationEntryContract::MetalPrefixCacheStreaming,
    )
    .expect("prefix-cache streaming must accept a request with no capabilities set");
    assert!(matches!(result, GenerationPreparation::Ready(_)));
}

/// #1354: `logprobs`/`enable_mtp` must be rejected before tokenization
/// discovers the prompt is empty, so a request violating both a
/// capability guard and the empty-prompt guard still returns the
/// capability error -- exactly the order the public wrapper ran these
/// checks in before this contract variant existed.
///
/// Mutation sensitivity: moving `validate_before_tokenization`'s call
/// site in `prepare_generation` to after tokenization (or folding these
/// checks into `validate_capabilities` instead) flips both assertions
/// below to `Err(Inference("empty prompt"))`.
#[test]
fn metal_prefix_cache_streaming_contract_rejects_capabilities_before_empty_prompt() {
    let tokenizer = tokenizer(&[("a", 0)]);

    let logprobs_and_empty = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 1;
        config.logprobs = Some(0);
        config
    };
    let err = prepare_with_contract(
        &tokenizer,
        "",
        &logprobs_and_empty,
        1,
        2,
        GenerationEntryContract::MetalPrefixCacheStreaming,
    )
    .expect_err("logprobs set on an empty prompt must still reject");
    assert!(
        matches!(
            err,
            InferenceError::InvalidInput(ref message) if message.contains("logprobs")
        ),
        "expected the logprobs error ahead of the empty-prompt error; got {err:?}"
    );

    let mtp_and_empty = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 1;
        config.enable_mtp = Some(true);
        config
    };
    let err = prepare_with_contract(
        &tokenizer,
        "",
        &mtp_and_empty,
        1,
        2,
        GenerationEntryContract::MetalPrefixCacheStreaming,
    )
    .expect_err("enable_mtp set on an empty prompt must still reject");
    assert!(
        matches!(
            err,
            InferenceError::InvalidInput(ref message) if message.contains("enable_mtp")
        ),
        "expected the MTP error ahead of the empty-prompt error; got {err:?}"
    );
}

/// #1354: when both capability guards are violated at once, `logprobs`
/// must win because `validate_before_tokenization` checks it first --
/// same order the public wrapper's two explicit preflight calls ran in.
#[test]
fn metal_prefix_cache_streaming_contract_rejects_logprobs_before_mtp() {
    let tokenizer = tokenizer(&[("a", 0)]);
    let gen_cfg = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 1;
        config.logprobs = Some(0);
        config.enable_mtp = Some(true);
        config
    };
    let err = prepare_with_contract(
        &tokenizer,
        "a",
        &gen_cfg,
        1,
        2,
        GenerationEntryContract::MetalPrefixCacheStreaming,
    )
    .expect_err("logprobs and enable_mtp set together must still reject");
    assert!(
        matches!(
            err,
            InferenceError::InvalidInput(ref message) if message.contains("logprobs")
        ),
        "expected the logprobs error (checked before MTP); got {err:?}"
    );
}

/// #1354: `logprobs`/`enable_mtp` must be rejected before the
/// zero-budget short-circuit too, not only before the empty-prompt
/// guard -- `validate_before_tokenization` runs unconditionally ahead
/// of every later step in `prepare_generation`, zero-budget included.
/// A `max_new_tokens: 0` request with `logprobs` set must therefore
/// still surface the logprobs error, not an early `Complete` with an
/// empty output.
#[test]
fn metal_prefix_cache_streaming_contract_rejects_capabilities_before_zero_budget() {
    let tokenizer = tokenizer(&[("a", 0)]);

    let logprobs_and_zero_budget = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 0;
        config.logprobs = Some(0);
        config
    };
    let err = prepare_with_contract(
        &tokenizer,
        "a",
        &logprobs_and_zero_budget,
        1,
        2,
        GenerationEntryContract::MetalPrefixCacheStreaming,
    )
    .expect_err("logprobs set on a zero-budget request must still reject");
    assert!(
        matches!(
            err,
            InferenceError::InvalidInput(ref message) if message.contains("logprobs")
        ),
        "expected the logprobs error ahead of the zero-budget completion; got {err:?}"
    );

    let mtp_and_zero_budget = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 0;
        config.enable_mtp = Some(true);
        config
    };
    let err = prepare_with_contract(
        &tokenizer,
        "a",
        &mtp_and_zero_budget,
        1,
        2,
        GenerationEntryContract::MetalPrefixCacheStreaming,
    )
    .expect_err("enable_mtp set on a zero-budget request must still reject");
    assert!(
        matches!(
            err,
            InferenceError::InvalidInput(ref message) if message.contains("enable_mtp")
        ),
        "expected the MTP error ahead of the zero-budget completion; got {err:?}"
    );
}

#[test]
fn prefix_zero_total_finishes_before_restoring_a_slot() {
    let tokenizer = tokenizer(&[("a", 0)]);
    let prepare = |cfg: &GenerateConfig| {
        prepare_with_contract(
            &tokenizer,
            "a",
            cfg,
            1,
            2,
            GenerationEntryContract::MetalPrefixCacheStreaming,
        )
    };
    let mut cfg = GenerateConfig::default();
    cfg.enable_mtp = Some(false);
    cfg.max_new_tokens = 8;
    cfg.total_token_cap = Some(0);
    let GenerationPreparation::Complete(out) = prepare(&cfg).unwrap() else {
        panic!("PREFIX_ZERO_TOTAL");
    };
    assert_eq!(out.prompt_tokens, 1);
    assert_eq!(out.generated_tokens, 0);
    assert_eq!(out.stop_reason, Some(StopReason::Length));

    cfg.enable_mtp = Some(true);
    assert!(
        matches!(prepare(&cfg), Err(InferenceError::InvalidInput(message)) if message.contains("enable_mtp"))
    );
    cfg.enable_mtp = Some(false);
    cfg.total_token_cap = Some(1);
    assert!(
        matches!(prepare(&cfg), Ok(GenerationPreparation::Ready(_))),
        "PREFIX_POSITIVE_TOTAL"
    );
}

#[test]
fn metal_streaming_context_uses_reasoning_aware_decode_cap() {
    let tokenizer = tokenizer(&[("a", 0)]);
    let gen_cfg = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 1;
        config.reasoning_budget = Some(1);
        config
    };
    let err = prepare_with_contract(
        &tokenizer,
        "a",
        &gen_cfg,
        1,
        3,
        GenerationEntryContract::MetalStreaming,
    )
    .expect_err("prompt plus reasoning-aware decode cap must fit the context");

    assert!(matches!(
        err,
        InferenceError::Inference(ref message)
            if message
                == "prompt (1 tokens) plus effective decode cap (3 tokens; \
                    max_new_tokens=1, reasoning_budget=1) exceeds model context window (3)"
    ));
}

#[test]
fn context_preflight_preserves_the_standalone_cpu_error() {
    let tokenizer = tokenizer(&[("a", 0)]);
    let gen_cfg = {
        let mut config = GenerateConfig::default();
        config.max_new_tokens = 2;
        config
    };
    let err = prepare(&tokenizer, "a", &gen_cfg, 1, 2)
        .expect_err("prompt plus decode budget must fit the context");

    assert!(matches!(
        err,
        InferenceError::Inference(ref message)
            if message
                == "prompt (1 tokens) plus max_new_tokens (2) exceeds model context window (2)"
    ));
}
