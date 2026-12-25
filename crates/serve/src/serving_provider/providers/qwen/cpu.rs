use crate::serving_cpu_host::{CpuRuntimeSource, SharedCpuHandle};
use crate::serving_preparation::PreparationHandle;
use crate::serving_provider::CheckpointEvidence;
use crate::serving_runtime::{QwenCpuRuntime, ServingRuntime};
use lattice_inference::model::qwen35::Qwen35Model;
use lattice_inference::model::qwen35_config::Qwen35Config;
use lattice_inference::tokenizer::bpe::BpeTokenizer;
use lattice_model_qwen35::forward::batch_prefill::CpuOptionScorer;
use lattice_model_qwen35::model::qwen35::{CpuWeightStore, Qwen35LoadOptions};
use lattice_weights::__internal::Snapshot;
use std::path::Path;
use std::sync::Arc;

pub(super) type PreparedLoad = Box<
    dyn FnOnce(Qwen35LoadOptions) -> Result<Qwen35Model, lattice_inference::error::InferenceError>
        + Send
        + Sync,
>;

/// Read the tokenizer from a verified private copy, and prepare a load that reads the large
/// matrices from that copy in place.
pub(super) fn prepare_mapped(
    snapshot: Snapshot,
) -> Result<(PreparedLoad, BpeTokenizer), lattice_inference::error::InferenceError> {
    let (load, tokenizer) = Qwen35Model::prepare_mapped_cpu_service(snapshot)?;
    Ok((Box::new(load), tokenizer))
}

pub(super) struct QwenCpuSource {
    scorer: CpuOptionScorer,
}

impl QwenCpuSource {
    fn new(model: Arc<Qwen35Model>) -> Self {
        Self {
            scorer: CpuOptionScorer::new(model),
        }
    }

    pub(super) fn tokenizer(&self) -> &BpeTokenizer {
        self.scorer.model().tokenizer()
    }

    pub(super) fn max_context(&self) -> usize {
        self.scorer.model().max_context()
    }
}

impl CpuRuntimeSource for QwenCpuSource {
    fn create_runtime(&self) -> Box<dyn ServingRuntime + '_> {
        Box::new(QwenCpuRuntime::new(&self.scorer))
    }
}

/// Select the Qwen3.5 safetensors store and its startup label before loading or
/// counting matrices. Doctor already has the config. Serve needs an early
/// config read only for a decider without an explicit override.
///
/// # Errors
/// Returns the model configuration error if that early read fails.
#[doc(hidden)]
pub fn resolve_cpu_weight_store(
    directory: &Path,
    requested: Option<CpuWeightStore>,
    config: Option<&Qwen35Config>,
) -> Result<(CpuWeightStore, &'static str), String> {
    if let Some(store) = requested {
        return Ok((store, "from --cpu-weight-store"));
    }
    if directory.join("decider_config.json").is_file() {
        let is_moe = match config {
            Some(cfg) => cfg.is_moe(),
            None => Qwen35Config::from_model_dir(directory)
                .map_err(|error| format!("failed to load model: {error}"))?
                .is_moe(),
        };
        if !is_moe {
            return Ok((CpuWeightStore::Bf16, "default for a decider checkpoint"));
        }
    }
    Ok((CpuWeightStore::F32, "default"))
}

/// Load for a server, bounding the served window as `--max-context` and
/// [`super::context::DEFAULT_SERVE_MAX_CONTEXT`] do for the Metal worker. The
/// RoPE table is built at the served window, never at the checkpoint's full one.
/// Report the store source alongside the actual tensor counts.
pub(super) fn load_with_max_context(
    evidence: &CheckpointEvidence,
    requested: Option<usize>,
    (store, origin): (CpuWeightStore, &str),
    prepared: Option<PreparedLoad>,
) -> Result<SharedCpuHandle, String> {
    let options = Qwen35LoadOptions::default()
        .with_max_positions(requested.unwrap_or(super::context::DEFAULT_SERVE_MAX_CONTEXT))
        .with_cpu_weight_store(store);
    let mut model = match prepared {
        Some(load) => load(options),
        None => Qwen35Model::from_safetensors_for_cpu_service(&evidence.directory, options),
    }
    .map_err(|error| format!("failed to load model: {error}"))?;
    eprintln!("[lattice serve] {} ({origin})", model.weight_load_report());
    let (window, source) = bound_served_window(&mut model, requested);
    eprintln!(
        "[lattice serve] CPU context window {window} ({})",
        source.describe()
    );
    Ok(from_model(model))
}

/// Resolve the served window against the checkpoint's declared window and lower
/// the model to it. A model already loaded at that window is left unchanged.
pub(crate) fn bound_served_window(
    model: &mut Qwen35Model,
    requested: Option<usize>,
) -> (usize, super::context::ServeContextSource) {
    let (window, source) =
        super::context::resolve_serve_context(model.config().max_position_embeddings, requested);
    model.limit_context(window);
    (model.max_context(), source)
}

pub(crate) fn from_model(mut model: Qwen35Model) -> SharedCpuHandle {
    model.ensure_tokenizer_max_seq_len(model.max_context());
    let model = Arc::new(model);
    let preparation = preparation(Arc::clone(&model));
    let source: Arc<dyn CpuRuntimeSource> = Arc::new(QwenCpuSource::new(model));
    SharedCpuHandle::new(source, preparation)
}

pub(crate) fn preparation(model: Arc<Qwen35Model>) -> PreparationHandle {
    PreparationHandle::qwen_cpu(QwenCpuSource::new(model))
}

#[cfg(test)]
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<QwenCpuSource>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::contract::ChatRequest;
    use crate::serving_provider::providers::framed_prompt::template_text;

    #[test]
    fn independent_scores_reuse_one_slot_across_request_runtimes() {
        let source = QwenCpuSource::new(Arc::new(
            lattice_inference::model::qwen35::test_support::tiny_zero_model_with_context(64),
        ));
        assert_eq!(source.scorer.retained_tokens(), None);
        for n in [17, 5, 19] {
            let row = crate::serving_worker::ScoreRow {
                ids: vec![2; n],
                labels: vec![3, 4],
            };
            let expected = source
                .scorer
                .model()
                .score_option_letters_batched(&row.ids, &row.labels)
                .unwrap();
            let mut runtime = source.create_runtime();
            let rows = std::slice::from_ref(&row);
            runtime
                .begin_option_rows(rows, &mut || false)
                .unwrap()
                .unwrap();
            let answer = runtime
                .score_option_rows(rows, &mut || false)
                .unwrap()
                .unwrap();
            assert_eq!(answer, vec![expected.logits]);
            drop(runtime);
            assert_eq!(source.scorer.retained_tokens(), Some(n.max(17)));
        }
    }

    #[test]
    fn cpu_preparation_preserves_supported_logprobs() {
        let model =
            lattice_inference::model::qwen35::test_support::tiny_zero_model_with_context(4096);
        let host = from_model(model);
        for (logprobs, top_logprobs, expected) in [
            (None, None, None),
            (Some(false), None, None),
            (Some(true), None, Some(0)),
            (Some(true), Some(0), Some(0)),
            (Some(true), Some(2), Some(2)),
            (Some(true), Some(20), Some(20)),
        ] {
            let req: ChatRequest = serde_json::from_value(serde_json::json!({
                "model": "served-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 5,
                "logprobs": logprobs,
                "top_logprobs": top_logprobs,
            }))
            .expect("chat request");
            let prepared = host
                .prepare(&req, "served-model", 64, 4096)
                .expect("CPU preparation must support logprobs");
            assert_eq!(prepared.prepared.logprobs, expected);
            assert_eq!(prepared.config.logprobs, expected);
        }
    }

    #[test]
    fn cpu_source_holds_shared_model_and_preparation_resources() {
        let model =
            lattice_inference::model::qwen35::test_support::tiny_zero_model_with_context(4096);
        assert_eq!(model.max_context(), 4096);
        let host = from_model(model);
        assert!(host.preparation().tokenizer().is_some());
        let _clone = host.clone();
        let base: ChatRequest = serde_json::from_value(serde_json::json!({
            "model": "served-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 5,
        }))
        .expect("default request");
        let default = crate::serve::prepare::prepare_chat_request_with_config(
            &base,
            "served-model",
            64,
            4096,
            false,
            str::len,
            || 4096,
        )
        .expect("default preparation");
        let cpu_default = host
            .prepare(&base, "served-model", 64, 4096)
            .expect("CPU provider default thinking request");
        assert_eq!(cpu_default.prepared.prompt, default.prepared.prompt);
        assert_eq!(
            template_text(&cpu_default.prepared.prompt),
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert!(!cpu_default.config.enable_thinking);
        for enabled in [true, false] {
            let req: ChatRequest = serde_json::from_value(serde_json::json!({
                "model": "served-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 5,
                "chat_template_kwargs": {"enable_thinking": enabled},
            }))
            .expect("explicit request");
            let prepared = crate::serve::prepare::prepare_chat_request_with_config(
                &req,
                "served-model",
                64,
                4096,
                false,
                str::len,
                || 4096,
            )
            .expect("explicit preparation");
            let cpu_prepared = host
                .prepare(&req, "served-model", 64, 4096)
                .expect("CPU provider explicit thinking switch");
            assert_eq!(cpu_prepared.prepared.prompt, prepared.prepared.prompt);
            let expected_prompt = if enabled {
                "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n"
            } else {
                "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            };
            assert_eq!(
                template_text(&cpu_prepared.prepared.prompt),
                expected_prompt
            );
            assert_eq!(cpu_prepared.config.enable_thinking, enabled);
            assert_eq!(
                crate::serve::GenerateConfigSnapshot::from(&cpu_prepared.config),
                crate::serve::GenerateConfigSnapshot::from(&prepared.config),
            );
        }

        let budgeted: ChatRequest = serde_json::from_value(serde_json::json!({
            "model": "served-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 5,
            "reasoning_budget": 16,
        }))
        .expect("budgeted request");
        let budgeted = host
            .prepare(&budgeted, "served-model", 64, 4096)
            .expect("CPU provider request budget enables thinking");
        assert_eq!(
            template_text(&budgeted.prepared.prompt),
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        assert!(budgeted.config.enable_thinking);
        assert_eq!(budgeted.config.reasoning_budget, Some(16));
    }

    #[test]
    fn the_served_window_bounds_what_cpu_preparation_admits() {
        use super::super::context::{DEFAULT_SERVE_MAX_CONTEXT, ServeContextSource};
        let tiny = lattice_inference::model::qwen35::test_support::tiny_zero_model_with_context;

        let mut model = tiny(4096);
        assert_eq!(
            bound_served_window(&mut model, Some(1_000_000)),
            (4096, ServeContextSource::Model)
        );
        let mut model = tiny(4096);
        assert_eq!(
            bound_served_window(&mut model, Some(300)),
            (300, ServeContextSource::Flag)
        );
        assert_eq!(model.max_context(), 300);

        let request = |max_tokens: usize| -> ChatRequest {
            serde_json::from_value(serde_json::json!({
                "model": "served-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": max_tokens,
            }))
            .expect("chat request")
        };
        let over_default = DEFAULT_SERVE_MAX_CONTEXT;
        let unbounded = from_model(tiny(40_000));
        assert!(
            unbounded
                .prepare(&request(over_default), "served-model", 64, 40_000)
                .is_ok(),
            "a 40000-position model admits the request before the bound"
        );

        let mut model = tiny(40_000);
        model.limit_context(DEFAULT_SERVE_MAX_CONTEXT);
        assert_eq!(
            bound_served_window(&mut model, None),
            (DEFAULT_SERVE_MAX_CONTEXT, ServeContextSource::DefaultCap),
            "a model loaded at the served window still names the default cap"
        );

        let mut model = tiny(40_000);
        assert_eq!(
            bound_served_window(&mut model, None),
            (DEFAULT_SERVE_MAX_CONTEXT, ServeContextSource::DefaultCap)
        );
        let bounded = from_model(model);
        assert!(
            bounded
                .prepare(&request(over_default), "served-model", 64, 40_000)
                .is_err(),
            "the default window refuses a prompt plus {over_default} new tokens"
        );
    }

    #[test]
    fn cpu_preparation_refuses_reserved_characters_only_on_the_chat_path() {
        use crate::serve::ApiError;
        use crate::serve::contract::GenerationDefaults;

        let model =
            lattice_inference::model::qwen35::test_support::tiny_zero_model_with_context(4096);
        let host = from_model(model);
        for content in ["a\u{FDD0}b", "a\u{FDD1}b"] {
            let req: ChatRequest = serde_json::from_value(serde_json::json!({
                "model": "served-model",
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 5,
            }))
            .expect("chat request");
            match host.prepare(&req, "served-model", 64, 4096) {
                Err(ApiError::BadRequest { code, .. }) => assert_eq!(code, "invalid_messages"),
                Err(other) => panic!("unexpected refusal: {other:?}"),
                Ok(_) => panic!("the chat path must refuse a reserved character"),
            }
            let preparation = host.preparation();
            assert!(preparation.refuse_standalone_unsupported(&req).is_ok());
            assert!(
                preparation
                    .prepare_standalone(
                        &req,
                        GenerationDefaults::standard(64),
                        "served-model",
                        false
                    )
                    .is_ok()
            );
        }
    }
}
