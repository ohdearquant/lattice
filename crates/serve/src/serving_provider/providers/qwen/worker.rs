use super::vision::VisionRuntime;
use crate::serve::lora::{AdapterIndex, ResidencyLimits};
use crate::serve::metal_worker::serving_tokenizer;
use crate::serve::prepare::PreparationHandle;
#[cfg(feature = "systemone-evidence")]
use crate::serve::systemone::evidence::{Inputs, LoadStage};
use crate::serving_provider::{StandalonePostReady, StandaloneQwenLoader};
use crate::serving_runtime::{QwenMetalRuntime, RuntimeFactory, ServingRuntime};
use crate::serving_runtime_contract::WorkerMetadata;
use lattice_inference::forward::metal_qwen35::MetalQwen35State;
use lattice_inference::model::qwen35::Qwen35Model;
use lattice_inference::model::qwen35_config::Qwen35Config;
use lattice_inference::model_format::{self, ModelFormat};
use lattice_inference::tokenizer::bpe::BpeTokenizer;
use std::sync::{Arc, RwLock};

struct LoadedModel {
    metal: MetalQwen35State,
    tokenizer: BpeTokenizer,
    format: String,
    model_max_context: usize,
}

impl LoadedModel {
    fn into_parts(self) -> (MetalQwen35State, BpeTokenizer, WorkerMetadata) {
        let metadata = WorkerMetadata {
            format: self.format,
            model_max_context: self.model_max_context,
            context_window_policy:
                crate::serving_runtime_contract::ContextWindowPolicy::PromptAndDecodeWithDelimiter,
        };
        (self.metal, self.tokenizer, metadata)
    }
}

pub(crate) fn stage_safetensors(
    model_dir: &std::path::Path,
    requested_context: usize,
    #[cfg(feature = "systemone-evidence")] inputs: Option<&mut Inputs<'_>>,
) -> Result<Qwen35Model, String> {
    // Let checkpoint errors precede Metal's own rejection of a zero window.
    let context = requested_context.max(1);
    let load = || Qwen35Model::from_safetensors_with_max_context(model_dir, context);
    #[cfg(feature = "systemone-evidence")]
    let result = match inputs {
        Some(i) => stage_with_inputs(model_dir, context, i),
        None => load(),
    };
    #[cfg(not(feature = "systemone-evidence"))]
    let result = load();
    result.map_err(|error| format!("safetensors load failed: {error}"))
}

fn load_model(
    model_dir: &std::path::Path,
    tokenizer_path: &std::path::Path,
    format: ModelFormat,
    requested_context: usize,
    #[cfg(feature = "systemone-evidence")] mut inputs: Option<&mut Inputs<'_>>,
) -> LoadResult {
    #[cfg(feature = "systemone-evidence")]
    let tokenizer = BpeTokenizer::from_tokenizer_json_recording(tokenizer_path, &mut |bytes| {
        if let Some(inputs) = &mut inputs {
            inputs.tokenizer(bytes);
        }
    });
    #[cfg(not(feature = "systemone-evidence"))]
    let tokenizer = BpeTokenizer::from_tokenizer_json(tokenizer_path);
    let tokenizer = tokenizer.map_err(|error| {
        format!(
            "tokenizer load failed ({}): {error}",
            tokenizer_path.display()
        )
    })?;

    let loaded = match format {
        ModelFormat::Q4 => {
            let config = Qwen35Config::from_model_dir(model_dir)
                .map_err(|error| format!("config.json load failed: {error}"))?;
            let metal = MetalQwen35State::from_q4_dir(
                model_dir,
                tokenizer_path,
                &config,
                requested_context,
            )
            .map_err(|error| format!("Q4 model load failed: {error}"))?;
            let model_max_context = metal.max_context();
            LoadedModel {
                metal,
                tokenizer,
                format: "q4".to_string(),
                model_max_context,
            }
        }
        ModelFormat::Safetensors => {
            let model = stage_safetensors(
                model_dir,
                requested_context,
                #[cfg(feature = "systemone-evidence")]
                inputs.as_deref_mut(),
            )?;
            #[cfg(feature = "systemone-evidence")]
            if stop_before_upload(inputs.as_deref_mut(), &model)? {
                return Ok(None);
            }
            #[cfg(not(feature = "systemone-evidence"))]
            let metal = MetalQwen35State::from_staged_model(model, requested_context);
            #[cfg(feature = "systemone-evidence")]
            let (metal, retained) = match inputs.as_deref() {
                Some(i) if i.stop.is_none() || !i.consume => (
                    MetalQwen35State::new(model.weights(), model.config(), requested_context),
                    Some(model),
                ),
                _ => (
                    MetalQwen35State::from_staged_model(model, requested_context),
                    None,
                ),
            };
            let metal = metal.map_err(|error| format!("Metal init failed: {error}"))?;
            let model_max_context = metal.max_context();
            #[cfg(feature = "systemone-evidence")]
            if let Some(inputs) = inputs
                && let Some(stop) = &mut inputs.stop
            {
                if inputs.consume == retained.is_some() {
                    return Err("probe CPU retention mismatch".into());
                }
                let done = stop(LoadStage::Metal {
                    context: model_max_context,
                });
                std::hint::black_box((&retained, &metal));
                if done {
                    return Ok(None);
                }
            }
            LoadedModel {
                metal,
                tokenizer,
                format: "bf16".to_string(),
                model_max_context,
            }
        }
        ModelFormat::Unknown => return Err(model_format::unrecognized_format_message(model_dir)),
        _ => return Err(model_format::unloadable_format_message(model_dir)),
    };
    #[cfg(feature = "systemone-evidence")]
    let loaded = Some(loaded);
    Ok(loaded)
}

#[cfg(feature = "systemone-evidence")]
type LoadResult = Result<Option<LoadedModel>, String>;
#[cfg(not(feature = "systemone-evidence"))]
type LoadResult = Result<LoadedModel, String>;

pub(crate) fn standalone_loader(requested_context: usize) -> StandaloneQwenLoader {
    Box::new(move |model_dir, tokenizer_path, format| {
        Box::new(move || {
            let model = load_model(
                &model_dir,
                &tokenizer_path,
                format,
                requested_context,
                #[cfg(feature = "systemone-evidence")]
                None,
            )?;
            #[cfg(feature = "systemone-evidence")]
            let model = model.ok_or("unexpected stop during standalone load")?;
            Ok(model.into_parts())
        })
    })
}

pub(crate) fn vocabulary_after_ready(
    tokenizer_path: std::path::PathBuf,
    model_dir: std::path::PathBuf,
) -> StandalonePostReady {
    StandalonePostReady::new(move || {
        let tokenizer = BpeTokenizer::from_tokenizer_json(&tokenizer_path).map_err(|error| {
            format!(
                "tokenizer load failed ({}): {error}",
                tokenizer_path.display()
            )
        })?;
        let vocab_size = Qwen35Config::from_model_dir(&model_dir)
            .map(|config| config.vocab_size)
            .map_err(|error| format!("config.json load failed: {error}"))?;
        Ok(Arc::new(tokenizer.vocab_bytes(vocab_size).map_err(
            |error| format!("tokenizer vocab_bytes failed: {error}"),
        )?))
    })
}

/// The worker tokenizer and request preparation, both sized from the one
/// served window in `metadata`. The worker's prompt admission reads the same
/// `metadata`.
fn serving_parts(
    tokenizer: BpeTokenizer,
    metadata: &WorkerMetadata,
    restore_empty_reasoning: bool,
) -> (Arc<BpeTokenizer>, PreparationHandle) {
    let tokenizer = Arc::new(serving_tokenizer(tokenizer, metadata.model_max_context));
    let preparation = PreparationHandle::qwen_with_history(
        Arc::clone(&tokenizer),
        metadata.model_max_context,
        restore_empty_reasoning,
    );
    (tokenizer, preparation)
}

pub(crate) type QwenLoader =
    Box<dyn FnOnce() -> Result<(MetalQwen35State, BpeTokenizer, WorkerMetadata), String> + Send>;

pub(crate) fn factory(
    loader: QwenLoader,
    vision: VisionRuntime,
    restore_empty_reasoning: bool,
) -> Box<dyn RuntimeFactory> {
    Box::new(QwenFactory {
        loader,
        vision,
        restore_empty_reasoning,
    })
}

struct QwenFactory {
    loader: QwenLoader,
    vision: VisionRuntime,
    restore_empty_reasoning: bool,
}

impl RuntimeFactory for QwenFactory {
    fn build(
        self: Box<Self>,
        index: Arc<RwLock<AdapterIndex>>,
        limits: ResidencyLimits,
    ) -> Result<(Box<dyn ServingRuntime>, WorkerMetadata, PreparationHandle), String> {
        let Self {
            loader,
            vision,
            restore_empty_reasoning,
        } = *self;
        let (runtime, metadata, preparation) =
            build_runtime(loader()?, vision, restore_empty_reasoning, index, limits);
        Ok((Box::new(runtime), metadata, preparation))
    }
}

fn build_runtime(
    (state, tokenizer, metadata): (MetalQwen35State, BpeTokenizer, WorkerMetadata),
    vision: VisionRuntime,
    restore_empty_reasoning: bool,
    index: Arc<RwLock<AdapterIndex>>,
    limits: ResidencyLimits,
) -> (QwenMetalRuntime, WorkerMetadata, PreparationHandle) {
    let (tokenizer, preparation) = serving_parts(tokenizer, &metadata, restore_empty_reasoning);
    let runtime = QwenMetalRuntime::new(
        state,
        tokenizer,
        vision,
        metadata.clone(),
        index,
        limits,
        restore_empty_reasoning,
    );
    (runtime, metadata, preparation)
}

#[cfg(feature = "systemone-evidence")]
fn stage_with_inputs(
    dir: &std::path::Path,
    context: usize,
    inputs: &mut Inputs<'_>,
) -> Result<Qwen35Model, lattice_inference::InferenceError> {
    if inputs.stop.is_none() {
        Qwen35Model::from_safetensors_recording(dir, context, |b| inputs.config(b))
    } else {
        use crate::serve::systemone::evidence::Staging;
        match inputs.staging {
            Staging::F32 => Qwen35Model::from_safetensors_with_max_context(dir, context),
            Staging::Bf16 => Qwen35Model::from_safetensors_staged_bf16(dir, context),
            Staging::WideTable => Qwen35Model::from_safetensors_staged_wide_table(dir, context),
        }
    }
}

#[cfg(feature = "systemone-evidence")]
fn stop_before_upload(
    inputs: Option<&mut Inputs<'_>>,
    model: &Qwen35Model,
) -> Result<bool, String> {
    use lattice_model_qwen35::model::qwen35::CpuWeightStore as Store;
    let Some(inputs) = inputs else {
        return Ok(false);
    };
    let Some(stop) = &mut inputs.stop else {
        record_upload(inputs, model)?;
        return Ok(false);
    };
    let report = model.weight_load_report();
    let wide = report.held_as(Store::F32);
    let compact = report.held_as(Store::Bf16);
    if wide != report.count("BF16", Store::F32) || compact != report.count("BF16", Store::Bf16) {
        return Err("probe requires BF16 source tensors".into());
    }
    Ok(stop(LoadStage::Cpu {
        wide,
        compact,
        context: model.max_context(),
    }))
}

#[cfg(feature = "systemone-evidence")]
type DeciderRuntime = (QwenMetalRuntime, BpeTokenizer, usize);

#[cfg(feature = "systemone-evidence")]
pub(crate) fn decider_runtime(
    dir: &std::path::Path,
    context: usize,
    index: Arc<RwLock<AdapterIndex>>,
    inputs: Option<&mut Inputs<'_>>,
) -> Result<Option<DeciderRuntime>, String> {
    if !matches!(model_format::detect_format(dir), ModelFormat::Safetensors) {
        return Err("the recorded decider requires Safetensors".into());
    }
    let Some(loaded) = load_model(
        dir,
        &dir.join("tokenizer.json"),
        ModelFormat::Safetensors,
        context,
        inputs,
    )?
    else {
        return Ok(None);
    };
    let tokenizer = loaded.tokenizer.clone().with_max_seq_len(usize::MAX);
    let (runtime, meta, _) = build_runtime(
        loaded.into_parts(),
        VisionRuntime::unsupported(),
        false,
        index,
        ResidencyLimits::default(),
    );
    Ok(Some((runtime, tokenizer, meta.model_max_context)))
}

#[cfg(feature = "systemone-evidence")]
pub(crate) fn record_upload(inputs: &mut Inputs<'_>, model: &Qwen35Model) -> Result<(), String> {
    use lattice_model_qwen35::model::qwen35::CpuWeightStore;
    inputs.upload(|observe| {
        model.visit_staged_f32(observe)?;
        Some(model.weight_load_report().held_as(CpuWeightStore::F32))
    })
}

#[cfg(test)]
mod tests {
    use super::super::context::{
        DEFAULT_SERVE_MAX_CONTEXT, ServeContextSource, parse_max_context, resolve_serve_context,
    };
    use super::*;
    use crate::serve::contract::{ChatRequest, GenerationDefaults};
    use crate::serving_runtime_contract::ContextWindowPolicy;
    use crate::serving_worker::check_prompt_fits_window;
    use std::collections::HashMap;

    fn checkpoint() -> (tempfile::TempDir, std::path::PathBuf) {
        let root = tempfile::tempdir().expect("temporary fixture root");
        let dir = root.path().join("model");
        lattice_inference::qwen35_checkpoint_fixture::write_checkpoint(&dir).expect("checkpoint");
        (root, dir)
    }

    #[test]
    fn safetensors_staging_bounds_the_table_but_keeps_the_declared_window() {
        let (_root, dir) = checkpoint();
        let model = stage_safetensors(
            &dir,
            17,
            #[cfg(feature = "systemone-evidence")]
            None,
        )
        .expect("staged model");
        assert_eq!(model.config().max_position_embeddings, 1024);
        assert_eq!(model.max_context(), 17);
    }

    #[test]
    fn safetensors_zero_window_reports_checkpoint_errors_before_metal_rejects_it() {
        let _gpu = lattice_inference::measurement::gpu_test_lock();
        let (root, dir) = checkpoint();
        let tokenizer = dir.join("tokenizer.json");
        let failure = |path| match load_model(
            path,
            &tokenizer,
            ModelFormat::Safetensors,
            0,
            #[cfg(feature = "systemone-evidence")]
            None,
        ) {
            Err(error) => error,
            Ok(_) => panic!("a zero window must fail"),
        };
        assert_eq!(
            failure(root.path()),
            format!(
                "safetensors load failed: Model not found: missing model.safetensors or \
                 model.safetensors.index.json in {}",
                root.path().display()
            )
        );
        assert_eq!(
            failure(&dir),
            "Metal init failed: new_session: max_cache_len must be > 0"
        );
    }

    #[test]
    fn served_window_sizes_the_clamp_the_tokenizer_and_the_refusal_alike() {
        let (window, source) = resolve_serve_context(262_144, None);
        assert_eq!(
            (window, source),
            (DEFAULT_SERVE_MAX_CONTEXT, ServeContextSource::DefaultCap)
        );
        let metadata = WorkerMetadata {
            format: "q4".to_string(),
            model_max_context: window,
            context_window_policy: ContextWindowPolicy::PromptAndDecodeWithDelimiter,
        };
        let tokenizer = BpeTokenizer::from_vocab_and_merges(
            HashMap::from([("a".to_string(), 0), ("b".to_string(), 1)]),
            Vec::new(),
        )
        .expect("tiny tokenizer must construct");
        let (tokenizer, preparation) = serving_parts(tokenizer, &metadata, true);
        assert_eq!(preparation.provider().messages_history(), Some(true));

        // The tokenizer cap only ever rises to the window, so prompts are
        // counted whole before admission.
        assert!(tokenizer.max_seq_len() >= window);

        let req: ChatRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "ab"}],
            "max_tokens": 1_000_000
        }))
        .expect("request must parse");
        let (_, config) = preparation
            .prepare_standalone(&req, GenerationDefaults::standard(256), "m", false)
            .expect("request must prepare");
        assert_eq!(config.max_new_tokens, window - 1);

        // The clamped request fits exactly with an empty prompt and is
        // refused one prompt token later, at the same window.
        let policy = metadata.context_window_policy;
        assert!(check_prompt_fits_window(policy, metadata.model_max_context, 0, &config).is_ok());
        assert!(check_prompt_fits_window(policy, metadata.model_max_context, 1, &config).is_err());
    }

    #[test]
    fn max_context_parse_refuses_zero_and_garbage() {
        assert_eq!(parse_max_context(None), Ok(None));
        assert_eq!(parse_max_context(Some("8192")), Ok(Some(8192)));
        for raw in ["0", "-1", "8k", ""] {
            assert!(parse_max_context(Some(raw)).is_err(), "{raw:?} accepted");
        }
    }
}
