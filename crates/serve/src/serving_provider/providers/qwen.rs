//! Qwen serving provider and typed CPU loader facade.

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use self::vision::VisionRuntime;
use crate::serve::route::{RouteRefusal, ServedRoute, select_route, select_standalone_route};
use crate::serve::systemone::{DeciderConfig, SystemOneError, http::DeciderServing};
use crate::serving_embeddings::PooledEmbeddingHandle;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use crate::serving_factory::ServingFactory;
use crate::serving_host::ServingHandle;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use crate::serving_provider::MAPPED_WEIGHTS_UNSUPPORTED;
use crate::serving_provider::{
    CheckpointEvidence, ImplicitPooledEmbeddingPlan, LatticeOpenOptions, LatticeRoutePlan,
    PooledEmbeddingLoadPlan, PooledEmbeddingProvider, RegisteredProvider, ServingEntry,
    ServingProvider,
};
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use crate::serving_provider::{
    StandaloneLoadOptions, StandaloneLoadPlan, StandaloneOptionPresence, StandaloneQwenLoader,
    StandaloneStartupDescription,
};
use lattice_inference::error::InferenceError;
use lattice_inference::model::qwen35::Qwen35Model;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use lattice_inference::model::qwen35_config::Qwen35Config;
use lattice_inference::model_format::{ModelFamily, ModelFormat};
use lattice_inference::tokenizer::bpe::BpeTokenizer;
use lattice_model_qwen35::model::qwen35::CpuWeightStore;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) mod adapters;
pub(crate) mod context;
pub(crate) mod cpu;
pub(crate) mod embedding;
pub(crate) mod framed;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) mod lattice_worker;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod mapped;
mod preparation;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) mod vision;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) mod worker;

pub(crate) use preparation::{
    QwenChatDefaults, build_cfg, lattice_gen_cfg, prepare_chat_request,
    prepare_standalone_chat_request,
};

pub(in crate::serving_provider) struct QwenProvider;

struct QwenLatticeRoutePlan {
    evidence: CheckpointEvidence,
    weights: PlannedWeights,
}

/// Where `open` takes safetensors weights from.
enum PlannedWeights {
    /// `open` reads the checkpoint itself.
    Checkpoint,
    /// Preparing the decider already opened the checkpoint.
    Prepared(cpu::PreparedLoad),
    /// The private copy `--mapped-weights` made.
    #[cfg_attr(not(any(target_os = "linux", target_os = "macos")), allow(dead_code))]
    Mapped {
        load: cpu::PreparedLoad,
        /// The copy's decider configuration and tokenizer, until they are served.
        decider: Option<(DeciderConfig, BpeTokenizer)>,
    },
}

impl LatticeRoutePlan for QwenLatticeRoutePlan {
    fn prepare_decider(
        &mut self,
        directory: &Path,
    ) -> Result<Option<DeciderServing>, SystemOneError> {
        if self.evidence.format != ModelFormat::Safetensors {
            return DeciderServing::load(directory);
        }
        match &mut self.weights {
            PlannedWeights::Checkpoint => {}
            PlannedWeights::Prepared(_) => {
                return Err(SystemOneError::Refused("decider already prepared".into()));
            }
            PlannedWeights::Mapped { decider, .. } => {
                return decider
                    .take()
                    .map(|(config, tokenizer)| DeciderServing::with_tokenizer(config, tokenizer))
                    .transpose();
            }
        }
        DeciderServing::load_with(&self.evidence.directory, |_| {
            let (load, tokenizer) =
                Qwen35Model::prepare_cpu_service(self.evidence.directory.clone())?;
            self.weights = PlannedWeights::Prepared(Box::new(load));
            Ok(tokenizer)
        })
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn map_weights(
        &mut self,
        listing: &Path,
        cache_root: &Path,
        requested: Option<CpuWeightStore>,
    ) -> Result<(), String> {
        if self.evidence.format != ModelFormat::Safetensors {
            return Err(MAPPED_WEIGHTS_UNSUPPORTED.to_owned());
        }
        let mapped = mapped::prepare(&self.evidence.directory, listing, cache_root, requested)?;
        self.weights = PlannedWeights::Mapped {
            load: mapped.load,
            decider: mapped.decider,
        };
        Ok(())
    }

    fn supports_reasoning_budget(&self) -> bool {
        true
    }

    fn selection_marker(&self) -> String {
        let backend = if self.evidence.format == ModelFormat::Q4 {
            "metal"
        } else {
            "cpu"
        };
        let format = match self.evidence.format {
            ModelFormat::Safetensors => "safetensors",
            ModelFormat::Q4 => "q4",
            _ => "unknown",
        };
        format!("[route] selected family=qwen35 backend={backend} format={format}")
    }

    fn implicit_embeddings(&self, model: &str) -> ImplicitPooledEmbeddingPlan {
        if matches!(self.weights, PlannedWeights::Mapped { .. }) {
            // The embedder would load the checkpoint a second time, into memory.
            return ImplicitPooledEmbeddingPlan {
                directory_to_try: None,
                disabled_line: Some(format!(
                    "Embeddings disabled ({model}): --mapped-weights maps the serving model only; name a directory with --embedding-model."
                )),
            };
        }
        ImplicitPooledEmbeddingPlan {
            directory_to_try: Some(self.evidence.directory.clone()),
            disabled_line: None,
        }
    }

    fn open(
        self: Box<Self>,
        options: LatticeOpenOptions,
        cpu_admission: Arc<tokio::sync::Semaphore>,
    ) -> Result<ServingHandle, String> {
        match self.evidence.format {
            ModelFormat::Safetensors => {
                let (prepared, mapped) = match self.weights {
                    PlannedWeights::Checkpoint => (None, false),
                    PlannedWeights::Prepared(load) => (Some(load), false),
                    PlannedWeights::Mapped { load, .. } => (Some(load), true),
                };
                let selection = if mapped {
                    (CpuWeightStore::Bf16, "from --mapped-weights")
                } else {
                    cpu::resolve_cpu_weight_store(
                        &self.evidence.directory,
                        options.cpu_weight_store,
                        None,
                    )?
                };
                let cpu = cpu::load_with_max_context(
                    &self.evidence,
                    options.max_context,
                    selection,
                    prepared,
                )?;
                Ok(ServingHandle::shared_cpu(cpu, cpu_admission))
            }
            ModelFormat::Q4 => {
                #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
                {
                    let _ = cpu_admission;
                    lattice_worker::open(self.evidence.directory, options)
                        .map_err(|error| format!("failed to load Q4 model: {error}"))
                }
                #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
                {
                    let _ = (options, cpu_admission);
                    Err(lattice_inference::model_format::metal_gpu_required_message(
                        &self.evidence.directory,
                    ))
                }
            }
            _ => {
                let _ = (options, cpu_admission);
                Err(lattice_inference::model_format::unloadable_format_message(
                    &self.evidence.directory,
                ))
            }
        }
    }
}

impl ServingProvider for QwenProvider {
    fn name(&self) -> &'static str {
        "qwen"
    }

    fn claims(&self, evidence: &CheckpointEvidence) -> bool {
        matches!(
            evidence.model_type.as_deref(),
            Some("qwen3_5" | "qwen3_5_moe")
        )
    }

    fn admit_lattice(
        &self,
        evidence: &CheckpointEvidence,
    ) -> Result<Box<dyn LatticeRoutePlan>, RouteRefusal> {
        match evidence.format {
            ModelFormat::Safetensors | ModelFormat::Q4 => Ok(Box::new(QwenLatticeRoutePlan {
                evidence: evidence.clone(),
                weights: PlannedWeights::Checkpoint,
            })),
            _ => Err(RouteRefusal::UnrecognizedFormat),
        }
    }

    fn legacy_route(
        &self,
        evidence: &CheckpointEvidence,
        entry: ServingEntry,
    ) -> Result<Option<ServedRoute>, RouteRefusal> {
        match entry {
            ServingEntry::Lattice => select_route(evidence.format, ModelFamily::Qwen35).map(Some),
            ServingEntry::Standalone => {
                match select_standalone_route(evidence.format, ModelFamily::Qwen35) {
                    Ok(route) => Ok(Some(route)),
                    Err(RouteRefusal::UnrecognizedFormat) => Ok(None),
                    Err(refusal) => Err(refusal),
                }
            }
        }
    }

    fn implicit_pooled_embeddings(
        &self,
        evidence: &CheckpointEvidence,
        _model: &str,
    ) -> crate::serving_provider::ImplicitPooledEmbeddingPlan {
        crate::serving_provider::ImplicitPooledEmbeddingPlan {
            directory_to_try: Some(evidence.directory.clone()),
            disabled_line: None,
        }
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    fn validate_standalone_options(
        &self,
        _entry: ServingEntry,
        _route: Option<ServedRoute>,
        _presence: &StandaloneOptionPresence,
    ) -> Result<(), String> {
        Ok(())
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    fn standalone_factory(
        &self,
        evidence: CheckpointEvidence,
        options: StandaloneLoadOptions,
        qwen_loader: StandaloneQwenLoader,
    ) -> Result<ServingFactory, String> {
        qwen_standalone_factory(evidence, options, qwen_loader)
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    fn standalone_startup_description(
        &self,
        format: lattice_inference::model_format::ModelFormat,
        route: Option<ServedRoute>,
    ) -> StandaloneStartupDescription {
        StandaloneStartupDescription {
            route_marker: route.map(|route| route.selection_marker(format)),
            loading_label: match format {
                ModelFormat::Q4 => "q4",
                ModelFormat::Safetensors => "bf16",
                _ => "unknown",
            },
        }
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    fn prepare_standalone_load(
        &self,
        evidence: CheckpointEvidence,
        _route: Option<ServedRoute>,
        options: StandaloneLoadOptions,
    ) -> Result<StandaloneLoadPlan, String> {
        qwen_standalone_plan(evidence, options)
    }
}

impl RegisteredProvider for QwenProvider {
    fn generation(&self) -> Option<&dyn ServingProvider> {
        Some(self)
    }

    fn pooled_embeddings(&self) -> Option<&dyn PooledEmbeddingProvider> {
        Some(self)
    }

    fn text_embeddings(&self) -> Option<&dyn crate::serving_provider::TextEmbeddingProvider> {
        None
    }
}

impl PooledEmbeddingProvider for QwenProvider {
    fn name(&self) -> &'static str {
        ServingProvider::name(self)
    }

    fn claims(&self, evidence: &CheckpointEvidence) -> bool {
        ServingProvider::claims(self, evidence)
    }

    fn plan(&self, directory: PathBuf) -> Box<dyn PooledEmbeddingLoadPlan> {
        Box::new(QwenPooledEmbeddingPlan { directory })
    }
}

struct QwenPooledEmbeddingPlan {
    directory: PathBuf,
}

impl PooledEmbeddingLoadPlan for QwenPooledEmbeddingPlan {
    fn load(self: Box<Self>, identified: bool) -> Result<PooledEmbeddingHandle, InferenceError> {
        let model = if identified {
            embedding::EmbeddingModel::from_directory_identified(&self.directory)
        } else {
            embedding::EmbeddingModel::from_directory(&self.directory)
        }
        .map_err(InferenceError::InvalidInput)?;
        Ok(PooledEmbeddingHandle::new(Arc::new(model)))
    }
}

/// Load a Qwen safetensors CPU model using the existing model loader.
#[doc(hidden)]
pub fn load_cpu(dir: &Path) -> Result<Qwen35Model, InferenceError> {
    Qwen35Model::from_safetensors(dir)
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(in crate::serving_provider) fn qwen_standalone_factory(
    evidence: CheckpointEvidence,
    options: StandaloneLoadOptions,
    qwen_loader: StandaloneQwenLoader,
) -> Result<ServingFactory, String> {
    let config = Qwen35Config::from_model_dir(&evidence.directory)
        .map_err(|error| format!("config.json load failed: {error}"))?;
    qwen_standalone_factory_with_config(evidence, &config, options, qwen_loader)
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn qwen_standalone_factory_with_config(
    evidence: CheckpointEvidence,
    config: &Qwen35Config,
    options: StandaloneLoadOptions,
    qwen_loader: StandaloneQwenLoader,
) -> Result<ServingFactory, String> {
    let mut vision_runtime = VisionRuntime::from_model_config(evidence.directory.clone(), config);
    if options.preload_vision
        && let Err(error) = vision_runtime.preload()
    {
        eprintln!(
            "[lattice_serve] WARNING: --preload-vision failed, falling back to lazy \
             vision loading: {error}"
        );
    }
    let loader = qwen_loader(evidence.directory, options.tokenizer_path, evidence.format);
    Ok(ServingFactory::qwen_metal_with_history(
        loader,
        vision_runtime,
        options.restore_empty_reasoning,
    ))
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(in crate::serving_provider) fn qwen_standalone_plan(
    evidence: CheckpointEvidence,
    options: StandaloneLoadOptions,
) -> Result<StandaloneLoadPlan, String> {
    let vocabulary_model_dir = evidence.directory.clone();
    let vocabulary_tokenizer_path = options.tokenizer_path.clone();
    let config = Qwen35Config::from_model_dir(&evidence.directory)
        .map_err(|error| format!("config.json load failed: {error}"))?;
    let (served_context, context_source) = context::resolve_serve_context(
        context::model_context_from_config(Some(&config)),
        options.max_context,
    );
    let factory = qwen_standalone_factory_with_config(
        evidence,
        &config,
        options,
        worker::standalone_loader(served_context),
    )?;
    let post_ready =
        worker::vocabulary_after_ready(vocabulary_tokenizer_path, vocabulary_model_dir);
    Ok(StandaloneLoadPlan::new(factory, post_ready).with_context_source(context_source))
}
