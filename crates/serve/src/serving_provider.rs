//! Directory-aware provider selection for serving entry points.

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use crate::serve::lora::ResidencyLimits;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use crate::serve::prepare::PreparationHandle;
use crate::serve::route::{RouteRefusal, ServedRoute};
use crate::serve::systemone::{SystemOneError, http::DeciderServing};
use crate::serving_embeddings::{PooledEmbeddingHandle, TextEmbeddingHandle};
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use crate::serving_factory::ServingFactory;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use crate::serving_runtime_contract::WorkerMetadata;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use crate::serving_worker::{AffineWorker, StartupError, WorkerClient, WorkerOwner};
use lattice_embed::{EmbeddingModel, NativeEmbeddingService};
use lattice_inference::error::InferenceError;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use lattice_inference::forward::metal_qwen35::MetalQwen35State;
use lattice_inference::model_format::ModelFormat;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
use lattice_inference::tokenizer::bpe::BpeTokenizer;
use lattice_model_qwen35::model::qwen35::CpuWeightStore;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Semaphore;

pub mod providers;

#[doc(hidden)]
pub use providers::qwen::context::{
    DEFAULT_SERVE_MAX_CONTEXT, FALLBACK_MODEL_MAX_CONTEXT, ServeContextSource,
    model_context_from_config, parse_max_context, resolve_serve_context,
};
#[doc(hidden)]
pub use providers::qwen::cpu::resolve_cpu_weight_store;

/// A binary's serving route policy.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServingEntry {
    /// The `lattice serve` command.
    Lattice,
    /// The standalone `lattice_serve` binary.
    Standalone,
}

/// Checkpoint facts collected at the serving startup inspection stage.
#[doc(hidden)]
#[derive(Clone)]
pub struct CheckpointEvidence {
    directory: PathBuf,
    format: ModelFormat,
    model_type: Option<String>,
}

/// Options used when opening a `lattice serve` route.
#[doc(hidden)]
pub struct LatticeOpenOptions {
    /// Optional directory containing the Q4 tokenizer.
    pub tokenizer_dir: Option<PathBuf>,
    /// Maximum number of queued and in-flight worker requests.
    pub max_pending: usize,
    /// Maximum number of resident adapter identities.
    pub max_resident_adapters: usize,
    /// Maximum resident adapter tensor payload, in bytes.
    pub max_resident_adapter_bytes: usize,
    /// Whether to eagerly load available vision weights before worker startup.
    pub preload_vision: bool,
    /// `--restore-empty-reasoning`: on a Qwen3.5 Metal text request with reasoning off, an
    /// earlier assistant turn without reasoning is rendered with the empty block the generation
    /// prompt held, which departs from the published chat template. Off by default.
    pub restore_empty_reasoning: bool,
    /// Qwen3.5 `--max-context`, capped at the model limit. The CPU default
    /// is [`DEFAULT_SERVE_MAX_CONTEXT`]. Metal defaults to [`Self::context_window`].
    pub max_context: Option<usize>,
    /// An explicit `--cpu-weight-store` override. `None` selects the Qwen3.5 CPU checkpoint default.
    pub cpu_weight_store: Option<CpuWeightStore>,
    /// Default Q4 Metal window when `--max-context` is omitted.
    pub context_window: usize,
}

impl CheckpointEvidence {
    /// The checkpoint format observed during inspection.
    pub fn format(&self) -> ModelFormat {
        self.format
    }
}

fn read_config(directory: &Path) -> Option<serde_json::Value> {
    let text = lattice_weights::bounded_config::read_config_json_bounded(
        &directory.join("config.json"),
        "config.json",
    )
    .ok()?;
    serde_json::from_str(&text).ok()
}

/// Inspect a checkpoint directory without turning probe failures into errors.
#[doc(hidden)]
pub fn inspect_checkpoint(directory: &Path) -> CheckpointEvidence {
    let format = lattice_inference::model_format::detect_format(directory);
    let model_type =
        read_config(directory).and_then(|root| root.get("model_type")?.as_str().map(str::to_owned));

    CheckpointEvidence {
        directory: directory.to_path_buf(),
        format,
        model_type,
    }
}

/// Why serving provider selection could not produce a route.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionError {
    /// More than one registered provider positively claimed the checkpoint.
    Ambiguous {
        /// The inspected checkpoint directory.
        directory: PathBuf,
        /// The provider names, in sorted order.
        claimants: Vec<&'static str>,
    },
    /// The selected provider refused this serving entry.
    Route {
        /// The inspected checkpoint directory.
        directory: PathBuf,
        /// The existing route refusal.
        refusal: RouteRefusal,
    },
}

impl SelectionError {
    /// Render the established route refusal or the sorted claimant list.
    pub fn message(&self) -> String {
        match self {
            Self::Ambiguous {
                directory,
                claimants,
            } => format!(
                "ambiguous serving providers for '{}': {}",
                directory.display(),
                claimants.join(", ")
            ),
            Self::Route { directory, refusal } => refusal.message(directory),
        }
    }
}

/// Why pooled embedding provider selection could not choose one provider.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmbeddingSelectionError {
    /// More than one registered provider claimed the checkpoint.
    Ambiguous {
        /// Provider names in deterministic sorted order.
        providers: Vec<&'static str>,
    },
}

impl std::fmt::Display for EmbeddingSelectionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ambiguous { providers } => {
                write!(
                    formatter,
                    "ambiguous pooled embedding providers: {}",
                    providers.join(", ")
                )
            }
        }
    }
}

impl std::error::Error for EmbeddingSelectionError {}

/// A local Qwen3.5 vision-language directory.
#[doc(hidden)]
pub struct PooledEmbeddingPlan(PathBuf);

impl PooledEmbeddingPlan {
    /// Loads the pooled service without computing a space identity.
    pub fn load(self) -> Result<PooledEmbeddingHandle, InferenceError> {
        self.open(false)
    }

    /// Loads the pooled service and reads the weights once more for full identity evidence.
    pub fn load_identified(self) -> Result<PooledEmbeddingHandle, InferenceError> {
        self.open(true)
    }

    fn open(self, identified: bool) -> Result<PooledEmbeddingHandle, InferenceError> {
        use providers::qwen::embedding::EmbeddingModel;
        let model = if identified {
            EmbeddingModel::from_directory_identified(&self.0)
        } else {
            EmbeddingModel::from_directory(&self.0)
        }
        .map_err(InferenceError::InvalidInput)?;
        Ok(PooledEmbeddingHandle::new(Arc::new(model)))
    }
}

#[derive(Debug, PartialEq, Eq)]
enum TextFamily {
    Bert,
    Native(EmbeddingModel),
    UnsupportedQwen3,
}

fn text_family(directory: &Path) -> Option<TextFamily> {
    let config = read_config(directory)?;
    let model = match config.get("model_type")?.as_str()? {
        "bert" | "xlm-roberta" => return Some(TextFamily::Bert),
        "embedding_gemma2" => EmbeddingModel::EmbeddingGemma2,
        // The generation and embedding configs both declare Qwen3ForCausalLM.
        // Match the embedding vocabulary as well as the size, even in a renamed directory.
        "qwen3" => match (
            config["hidden_size"].as_u64(),
            config["num_hidden_layers"].as_u64(),
            config["vocab_size"].as_u64(),
        ) {
            (Some(1024), Some(28), Some(151_669)) => EmbeddingModel::Qwen3Embedding0_6B,
            (Some(2560), Some(36), Some(151_665)) => EmbeddingModel::Qwen3Embedding4B,
            _ => return Some(TextFamily::UnsupportedQwen3),
        },
        _ => return None,
    };
    Some(TextFamily::Native(model))
}

/// A local text checkpoint and its optional pooling override.
#[doc(hidden)]
pub struct TextEmbeddingPlan {
    directory: PathBuf,
    family: TextFamily,
    pooling_override: Option<String>,
}

impl TextEmbeddingPlan {
    /// Loads without reading the weights for space identity.
    pub fn load(self) -> Result<TextEmbeddingHandle, String> {
        self.open(false)
    }

    /// Binds the text space at load, reading the same open weights once more
    /// for Full evidence when a configuration file is present.
    pub fn load_identified(self) -> Result<TextEmbeddingHandle, String> {
        self.open(true)
    }

    fn open(self, identified: bool) -> Result<TextEmbeddingHandle, String> {
        let pooling = self.pooling_override.as_deref();
        let model = match self.family {
            TextFamily::Bert => return providers::bert::load(&self.directory, pooling, identified),
            TextFamily::Native(model) => model,
            TextFamily::UnsupportedQwen3 => return Err(
                "Qwen3 generation and unknown configurations are unsupported. Use Qwen3-Embedding-0.6B or Qwen3-Embedding-4B".into(),
            ),
        };
        let (name, required, loader) = if model == EmbeddingModel::EmbeddingGemma2 {
            ("EmbeddingGemma 2", "mean", "embeddinggemma2-safetensors")
        } else {
            (
                "Qwen3-Embedding",
                "last_token",
                "qwen3-embedding-safetensors",
            )
        };
        if let Some(pooling) = pooling
            && pooling != required
        {
            return Err(format!(
                "invalid --embedding-pooling '{pooling}'; {name} takes '{required}' only"
            ));
        }
        let path = self.directory.display();
        eprintln!("Loading {name} from {path} ...");
        let loaded = NativeEmbeddingService::load_directory(model, &self.directory, identified)
            .map_err(|error| format!("embedding model load failed ({path}): {error}"))?;
        let dimensions = loaded.dimensions();
        if let Some(backend) = loaded.gemma_backend() {
            eprintln!("{name} ready (backend={backend}, dimensions={dimensions})");
        } else {
            eprintln!("{name} ready (dimensions={dimensions})");
        }
        Ok(TextEmbeddingHandle::new(loaded, loader))
    }
}

/// An implicit pooled embedding action selected alongside generation.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImplicitPooledEmbeddingPlan {
    /// Checkpoint directory to try after generation loading succeeds.
    pub directory_to_try: Option<PathBuf>,
    /// Startup line to emit when pooled embeddings are disabled.
    pub disabled_line: Option<String>,
}

const MAPPED_WEIGHTS_UNSUPPORTED: &str = "unsupported_feature: --mapped-weights needs a dense Qwen3.5 safetensors checkpoint, on Linux or macOS";

/// `~/.lattice`, made if missing: `--mapped-weights` keeps its private copies under it.
///
/// # Errors
/// Returns an error when `HOME` is not set or the directory cannot be made.
#[doc(hidden)]
pub fn mapped_weights_root() -> Result<PathBuf, String> {
    let home = std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .ok_or(
            "--mapped-weights keeps its private copy in the home directory, and HOME is not set",
        )?;
    let root = Path::new(&home).join(".lattice");
    std::fs::create_dir_all(&root)
        .and_then(|()| root.canonicalize())
        .map_err(|error| format!("--mapped-weights: {}: {error}", root.display()))
}

pub(crate) trait LatticeRoutePlan {
    fn prepare_decider(
        &mut self,
        directory: &Path,
    ) -> Result<Option<DeciderServing>, SystemOneError> {
        DeciderServing::load(directory)
    }
    /// Copy and check the files `listing` pins, and read the weights in place from that copy.
    fn map_weights(
        &mut self,
        listing: &Path,
        cache_root: &Path,
        requested: Option<CpuWeightStore>,
    ) -> Result<(), String> {
        let _ = (listing, cache_root, requested);
        Err(MAPPED_WEIGHTS_UNSUPPORTED.to_owned())
    }
    fn supports_reasoning_budget(&self) -> bool {
        false
    }
    fn selection_marker(&self) -> String;
    fn implicit_embeddings(&self, model: &str) -> ImplicitPooledEmbeddingPlan;
    fn open(
        self: Box<Self>,
        options: LatticeOpenOptions,
        cpu_admission: Arc<Semaphore>,
    ) -> Result<crate::serving_host::ServingHandle, String>;
}

/// Plans a pooled embedding load from a checkpoint directory.
#[doc(hidden)]
pub fn plan_pooled_embeddings(
    directory: &Path,
) -> Result<PooledEmbeddingPlan, EmbeddingSelectionError> {
    Ok(PooledEmbeddingPlan(directory.to_owned()))
}

/// The text-only entry points retain the BERT loader for older directories without a type.
#[doc(hidden)]
pub fn plan_text_embeddings(
    directory: &Path,
    pooling_override: Option<String>,
) -> Result<TextEmbeddingPlan, EmbeddingSelectionError> {
    Ok(TextEmbeddingPlan {
        directory: directory.to_owned(),
        family: text_family(directory).unwrap_or(TextFamily::Bert),
        pooling_override,
    })
}

/// In the mixed route an unclaimed directory still goes to the Qwen3.5 pooled loader.
#[doc(hidden)]
pub fn plan_claimed_text_embeddings(
    directory: &Path,
) -> Result<Option<TextEmbeddingPlan>, EmbeddingSelectionError> {
    Ok(text_family(directory).map(|family| TextEmbeddingPlan {
        directory: directory.to_owned(),
        family,
        pooling_override: None,
    }))
}

/// Presence of standalone flags that a provider may reject.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[doc(hidden)]
pub struct StandaloneOptionPresence {
    /// Whether `--preload-vision` appeared as a separate argument.
    pub preload_vision: bool,
    /// Whether `--tokenizer-dir` appeared as a separate argument.
    pub tokenizer_dir: bool,
    /// Whether `--max-resident-adapters` appeared as a separate argument.
    pub resident_count: bool,
    /// Whether `--max-resident-adapter-bytes` appeared as a separate argument.
    pub resident_bytes: bool,
    /// Whether `--restore-empty-reasoning` appeared as a separate argument.
    pub restore_empty_reasoning: bool,
    /// Whether the parsed reasoning budget is positive.
    pub positive_reasoning_budget: bool,
}

/// Options used to prepare a standalone load plan.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[doc(hidden)]
pub struct StandaloneLoadOptions {
    /// Tokenizer file used by the existing Qwen worker loader.
    pub tokenizer_path: PathBuf,
    /// Whether Qwen vision weights should be loaded before worker startup.
    pub preload_vision: bool,
    /// `--restore-empty-reasoning`: on a Qwen3.5 Metal text request with reasoning off, an
    /// earlier assistant turn without reasoning is rendered with the empty block the generation
    /// prompt held, which departs from the published chat template. Off by default.
    pub restore_empty_reasoning: bool,
    /// `--max-context`: caps the served context window. `None` serves
    /// the smaller of the model window and the default serving cap.
    pub max_context: Option<usize>,
}

/// Compatibility loader builder for existing standalone factory callers.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[doc(hidden)]
pub type StandaloneQwenLoader = Box<
    dyn FnOnce(
            PathBuf,
            PathBuf,
            ModelFormat,
        ) -> Box<
            dyn FnOnce() -> Result<(MetalQwen35State, BpeTokenizer, WorkerMetadata), String>
                + Send
                + 'static,
        > + Send
        + 'static,
>;

/// Startup text selected with the serving provider.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[doc(hidden)]
pub struct StandaloneStartupDescription {
    /// Route evidence printed before the loading line.
    pub route_marker: Option<String>,
    /// Format label used by the loading line.
    pub loading_label: &'static str,
}

/// A provider's staged standalone worker load and post-ready continuation.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[doc(hidden)]
pub struct StandaloneLoadPlan {
    factory: ServingFactory,
    post_ready: StandalonePostReady,
    context_source: Option<ServeContextSource>,
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
impl StandaloneLoadPlan {
    pub(crate) fn new(factory: ServingFactory, post_ready: StandalonePostReady) -> Self {
        Self {
            factory,
            post_ready,
            context_source: None,
        }
    }

    pub(crate) fn with_context_source(mut self, source: ServeContextSource) -> Self {
        self.context_source = Some(source);
        self
    }

    /// Open the worker and load the selected provider's model on its thread.
    pub fn open(
        self,
        max_pending: usize,
        residency_limits: ResidencyLimits,
    ) -> Result<StartedStandalone, String> {
        let (owner, jobs, metadata, preparation) = AffineWorker::spawn_with_vision(
            self.factory,
            max_pending,
            residency_limits,
        )
        .map_err(|error| match error {
            StartupError::Load(message) => message,
            StartupError::ThreadExited => "worker thread exited during model load".to_owned(),
            other => other.to_string(),
        })?;
        Ok(StartedStandalone {
            owner,
            jobs,
            metadata,
            preparation,
            post_ready: self.post_ready,
            context_source: self.context_source,
        })
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
type GrammarVocabularyLoad =
    Box<dyn FnOnce() -> Result<std::sync::Arc<Vec<Vec<u8>>>, String> + Send + 'static>;

/// One-shot work that follows the worker's ready line.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[doc(hidden)]
pub struct StandalonePostReady {
    finish: GrammarVocabularyLoad,
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
impl StandalonePostReady {
    pub(crate) fn new(
        finish: impl FnOnce() -> Result<std::sync::Arc<Vec<Vec<u8>>>, String> + Send + 'static,
    ) -> Self {
        Self {
            finish: Box::new(finish),
        }
    }

    /// Complete provider work and return the grammar vocabulary.
    pub fn finish(self) -> Result<std::sync::Arc<Vec<Vec<u8>>>, String> {
        (self.finish)()
    }
}

/// The standalone worker handles and post-ready continuation.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[doc(hidden)]
pub struct StartedStandalone {
    /// Owner retained for the server lifetime.
    pub owner: WorkerOwner,
    /// Client stored in the standalone application state.
    pub jobs: WorkerClient,
    /// Metadata from the loaded model.
    pub metadata: WorkerMetadata,
    /// Preparation data returned by the worker factory.
    pub preparation: PreparationHandle,
    /// Provider-owned work performed after the ready line.
    pub post_ready: StandalonePostReady,
    /// Where the served context window came from, when the provider chose
    /// it. `None` means the model's own window.
    pub context_source: Option<ServeContextSource>,
}

/// The provider selected for one checkpoint and its admitted serving entry.
#[doc(hidden)]
pub struct SelectedProvider<'a> {
    #[cfg_attr(not(all(target_os = "macos", feature = "metal-gpu")), allow(dead_code))]
    provider: &'a dyn ServingProvider,
    evidence: CheckpointEvidence,
    entry: ServingEntry,
    lattice_reasoning_budget: Option<usize>,
    lattice_plan: Option<Box<dyn LatticeRoutePlan>>,
}

impl SelectedProvider<'_> {
    /// Validate a decider checkpoint before opening weights for this route.
    #[doc(hidden)]
    pub fn prepare_decider(mut self) -> Result<(Self, Option<DeciderServing>), SystemOneError> {
        let dir = &self.evidence.directory;
        let decider = match &mut self.lattice_plan {
            Some(plan) => plan.prepare_decider(dir)?,
            None => DeciderServing::load(dir)?,
        };
        Ok((self, decider))
    }

    /// Serve from a private copy, under `cache_root`, of the files `listing` pins. The large
    /// matrices are read in place from the copy, which lasts until the opened model is dropped.
    ///
    /// # Errors
    /// Returns an error when this route cannot map its weights, when `requested` asks for another
    /// store, and when the listing, the checkpoint or its copy fails a check.
    #[doc(hidden)]
    pub fn with_mapped_weights(
        mut self,
        listing: &Path,
        cache_root: &Path,
        requested: Option<CpuWeightStore>,
    ) -> Result<Self, String> {
        self.lattice_plan
            .as_mut()
            .ok_or(MAPPED_WEIGHTS_UNSUPPORTED)?
            .map_weights(listing, cache_root, requested)?;
        Ok(self)
    }

    /// Set a default for requests that use thinking, before opening the selected model.
    ///
    /// # Errors
    /// Returns an error when this route cannot enforce a positive budget.
    #[doc(hidden)]
    pub fn with_lattice_reasoning_budget(mut self, tokens: usize) -> Result<Self, String> {
        if tokens > 0
            && !self
                .lattice_plan
                .as_ref()
                .is_some_and(|plan| plan.supports_reasoning_budget())
        {
            return Err(
                "unsupported_feature: --reasoning-budget is not supported for this model".into(),
            );
        }
        self.lattice_reasoning_budget = (tokens > 0).then_some(tokens);
        Ok(self)
    }

    /// The route exposed by the selected provider's historical interface.
    pub fn legacy_route(&self) -> Option<ServedRoute> {
        self.provider
            .legacy_route(&self.evidence, self.entry)
            .ok()
            .flatten()
    }

    /// Describes the selected provider's implicit pooled embedding action.
    pub fn implicit_pooled_embeddings(&self, model: &str) -> ImplicitPooledEmbeddingPlan {
        self.provider
            .implicit_pooled_embeddings(&self.evidence, model)
    }

    /// Describes the selected provider's implicit pooled embedding action.
    #[doc(hidden)]
    pub fn implicit_embeddings(&self, model: &str) -> ImplicitPooledEmbeddingPlan {
        self.lattice_plan
            .as_ref()
            .map(|plan| plan.implicit_embeddings(model))
            .unwrap_or_else(|| {
                self.provider
                    .implicit_pooled_embeddings(&self.evidence, model)
            })
    }

    /// Returns the startup marker for an admitted `lattice serve` route.
    #[doc(hidden)]
    pub fn lattice_selection_marker(&self) -> Option<String> {
        self.lattice_plan
            .as_ref()
            .map(|plan| plan.selection_marker())
    }

    /// Open the selected route for the `lattice serve` command.
    #[doc(hidden)]
    pub fn open_lattice(
        self,
        options: LatticeOpenOptions,
        cpu_admission: Arc<Semaphore>,
    ) -> Result<crate::serving_host::ServingHandle, String> {
        if self.entry != ServingEntry::Lattice {
            return Err("lattice loading requested for a non-lattice entry".to_owned());
        }
        let Some(plan) = self.lattice_plan else {
            return Err(lattice_inference::model_format::unloadable_format_message(
                &self.evidence.directory,
            ));
        };
        let mut host = plan.open(options, cpu_admission)?;
        host.default_reasoning_budget = self.lattice_reasoning_budget;
        Ok(host)
    }

    /// Validate standalone flag presence through the selected provider.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub fn validate_standalone_options(
        &self,
        entry: ServingEntry,
        presence: &StandaloneOptionPresence,
    ) -> Result<(), String> {
        self.provider
            .validate_standalone_options(entry, self.legacy_route(), presence)
    }

    /// Describe the route before model loading starts.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub fn standalone_startup_description(&self) -> StandaloneStartupDescription {
        self.provider
            .standalone_startup_description(self.evidence.format, self.legacy_route())
    }

    /// Prepare the selected provider's staged standalone load plan.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub fn prepare_standalone_load(
        self,
        options: StandaloneLoadOptions,
    ) -> Result<StandaloneLoadPlan, String> {
        if self.entry != ServingEntry::Standalone {
            return Err("standalone load plan requested for a non-standalone entry".to_owned());
        }
        let route = self.legacy_route();
        self.provider
            .prepare_standalone_load(self.evidence, route, options)
    }

    /// Build the standalone worker factory through the selected provider.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub fn into_standalone_factory(
        self,
        entry: ServingEntry,
        evidence: CheckpointEvidence,
        options: StandaloneLoadOptions,
        qwen_loader: StandaloneQwenLoader,
    ) -> Result<ServingFactory, String> {
        if entry != ServingEntry::Standalone {
            return Err("standalone factory requested for a non-standalone entry".to_owned());
        }
        self.provider
            .standalone_factory(evidence, options, qwen_loader)
    }
}

pub(crate) trait ServingProvider: Sync {
    fn name(&self) -> &'static str;
    fn claims(&self, evidence: &CheckpointEvidence) -> bool;
    fn admit_lattice(
        &self,
        evidence: &CheckpointEvidence,
    ) -> Result<Box<dyn LatticeRoutePlan>, RouteRefusal>;
    fn legacy_route(
        &self,
        evidence: &CheckpointEvidence,
        entry: ServingEntry,
    ) -> Result<Option<ServedRoute>, RouteRefusal> {
        let _ = (evidence, entry);
        Ok(None)
    }

    fn implicit_pooled_embeddings(
        &self,
        evidence: &CheckpointEvidence,
        model: &str,
    ) -> ImplicitPooledEmbeddingPlan {
        let _ = model;
        ImplicitPooledEmbeddingPlan {
            directory_to_try: Some(evidence.directory.clone()),
            disabled_line: None,
        }
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    fn validate_standalone_options(
        &self,
        entry: ServingEntry,
        route: Option<ServedRoute>,
        presence: &StandaloneOptionPresence,
    ) -> Result<(), String>;

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    fn standalone_startup_description(
        &self,
        format: ModelFormat,
        route: Option<ServedRoute>,
    ) -> StandaloneStartupDescription;

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    fn prepare_standalone_load(
        &self,
        evidence: CheckpointEvidence,
        route: Option<ServedRoute>,
        options: StandaloneLoadOptions,
    ) -> Result<StandaloneLoadPlan, String>;

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    fn standalone_factory(
        &self,
        evidence: CheckpointEvidence,
        options: StandaloneLoadOptions,
        qwen_loader: StandaloneQwenLoader,
    ) -> Result<ServingFactory, String>;
}

pub(crate) struct ProviderRegistry<'a> {
    providers: &'a [&'a dyn ServingProvider],
    legacy_generation: &'a dyn ServingProvider,
}

/// Select a provider and admit one serving entry.
#[doc(hidden)]
pub fn select(
    evidence: CheckpointEvidence,
    entry: ServingEntry,
) -> Result<SelectedProvider<'static>, SelectionError> {
    let registry = ProviderRegistry {
        providers: &providers::PROVIDERS,
        legacy_generation: &providers::QWEN_PROVIDER,
    };
    select_with_registry(evidence, entry, &registry)
}

pub(crate) fn select_with_registry<'a>(
    evidence: CheckpointEvidence,
    entry: ServingEntry,
    registry: &ProviderRegistry<'a>,
) -> Result<SelectedProvider<'a>, SelectionError> {
    let claims: Vec<_> = registry
        .providers
        .iter()
        .copied()
        .filter(|provider| provider.claims(&evidence))
        .collect();
    let provider = match claims.as_slice() {
        [] => registry.legacy_generation,
        [one] => *one,
        _ => {
            let mut claimants: Vec<_> = claims.into_iter().map(ServingProvider::name).collect();
            claimants.sort_unstable();
            return Err(SelectionError::Ambiguous {
                directory: evidence.directory.clone(),
                claimants,
            });
        }
    };
    let lattice_plan = match entry {
        ServingEntry::Lattice => {
            let plan =
                provider
                    .admit_lattice(&evidence)
                    .map_err(|refusal| SelectionError::Route {
                        directory: evidence.directory.clone(),
                        refusal,
                    })?;
            Some(plan)
        }
        ServingEntry::Standalone => {
            provider
                .legacy_route(&evidence, entry)
                .map_err(|refusal| SelectionError::Route {
                    directory: evidence.directory.clone(),
                    refusal,
                })?;
            None
        }
    };

    Ok(SelectedProvider {
        provider,
        evidence,
        entry,
        lattice_plan,
        lattice_reasoning_budget: None,
    })
}

#[cfg(test)]
mod tests;
