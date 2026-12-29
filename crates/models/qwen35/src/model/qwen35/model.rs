//! Qwen3.5 model type, safetensors loader, accessors, LoRA setter, train-backward weight accessors, and layer weight statistics.
use super::loading::{
    WeightLoadReport, WeightReader, indexed_matrices_are_bf16, load_mapped_weights,
    validate_required_tensor_names,
};
#[cfg(feature = "train-backward")]
use super::weights::AttentionWeights;
use super::weights::{AttentionView, FeedForwardWeights, ModelWeights};
use lattice_arch::qwen35_config::{Qwen35Config, ValidatedQwen35Config};
use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_compute::rope::RopeTable;
use lattice_inference_core::InferenceError;
use lattice_tokenizer::bpe::BpeTokenizer;
use lattice_weights::{SafetensorsFile, ShardedSafetensors, TensorSource};
#[cfg(feature = "serving-support")]
use lattice_weights::{bounded_read::read_bytes_bounded, consumed::ConsumedBytes};
use std::borrow::Cow;
use std::path::Path;

/// The CPU model's RoPE table, covering every position the checkpoint declares
/// (`max_position_embeddings`). Its length is [`Qwen35Model::max_context`]. Config
/// validation (`MAX_ROPE_TABLE_BYTES` in `lattice_arch::qwen35_config`) already
/// rejects a config whose cos/sin tables would exceed 1 GiB, so the size an untrusted
/// `config.json` can request is bounded before this runs.
///
/// Qwen3.5 uses `theta^(-2i/rope_dim)` (not head_dim) — empirically verified by
/// PPL regression when using head_dim. The partial-RoPE frequency spectrum is
/// compressed into the first `rope_dim` dimensions rather than sliced from a
/// head_dim-wide spectrum.
pub(crate) fn cpu_rope_table(config: &Qwen35Config) -> RopeTable {
    cpu_rope_table_up_to(config, config.max_position_embeddings)
}

/// [`cpu_rope_table`] for the first `max_positions` positions, never more than the
/// config declares. Entries are identical to the full table's for every position kept.
fn cpu_rope_table_up_to(config: &Qwen35Config, max_positions: usize) -> RopeTable {
    RopeTable::new(
        config.rope_dim(),
        max_positions.min(config.max_position_embeddings),
        config.rope_theta,
    )
}

/// **Unstable**: options for [`Qwen35Model::from_safetensors_with_options`].
///
/// The default is what [`Qwen35Model::from_safetensors`] loads: the checkpoint's whole
/// declared window and every matrix held as f32.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Qwen35LoadOptions {
    /// Bound on [`Qwen35Model::max_context`]; `None` keeps the checkpoint's declared window.
    pub max_positions: Option<usize>,
    /// How the projection, feed-forward, embedding and head matrices are held.
    pub cpu_weight_store: CpuWeightStore,
}

impl Qwen35LoadOptions {
    /// **Unstable**: bound [`Qwen35Model::max_context`] to at most `max_positions`.
    pub fn with_max_positions(mut self, max_positions: usize) -> Self {
        self.max_positions = Some(max_positions);
        self
    }

    /// **Unstable**: hold the large matrices in `store`.
    pub fn with_cpu_weight_store(mut self, store: CpuWeightStore) -> Self {
        self.cpu_weight_store = store;
        self
    }
}

/// **Unstable**: Qwen3.5-2B text generation model; Metal GPU path under development.
pub struct Qwen35Model {
    pub(crate) config: Qwen35Config,
    pub(crate) weights: ModelWeights,
    pub(crate) tokenizer: BpeTokenizer,
    pub(crate) rope: RopeTable,
    /// Optional LoRA adapter hook. Default: NoopLoraHook (no adapter).
    pub(crate) lora: Box<dyn lattice_compute::lora_hook::LoraHook>,
    /// How the load held each tensor; the default for a model not loaded from a checkpoint.
    pub(crate) load_report: WeightLoadReport,
}

#[cfg(feature = "serving-support")]
type CpuServiceOpen<F> = Result<(F, BpeTokenizer), InferenceError>;

type Q8Upload = fn(&Qwen35Config) -> bool;

enum MetalSource {
    Uniform(Q8Upload),
    Indexed(Q8Upload),
}

enum WeightSource {
    Single(Box<dyn TensorSource>),
    Indexed(Box<ShardedSafetensors>),
}

impl WeightSource {
    fn as_mut(&mut self) -> &mut dyn TensorSource {
        match self {
            Self::Single(source) => source.as_mut(),
            Self::Indexed(source) => source.as_mut(),
        }
    }
}

type OpenedWeights = (WeightSource, Option<MetalSource>);

fn open_weights(path: &Path, upload: Option<Q8Upload>) -> Result<OpenedWeights, InferenceError> {
    let model_path = path.join("model.safetensors");
    let index_path = path.join("model.safetensors.index.json");
    let (mut source, metal): OpenedWeights = if model_path.exists() {
        let (source, uniform_bf16) = SafetensorsFile::open_owned_with_bf16_status(&model_path)?;
        (
            WeightSource::Single(source),
            upload.filter(|_| uniform_bf16).map(MetalSource::Uniform),
        )
    } else if index_path.exists() {
        (
            WeightSource::Indexed(Box::new(ShardedSafetensors::open_index(&index_path)?)),
            upload.map(MetalSource::Indexed),
        )
    } else {
        return Err(InferenceError::ModelNotFound(format!(
            "missing model.safetensors or model.safetensors.index.json in {}",
            path.display()
        )));
    };
    if metal.is_some() && source.as_mut().has_tensor("lm_head.weight")? {
        return Ok((source, None));
    }
    Ok((source, metal))
}

fn compact_staging(cfg: &Qwen35Config, upload: Option<Q8Upload>) -> bool {
    let Some(uses_q8) = upload else {
        return false;
    };
    let base = Qwen35Config::qwen35_0_8b();
    !cfg.is_moe()
        && cfg.tie_word_embeddings
        && cfg.hidden_size == base.hidden_size
        && cfg.intermediate_size == base.intermediate_size
        && cfg.vocab_size == base.vocab_size
        && cfg.num_hidden_layers == base.num_hidden_layers
        && cfg.layer_types == base.layer_types
        && cfg.layer_mask == base.layer_mask
        && cfg.num_attention_heads == base.num_attention_heads
        && cfg.num_key_value_heads == base.num_key_value_heads
        && cfg.head_dim == base.head_dim
        && cfg.rope_dim() == base.rope_dim()
        && cfg.linear_num_key_heads == base.linear_num_key_heads
        && cfg.linear_num_value_heads() == base.linear_num_value_heads()
        && cfg.linear_key_head_dim == base.linear_key_head_dim
        && cfg.linear_value_head_dim == base.linear_value_head_dim
        && cfg.linear_conv_kernel_dim == base.linear_conv_kernel_dim
        && uses_q8(cfg)
}

/// **Unstable**: a checkpoint whose config and tensor names have been checked and whose weights
/// have not been read. `Qwen35Model::stage_for_metal` returns one for the Metal upload to read.
#[doc(hidden)]
pub struct Qwen35Checkpoint {
    pub(crate) source: Box<dyn TensorSource>,
    pub(crate) config: ValidatedQwen35Config,
    pub(crate) store: CpuWeightStore,
    pub(crate) report: WeightLoadReport,
}

impl Qwen35Checkpoint {
    /// `store` holds the large matrices unless `upload` allows compact staging.
    fn open(
        path: &Path,
        store: CpuWeightStore,
        upload: Option<Q8Upload>,
    ) -> Result<Self, InferenceError> {
        let (mut source, metal) = open_weights(path, upload)?;

        // CLASS C ingress: `from_model_dir_validated` runs `Qwen35Config::validate` before
        // this directory's tensors are ever touched, and `validate_required_tensor_names` /
        // `WeightReader::new` both require the resulting `ValidatedQwen35Config` -- an
        // unvalidated config cannot reach either. See the CLASS C ingress table in the PR
        // body.
        let config = Qwen35Config::from_model_dir_validated(path)?;

        let names = validate_required_tensor_names(source.as_mut(), &config)?;
        let (source, compact): (Box<dyn TensorSource>, bool) = match (source, metal) {
            (WeightSource::Single(source), Some(MetalSource::Uniform(q8))) => {
                (source, compact_staging(&config, Some(q8)))
            }
            (WeightSource::Indexed(mut source), Some(MetalSource::Indexed(q8)))
                if !config.is_moe() && config.tie_word_embeddings && q8(&config) =>
            {
                let compact =
                    source.check_bf16_window(|reader| indexed_matrices_are_bf16(reader, &names))?;
                (source, compact)
            }
            (WeightSource::Single(source), _) => (source, false),
            (WeightSource::Indexed(source), _) => (source, false),
        };
        let store = if compact { CpuWeightStore::Bf16 } else { store };
        Ok(Self {
            source,
            config,
            store,
            report: WeightLoadReport::new(store),
        })
    }

    pub(crate) fn reader(&mut self) -> Result<WeightReader<'_, dyn TensorSource>, InferenceError> {
        WeightReader::new(self.source.as_mut(), &self.config, self.store)
    }

    /// **Unstable**: the checkpoint's configuration.
    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    /// **Unstable**: how the tensors read so far were held; empty until the weights are read.
    pub fn weight_load_report(&self) -> &WeightLoadReport {
        &self.report
    }
}

fn check_max_positions(max_positions: Option<usize>) -> Result<(), InferenceError> {
    if max_positions == Some(0) {
        return Err(InferenceError::InvalidInput(
            "max_positions must be at least 1".to_owned(),
        ));
    }
    Ok(())
}

impl Qwen35Model {
    /// **Unstable**: load Qwen3.5-2B or Qwen3.6 from a local safetensors directory.
    ///
    /// Required names are preflighted, then each tensor's own declared
    /// payload is decoded and finite-value-checked at the shared ingress
    /// seam (`weights::ingress::validate_ingested_tensor`) while owned
    /// weights are assembled; a failure there drops the local assembly state
    /// and returns an error without exposing a partially built model.
    ///
    /// Every required tensor — embeddings, the LM head, the final norm,
    /// per-layer input/post-attention norms, dense FFN weights, full
    /// attention Q/K/V/O and their norms, the GDN projection and decay
    /// tensors, and the MoE router/expert/shared-expert tensors — is also
    /// checked against a config-derived expected shape at assembly
    /// (`load_owned_tensor_checked`), so a finite but undersized or
    /// otherwise config-incompatible tensor is rejected here rather than
    /// reaching a forward pass built for a different shape. A checkpoint
    /// whose tensor shapes are incompatible with the config returns
    /// `Err(InferenceError::ShapeMismatch)` instead of constructing a model.
    pub fn from_safetensors(path: &Path) -> Result<Self, InferenceError> {
        Self::from_safetensors_with_options(path, Qwen35LoadOptions::default())
    }

    /// **Unstable**: [`Self::from_safetensors`] with [`Self::max_context`] at most
    /// `max_positions`.
    ///
    /// The RoPE table is built once at the smaller window, so a server bounding its
    /// window never materializes the checkpoint's full `max_position_embeddings`
    /// table. [`Self::config`] still reports the checkpoint's declared window.
    ///
    /// # Errors
    ///
    /// Everything [`Self::from_safetensors`] returns, and
    /// [`InferenceError::InvalidInput`] when `max_positions` is zero.
    pub fn from_safetensors_with_max_context(
        path: &Path,
        max_positions: usize,
    ) -> Result<Self, InferenceError> {
        Self::from_safetensors_with_options(
            path,
            Qwen35LoadOptions::default().with_max_positions(max_positions),
        )
    }

    /// **Unstable**: [`Self::from_safetensors`] with the given options.
    ///
    /// With [`CpuWeightStore::Bf16`], each projection, feed-forward, embedding and head
    /// matrix the checkpoint stores as BF16 is held as its bf16 bits, which halves its
    /// resident bytes; every other tensor is loaded as f32 as before.
    /// [`Self::weight_load_report`] counts what the load held in each store.
    /// An immutable, all-BF16 single file is read in bounded chunks after validating
    /// its mapped header. Both stores still own the decoded weights.
    ///
    /// # Errors
    ///
    /// Everything [`Self::from_safetensors`] returns,
    /// [`InferenceError::InvalidInput`] when `max_positions` is zero, and
    /// [`InferenceError::InvalidInput`] when [`CpuWeightStore::Bf16`] is asked of a
    /// mixture-of-experts checkpoint.
    pub fn from_safetensors_with_options(
        path: &Path,
        options: Qwen35LoadOptions,
    ) -> Result<Self, InferenceError> {
        Self::load_with_tokenizer(path, options, BpeTokenizer::from_tokenizer_json)
    }

    /// Parse once for label validation and return a one-shot loader for the same directory.
    /// Changing the returned tokenizer's limit leaves the model's limit intact.
    #[cfg(feature = "serving-support")]
    #[doc(hidden)]
    pub fn prepare_cpu_service(
        directory: std::path::PathBuf,
    ) -> CpuServiceOpen<impl FnOnce(Qwen35LoadOptions) -> Result<Self, InferenceError>> {
        let capture = |bytes: &[u8]| ConsumedBytes::capture(bytes, "tokenizer.json", &mut |_| {});
        let mut input = None;
        let tokenizer = BpeTokenizer::from_tokenizer_json_recording(
            &directory.join("tokenizer.json"),
            &mut |bytes| input = Some(capture(bytes)),
        )?;
        let input =
            input.ok_or_else(|| InferenceError::Tokenizer("missing tokenizer input".into()))?;
        let http = tokenizer.clone();
        let load = move |options| {
            Self::load_with_tokenizer(&directory, options, |path| {
                let bytes = read_bytes_bounded(path, input.size()).map_err(|err| {
                    InferenceError::Tokenizer(format!(
                        "failed to recheck {}: {err:?}",
                        path.display()
                    ))
                })?;
                if capture(&bytes) != input {
                    return Err(InferenceError::Tokenizer(format!(
                        "{} changed during model loading",
                        path.display()
                    )));
                }
                Ok(tokenizer)
            })
        };
        Ok((load, http))
    }

    /// Parse a private copy's configuration and tokenizer once and return a one-shot loader that
    /// reads its large matrices in place.
    ///
    /// `snapshot` holds `config.json`, `tokenizer.json` and `model.safetensors`; all three are
    /// read through the descriptors they were verified on. The model keeps the copy until it is
    /// dropped. The loader holds BF16 only, so it refuses options that ask for another store.
    #[cfg(all(
        feature = "serving-support",
        any(target_os = "linux", target_os = "macos")
    ))]
    #[doc(hidden)]
    pub fn prepare_mapped_cpu_service(
        snapshot: lattice_weights::__internal::Snapshot,
    ) -> CpuServiceOpen<impl FnOnce(Qwen35LoadOptions) -> Result<Self, InferenceError>> {
        const MAX_CONFIG_BYTES: usize = 8 << 20;
        const MAX_TOKENIZER_BYTES: usize = 64 << 20;
        let text = |name: &str, limit| {
            let bytes = snapshot.read(name, limit).map_err(InferenceError::Io)?;
            String::from_utf8(bytes)
                .map_err(|error| InferenceError::Inference(format!("{name}: {error}")))
        };
        let config =
            Qwen35Config::from_config_json_str_validated(&text("config.json", MAX_CONFIG_BYTES)?)?;
        let tokenizer =
            BpeTokenizer::from_tokenizer_json_str(&text("tokenizer.json", MAX_TOKENIZER_BYTES)?)?;
        let http = tokenizer.clone();
        let load = move |options: Qwen35LoadOptions| {
            if options.cpu_weight_store != CpuWeightStore::Bf16 {
                return Err(InferenceError::InvalidInput(
                    "a mapped load holds its matrices as bf16".to_owned(),
                ));
            }
            let file = lattice_weights::__internal::safetensors_from_snapshot(
                snapshot,
                "model.safetensors",
            )?;
            Self::from_mapped_safetensors(file, config, tokenizer, options.max_positions)
        };
        Ok((load, http))
    }

    /// Assemble owned CPU serving weights without retaining the full BF16 input mapping.
    #[cfg(feature = "serving-support")]
    #[doc(hidden)]
    pub fn from_safetensors_for_cpu_service(
        path: &Path,
        options: Qwen35LoadOptions,
    ) -> Result<Self, InferenceError> {
        Self::from_safetensors_with_options(path, options)
    }

    /// Open and check a checkpoint for a standalone Metal upload, which then reads the weights
    /// one layer at a time. Automatic Q8_0 staging preserves BF16 for the measured single-file
    /// layout and for dense indexed checkpoints with tied embeddings, no separate head and
    /// BF16 matrices. For a single indexed shard, a bounded buffer reads the matrices
    /// through the descriptor that supplied their dtypes.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    #[doc(hidden)]
    pub fn stage_for_metal(
        path: &Path,
        store: Option<CpuWeightStore>,
    ) -> Result<Qwen35Checkpoint, InferenceError> {
        match store {
            Some(store) => Qwen35Checkpoint::open(path, store, None),
            None => Qwen35Checkpoint::open(path, CpuWeightStore::F32, Some(Self::can_stage_q8)),
        }
    }

    fn load_with_tokenizer(
        path: &Path,
        options: Qwen35LoadOptions,
        load_tokenizer: impl FnOnce(&Path) -> Result<BpeTokenizer, InferenceError>,
    ) -> Result<Self, InferenceError> {
        check_max_positions(options.max_positions)?;
        let mut checkpoint = Qwen35Checkpoint::open(path, options.cpu_weight_store, None)?;
        let (weights, load_report) = checkpoint.reader()?.all()?;
        let config = checkpoint.config.into_inner();

        let tokenizer = load_tokenizer(&path.join("tokenizer.json"))?;
        Ok(Self::assemble(
            config,
            weights,
            tokenizer,
            options.max_positions,
            load_report,
        ))
    }

    /// Build a dense model whose large matrices are read in place from `file`'s mapping.
    ///
    /// The model keeps the mapping and not the parsed file. The mapping lasts as long as the
    /// model, so the file's bytes must not change until the model is dropped, not only while
    /// it loads: `file` must be mapped from a private copy, which the mapping keeps. Scoring
    /// runs the arithmetic of [`CpuWeightStore::Bf16`] on the same values.
    ///
    /// # Errors
    ///
    /// Everything [`Self::from_safetensors_with_options`] returns for that store, and an error
    /// naming the tensor when a large matrix cannot be read in place: it is never copied into
    /// memory instead.
    #[cfg_attr(
        not(all(
            feature = "serving-support",
            any(target_os = "linux", target_os = "macos")
        )),
        allow(dead_code)
    )]
    pub(crate) fn from_mapped_safetensors(
        mut file: SafetensorsFile,
        config: ValidatedQwen35Config,
        tokenizer: BpeTokenizer,
        max_positions: Option<usize>,
    ) -> Result<Self, InferenceError> {
        check_max_positions(max_positions)?;
        validate_required_tensor_names(&mut file, &config)?;
        let (weights, load_report) = load_mapped_weights(&mut file, &config)?;
        Ok(Self::assemble(
            config.into_inner(),
            weights,
            tokenizer,
            max_positions,
            load_report,
        ))
    }

    pub(super) fn assemble(
        config: Qwen35Config,
        weights: ModelWeights,
        tokenizer: BpeTokenizer,
        max_positions: Option<usize>,
        load_report: WeightLoadReport,
    ) -> Self {
        let rope = match max_positions {
            Some(max_positions) => cpu_rope_table_up_to(&config, max_positions),
            None => cpu_rope_table(&config),
        };
        Self {
            config,
            weights,
            tokenizer,
            rope,
            lora: Box::new(lattice_compute::lora_hook::NoopLoraHook),
            load_report,
        }
    }

    /// **Unstable**: how the load held each tensor it read, counted per declared dtype and
    /// store. Its [`Display`](std::fmt::Display) form is one line for a startup log.
    pub fn weight_load_report(&self) -> &WeightLoadReport {
        &self.load_report
    }

    /// **Unstable**: attach a LoRA adapter hook; hook trait API may change.
    ///
    /// Calls [`LoraHook::validate_geometry`](lattice_compute::lora_hook::LoraHook::validate_geometry)
    /// against this model's own config before installing the hook, so a
    /// rank/dimension-mismatched adapter is rejected up front instead of
    /// silently corrupting projection outputs (or panicking past a
    /// `debug_assert` in a release build). The previously-installed hook
    /// stays active if validation fails.
    ///
    /// # Errors
    ///
    /// Returns `Err` (via [`InferenceError::InvalidInput`]) when the hook's
    /// own validator reports a rank, dimension, or layer-index
    /// mismatch against this model's geometry.
    pub fn set_lora(
        &mut self,
        hook: Box<dyn lattice_compute::lora_hook::LoraHook>,
    ) -> Result<(), InferenceError> {
        hook.validate_geometry(&crate::lora_hook::Qwen35LoraGeometry::new(&self.config))
            .map_err(InferenceError::InvalidInput)?;
        self.lora = hook;
        Ok(())
    }

    /// **Unstable**: access raw model weights.
    pub fn weights(&self) -> &ModelWeights {
        &self.weights
    }

    /// **Unstable**: access Qwen3.5 configuration.
    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    /// **Unstable**: override the post-load model's configured EOS token id.
    ///
    /// CLASS C ingress: replaces the former `config_mut(&mut self) -> &mut Qwen35Config`,
    /// which handed out an unrestricted `&mut` onto a config that had already passed
    /// [`Qwen35Config::validate`] -- every call site in this crate (grepped before this
    /// change) only ever touched `eos_token_id`, so this checked setter covers the real
    /// need without reopening a path for a caller to mutate an allocation-driving field
    /// (`hidden_size`, `vocab_size`, the GDN dims, ...) post-validation. `eos_token_id`
    /// itself drives no allocation or indexing -- it is only ever compared against a
    /// generated token id -- so no re-validation is required here. See the CLASS C
    /// ingress table in the PR body.
    ///
    /// Established idiom already used throughout this crate's own test suite (e.g.
    /// `model.set_eos_token_id(u32::MAX)`) to push the model's configured EOS token id out
    /// of the reachable vocab range, which `should_stop_token` (the single shared stop
    /// predicate every CPU/Metal decode loop calls) then never matches -- see
    /// `qwen35_generate --emit-phase-events` (PR #882), which combines this with
    /// `GenerateConfig::stop_token_ids: vec![]` (already public) to force continuation to
    /// the exact requested token count for a benchmark trial.
    pub fn set_eos_token_id(&mut self, eos_token_id: u32) {
        self.config.eos_token_id = eos_token_id;
    }

    /// **Unstable**: raise the tokenizer's sequence cap to at least `max_seq_len`.
    ///
    /// Serving callers should pass [`Self::max_context`] before sharing the model
    /// so tokenization preserves admitted prompts. Smaller values leave the cap
    /// unchanged. This does not extend the model's context window.
    pub fn ensure_tokenizer_max_seq_len(&mut self, max_seq_len: usize) {
        if self.tokenizer.max_seq_len() < max_seq_len {
            self.tokenizer = self.tokenizer.with_max_seq_len(max_seq_len);
        }
    }

    /// **Unstable**: access the BPE tokenizer.
    pub fn tokenizer(&self) -> &BpeTokenizer {
        &self.tokenizer
    }

    /// **Unstable**: maximum sequence length the precomputed RoPE table can
    /// serve. `forward_step(token, position, ..)` panics if `position` is at
    /// or above this value, so callers driving long-context evaluation must
    /// keep their per-window position strictly below it.
    ///
    /// This is the window the model serves, and it can be below the checkpoint's
    /// declared `config().max_position_embeddings` after
    /// [`Self::from_safetensors_with_max_context`] or [`Self::limit_context`].
    /// Bound positions by this value, not by the config field.
    pub fn max_context(&self) -> usize {
        self.rope.max_positions()
    }

    /// **Unstable**: lower [`Self::max_context`] to at most `max_positions`.
    ///
    /// A server bounds the window it admits with this, since every CPU entry
    /// point refuses input longer than [`Self::max_context`] and per-request
    /// KV memory grows with the admitted length. The RoPE table is rebuilt at
    /// the smaller size, and its entries are unchanged for every position kept.
    /// A value at or above the current window, or zero, leaves the model
    /// unchanged.
    pub fn limit_context(&mut self, max_positions: usize) {
        if max_positions == 0 || max_positions >= self.max_context() {
            return;
        }
        self.rope = cpu_rope_table_up_to(&self.config, max_positions);
    }

    /// **Unstable**: the embedding weights as f32, for debugging: borrowed when they are held
    /// as f32, widened when they are held as bf16.
    pub fn embed_weights(&self) -> Cow<'_, [f32]> {
        self.weights.embed_tokens.to_f32()
    }

    /// **Unstable (train-backward)**: Return weight slices for a GQA layer that the
    /// backward trainer needs to compute gradients.
    ///
    /// Returns `None` if the requested layer is not a full-attention (GQA) layer, or if one of
    /// its projection matrices is held as bf16.
    /// All returned slices are views into the model weight storage; their lifetime
    /// is tied to `&self`.
    ///
    /// Shapes for Qwen3.5-0.8B (24 layers, 8 Q-heads, 2 KV-heads, head_dim=256):
    ///   lm_head:  [vocab, hidden]
    ///   final_norm: `[hidden]`
    ///   embed: [vocab, hidden]
    ///   q_proj: [2*q_dim, hidden]
    ///   k_proj: [kv_dim, hidden]
    ///   v_proj: [kv_dim, hidden]
    ///   o_proj: [hidden, q_dim]
    ///   q_norm: `[head_dim]`
    ///   k_norm: `[head_dim]`
    ///   pre_attn_norm: `[hidden]`  (input_layernorm)
    ///   post_attn_norm: `[hidden]`  (post_attention_layernorm)
    ///   gate_proj: [inter, hidden]
    ///   up_proj: [inter, hidden]
    ///   down_proj: [hidden, inter]
    #[cfg(feature = "train-backward")]
    #[allow(clippy::type_complexity)]
    pub fn gqa_layer_weights(
        &self,
        layer: usize,
    ) -> Option<(
        &[f32], // q_proj
        &[f32], // k_proj
        &[f32], // v_proj
        &[f32], // o_proj
        &[f32], // q_norm
        &[f32], // k_norm
        &[f32], // pre_attn_norm
        &[f32], // post_attn_norm
        &[f32], // gate_proj
        &[f32], // up_proj
        &[f32], // down_proj
    )> {
        let (attn, common) = &self.weights.layers[layer];
        let full = match attn {
            AttentionWeights::Full(w) => w,
            AttentionWeights::Linear(_) | AttentionWeights::LinearMapped(_) => return None,
        };
        let dense = match &common.ffn {
            FeedForwardWeights::Dense(d) => d,
            FeedForwardWeights::Moe(_) => return None,
        };
        Some((
            full.q_proj.as_f32()?,
            full.k_proj.as_f32()?,
            full.v_proj.as_f32()?,
            full.o_proj.as_f32()?,
            &full.q_norm,
            &full.k_norm,
            &common.input_layernorm,
            &common.post_attention_layernorm,
            dense.gate_proj.as_f32()?,
            dense.up_proj.as_f32()?,
            dense.down_proj.as_f32()?,
        ))
    }

    /// **Unstable (train-backward)**: Return GDN (linear-attention) layer weights
    /// plus the layer's norm + Dense-FFN weights.
    ///
    /// Returns `None` if the layer is not a GatedDeltaNet layer, its FFN is not
    /// Dense, or one of its GatedDeltaNet projections (`in_proj_qkv`, `in_proj_z`,
    /// `out_proj`) or FFN matrices is held as bf16. Tuple is `(gdn_mixer,
    /// input_layernorm, post_attention_layernorm, gate_proj, up_proj, down_proj)` — the GDN analogue of [`Self::gqa_layer_weights`].
    /// `gdn_mixer` is the frozen linear-attention block; `input_layernorm` is the
    /// pre-mixer shifted RMSNorm gamma. Used by the GDN differential test and the
    /// full-depth backward tape (`gdn_backward` for dx through frozen GDN layers,
    /// plus the layer's own FFN block).
    #[cfg(feature = "train-backward")]
    #[allow(clippy::type_complexity)]
    pub fn gdn_layer_weights(
        &self,
        layer: usize,
    ) -> Option<(
        &crate::attention::gdn::GatedDeltaNetWeights,
        &[f32], // input_layernorm
        &[f32], // post_attention_layernorm
        &[f32], // gate_proj
        &[f32], // up_proj
        &[f32], // down_proj
    )> {
        let (attn, common) = &self.weights.layers[layer];
        let gdn = match attn {
            AttentionWeights::Linear(w) => w,
            AttentionWeights::LinearMapped(_) | AttentionWeights::Full(_) => return None,
        };
        if gdn.in_proj_qkv.is_bf16() || gdn.in_proj_z.is_bf16() || gdn.out_proj.is_bf16() {
            return None;
        }
        let dense = match &common.ffn {
            FeedForwardWeights::Dense(d) => d,
            FeedForwardWeights::Moe(_) => return None,
        };
        Some((
            gdn,
            &common.input_layernorm,
            &common.post_attention_layernorm,
            dense.gate_proj.as_f32()?,
            dense.up_proj.as_f32()?,
            dense.down_proj.as_f32()?,
        ))
    }

    /// **Unstable (train-backward)**: Number of layers actually present in the
    /// loaded weight storage.
    ///
    /// Callers deriving a layer range from `config().num_hidden_layers` must
    /// check it against this value first — indexing past it inside
    /// [`Self::gqa_layer_weights`]/[`Self::gdn_layer_weights`] panics rather
    /// than returning `None`.
    #[cfg(feature = "train-backward")]
    pub fn loaded_layer_count(&self) -> usize {
        self.weights.layers.len()
    }

    /// **Unstable (train-backward)**: Return lm_head, final_norm, and embed values as f32.
    ///
    /// The two matrices are borrowed when they are held as f32 and widened when they are held
    /// as bf16.
    #[cfg(feature = "train-backward")]
    pub fn head_weights(&self) -> (Cow<'_, [f32]>, &[f32], Cow<'_, [f32]>) {
        (
            self.weights.logits_weight().to_f32(),
            &self.weights.final_norm,
            self.weights.embed_tokens.to_f32(),
        )
    }

    /// **Unstable**: diagnostic weight statistics for a layer.
    pub fn layer_weight_stats(&self, layer: usize) -> Vec<(String, f32, f32)> {
        fn stats(name: &str, data: &[f32]) -> (String, f32, f32) {
            let n = data.len() as f32;
            let mean = data.iter().sum::<f32>() / n;
            let std = (data.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n).sqrt();
            (name.to_string(), mean, std)
        }
        let (attn, common) = &self.weights.layers[layer];
        let mut v = vec![stats("input_layernorm", &common.input_layernorm)];
        match &common.ffn {
            FeedForwardWeights::Dense(dense) => {
                v.push(stats("gate_proj", &dense.gate_proj.to_f32()));
            }
            FeedForwardWeights::Moe(moe) => {
                v.push(stats("router_gate", &moe.router.gate));
            }
        }
        match attn.view() {
            AttentionView::Linear(w) => {
                v.push(stats("in_proj_qkv", &w.in_proj_qkv.to_f32()));
                v.push(stats("in_proj_z", &w.in_proj_z.to_f32()));
                v.push(stats("a_log", w.a_log));
                v.push(stats("dt_bias", w.dt_bias));
                v.push(stats("conv1d", w.conv1d_weight));
                v.push(stats("norm", w.norm_weight));
            }
            AttentionView::Full(w) => {
                v.push(stats("q_proj", &w.q_proj.to_f32()));
                v.push(stats("k_proj", &w.k_proj.to_f32()));
                v.push(stats("o_proj", &w.o_proj.to_f32()));
            }
        }
        v
    }
}

#[cfg(test)]
mod staging_tests {
    use super::*;

    #[test]
    fn compact_staging_needs_the_measured_layout_and_q8() {
        let base = Qwen35Config::qwen35_0_8b();
        let allowed = |cfg: &Qwen35Config| compact_staging(cfg, Some(|_| true));
        assert!(allowed(&base));
        assert!(!compact_staging(&base, None));
        assert!(!compact_staging(&base, Some(|_| false)));
        assert!(!allowed(&Qwen35Config::qwen35_2b()));
        let rejected = |label: &str, change: fn(&mut Qwen35Config)| {
            let mut cfg = base.clone();
            change(&mut cfg);
            assert!(!allowed(&cfg), "{label}");
        };
        rejected("untied head", |c| c.tie_word_embeddings = false);
        rejected("MoE", |c| c.num_experts = Some(2));
        rejected("hidden", |c| c.hidden_size += 1);
        rejected("intermediate", |c| c.intermediate_size += 1);
        rejected("vocabulary", |c| c.vocab_size += 1);
        rejected("layers", |c| c.num_hidden_layers -= 1);
        rejected("layer order", |c| c.layer_types.swap(0, 3));
        rejected("pruned", |c| c.layer_mask[1] = false);
        rejected("query heads", |c| c.num_attention_heads *= 2);
        rejected("KV heads", |c| c.num_key_value_heads *= 2);
        rejected("head width", |c| c.head_dim /= 2);
        rejected("rotary width", |c| c.partial_rotary_factor = 0.5);
        rejected("linear keys", |c| c.linear_num_key_heads *= 2);
        rejected("linear values", |c| c.linear_num_value_heads = None);
        rejected("linear key width", |c| c.linear_key_head_dim /= 2);
        rejected("linear value width", |c| c.linear_value_head_dim /= 2);
        rejected("convolution", |c| c.linear_conv_kernel_dim += 1);
    }

    #[test]
    fn single_file_staging_requires_uniform_bf16_without_a_head() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("model.safetensors");
        let open = |upload| open_weights(root.path(), upload).unwrap().1.is_some();
        let q8: Q8Upload = |_| true;
        let write = |header: &str, len: usize| {
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            bytes.resize(bytes.len() + len, 0);
            std::fs::write(&path, bytes).unwrap();
        };
        write("{}", 0);
        assert!(!open(Some(q8)), "empty header");
        write(r#"{"x":{"shape":[1],"data_offsets":[0,2]}}"#, 2);
        assert!(
            matches!(open_weights(root.path(), Some(q8)), Err(InferenceError::InvalidSafetensors(msg)) if msg.contains("dtype"))
        );
        for (name, dtype, expected) in [
            ("extra", "F16", false),
            ("extra", "F32", false),
            ("extra", "I16", false),
            ("lm_head.weight", "BF16", false),
            ("extra", "BF16", true),
        ] {
            let width = if dtype == "F32" { 4 } else { 2 };
            let header = serde_json::json!({
                "x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},
                (name):{"dtype":dtype,"shape":[1],"data_offsets":[2,2+width]},
            })
            .to_string();
            write(&header, 2 + width);
            assert_eq!(open(Some(q8)), expected, "{name} {dtype}");
            assert!(!open(None));
        }
        std::fs::rename(path, root.path().join("one.safetensors")).unwrap();
        std::fs::write(
            root.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"x":"one.safetensors","extra":"one.safetensors"}}"#,
        )
        .unwrap();
        let candidate = open_weights(root.path(), Some(q8)).unwrap().1;
        assert!(matches!(candidate, Some(MetalSource::Indexed(_))));
        assert!(!open(None));
    }

    const EMBED: &str = "model.language_model.embed_tokens.weight";
    const DOWN: &str = "model.language_model.layers.3.mlp.down_proj.weight";

    fn indexed() -> (tempfile::TempDir, std::path::PathBuf) {
        use crate::qwen35_checkpoint_fixture::{write_checkpoint, write_checkpoint_with_tokenizer};
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("indexed");
        let wide = root.path().join("wide");
        write_checkpoint_with_tokenizer(&dir, 7, "{}", true).unwrap();
        write_checkpoint(&wide).unwrap();
        for (from, shard) in [(&dir, "half.safetensors"), (&wide, "wide.safetensors")] {
            std::fs::rename(from.join("model.safetensors"), dir.join(shard)).unwrap();
        }
        (root, dir)
    }

    fn write_index(dir: &Path, overrides: &[(&str, &str)]) {
        let cfg = Qwen35Config::from_model_dir_validated(dir).unwrap();
        let mut weights: std::collections::BTreeMap<_, _> =
            lattice_arch::qwen35_tensors::qwen_required_tensor_names(&cfg)
                .into_iter()
                .map(|name| (name, "half.safetensors"))
                .collect();
        for &(name, file) in overrides {
            weights.insert(name.to_owned(), file);
        }
        let index = serde_json::json!({ "weight_map": weights });
        std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    }

    #[test]
    fn automatic_indexed_store_requires_bf16_for_every_matrix_only() {
        use CpuWeightStore::{Bf16, F32};
        let (_root, dir) = indexed();
        let open = |upload| Qwen35Checkpoint::open(&dir, F32, upload).unwrap();
        let q8: Q8Upload = |_| true;
        write_index(&dir, &[]);
        let staged = open(Some(q8));
        assert_eq!(staged.weight_load_report().store(), Bf16);
        assert_eq!(staged.weight_load_report().held_as(Bf16), 0);
        let cpu = open(None);
        let q4 = open(Some(|_| false));
        assert_eq!(cpu.weight_load_report().store(), F32);
        assert_eq!(q4.weight_load_report().store(), F32);

        let tail = dir.join("tail.safetensors");
        std::fs::copy(dir.join("half.safetensors"), &tail).unwrap();
        write_index(
            &dir,
            &[
                (DOWN, "tail.safetensors"),
                ("model.language_model.norm.weight", "wide.safetensors"),
            ],
        );
        let mut staged = open(Some(q8));
        // A second open by pathname would now fail.
        std::fs::rename(tail, dir.join("moved.safetensors")).unwrap();
        let (_, report) = staged.reader().unwrap().all().unwrap();
        assert_eq!(report.count("BF16", Bf16), 26);
        assert_eq!(report.count("F32", F32), 1);

        for name in [EMBED, DOWN, "lm_head.weight"] {
            write_index(&dir, &[(name, "wide.safetensors")]);
            let mut fallback = open(Some(q8));
            assert_eq!(fallback.weight_load_report().store(), F32, "{name}");
            let (_, report) = fallback.reader().unwrap().all().unwrap();
            assert_eq!(report.held_as(Bf16), 0, "{name}");
        }

        write_index(&dir, &[(DOWN, "wide.safetensors")]);
        let mut explicit = Qwen35Checkpoint::open(&dir, Bf16, None).unwrap();
        let (_, report) = explicit.reader().unwrap().all().unwrap();
        assert_eq!(report.held_as(Bf16), 25);
    }

    #[test]
    fn automatic_single_shard_keeps_the_checked_file_and_store() {
        use CpuWeightStore::{Bf16, F32};
        let (_root, dir) = indexed();
        write_index(&dir, &[]);
        let mut auto = Qwen35Checkpoint::open(&dir, F32, Some(|_| true)).unwrap();
        let mut explicit = Qwen35Checkpoint::open(&dir, Bf16, None).unwrap();
        // Pin the mapped reference before replacing the path.
        assert_eq!(
            explicit.source.tensor_dtype(EMBED).unwrap().as_deref(),
            Some("BF16")
        );
        let first = dir.join("half.safetensors");
        std::fs::rename(&first, dir.join("original.safetensors")).unwrap();
        std::fs::write(&first, b"broken").unwrap();
        let reference = explicit.source.get_bf16_bits_owned(EMBED).unwrap().unwrap();
        assert_eq!(
            auto.source.get_bf16_bits_owned(EMBED).unwrap(),
            Some(reference)
        );
        let (_, report) = auto.reader().unwrap().all().unwrap();
        assert_eq!(report.count("BF16", Bf16), 26);
        assert_eq!(report.store(), Bf16);
    }

    #[test]
    fn indexed_window_checks_names_before_opening_the_only_shard() {
        use CpuWeightStore::{Bf16, F32};
        let (_root, dir) = indexed();
        write_index(&dir, &[]);
        std::fs::write(dir.join("half.safetensors"), b"broken").unwrap();
        let q4: Q8Upload = |_| false;
        for (store, upload) in [(F32, None), (Bf16, None), (F32, Some(q4))] {
            let mut mapped = Qwen35Checkpoint::open(&dir, store, upload).unwrap();
            assert!(matches!(
                mapped.reader().unwrap().embedding(),
                Err(InferenceError::InvalidSafetensors(_))
            ));
        }
        let auto = || Qwen35Checkpoint::open(&dir, F32, Some(|_| true));
        assert!(matches!(auto(), Err(InferenceError::InvalidSafetensors(_))));
        let path = dir.join("model.safetensors.index.json");
        let mut index: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert!(
            index["weight_map"]
                .as_object_mut()
                .unwrap()
                .remove(DOWN)
                .is_some()
        );
        std::fs::write(path, index.to_string()).unwrap();
        assert!(matches!(auto(), Err(InferenceError::MissingTensor(n)) if n == DOWN));
    }

    #[test]
    fn indexed_matrix_errors_survive_precision_selection() {
        let (_root, dir) = indexed();
        let file = dir.join("bad.safetensors");
        std::fs::write(&file, b"broken").unwrap();
        write_index(&dir, &[(DOWN, "bad.safetensors")]);
        let auto = || Qwen35Checkpoint::open(&dir, CpuWeightStore::F32, Some(|_| true));
        let got = auto().err().unwrap();
        let mut original = Qwen35Checkpoint::open(&dir, CpuWeightStore::F32, None).unwrap();
        let expected = original.reader().unwrap().all().err().unwrap();
        assert!(matches!(got, InferenceError::InvalidSafetensors(_)));
        assert_eq!(got.to_string(), expected.to_string());

        write_index(
            &dir,
            &[(EMBED, "wide.safetensors"), (DOWN, "bad.safetensors")],
        );
        let got = auto().err().unwrap();
        assert!(matches!(got, InferenceError::InvalidSafetensors(_)));
    }

    #[test]
    fn indexed_checks_keep_missing_names_and_wrong_shapes_visible() {
        let (_root, dir) = indexed();
        let file = dir.join("other.safetensors");
        let auto = || Qwen35Checkpoint::open(&dir, CpuWeightStore::F32, Some(|_| true));
        write_index(&dir, &[(EMBED, "other.safetensors")]);
        std::fs::write(&file, b"\x02\0\0\0\0\0\0\0{}").unwrap();
        let error = auto().err().unwrap();
        assert!(matches!(error, InferenceError::MissingTensor(name) if name == EMBED));

        let header =
            serde_json::json!({(EMBED): {"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})
                .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0, 0]);
        std::fs::write(file, bytes).unwrap();
        let mut staged = auto().unwrap();
        let error = staged.reader().unwrap().embedding().err().unwrap();
        assert!(matches!(error, InferenceError::ShapeMismatch { name, .. } if name == EMBED));
    }
}
