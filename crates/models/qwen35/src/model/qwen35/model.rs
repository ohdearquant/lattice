//! Qwen3.5 model type, safetensors loader, accessors, LoRA setter, train-backward weight accessors, and layer weight statistics.
use super::loading::{WeightLoadReport, load_weights_with_store, validate_required_tensor_names};
use super::weights::{AttentionWeights, FeedForwardWeights, ModelWeights};
use lattice_arch::qwen35_config::Qwen35Config;
use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_compute::rope::RopeTable;
use lattice_inference_core::InferenceError;
use lattice_tokenizer::bpe::BpeTokenizer;
use lattice_weights::{SafetensorsFile, ShardedSafetensors, TensorSource};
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
        Self::load_directory::<false>(path, options, Qwen35Config::from_model_dir_validated)
    }

    /// Stage compact matrices for the unrecorded load measurement.
    #[cfg(feature = "load-observer")]
    #[doc(hidden)]
    pub fn from_safetensors_staged_bf16(
        path: &Path,
        max_positions: usize,
    ) -> Result<Self, InferenceError> {
        let options = Qwen35LoadOptions::default()
            .with_max_positions(max_positions)
            .with_cpu_weight_store(CpuWeightStore::Bf16);
        Self::from_safetensors_with_options(path, options)
    }

    /// Measure a dense BF16 upload with the tied input and output table held wide.
    #[cfg(feature = "load-observer")]
    #[doc(hidden)]
    pub fn from_safetensors_staged_wide_table(
        path: &Path,
        max_positions: usize,
    ) -> Result<Self, InferenceError> {
        let options = Qwen35LoadOptions::default()
            .with_max_positions(max_positions)
            .with_cpu_weight_store(CpuWeightStore::Bf16);
        Self::load_directory::<true>(path, options, Qwen35Config::from_model_dir_validated)
    }

    /// Observe the bounded config that governs the staged F32 tensors.
    #[cfg(feature = "load-observer")]
    #[doc(hidden)]
    pub fn from_safetensors_recording(
        path: &Path,
        max_positions: usize,
        record: impl FnOnce(&[u8]),
    ) -> Result<Self, InferenceError> {
        let options = Qwen35LoadOptions::default().with_max_positions(max_positions);
        Self::load_directory::<false>(path, options, |dir| {
            let text = lattice_weights::bounded_config::read_config_json_bounded(
                &dir.join("config.json"),
                "config.json",
            )?;
            let validated = Qwen35Config::from_config_json_str_validated(&text)?;
            record(text.as_bytes());
            Ok(validated)
        })
    }

    fn load_directory<const WIDE_TABLE: bool>(
        path: &Path,
        options: Qwen35LoadOptions,
        read_config: impl FnOnce(
            &Path,
        ) -> Result<
            lattice_arch::qwen35_config::ValidatedQwen35Config,
            InferenceError,
        >,
    ) -> Result<Self, InferenceError> {
        if options.max_positions == Some(0) {
            return Err(InferenceError::InvalidInput(
                "max_positions must be at least 1".to_owned(),
            ));
        }
        let max_positions = options.max_positions;
        let model_path = path.join("model.safetensors");
        let index_path = path.join("model.safetensors.index.json");
        let mut source: Box<dyn TensorSource> = if model_path.exists() {
            Box::new(SafetensorsFile::open(&model_path)?)
        } else if index_path.exists() {
            Box::new(ShardedSafetensors::open_index(&index_path)?)
        } else {
            return Err(InferenceError::ModelNotFound(format!(
                "missing model.safetensors or model.safetensors.index.json in {}",
                path.display()
            )));
        };

        // CLASS C ingress: both config readers run `Qwen35Config::validate` before
        // this directory's tensors are ever touched, and `validate_required_tensor_names` /
        // `load_weights` both require the resulting `ValidatedQwen35Config` -- an
        // unvalidated config cannot reach either. See the CLASS C ingress table in the PR
        // body.
        let validated_config = read_config(path)?;

        validate_required_tensor_names(source.as_mut(), &validated_config)?;

        let store = options.cpu_weight_store;
        let (weights, load_report) = if WIDE_TABLE {
            super::loading::load_staged_weights(
                source.as_mut(),
                &validated_config,
                store,
                CpuWeightStore::F32,
            )?
        } else {
            load_weights_with_store(source.as_mut(), &validated_config, store)?
        };
        let config = validated_config.into_inner();

        let tokenizer_path = path.join("tokenizer.json");
        let tokenizer = BpeTokenizer::from_tokenizer_json(&tokenizer_path)?;

        let rope = match max_positions {
            Some(max_positions) => cpu_rope_table_up_to(&config, max_positions),
            None => cpu_rope_table(&config),
        };

        Ok(Self {
            config,
            weights,
            tokenizer,
            rope,
            lora: Box::new(lattice_compute::lora_hook::NoopLoraHook),
            load_report,
        })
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
            AttentionWeights::Linear(_) => return None,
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
            AttentionWeights::Full(_) => return None,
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

    /// Visit the exact dense F32 upload inputs, once per owned tensor, in storage order.
    /// A tied output head shares the input embedding and is visited only once.
    #[cfg(feature = "load-observer")]
    #[doc(hidden)]
    pub fn visit_staged_f32(&self, mut record: impl FnMut(&[f32])) -> Option<()> {
        let weights = &self.weights;
        record(weights.embed_tokens.as_f32()?);
        if let Some(head) = &weights.lm_head {
            record(head.as_f32()?);
        }
        record(&weights.final_norm);
        for (attention, common) in &weights.layers {
            record(&common.input_layernorm);
            record(&common.post_attention_layernorm);
            let FeedForwardWeights::Dense(dense) = &common.ffn else {
                return None;
            };
            record(dense.gate_proj.as_f32()?);
            record(dense.up_proj.as_f32()?);
            record(dense.down_proj.as_f32()?);
            match attention {
                AttentionWeights::Full(w) => {
                    record(w.q_proj.as_f32()?);
                    record(w.k_proj.as_f32()?);
                    record(w.v_proj.as_f32()?);
                    record(w.o_proj.as_f32()?);
                    record(&w.q_norm);
                    record(&w.k_norm);
                }
                AttentionWeights::Linear(w) => {
                    record(w.in_proj_qkv.as_f32()?);
                    record(w.in_proj_z.as_f32()?);
                    record(&w.in_proj_b);
                    record(&w.in_proj_a);
                    record(&w.a_log);
                    record(&w.dt_bias);
                    record(&w.conv1d_weight);
                    record(&w.norm_weight);
                    record(w.out_proj.as_f32()?);
                }
            }
        }
        Some(())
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
        match attn {
            AttentionWeights::Linear(w) => {
                v.push(stats("in_proj_qkv", &w.in_proj_qkv.to_f32()));
                v.push(stats("in_proj_z", &w.in_proj_z.to_f32()));
                v.push(stats("a_log", &w.a_log));
                v.push(stats("dt_bias", &w.dt_bias));
                v.push(stats("conv1d", &w.conv1d_weight));
                v.push(stats("norm", &w.norm_weight));
            }
            AttentionWeights::Full(w) => {
                v.push(stats("q_proj", &w.q_proj.to_f32()));
                v.push(stats("k_proj", &w.k_proj.to_f32()));
                v.push(stats("o_proj", &w.o_proj.to_f32()));
            }
        }
        v
    }
}
