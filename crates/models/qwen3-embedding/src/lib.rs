//! Qwen3-Embedding model: decoder-only transformer inference.
//!
//! Architecture: causal attention with GQA, RoPE, RMSNorm, SwiGLU FFN,
//! last-token pooling. Supports Matryoshka (output dimension truncation).

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

mod embedding_result;
mod encoder;
/// Qwen3 Metal backend, with an off-platform stub.
pub mod metal;

/// WGPU forward graph for Qwen3.
#[cfg(feature = "wgpu-gpu")]
pub mod gpu;

pub use encoder::QwenEncoder;

#[cfg(feature = "test-utils")]
std::thread_local! {
    static CPU_FORWARD_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Returns the result and the number of CPU forwards completed on this thread during the call.
#[cfg(feature = "test-utils")]
#[doc(hidden)]
pub fn observe_cpu_forwards<T>(run: impl FnOnce() -> T) -> (T, usize) {
    let before = CPU_FORWARD_COUNT.with(std::cell::Cell::get);
    let result = run();
    let after = CPU_FORWARD_COUNT.with(std::cell::Cell::get);
    (result, after.wrapping_sub(before))
}

use crate::metal::MetalForwardPass;
use embedding_result::{FinalRowObserver, FinalRowsObserver};
use lattice_arch::encoder::Normalization;
#[doc(inline)]
pub use lattice_arch::qwen_config::QwenConfig;
use lattice_compute::attention::gqa::{GqaConfig, GqaScratch, apply_gqa_attention};
use lattice_compute::forward::cpu::bf16_matmul::Bf16MatmulScratch;
#[doc(inline)]
pub use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_compute::forward::cpu::weight_matrix::WeightMatrix;
use lattice_compute::forward::cpu::{elementwise_mul, matmul_bt, rms_norm, silu_inplace};
use lattice_compute::pool::{last_token_pool, normalize_embedding};
use lattice_compute::rope::RopeTable;
use lattice_inference_core::InferenceError;
use lattice_model_io::download::ensure_model_files;
use lattice_tokenizer::common::{EmbeddingTokenCounts, TokenizedInput, Tokenizer, load_tokenizer};
use lattice_weights::{EmbeddingTable, QwenWeights, SafetensorsFile, ShardedSafetensors};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::mem::ManuallyDrop;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

/// **Unstable**: Qwen3 checkpoint assembly over neutral weight storage.
pub mod weight_loading;
pub use weight_loading::CpuWeightLoadReport;

/// Backing storage for Qwen model weights: an owned heap allocation read from
/// a single-file or sharded checkpoint. `None` only for test fixtures whose
/// weights are `'static`.
///
/// `QwenModel` wraps both `weights` and `_storage` in `ManuallyDrop` and
/// implements `Drop` to drop `weights` before `_storage`, keeping tensor
/// slice references valid regardless of field declaration order.
type SafetensorsStorage = Option<Box<weight_loading::OwnedQwenWeights>>;

/// **Unstable**: per-component timing for profiling forward passes; fields may grow.
#[derive(Debug, Clone, Default)]
pub struct ProfileTimings {
    pub tokenize_us: u64,
    pub embed_lookup_us: u64,
    /// Per-layer breakdown (indexed by layer).
    pub layers: Vec<LayerTimings>,
    pub final_norm_us: u64,
    pub pool_us: u64,
    pub normalize_us: u64,
    pub total_us: u64,
}

/// **Unstable**: per-layer timing breakdown; field set may change as attention paths evolve.
#[derive(Debug, Clone, Default)]
pub struct LayerTimings {
    pub pre_norm_us: u64,
    pub qkv_proj_us: u64,
    pub qk_norm_us: u64,
    pub rope_us: u64,
    pub attention_us: u64,
    pub o_proj_us: u64,
    pub post_norm_us: u64,
    pub ffn_us: u64,
}

impl ProfileTimings {
    /// **Unstable**: human-readable timing report for debugging; format may change.
    pub fn print_report(&self, seq_len: usize) {
        println!("=== Qwen3 Forward Pass Profile (seq_len={seq_len}) ===\n");
        println!("{:>20}  {:>10}", "Component", "Time (us)");
        println!("{:->20}  {:->10}", "", "");
        println!("{:>20}  {:>10}", "Tokenize", self.tokenize_us);
        println!("{:>20}  {:>10}", "Embed lookup", self.embed_lookup_us);

        // Aggregate layer stats.
        let n = self.layers.len();
        let mut sum = LayerTimings::default();
        for l in &self.layers {
            sum.pre_norm_us += l.pre_norm_us;
            sum.qkv_proj_us += l.qkv_proj_us;
            sum.qk_norm_us += l.qk_norm_us;
            sum.rope_us += l.rope_us;
            sum.attention_us += l.attention_us;
            sum.o_proj_us += l.o_proj_us;
            sum.post_norm_us += l.post_norm_us;
            sum.ffn_us += l.ffn_us;
        }
        let layer_total = sum.pre_norm_us
            + sum.qkv_proj_us
            + sum.qk_norm_us
            + sum.rope_us
            + sum.attention_us
            + sum.o_proj_us
            + sum.post_norm_us
            + sum.ffn_us;

        println!("{:>20}  {:>10}  ({n} layers)", "Layers total", layer_total);
        println!(
            "{:>20}  {:>10}  ({:.0}/layer)",
            "  Pre-norm",
            sum.pre_norm_us,
            sum.pre_norm_us as f64 / n as f64
        );
        println!(
            "{:>20}  {:>10}  ({:.0}/layer)",
            "  QKV proj",
            sum.qkv_proj_us,
            sum.qkv_proj_us as f64 / n as f64
        );
        println!(
            "{:>20}  {:>10}  ({:.0}/layer)",
            "  QK-norm",
            sum.qk_norm_us,
            sum.qk_norm_us as f64 / n as f64
        );
        println!(
            "{:>20}  {:>10}  ({:.0}/layer)",
            "  RoPE",
            sum.rope_us,
            sum.rope_us as f64 / n as f64
        );
        println!(
            "{:>20}  {:>10}  ({:.0}/layer)",
            "  Attention",
            sum.attention_us,
            sum.attention_us as f64 / n as f64
        );
        println!(
            "{:>20}  {:>10}  ({:.0}/layer)",
            "  O proj",
            sum.o_proj_us,
            sum.o_proj_us as f64 / n as f64
        );
        println!(
            "{:>20}  {:>10}  ({:.0}/layer)",
            "  Post-norm",
            sum.post_norm_us,
            sum.post_norm_us as f64 / n as f64
        );
        println!(
            "{:>20}  {:>10}  ({:.0}/layer)",
            "  FFN",
            sum.ffn_us,
            sum.ffn_us as f64 / n as f64
        );
        println!("{:>20}  {:>10}", "Final norm", self.final_norm_us);
        println!("{:>20}  {:>10}", "Pool", self.pool_us);
        println!("{:>20}  {:>10}", "L2 normalize", self.normalize_us);
        println!("{:->20}  {:->10}", "", "");
        println!(
            "{:>20}  {:>10}  ({:.1}ms)",
            "TOTAL",
            self.total_us,
            self.total_us as f64 / 1000.0
        );

        // Percentage breakdown.
        let t = self.total_us.max(1) as f64;
        println!("\n--- Percentage Breakdown ---");
        println!(
            "  Tokenize:     {:>5.1}%",
            self.tokenize_us as f64 / t * 100.0
        );
        println!(
            "  Embed lookup: {:>5.1}%",
            self.embed_lookup_us as f64 / t * 100.0
        );
        println!(
            "  QKV proj:     {:>5.1}%",
            sum.qkv_proj_us as f64 / t * 100.0
        );
        println!(
            "  QK-norm:      {:>5.1}%",
            sum.qk_norm_us as f64 / t * 100.0
        );
        println!("  RoPE:         {:>5.1}%", sum.rope_us as f64 / t * 100.0);
        println!(
            "  Attention:    {:>5.1}%",
            sum.attention_us as f64 / t * 100.0
        );
        println!("  O proj:       {:>5.1}%", sum.o_proj_us as f64 / t * 100.0);
        println!("  FFN:          {:>5.1}%", sum.ffn_us as f64 / t * 100.0);
        println!(
            "  Norms:        {:>5.1}%",
            (sum.pre_norm_us + sum.post_norm_us + self.final_norm_us) as f64 / t * 100.0
        );
        println!(
            "  Pool+Norm:    {:>5.1}%",
            (self.pool_us + self.normalize_us) as f64 / t * 100.0
        );
    }
}

/// Per-model inference configuration.
///
/// Loaded from `inference_config.json` in the model directory.
/// Defaults preserve exact Qwen3-Embedding-0.6B behavior.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default)]
pub struct ModelInferenceConfig {
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: u32,

    #[serde(default = "default_rope_table_max_seq_len")]
    pub rope_table_max_seq_len: usize,

    #[serde(default = "default_gpu_max_seq_len")]
    pub gpu_max_seq_len: usize,

    /// Base model revision the embedding cache was produced against. Checked
    /// at `cache_load` time so a cache built for a different model revision
    /// fails closed instead of poisoning lookups with stale embeddings.
    ///
    /// If left unset (or explicitly `"none"`) in `inference_config.json`,
    /// `ModelInferenceConfig::load` derives it via `derive_base_model_rev`:
    /// a boundary-sampled fingerprint over `config.json` plus the weight
    /// shard filenames/lengths/boundary bytes, so two checkpoints that share
    /// `config.json` but differ in weights (e.g. a HF re-upload with fixed
    /// weights and unchanged config) derive distinct revisions instead of a
    /// vacuously-matching one. An explicit non-`"none"` value in the JSON
    /// always wins over derivation.
    #[serde(default = "default_cache_compat_rev")]
    pub base_model_rev: String,

    /// Tokenizer revision the embedding cache was produced against, checked
    /// the same way as `base_model_rev`.
    ///
    /// If left unset (or explicitly `"none"`) in `inference_config.json`,
    /// `ModelInferenceConfig::load` derives it as `sha256:<first 16 hex
    /// chars of the SHA-256 of tokenizer.json>` so the compat check is
    /// non-vacuous by default. An explicit non-`"none"` value in the JSON
    /// always wins over derivation.
    #[serde(default = "default_cache_compat_rev")]
    pub tokenizer_rev: String,
}

fn default_eos_token_id() -> u32 {
    151_643
}
fn default_rope_table_max_seq_len() -> usize {
    8192
}
fn default_gpu_max_seq_len() -> usize {
    2048
}
fn default_cache_compat_rev() -> String {
    "none".to_string()
}

impl Default for ModelInferenceConfig {
    fn default() -> Self {
        Self {
            eos_token_id: default_eos_token_id(),
            rope_table_max_seq_len: default_rope_table_max_seq_len(),
            gpu_max_seq_len: default_gpu_max_seq_len(),
            base_model_rev: default_cache_compat_rev(),
            tokenizer_rev: default_cache_compat_rev(),
        }
    }
}

impl ModelInferenceConfig {
    pub fn load(model_dir: &Path) -> Self {
        Self::load_recording(model_dir, None)
    }

    fn load_recording(
        model_dir: &Path,
        mut report: Option<&mut Option<lattice_weights::consumed::ConsumedBytes>>,
    ) -> Self {
        let path = model_dir.join("inference_config.json");
        let mut cfg = match std::fs::read_to_string(&path) {
            Ok(text) => {
                if let Some(slot) = report.as_mut() {
                    **slot = Some(lattice_weights::consumed::ConsumedBytes::capture(
                        text.as_bytes(),
                        "inference_config.json",
                        &mut |_| {},
                    ));
                }
                match serde_json::from_str::<Self>(&text) {
                    Ok(cfg) => cfg,
                    Err(e) => {
                        lattice_inference_core::warn!(
                            path = %path.display(),
                            error = %e,
                            "failed to parse inference_config.json, using defaults"
                        );
                        Self::default()
                    }
                }
            }
            Err(_) => Self::default(),
        };

        // An explicit value in inference_config.json always wins; only derive
        // a real revision when the field is still at the "unset" sentinel, so
        // the manifest compat check in `cache_load` is non-vacuous by default
        // instead of comparing "none" == "none" on every real deployment.
        if cfg.base_model_rev == default_cache_compat_rev()
            && let Some(rev) = derive_base_model_rev(model_dir)
        {
            cfg.base_model_rev = rev;
        }
        if cfg.tokenizer_rev == default_cache_compat_rev()
            && let Some(rev) = derive_cache_compat_rev(&model_dir.join("tokenizer.json"))
        {
            cfg.tokenizer_rev = rev;
        }

        cfg
    }
}

/// Derive a short, stable revision tag from a file's contents:
/// `sha256:<first 16 hex chars of the file's SHA-256>`. Used to give
/// `base_model_rev`/`tokenizer_rev` a real, content-addressed value when
/// `inference_config.json` does not set one explicitly. Returns `None` if the
/// file is missing or unreadable — callers must leave the field at its
/// existing sentinel in that case, since a missing derivation source is not a
/// construction failure.
fn derive_cache_compat_rev(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let full_hex = embedding_cache_sha256_hex(&bytes);
    Some(format!("sha256:{}", &full_hex[..16]))
}

/// Number of bytes sampled from the head and tail of a weight shard larger
/// than [`WEIGHT_FINGERPRINT_INLINE_CAP`] when folding it into
/// `derive_base_model_rev`.
const WEIGHT_FINGERPRINT_SAMPLE_LEN: u64 = 1024 * 1024; // 1 MiB
/// Weight shards at or under this size are hashed in full; larger shards are
/// hashed via [`WEIGHT_FINGERPRINT_SAMPLE_LEN`]-byte head/tail samples only,
/// so `derive_base_model_rev` never reads a whole multi-GB checkpoint shard.
const WEIGHT_FINGERPRINT_INLINE_CAP: u64 = 2 * 1024 * 1024; // 2 MiB

/// Resolve the model directory's weight shard filenames for
/// `derive_base_model_rev`, in the same precedence order the weight loader
/// itself uses: a single `model.safetensors` if present — matching
/// `QwenModel::from_directory`, which takes the single-file path first when
/// both a single file and a sharded index exist — else a sharded
/// `model.safetensors.index.json` if present (its `weight_map` values,
/// deduplicated and lexically sorted so the fingerprint is stable regardless
/// of key iteration order), else no weight files (config-only derivation).
fn resolve_weight_fingerprint_files(dir: &Path) -> Vec<String> {
    if dir.join("model.safetensors").is_file() {
        return vec!["model.safetensors".to_string()];
    }
    let index_path = dir.join("model.safetensors.index.json");
    if let Ok(index_bytes) = std::fs::read(&index_path)
        && let Ok(index_json) = serde_json::from_slice::<serde_json::Value>(&index_bytes)
        && let Some(weight_map) = index_json.get("weight_map").and_then(|v| v.as_object())
    {
        let files: std::collections::BTreeSet<String> = weight_map
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        if !files.is_empty() {
            return files.into_iter().collect();
        }
    }
    Vec::new()
}

/// Fold one weight shard's filename, byte length, and boundary-sampled
/// content into `hasher`, as part of `derive_base_model_rev`. Shards at or
/// under [`WEIGHT_FINGERPRINT_INLINE_CAP`] are hashed whole; larger shards
/// are hashed via their first and last [`WEIGHT_FINGERPRINT_SAMPLE_LEN`]
/// bytes only. Uses buffered/seeked reads throughout — never loads a whole
/// multi-GB shard into memory.
fn fold_weight_file_into_hasher(
    hasher: &mut Sha256,
    dir: &Path,
    file_name: &str,
) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};

    // Index-declared shard names are untrusted checkpoint content (#1069);
    // a containment failure degrades to the config-only derivation via this
    // function's existing error path, same as any other unreadable shard.
    let path = lattice_weights::contained_shard_path(dir, file_name)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))?;
    let opened = lattice_weights::mmap_trust::open_regular_file_no_hang(&path)
        .map_err(std::io::Error::other)?;
    let mut file = std::io::BufReader::new(opened);
    let len = file.get_ref().metadata()?.len();

    hasher.update(file_name.as_bytes());
    hasher.update(len.to_le_bytes());

    if len <= WEIGHT_FINGERPRINT_INLINE_CAP {
        let mut buf = Vec::with_capacity(len as usize);
        file.read_to_end(&mut buf)?;
        hasher.update(&buf);
        return Ok(());
    }

    let sample_len = WEIGHT_FINGERPRINT_SAMPLE_LEN as usize;
    let mut head = vec![0u8; sample_len];
    file.read_exact(&mut head)?;
    hasher.update(&head);

    file.seek(SeekFrom::Start(len - WEIGHT_FINGERPRINT_SAMPLE_LEN))?;
    let mut tail = vec![0u8; sample_len];
    file.read_exact(&mut tail)?;
    hasher.update(&tail);

    Ok(())
}

/// Derive `base_model_rev` from `config.json` plus a boundary-sampled
/// fingerprint of the model directory's weight files, so two checkpoints
/// that share `config.json` (and `tokenizer.json`) but differ in weights —
/// e.g. a HF re-upload that fixes weights but leaves config unchanged —
/// derive distinct revisions instead of an identical one that would let a
/// stale embedding cache pass the `cache_load` compat check.
///
/// This is a **boundary-sampled revision fingerprint, not an
/// adversarial-collision-resistant content hash**: for each resolved weight
/// shard (see [`resolve_weight_fingerprint_files`]) it folds in the shard's
/// filename, byte length, and first/last 1 MiB of content, not every byte
/// of every shard. It is designed to detect checkpoint revision drift,
/// including weight-only updates, cheaply — it is not designed to resist a
/// file crafted to preserve this fingerprint while corrupting unsampled
/// bytes. The integrity boundary for the cache payload itself remains
/// `payload_sha256` in the embedding cache manifest, which does hash every
/// payload byte.
///
/// Returns `None` only when `config.json` itself is missing or unreadable
/// (mirroring `derive_cache_compat_rev`), in which case the caller leaves
/// `base_model_rev` at its existing sentinel. A read failure partway
/// through a weight file degrades gracefully to the config-only derivation
/// (`derive_cache_compat_rev`) rather than failing `ModelInferenceConfig`
/// construction.
fn derive_base_model_rev(dir: &Path) -> Option<String> {
    let config_path = dir.join("config.json");
    let config_bytes = std::fs::read(&config_path).ok()?;

    let weight_files = resolve_weight_fingerprint_files(dir);

    let mut hasher = Sha256::new();
    hasher.update(&config_bytes);

    for file_name in &weight_files {
        if fold_weight_file_into_hasher(&mut hasher, dir, file_name).is_err() {
            return derive_cache_compat_rev(&config_path);
        }
    }

    let hex = lattice_inference_core::hex_lower(&hasher.finalize());
    Some(format!("sha256:{}", &hex[..16]))
}

#[derive(Clone, Copy)]
enum ForwardStage {
    Embedding,
    PreNorm,
    Qkv,
    QkNorm,
    Rope,
    Attention,
    Output,
    PostNorm,
    Ffn,
    FinalNorm,
}

trait ForwardObserver {
    type Stamp;
    type Output;

    fn start(&self) -> Self::Stamp;
    #[inline]
    fn record(&mut self, _stage: ForwardStage, _stamp: Self::Stamp) {}
    #[inline]
    fn layer_finished(&mut self, _hidden: &[f32]) {}
    /// Applies the final RMSNorm to every row this observer's output reads. An observer whose
    /// output does not read the final hidden state may skip it; its caller then owns the norm.
    fn final_norm(&self, hidden: &mut [f32], weight: &[f32], hidden_size: usize, eps: f32) {
        rms_norm(hidden, weight, hidden_size, eps);
    }
    fn finish(self, hidden: &[f32]) -> Self::Output;
}

struct NoopObserver;

impl ForwardObserver for NoopObserver {
    type Stamp = ();
    type Output = Vec<f32>;

    #[inline]
    fn start(&self) {}

    #[inline]
    fn finish(self, hidden: &[f32]) -> Self::Output {
        hidden.to_vec()
    }
}

/// Keeps each layer's final-token row before the final norm; the caller normalizes the rows.
struct LayerObserver {
    hidden_size: usize,
    layers: Vec<Vec<f32>>,
}

impl ForwardObserver for LayerObserver {
    type Stamp = ();
    type Output = Vec<Vec<f32>>;

    #[inline]
    fn start(&self) {}

    fn layer_finished(&mut self, hidden: &[f32]) {
        self.layers
            .push(hidden[hidden.len() - self.hidden_size..].to_vec());
    }

    #[inline]
    fn final_norm(&self, _hidden: &mut [f32], _weight: &[f32], _hidden_size: usize, _eps: f32) {}

    fn finish(self, _hidden: &[f32]) -> Self::Output {
        self.layers
    }
}

struct TimingObserver<'a> {
    timings: &'a mut ProfileTimings,
    layers: Vec<LayerTimings>,
    current: LayerTimings,
}

impl ForwardObserver for TimingObserver<'_> {
    type Stamp = Instant;
    type Output = (Vec<f32>, Vec<LayerTimings>);

    #[inline]
    fn start(&self) -> Instant {
        Instant::now()
    }

    fn record(&mut self, stage: ForwardStage, stamp: Instant) {
        let elapsed = stamp.elapsed().as_micros() as u64;
        match stage {
            ForwardStage::Embedding => self.timings.embed_lookup_us = elapsed,
            ForwardStage::PreNorm => self.current.pre_norm_us = elapsed,
            ForwardStage::Qkv => self.current.qkv_proj_us = elapsed,
            ForwardStage::QkNorm => self.current.qk_norm_us = elapsed,
            ForwardStage::Rope => self.current.rope_us = elapsed,
            ForwardStage::Attention => self.current.attention_us = elapsed,
            ForwardStage::Output => self.current.o_proj_us = elapsed,
            ForwardStage::PostNorm => self.current.post_norm_us = elapsed,
            ForwardStage::Ffn => self.current.ffn_us = elapsed,
            ForwardStage::FinalNorm => self.timings.final_norm_us = elapsed,
        }
    }

    fn layer_finished(&mut self, _hidden: &[f32]) {
        self.layers.push(std::mem::take(&mut self.current));
    }

    fn finish(self, hidden: &[f32]) -> Self::Output {
        (hidden.to_vec(), self.layers)
    }
}

/// Pre-allocated buffers for the forward pass, reused across calls.
/// Buffers grow monotonically — allocate larger if needed, never shrink.
#[derive(Default)]
struct ForwardBuffers {
    hidden: Vec<f32>,
    residual: Vec<f32>,
    // Once scattered, a projection can give its storage to the next output.
    projected: Vec<f32>,
    scattered: Vec<f32>,
    gqa_scratch: GqaScratch,
    // Widening scratch for matrices held as bf16 bits; unused by the f32 store.
    bf16_scratch: Bf16MatmulScratch,
}

impl ForwardBuffers {
    fn ensure_capacity(&mut self, seq_len: usize, attention_len: usize, cfg: &QwenConfig) {
        let hidden = cfg.hidden_size;
        let width = (cfg.q_dim() + 2 * cfg.kv_dim()).max(2 * cfg.intermediate_size);

        let resize = |buf: &mut Vec<f32>, needed: usize| {
            if buf.len() < needed {
                buf.resize(needed, 0.0);
            }
        };

        resize(&mut self.hidden, seq_len * hidden);
        resize(&mut self.residual, seq_len * hidden);
        resize(&mut self.projected, seq_len * width.max(hidden));
        resize(&mut self.scattered, seq_len * width);
        self.gqa_scratch.reserve_for(
            attention_len,
            GqaConfig {
                num_heads: cfg.num_attention_heads,
                num_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
            },
        );
    }
}

/// Maximum number of cached embeddings. 10K × 1024d × 4B = ~40MB.
///
/// Two policies apply at the cap. [`QwenModel::cache_load`] refuses a file whose merge would
/// take the cache past the cap and leaves the cache unchanged. An insert from encoding at the
/// cap clears the whole cache first ([`insert_flushing_at_cap`]), so encoding never fails on a
/// full cache.
const EMBEDDING_CACHE_CAP: usize = 10_000;

/// Inserts an encoded result, clearing the whole cache first when it is at
/// [`EMBEDDING_CACHE_CAP`].
fn insert_flushing_at_cap(
    cache: &mut HashMap<u64, EmbeddingCacheEntry>,
    key: u64,
    entry: EmbeddingCacheEntry,
) {
    if cache.len() >= EMBEDDING_CACHE_CAP {
        cache.clear();
    }
    cache.insert(key, entry);
}

/// Token budget of one packed forward in [`QwenModel::encode_batch`]. It bounds the
/// size of each pack's forward buffers; a single text longer than the budget runs as a pack
/// of one. A Metal pass lowers it to the rows its buffers hold. The value is not yet tuned.
const PACKED_FORWARD_MAX_TOKENS: usize = 1024;

#[cfg(test)]
thread_local! {
    /// Token count of each packed forward run on this thread, in order, for tests.
    static PACKED_FORWARD_TOKENS: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Packed forwards on this thread that the Metal pass completed, for tests.
    static METAL_PACKED_FORWARDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    static CACHE_TEST_KEY_OVERRIDE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    static CACHE_TEST_KEY_USES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CACHE_TEST_SERIAL_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CACHE_TEST_BATCH_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
/// Embedding cache file magic, identifying the versioned manifest format
/// below. Distinguishes governed cache files from the pre-manifest raw
/// record stream, which is now rejected rather than silently parsed.
const EMBEDDING_CACHE_MAGIC: &[u8; 8] = b"LQECACHE";
/// Current embedding cache manifest format version.
const EMBEDDING_CACHE_VERSION: u32 = 2;
// Older readers ignore unknown JSON fields, but refuse unknown versions.
const ORDERED_L2_CACHE_VERSION: u32 = 3;
/// Upper bound on the manifest header length, rejected before JSON parsing
/// so a corrupt or hostile `manifest_len` cannot drive an oversized read.
const EMBEDDING_CACHE_MANIFEST_CAP: u32 = 64 * 1024;

/// Process-global counter folded into `cache_save`'s temp file name so two
/// threads in the same process (e.g. two `NativeEmbeddingService` instances
/// sharing a global cache path) never race on the same `<name>.tmp.<pid>`
/// path — the previous PID-only name was unique across processes but not
/// within one, letting concurrent saves overwrite or rename over each
/// other's temp file.
static EMBEDDING_CACHE_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bound on retries when a `<name>.tmp.<pid>.<seq>` path unexpectedly
/// already exists (e.g. a leftover from a killed process that reused a PID
/// and hit the same sequence number). `cache_save` fails closed rather than
/// looping forever once this many attempts collide.
const EMBEDDING_CACHE_TMP_MAX_ATTEMPTS: u32 = 16;

/// Integrity and compatibility manifest embedded in the embedding cache
/// file header, mirroring the LoRA adapter manifest pattern
/// (`crates/tune/src/lora/manifest.rs`): a content hash plus compatibility
/// fields checked before any cache record is trusted.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct EmbeddingCacheManifest {
    version: u32,
    payload_sha256: String,
    base_model_rev: String,
    tokenizer_rev: String,
    embedding_dim: usize,
    entry_count: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct EmbeddingCacheEntry {
    token_ids_sha256: [u8; 32],
    embedding: Vec<f32>,
}

/// Evidence retained from a successful Qwen directory load.
#[derive(Debug, Clone)]
#[doc(hidden)]
pub struct QwenFullLoadReport {
    /// Exact model configuration bytes, or none for the builtin fallback.
    pub config: Option<lattice_weights::consumed::ConsumedBytes>,
    /// Exact inference configuration bytes, if read successfully.
    pub inference_config: Option<lattice_weights::consumed::ConsumedBytes>,
    /// Name, size and digest of each tokenizer source file, in read order.
    pub tokenizer_inputs: Vec<(String, lattice_weights::consumed::ConsumedBytes)>,
    /// Tokenizer format and resolved settings from the successful load.
    pub tokenizer: lattice_tokenizer::common::TokenizerSelection,
    /// Evidence for a single-file checkpoint, if selected.
    pub single: Option<lattice_weights::consumed::ConsumedSafetensors>,
    /// Evidence for the parsed sharded index and opened shards, if selected.
    pub sharded: Option<lattice_weights::f32_weights::ShardedFullReport>,
}

/// Backend that produced a particular uncached Qwen embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub enum QwenEmbeddingBackend {
    /// CPU transformer forward.
    Cpu,
    /// Metal transformer forward.
    Metal,
}

/// **Unstable**: Qwen3-Embedding model loaded for inference; internal architecture under active development.
///
/// Uses the same self-referential mmap pattern as BertModel — see BertModel
/// docs for the safety argument. Field order is critical: weights before backing.
pub struct QwenModel {
    config: QwenConfig,
    full_load_report: Option<QwenFullLoadReport>,
    inference_config: ModelInferenceConfig,
    tokenizer: Box<dyn Tokenizer>,
    rope: RopeTable,
    output_dim: Option<usize>,
    normalization: Normalization,
    /// Reusable forward-pass buffers. Mutex for Sync (uncontended lock ~25ns).
    buffers: Mutex<ForwardBuffers>,
    /// The primary hash selects a slot; SHA-256 token identity decides a hit.
    cache: Mutex<HashMap<u64, EmbeddingCacheEntry>>,
    /// Optional Metal GPU forward pass. When available, transformer layers run on GPU
    /// while embedding lookup and pooling stay on CPU.
    metal: Option<Mutex<MetalForwardPass>>,
    // Both fields are `ManuallyDrop` so that `Drop for QwenModel` can enforce
    // explicit drop order: `metal`, then `weights`, then `_storage`. This is independent of
    // field declaration order — a reorder cannot cause use-after-free.
    weights: ManuallyDrop<ModelWeights>,
    _storage: ManuallyDrop<SafetensorsStorage>,
    cpu_weight_load_report: CpuWeightLoadReport,
}

/// The weights the forward reads, in the store the model was loaded in.
enum ModelWeights {
    /// f32 views into the owner kept in `QwenModel::_storage`.
    F32(QwenWeights<'static>),
    /// The bf16 store owns its weights; `_storage` is empty.
    Bf16(Box<weight_loading::Bf16StoreWeights>),
}

impl ModelWeights {
    fn embed_tokens(&self) -> EmbeddingTable<'_> {
        match self {
            Self::F32(weights) => weights.embed_tokens,
            Self::Bf16(store) => store.embed_tokens(),
        }
    }

    fn final_norm(&self) -> &[f32] {
        match self {
            Self::F32(weights) => weights.norm_weight.data,
            Self::Bf16(store) => store.final_norm(),
        }
    }
}

/// The weights one directory load read, in the store it was asked for.
enum LoadedWeights {
    F32(Box<weight_loading::OwnedQwenWeights>),
    Bf16(Box<weight_loading::Bf16StoreWeights>),
}

impl LoadedWeights {
    fn read<S: weight_loading::ProjectionSource + ?Sized>(
        source: &mut S,
        config: &QwenConfig,
        store: CpuWeightStore,
    ) -> Result<(Self, CpuWeightLoadReport), InferenceError> {
        match store {
            CpuWeightStore::F32 => {
                let (owned, report) = weight_loading::read_owned_weights(
                    source,
                    config.num_hidden_layers,
                    config.hidden_size,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                    config.intermediate_size,
                )?;
                Ok((Self::F32(Box::new(owned)), report))
            }
            CpuWeightStore::Bf16 => {
                let (weights, report) = weight_loading::read_bf16_store_weights(
                    source,
                    config.num_hidden_layers,
                    config.hidden_size,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                    config.intermediate_size,
                )?;
                lattice_inference_core::info!(
                    projection_bytes = weights.projection_bytes(),
                    "Qwen3 layer matrices read for the bf16 CPU weight store"
                );
                Ok((Self::Bf16(Box::new(weights)), report))
            }
        }
    }
}

/// A matrix the CPU forward multiplies, borrowed from the store the model was loaded in.
#[derive(Clone, Copy)]
enum CpuMatrix<'a> {
    F32(&'a [f32]),
    Held(&'a WeightMatrix),
}

impl CpuMatrix<'_> {
    #[inline]
    fn matmul_bt(
        self,
        a: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        scratch: &mut Bf16MatmulScratch,
    ) {
        match self {
            Self::F32(w) => matmul_bt(a, w, c, m, k, n),
            Self::Held(w) => w.matmul_bt(a, c, m, k, n, scratch),
        }
    }
}

/// The weights one layer of the CPU forward reads.
struct CpuLayer<'a> {
    input_ln: &'a [f32],
    post_ln: &'a [f32],
    q_norm: &'a [f32],
    k_norm: &'a [f32],
    qkv: CpuMatrix<'a>,
    o: CpuMatrix<'a>,
    gate_up: CpuMatrix<'a>,
    down: CpuMatrix<'a>,
}

/// Validated input for repeatable CPU embedding forwards in benchmark tooling.
#[doc(hidden)]
pub struct PreparedCpuEmbedding<'model> {
    model: &'model QwenModel,
    token_ids: Vec<u32>,
}

impl PreparedCpuEmbedding<'_> {
    /// Unpadded IDs, including EOS, consumed by the forward pass.
    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    /// Runs a fresh CPU forward and returns its final hidden row before embedding normalization.
    pub fn forward_cpu(&self) -> Vec<f32> {
        self.model.forward_cpu_embedding_row(&self.token_ids)
    }
}

impl Drop for QwenModel {
    fn drop(&mut self) {
        // The Metal pass binds the projection storage owned by `_storage` in place,
        // so it is released before that storage.
        self.metal = None;
        // SAFETY: under the f32 store `weights` holds slice references into the data owned
        // by `_storage`. We drop `weights` first to release those references, then drop
        // `_storage`.
        // Using `ManuallyDrop` here makes this ordering explicit and independent of
        // field declaration order — a future field reorder cannot cause use-after-free.
        unsafe {
            ManuallyDrop::drop(&mut self.weights);
            ManuallyDrop::drop(&mut self._storage);
        }
    }
}

/// Fail-closed row finalization retained for the diagnostic baseline and its C1 controls.
#[cfg(test)]
fn causal_softmax_row(row: &mut [f32], qi: usize, scale: f32) {
    for (ki, v) in row.iter_mut().enumerate() {
        if ki > qi {
            *v = f32::NEG_INFINITY;
        } else {
            *v *= scale;
        }
    }
    let (max_val, any_nan) = lattice_compute::attention::softmax_row::row_max_and_any_nan(row);
    if lattice_compute::attention::softmax_row::row_fails_closed_pre_exp(max_val, any_nan) {
        row.fill(0.0);
        return;
    }
    let mut sum = 0.0f32;
    for v in row.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    lattice_compute::attention::softmax_row::finalize_row(row, sum);
}

/// The id sequence `QwenModel` embeds for one tokenizer result, with its token counts.
///
/// A tokenizer that already ended the sequence with `eos` is used as is; otherwise the model
/// appends `eos`, or overwrites the last token with it when the sequence already fills
/// `max_len`. `embedded` is the length of the ids built here, and `before_truncation` is the
/// tokenizer's pre-truncation length plus the end token when the model had to supply it.
fn embedding_sequence(
    input: &TokenizedInput,
    max_len: usize,
    eos: u32,
) -> (Vec<u32>, EmbeddingTokenCounts) {
    let mut ids: Vec<u32> = input.input_ids[..input.real_length].to_vec();

    // Only append EOS if the tokenizer has not already done so. Qwen3's
    // tokenizer.json post_processor (TemplateProcessing) appends <|endoftext|>
    // automatically; a second append would pool from a spurious extra EOS
    // token instead of the real last-content token, causing embedding divergence.
    let tokenizer_ended = ids.last() == Some(&eos);
    if !tokenizer_ended {
        if ids.len() < max_len {
            ids.push(eos);
        } else if let Some(last) = ids.last_mut() {
            *last = eos;
        }
    }

    let counts = EmbeddingTokenCounts {
        before_truncation: input.pre_truncation_len + usize::from(!tokenizer_ended),
        embedded: ids.len(),
    };
    (ids, counts)
}

fn effective_context_len(
    config: &QwenConfig,
    inference_config: &ModelInferenceConfig,
    tokenizer_max_seq_len: usize,
) -> Result<usize, InferenceError> {
    let max_context = config
        .max_position_embeddings
        .min(inference_config.rope_table_max_seq_len)
        .min(tokenizer_max_seq_len);
    if max_context == 0 {
        return Err(InferenceError::InvalidInput(format!(
            "Qwen effective context must be non-zero: max_position_embeddings={}, \
             rope_table_max_seq_len={}, tokenizer_max_seq_len={tokenizer_max_seq_len}",
            config.max_position_embeddings, inference_config.rope_table_max_seq_len
        )));
    }
    Ok(max_context)
}

impl QwenModel {
    /// **Unstable**: load Qwen3 model from a local directory; path convention may change.
    ///
    /// Single-file and sharded checkpoints validate every accessed tensor
    /// before `Self` is assembled. If loading fails partway through the
    /// checkpoint, local backing and fused-weight state are dropped and no
    /// partially built model is returned.
    pub fn from_directory(dir: &Path) -> Result<Self, InferenceError> {
        Self::load_directory(dir, false, true, CpuWeightStore::F32)
    }

    /// **Unstable**: load like [`Self::from_directory`], holding the CPU forward's matrices in
    /// `store`.
    ///
    /// [`CpuWeightStore::Bf16`] holds each layer's four multiplied matrices (fused Q/K/V,
    /// output, fused gate/up, down) as their BF16 bits when the checkpoint stores them as BF16,
    /// which halves their resident bytes and adds a widening pass to every product. It is a
    /// CPU-only store: a build with Metal support refuses it unless `LATTICE_NO_GPU` is set,
    /// and [`Self::weights`] returns an error for a model loaded in it.
    pub fn from_directory_with_cpu_weight_store(
        dir: &Path,
        store: CpuWeightStore,
    ) -> Result<Self, InferenceError> {
        Self::load_directory(dir, false, true, store)
    }

    /// Load with Full reports from the inputs consumed by this successful load.
    #[doc(hidden)]
    pub fn from_directory_with_full_report(dir: &Path) -> Result<Self, InferenceError> {
        Self::load_directory(dir, true, true, CpuWeightStore::F32)
    }

    /// Loads a local checkpoint fixture without initializing a Metal backend.
    #[cfg(feature = "test-utils")]
    #[doc(hidden)]
    pub fn load_cpu_fixture(dir: &Path) -> Result<Self, InferenceError> {
        Self::load_directory(dir, false, false, CpuWeightStore::F32)
    }

    /// Loads a local checkpoint fixture in `store` without initializing a Metal backend.
    #[cfg(feature = "test-utils")]
    #[doc(hidden)]
    pub fn load_cpu_fixture_with_cpu_weight_store(
        dir: &Path,
        store: CpuWeightStore,
    ) -> Result<Self, InferenceError> {
        Self::load_directory(dir, false, false, store)
    }

    fn load_directory(
        dir: &Path,
        reporting: bool,
        allow_metal: bool,
        store: CpuWeightStore,
    ) -> Result<Self, InferenceError> {
        // The bf16 store has no Metal path: refuse before reading any tensor.
        if store == CpuWeightStore::Bf16
            && allow_metal
            && cfg!(all(target_os = "macos", feature = "metal-gpu"))
            && !lattice_model_io::env_switch_enabled("LATTICE_NO_GPU")
        {
            return Err(InferenceError::InvalidInput(
                "the bf16 CPU weight store is CPU-only, and this build runs the Qwen3 layers on \
                 Metal: load with CpuWeightStore::F32, or set LATTICE_NO_GPU=1 to run them on \
                 the CPU"
                    .into(),
            ));
        }
        let mut tokenizer_inputs = Vec::new();
        let (tokenizer, tokenizer_selection) = if reporting {
            let (tokenizer, selection) =
                lattice_tokenizer::common::load_tokenizer_observed(dir, &mut |name, bytes| {
                    let report =
                        lattice_weights::consumed::ConsumedBytes::capture(bytes, name, &mut |_| {});
                    tokenizer_inputs.push((name.to_string(), report));
                })?;
            (tokenizer, Some(selection))
        } else {
            (load_tokenizer(dir)?, None)
        };
        let mut inference_input = None;
        let inference_config = if reporting {
            ModelInferenceConfig::load_recording(dir, Some(&mut inference_input))
        } else {
            ModelInferenceConfig::load(dir)
        };

        let model_path = dir.join("model.safetensors");
        let index_path = dir.join("model.safetensors.index.json");

        let config_path = dir.join("config.json");
        let mut config_input = None;
        let config = if config_path.exists() {
            let text = std::fs::read_to_string(&config_path)?;
            let config = QwenConfig::from_json_str(&text)?;
            if reporting {
                config_input = Some(lattice_weights::consumed::ConsumedBytes::capture(
                    text.as_bytes(),
                    "config.json",
                    &mut |_| {},
                ));
            }
            config
        } else if is_qwen3_embedding_0_6b_dir(dir) {
            QwenConfig::qwen3_embedding_0_6b()
        } else {
            return Err(InferenceError::Inference(format!(
                "config.json not found in {} — required for non-0.6B models",
                dir.display()
            )));
        };

        let max_context =
            effective_context_len(&config, &inference_config, tokenizer.max_seq_len())?;
        let gpu_max_seq_len = inference_config.gpu_max_seq_len.min(max_context);

        let mut single_report = None;
        let mut sharded_report = None;
        let loaded = if model_path.exists() {
            let mut file = if reporting {
                let (file, report) = SafetensorsFile::open_with_report(
                    &model_path,
                    "model.safetensors",
                    lattice_weights::consumed::WeightDigestMode::Full,
                    &mut |_| {},
                )?;
                single_report = Some(report);
                file
            } else {
                SafetensorsFile::open(&model_path)?
            };
            // The file is dropped once its tensors are moved into the owner, so its
            // mapping does not stay resident beside the f32 weights.
            LoadedWeights::read(&mut file, &config, store)?
        } else if index_path.exists() {
            lattice_inference_core::info!(
                index = %index_path.display(),
                "Loading sharded safetensors checkpoint"
            );
            let mut sharded = if reporting {
                ShardedSafetensors::open_index_with_full_report(&index_path)?
            } else {
                ShardedSafetensors::open_index(&index_path)?
            };
            let loaded = LoadedWeights::read(&mut sharded, &config, store)?;
            sharded_report = sharded.full_report().cloned();
            loaded
        } else {
            return Err(InferenceError::ModelNotFound(format!(
                "missing model.safetensors or model.safetensors.index.json in {}",
                dir.display()
            )));
        };

        let (loaded, cpu_weight_load_report) = loaded;
        lattice_inference_core::info!("{cpu_weight_load_report}");
        let embed_rows = match &loaded {
            LoadedWeights::F32(storage) => storage.assemble_borrowed_weights().embed_tokens.rows(),
            LoadedWeights::Bf16(store) => store.embed_tokens().rows(),
        };
        if embed_rows != config.vocab_size {
            return Err(InferenceError::InvalidInput(format!(
                "Qwen embed_tokens rows {embed_rows} do not match config vocab_size {}",
                config.vocab_size
            )));
        }

        let metal = if !allow_metal {
            None
        } else if lattice_model_io::env_switch_enabled("LATTICE_NO_GPU") {
            lattice_inference_core::info!("Metal GPU disabled by LATTICE_NO_GPU env var");
            None
        } else if let LoadedWeights::F32(storage) = &loaded {
            // SAFETY: the pass binds `storage`'s projection memory in place. The box
            // moves into `_storage` below without moving that memory, nothing writes
            // it after load, and `Drop` releases `metal` before `_storage`.
            match unsafe { MetalForwardPass::with_owned_weights(&config, storage, gpu_max_seq_len) }
            {
                Ok(m) => {
                    lattice_inference_core::info!(
                        max_seq_len = gpu_max_seq_len,
                        "Metal GPU forward pass enabled"
                    );
                    Some(Mutex::new(m))
                }
                Err(e) => {
                    lattice_inference_core::debug!("Metal GPU not available, using CPU: {e}");
                    None
                }
            }
        } else {
            // A bf16 store load reaches here only on a build without Metal support.
            None
        };

        let (weights, storage) = match loaded {
            LoadedWeights::F32(storage) => {
                // SAFETY: The boxed owner holds the data these views borrow. Moving the box
                // into `_storage` does not move that data, and `Drop` releases `weights`
                // before `_storage`, independent of field order.
                let views: QwenWeights<'static> =
                    unsafe { std::mem::transmute(storage.assemble_borrowed_weights()) };
                (ModelWeights::F32(views), Some(storage))
            }
            LoadedWeights::Bf16(store) => (ModelWeights::Bf16(store), None),
        };

        let rope = RopeTable::new(config.head_dim, max_context, config.rope_theta);

        Ok(Self {
            config,
            full_load_report: tokenizer_selection.map(|tokenizer| QwenFullLoadReport {
                config: config_input,
                inference_config: inference_input,
                tokenizer_inputs,
                tokenizer,
                single: single_report,
                sharded: sharded_report,
            }),
            inference_config,
            tokenizer,
            rope,
            output_dim: None,
            normalization: Normalization::L2,
            buffers: Mutex::default(),
            cache: Mutex::new(HashMap::with_capacity(1024)),
            metal,
            weights: ManuallyDrop::new(weights),
            _storage: ManuallyDrop::new(storage),
            cpu_weight_load_report,
        })
    }

    /// **Unstable**: load from the default cache, downloading if absent.
    pub fn from_pretrained(model_name: &str) -> Result<Self, InferenceError> {
        let cache_dir = lattice_model_io::default_cache_dir()?;
        let model_dir = ensure_model_files(model_name, &cache_dir)?;
        Self::from_directory(&model_dir)
    }

    /// Selects ordered binary64 normalization before wrapping the loaded model.
    pub fn with_ordered_l2(mut self) -> Self {
        if self.normalization != Normalization::L2OrderedF64V1 {
            self.cache_clear();
            self.normalization = Normalization::L2OrderedF64V1;
        }
        self
    }

    /// Normalization used by this model and its embedding space identity.
    pub fn normalization(&self) -> Normalization {
        self.normalization
    }

    fn cache_version(&self) -> u32 {
        if self.normalization == Normalization::L2OrderedF64V1 {
            ORDERED_L2_CACHE_VERSION
        } else {
            EMBEDDING_CACHE_VERSION
        }
    }

    /// **Unstable**: set Matryoshka output truncation dimension.
    ///
    /// Widths above the hidden size select the full vector. Changing the
    /// effective setting clears cached embeddings. Repeating it preserves them.
    pub fn set_output_dim(&mut self, dim: Option<usize>) {
        let dim = dim.map(|width| width.min(self.config.hidden_size));
        if self.output_dim != dim {
            self.output_dim = dim;
            self.cache_clear();
        }
    }

    /// **Unstable**: access the model configuration.
    pub fn config(&self) -> &QwenConfig {
        &self.config
    }

    /// Full evidence for the successful directory load, when requested.
    #[doc(hidden)]
    pub fn full_load_report(&self) -> Option<&QwenFullLoadReport> {
        self.full_load_report.as_ref()
    }

    /// Effective inference configuration after defaults and overrides.
    #[doc(hidden)]
    pub fn effective_inference_config(&self) -> &ModelInferenceConfig {
        &self.inference_config
    }

    /// **Unstable**: access the tokenizer.
    pub fn tokenizer(&self) -> &dyn Tokenizer {
        self.tokenizer.as_ref()
    }

    /// **Unstable**: access the model's f32 weights, for lm_head weight tying or to build
    /// another backend's copy of them.
    ///
    /// # Errors
    ///
    /// [`InferenceError::InvalidInput`], naming the f32 store, for a model loaded with
    /// [`CpuWeightStore::Bf16`]: that store holds the layer matrices as BF16 bits, so it has
    /// no f32 views to lend. A model loaded with [`CpuWeightStore::F32`] (every constructor
    /// but [`Self::from_directory_with_cpu_weight_store`]) always returns `Ok`.
    pub fn weights(&self) -> Result<&QwenWeights<'_>, InferenceError> {
        match &*self.weights {
            ModelWeights::F32(weights) => Ok(weights),
            ModelWeights::Bf16(_) => Err(InferenceError::InvalidInput(
                "this Qwen3 model was loaded with the bf16 CPU weight store, which holds its layer \
                 matrices as BF16 bits and has no f32 weights to lend: load it with \
                 CpuWeightStore::F32 to read them"
                    .into(),
            )),
        }
    }

    /// **Unstable**: the store the CPU forward holds its matrices in, and how the load held
    /// each tensor it read. Its `Display` is the line the load logs.
    pub fn cpu_weight_load_report(&self) -> &CpuWeightLoadReport {
        &self.cpu_weight_load_report
    }

    /// The weights layer `index` of the CPU forward reads, from the store the model holds.
    fn cpu_layer(&self, index: usize) -> CpuLayer<'_> {
        match &*self.weights {
            ModelWeights::Bf16(store) => {
                let p = &store.projections[index];
                CpuLayer {
                    input_ln: &store.input_ln[index],
                    post_ln: &store.post_ln[index],
                    q_norm: &store.q_norm[index],
                    k_norm: &store.k_norm[index],
                    qkv: CpuMatrix::Held(&p.qkv),
                    o: CpuMatrix::Held(&p.o),
                    gate_up: CpuMatrix::Held(&p.gate_up),
                    down: CpuMatrix::Held(&p.down),
                }
            }
            ModelWeights::F32(weights) => {
                let layer = &weights.layers[index];
                CpuLayer {
                    input_ln: layer.input_layernorm_weight.data,
                    post_ln: layer.post_attention_layernorm_weight.data,
                    q_norm: layer.q_norm_weight.data,
                    k_norm: layer.k_norm_weight.data,
                    qkv: CpuMatrix::F32(&layer.fused_qkv),
                    o: CpuMatrix::F32(layer.o_proj_weight.data),
                    gate_up: CpuMatrix::F32(&layer.fused_gate_up),
                    down: CpuMatrix::F32(layer.down_proj_weight.data),
                }
            }
        }
    }

    /// **Unstable**: access the RoPE frequency table.
    pub fn rope(&self) -> &RopeTable {
        &self.rope
    }

    /// **Unstable**: active output dimension (after Matryoshka truncation, if set).
    pub fn dimensions(&self) -> usize {
        self.output_dim.unwrap_or(self.config.hidden_size)
    }

    /// Whether Metal GPU acceleration is available for the forward pass.
    pub fn has_gpu(&self) -> bool {
        self.metal.is_some()
    }

    /// Number of cached embeddings.
    pub fn cache_size(&self) -> usize {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Clear the embedding cache.
    pub fn cache_clear(&self) {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Load embedding cache from a versioned binary file with an integrity
    /// manifest. Fails closed on any magic/version/hash/compatibility
    /// mismatch instead of loading a partial or stale cache; a missing file
    /// is not an error since no artifact was expected to be loaded.
    ///
    /// Refuses without changing the cache if the merged distinct-key count
    /// would exceed the cache cap. Existing keys are replaced in file order;
    /// the returned count includes duplicate records in the file.
    pub fn cache_load(&self, path: &Path) -> Result<usize, InferenceError> {
        let data = match read_embedding_cache_file(path, self.dimensions()) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(e) => return Err(InferenceError::Inference(format!("cache load: {e}"))),
        };
        let entries = parse_embedding_cache_file(
            self.cache_version(),
            &data,
            self.dimensions(),
            &self.inference_config.base_model_rev,
            &self.inference_config.tokenizer_rev,
        )?;

        let count = entries.len();
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let current = cache.len();
        let new_count = entries
            .iter()
            .map(|(hash, _)| *hash)
            .filter(|hash| !cache.contains_key(hash))
            .collect::<HashSet<_>>()
            .len();
        if current.saturating_add(new_count) > EMBEDDING_CACHE_CAP {
            return Err(InferenceError::Inference(format!(
                "embedding cache merge exceeds cap: cap={EMBEDDING_CACHE_CAP}, current={current}, new_keys={new_count}, file_records={count}"
            )));
        }
        for (hash, entry) in entries {
            cache.insert(hash, entry);
        }
        Ok(count)
    }

    /// Save embedding cache to a binary file, prefixed with an integrity and
    /// compatibility manifest (magic, version, payload SHA-256, base model
    /// and tokenizer revisions) so `cache_load` can verify it before trust.
    ///
    /// Writes to a temp file in the same directory and renames it over the
    /// target, so a crash or kill mid-write cannot leave a truncated file at
    /// `path` — the fail-closed loader would otherwise reject that truncated
    /// file forever. Mirrors the temp-file + rename pattern in
    /// `forward::metal_qwen35::write_merged_qkvz`.
    pub fn cache_save(&self, path: &Path) -> Result<usize, InferenceError> {
        let cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = cache.len();
        let payload = serialize_embedding_cache_payload(&cache);
        let file_bytes = wrap_embedding_cache_payload(
            self.cache_version(),
            payload,
            &self.inference_config.base_model_rev,
            &self.inference_config.tokenizer_rev,
            self.dimensions(),
            count,
        )?;
        write_embedding_cache_file_atomic(path, &file_bytes)?;
        Ok(count)
    }

    fn tokenize_for_embedding(&self, text: &str) -> Result<(Vec<u32>, usize), InferenceError> {
        let input = self.tokenizer.tokenize(text);
        let (ids, _) = embedding_sequence(
            &input,
            self.tokenizer.max_seq_len(),
            self.inference_config.eos_token_id,
        );

        let rows = self.weights.embed_tokens().rows();
        if let Some(&id) = ids.iter().find(|&&id| id as usize >= rows) {
            return Err(InferenceError::InvalidInput(format!(
                "Qwen token id {id} is outside embedding row bound {rows}"
            )));
        }

        let seq_len = ids.len();
        let rope_capacity = self.rope.max_positions();
        if seq_len > rope_capacity {
            return Err(InferenceError::InvalidInput(format!(
                "Qwen input length {seq_len} exceeds RoPE capacity {rope_capacity}"
            )));
        }
        Ok((ids, seq_len))
    }

    /// Validates and tokenizes text once so the same IDs can be reused for CPU and GPU timings.
    #[doc(hidden)]
    pub fn prepare_cpu_embedding(
        &self,
        text: &str,
    ) -> Result<PreparedCpuEmbedding<'_>, InferenceError> {
        let (token_ids, _) = self.tokenize_for_embedding(text)?;
        Ok(PreparedCpuEmbedding {
            model: self,
            token_ids,
        })
    }

    /// **Unstable**: token counts of `text` as `encode` and `encode_batch` consume it.
    ///
    /// `before_truncation` comes from the tokenizer's own pre-truncation length, so one
    /// tokenization yields both figures. Both count the end-of-sequence token every
    /// embedded sequence carries, whether the tokenizer appends it or the model does.
    /// The limit is the tokenizer's sequence limit.
    pub fn embedding_token_counts(&self, text: &str) -> EmbeddingTokenCounts {
        embedding_sequence(
            &self.tokenizer.tokenize(text),
            self.tokenizer.max_seq_len(),
            self.inference_config.eos_token_id,
        )
        .1
    }

    fn embedding_prefix(&self, pooled: Vec<f32>) -> Vec<f32> {
        let dim = self.dimensions();
        if dim < pooled.len() {
            pooled[..dim].to_vec()
        } else {
            pooled
        }
    }

    fn normalized_embedding(&self, pooled: Vec<f32>) -> Result<Vec<f32>, InferenceError> {
        let mut output = self.embedding_prefix(pooled);
        normalize_embedding(&mut output, self.normalization)?;
        Ok(output)
    }

    /// Encode a single text into an embedding vector.
    ///
    /// Reuses cached vectors with matching token identity. At capacity, the cache
    /// is cleared before inserting the next result.
    pub fn encode(&self, text: &str) -> Result<Vec<f32>, InferenceError> {
        let (ids, seq_len) = self.tokenize_for_embedding(text)?;

        let key = hash_token_ids(&ids);
        let token_ids_sha256 = embedding_cache_token_ids_sha256(&ids);
        if let Some(cached) = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .filter(|entry| entry.token_ids_sha256 == token_ids_sha256)
        {
            #[cfg(test)]
            CACHE_TEST_SERIAL_HITS.with(|hits| hits.set(hits.get() + 1));
            return Ok(cached.embedding.clone());
        }

        let pooled = if self.metal.is_none() {
            self.forward_cpu_embedding_row(&ids)
        } else {
            let hidden_states = self.forward(&ids, seq_len);

            // Build attention mask for last_token_pool (all 1s since we have no padding).
            let attention_mask = vec![1u32; seq_len];
            last_token_pool(
                &hidden_states,
                &attention_mask,
                seq_len,
                self.config.hidden_size,
            )
        };

        // Matryoshka truncation + L2 normalize.
        let output = self.normalized_embedding(pooled)?;

        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        insert_flushing_at_cap(
            &mut cache,
            key,
            EmbeddingCacheEntry {
                token_ids_sha256,
                embedding: output.clone(),
            },
        );

        Ok(output)
    }

    /// Encode freshly, bypassing both in-memory and persistent cache entries.
    ///
    /// Returns the backend that actually produced this vector, including CPU fallback.
    #[doc(hidden)]
    pub fn encode_identified_uncached(
        &self,
        text: &str,
    ) -> Result<(Vec<f32>, QwenEmbeddingBackend), InferenceError> {
        let (ids, seq_len) = self.tokenize_for_embedding(text)?;
        let (pooled, backend) = if self.metal.is_none() {
            (
                self.forward_cpu_embedding_row(&ids),
                QwenEmbeddingBackend::Cpu,
            )
        } else {
            let (hidden_states, backend) = self.forward_with_backend(&ids, seq_len, true);
            let mask = vec![1u32; seq_len];
            let pooled = last_token_pool(&hidden_states, &mask, seq_len, self.config.hidden_size);
            (pooled, backend)
        };
        let output = self.normalized_embedding(pooled)?;
        Ok((output, backend))
    }

    /// Encode text and return embeddings at EVERY layer exit point (0..num_layers).
    /// Used for early-exit analysis: find the shallowest layer that produces good embeddings.
    /// Returns Vec of (layer_index, embedding) — layer 0 is after the first transformer layer.
    pub fn encode_all_layers(&self, text: &str) -> Result<Vec<Vec<f32>>, InferenceError> {
        let (ids, seq_len) = self.tokenize_for_embedding(text)?;
        let hidden_size = self.config.hidden_size;
        let dim = self.dimensions();

        let final_rows = self.forward_all_layers(&ids, seq_len);

        let mut results = Vec::with_capacity(final_rows.len());
        for mut row in final_rows {
            rms_norm(
                &mut row,
                self.weights.final_norm(),
                hidden_size,
                self.config.rms_norm_eps,
            );
            row.truncate(dim);
            normalize_embedding(&mut row, self.normalization)?;
            results.push(row);
        }
        Ok(results)
    }

    /// Forward pass that returns the final token's hidden state after EVERY layer.
    fn forward_all_layers(&self, input_ids: &[u32], seq_len: usize) -> Vec<Vec<f32>> {
        self.forward_cpu(
            input_ids,
            seq_len,
            LayerObserver {
                hidden_size: self.config.hidden_size,
                layers: Vec::with_capacity(self.config.num_hidden_layers),
            },
        )
    }

    /// Batch-encode multiple texts.
    ///
    /// Uses the same cache as [`Self::encode`]. The texts that miss the cache run as packed
    /// forwards under an internal token budget, so each weight matrix is read once per pack
    /// instead of once per text. The budget bounds packs of several texts only: a text
    /// longer than the budget runs alone, as a pack of one. With a Metal forward pass, a pack
    /// runs on Metal within the rows its buffers hold, as [`Self::encode`] runs one text,
    /// and on the CPU if the Metal pass refuses it.
    pub fn encode_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, InferenceError> {
        let budget = match self.metal.as_ref() {
            Some(metal) => PACKED_FORWARD_MAX_TOKENS.min(
                metal
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .max_seq_len(),
            ),
            None => PACKED_FORWARD_MAX_TOKENS,
        };

        let mut outputs: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        // Exact IDs disambiguate pending sequences that share a primary key.
        // Output positions, primary key, token IDs and their SHA-256 for one distinct sequence.
        type PendingSequence = (Vec<usize>, u64, Vec<u32>, [u8; 32]);
        let mut pending: Vec<PendingSequence> = Vec::new();
        let mut pending_by_key: HashMap<u64, usize> = HashMap::new();
        let mut pending_collisions: HashMap<u64, Vec<usize>> = HashMap::new();
        for (index, text) in texts.iter().enumerate() {
            let (ids, _) = self.tokenize_for_embedding(text)?;
            let key = hash_token_ids(&ids);
            let pending_slot = pending_by_key
                .get(&key)
                .copied()
                .filter(|&slot| pending[slot].2 == ids)
                .or_else(|| {
                    pending_collisions
                        .get(&key)?
                        .iter()
                        .copied()
                        .find(|&slot| pending[slot].2 == ids)
                });
            if let Some(slot) = pending_slot {
                pending[slot].0.push(index);
                continue;
            }
            let token_ids_sha256 = embedding_cache_token_ids_sha256(&ids);
            let cached = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&key)
                .filter(|entry| entry.token_ids_sha256 == token_ids_sha256)
                .map(|entry| entry.embedding.clone());
            #[cfg(test)]
            if cached.is_some() {
                CACHE_TEST_BATCH_HITS.with(|hits| hits.set(hits.get() + 1));
            }
            match cached {
                Some(vector) => outputs[index] = Some(vector),
                None => {
                    if let std::collections::hash_map::Entry::Vacant(entry) =
                        pending_by_key.entry(key)
                    {
                        entry.insert(pending.len());
                    } else {
                        pending_collisions
                            .entry(key)
                            .or_default()
                            .push(pending.len());
                    }
                    pending.push((vec![index], key, ids, token_ids_sha256));
                }
            }
        }

        let mut next = 0;
        while next < pending.len() {
            let mut end = next + 1;
            let mut tokens = pending[next].2.len();
            while end < pending.len() && tokens + pending[end].2.len() <= budget {
                tokens += pending[end].2.len();
                end += 1;
            }
            let pack = &pending[next..end];
            let segments: Vec<usize> = pack.iter().map(|(_, _, ids, _)| ids.len()).collect();
            let mut packed_ids = Vec::with_capacity(tokens);
            for (_, _, ids, _) in pack {
                packed_ids.extend_from_slice(ids);
            }
            #[cfg(test)]
            PACKED_FORWARD_TOKENS.with(|packs| packs.borrow_mut().push(packed_ids.len()));
            let pooled_rows = self.forward_packed(&packed_ids, &segments);

            for ((indices, key, _ids, token_ids_sha256), pooled) in pack.iter().zip(pooled_rows) {
                let output = self.normalized_embedding(pooled)?;

                let mut cache = self
                    .cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                insert_flushing_at_cap(
                    &mut cache,
                    *key,
                    EmbeddingCacheEntry {
                        token_ids_sha256: *token_ids_sha256,
                        embedding: output.clone(),
                    },
                );
                drop(cache);

                for &index in indices {
                    outputs[index] = Some(output.clone());
                }
            }
            next = end;
        }

        outputs
            .into_iter()
            .map(|output| {
                output.ok_or_else(|| {
                    InferenceError::Inference("packed encode left a text without a vector".into())
                })
            })
            .collect()
    }

    /// Encode with per-component timing breakdown.
    pub fn encode_profiled(
        &self,
        text: &str,
    ) -> Result<(Vec<f32>, ProfileTimings), InferenceError> {
        let total_start = Instant::now();
        let mut timings = ProfileTimings::default();

        let t = Instant::now();
        let (ids, seq_len) = self.tokenize_for_embedding(text)?;
        timings.tokenize_us = t.elapsed().as_micros() as u64;

        let (hidden_states, layer_timings) = self.forward_profiled(&ids, seq_len, &mut timings);
        timings.layers = layer_timings;

        let t = Instant::now();
        let attention_mask = vec![1u32; seq_len];
        let pooled = last_token_pool(
            &hidden_states,
            &attention_mask,
            seq_len,
            self.config.hidden_size,
        );
        timings.pool_us = t.elapsed().as_micros() as u64;

        let mut output = self.embedding_prefix(pooled);
        let t = Instant::now();
        normalize_embedding(&mut output, self.normalization)?;
        timings.normalize_us = t.elapsed().as_micros() as u64;

        timings.total_us = total_start.elapsed().as_micros() as u64;
        Ok((output, timings))
    }

    /// Profiled forward pass — same scatter+contiguous logic as forward() but collects per-component timings.
    fn forward_profiled(
        &self,
        input_ids: &[u32],
        seq_len: usize,
        timings: &mut ProfileTimings,
    ) -> (Vec<f32>, Vec<LayerTimings>) {
        self.forward_cpu(
            input_ids,
            seq_len,
            TimingObserver {
                timings,
                layers: Vec::with_capacity(self.config.num_hidden_layers),
                current: LayerTimings::default(),
            },
        )
    }

    /// Full decoder forward pass. Returns hidden states [seq_len * hidden_size].
    ///
    /// When a Metal GPU is available, runs the transformer layers on GPU (5x faster).
    /// Embedding lookup and final pooling always run on CPU.
    fn forward(&self, input_ids: &[u32], seq_len: usize) -> Vec<f32> {
        self.forward_with_backend(input_ids, seq_len, false).0
    }

    fn forward_with_backend(
        &self,
        input_ids: &[u32],
        seq_len: usize,
        require_all_layers: bool,
    ) -> (Vec<f32>, QwenEmbeddingBackend) {
        // GPU path: embedding lookup on CPU, transformer layers on Metal GPU.
        // MetalForwardPass validates seq_len <= its max_seq_len internally.
        if let Some(ref metal_mutex) = self.metal {
            {
                let hidden_size = self.config.hidden_size;
                let mut hidden_input = vec![0.0f32; seq_len * hidden_size];
                for i in 0..seq_len {
                    let tok_id = input_ids[i] as usize;
                    self.weights.embed_tokens().copy_row_into(
                        tok_id,
                        &mut hidden_input[i * hidden_size..(i + 1) * hidden_size],
                    );
                }
                let mut metal = metal_mutex
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !require_all_layers || metal.executes_all_layers() {
                    match metal.forward(&hidden_input, seq_len) {
                        Ok(output) => return (output, QwenEmbeddingBackend::Metal),
                        Err(e) => {
                            lattice_inference_core::warn!(
                                "Metal forward failed (seq_len={seq_len}), falling back to CPU: {e}"
                            );
                        }
                    }
                }
            }
        }

        (
            self.forward_cpu(input_ids, seq_len, NoopObserver),
            QwenEmbeddingBackend::Cpu,
        )
    }

    /// The final-normed last row of each of `segments`, packed back to back in `input_ids`:
    /// on Metal when a pass is loaded, as [`Self::forward`] runs, and on the CPU otherwise
    /// or when the pass refuses.
    fn forward_packed(&self, input_ids: &[u32], segments: &[usize]) -> Vec<Vec<f32>> {
        let hidden_size = self.config.hidden_size;
        if let Some(ref metal_mutex) = self.metal {
            let mut hidden_input = vec![0.0f32; input_ids.len() * hidden_size];
            for (row, &token) in hidden_input.chunks_exact_mut(hidden_size).zip(input_ids) {
                self.weights
                    .embed_tokens()
                    .copy_row_into(token as usize, row);
            }
            let mut metal = metal_mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match metal.forward_segments(&hidden_input, segments) {
                Ok(hidden) => {
                    #[cfg(test)]
                    METAL_PACKED_FORWARDS.with(|count| count.set(count.get() + 1));
                    let mut end = 0;
                    return segments
                        .iter()
                        .map(|&len| {
                            end += len;
                            hidden[(end - 1) * hidden_size..end * hidden_size].to_vec()
                        })
                        .collect();
                }
                Err(e) => {
                    lattice_inference_core::warn!(
                        "Metal packed forward failed ({} tokens), falling back to CPU: {e}",
                        input_ids.len()
                    );
                }
            }
        }
        self.forward_cpu_segments(
            input_ids,
            segments,
            FinalRowsObserver {
                segments,
                hidden_size,
            },
        )
    }

    fn forward_cpu_embedding_row(&self, input_ids: &[u32]) -> Vec<f32> {
        self.forward_cpu(
            input_ids,
            input_ids.len(),
            FinalRowObserver {
                hidden_size: self.config.hidden_size,
            },
        )
    }

    fn forward_cpu<O: ForwardObserver>(
        &self,
        input_ids: &[u32],
        seq_len: usize,
        observer: O,
    ) -> O::Output {
        self.forward_cpu_segments(&input_ids[..seq_len], &[seq_len], observer)
    }

    /// CPU forward over `segments.len()` independent sequences packed back to back in
    /// `input_ids`: projections, norms and the FFN run once over every token, while RoPE
    /// positions restart at each segment and attention never crosses a segment boundary.
    fn forward_cpu_segments<O: ForwardObserver>(
        &self,
        input_ids: &[u32],
        segments: &[usize],
        mut observer: O,
    ) -> O::Output {
        let seq_len: usize = segments.iter().sum();
        assert_eq!(
            input_ids.len(),
            seq_len,
            "packed ids must cover every segment"
        );
        let attention_len = segments.iter().copied().max().unwrap_or(0);
        let hidden_size = self.config.hidden_size;
        let num_heads = self.config.num_attention_heads;
        let num_kv_heads = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim;
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let eps = self.config.rms_norm_eps;
        let qkv_dim = q_dim + 2 * kv_dim;
        let gate_up_dim = 2 * self.config.intermediate_size;
        let inter = self.config.intermediate_size;

        let mut bufs = self
            .buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        bufs.ensure_capacity(seq_len, attention_len, &self.config);

        let ForwardBuffers {
            hidden,
            residual,
            projected,
            scattered,
            gqa_scratch,
            bf16_scratch,
        } = &mut *bufs;

        let hidden = &mut hidden[..seq_len * hidden_size];
        let residual = &mut residual[..seq_len * hidden_size];

        let stamp = observer.start();
        // Token embeddings (no position embeddings — RoPE is applied in attention).
        for i in 0..seq_len {
            let tok_id = input_ids[i] as usize;
            self.weights
                .embed_tokens()
                .copy_row_into(tok_id, &mut hidden[i * hidden_size..(i + 1) * hidden_size]);
        }

        observer.record(ForwardStage::Embedding, stamp);

        for layer_idx in 0..self.config.num_hidden_layers {
            let layer = self.cpu_layer(layer_idx);

            let stamp = observer.start();
            // --- Pre-attention RMSNorm ---
            residual.copy_from_slice(hidden);
            rms_norm(hidden, layer.input_ln, hidden_size, eps);
            observer.record(ForwardStage::PreNorm, stamp);

            let stamp = observer.start();
            // --- Fused QKV projection: 1 GEMM instead of 3 ---
            let qkv_buf = &mut projected[..seq_len * qkv_dim];
            layer
                .qkv
                .matmul_bt(hidden, qkv_buf, seq_len, hidden_size, qkv_dim, bf16_scratch);

            // --- Scatter fused QKV to contiguous Q, K, V buffers ---
            let (q_buf, kv) = scattered[..seq_len * qkv_dim].split_at_mut(seq_len * q_dim);
            let (k_buf, v_buf) = kv.split_at_mut(seq_len * kv_dim);
            for i in 0..seq_len {
                let qkv_row = i * qkv_dim;
                q_buf[i * q_dim..(i + 1) * q_dim]
                    .copy_from_slice(&qkv_buf[qkv_row..qkv_row + q_dim]);
                k_buf[i * kv_dim..(i + 1) * kv_dim]
                    .copy_from_slice(&qkv_buf[qkv_row + q_dim..qkv_row + q_dim + kv_dim]);
                v_buf[i * kv_dim..(i + 1) * kv_dim]
                    .copy_from_slice(&qkv_buf[qkv_row + q_dim + kv_dim..qkv_row + qkv_dim]);
            }

            observer.record(ForwardStage::Qkv, stamp);

            let stamp = observer.start();
            // --- QK-norm on contiguous Q and K buffers ---
            for pos in 0..seq_len {
                for h in 0..num_heads {
                    let q_start = pos * q_dim + h * head_dim;
                    rms_norm(
                        &mut q_buf[q_start..q_start + head_dim],
                        layer.q_norm,
                        head_dim,
                        eps,
                    );
                }
                for h in 0..num_kv_heads {
                    let k_start = pos * kv_dim + h * head_dim;
                    rms_norm(
                        &mut k_buf[k_start..k_start + head_dim],
                        layer.k_norm,
                        head_dim,
                        eps,
                    );
                }
            }

            observer.record(ForwardStage::QkNorm, stamp);

            let stamp = observer.start();
            // --- Apply RoPE on contiguous Q and K buffers, positions per segment ---
            let mut row = 0;
            for &segment_len in segments {
                for pos in 0..segment_len {
                    for h in 0..num_heads {
                        let q_start = row * q_dim + h * head_dim;
                        self.rope
                            .apply(&mut q_buf[q_start..q_start + head_dim], pos);
                    }
                    for h in 0..num_kv_heads {
                        let k_start = row * kv_dim + h * head_dim;
                        self.rope
                            .apply(&mut k_buf[k_start..k_start + head_dim], pos);
                    }
                    row += 1;
                }
            }

            observer.record(ForwardStage::Rope, stamp);

            let stamp = observer.start();
            // --- Grouped-Query Attention (batched per KV-head) ---
            // The fused QKV in `projected` is dead once scattered into Q, K and V.
            let attn_out = &mut projected[..seq_len * q_dim];
            let gqa_cfg = GqaConfig {
                num_heads,
                num_kv_heads,
                head_dim,
            };
            let mut start = 0;
            for &segment_len in segments {
                let end = start + segment_len;
                apply_gqa_attention(
                    &q_buf[start * q_dim..end * q_dim],
                    &k_buf[start * kv_dim..end * kv_dim],
                    &v_buf[start * kv_dim..end * kv_dim],
                    &mut attn_out[start * q_dim..end * q_dim],
                    segment_len,
                    gqa_cfg,
                    gqa_scratch,
                );
                start = end;
            }

            observer.record(ForwardStage::Attention, stamp);

            let stamp = observer.start();
            // Output projection: maps q_dim back to hidden_size.
            layer
                .o
                .matmul_bt(attn_out, hidden, seq_len, q_dim, hidden_size, bf16_scratch);

            // Residual connection.
            for i in 0..seq_len * hidden_size {
                hidden[i] += residual[i];
            }

            observer.record(ForwardStage::Output, stamp);

            let stamp = observer.start();
            // --- Pre-FFN RMSNorm ---
            residual.copy_from_slice(hidden);
            rms_norm(hidden, layer.post_ln, hidden_size, eps);

            observer.record(ForwardStage::PostNorm, stamp);

            let stamp = observer.start();
            // --- Fused SwiGLU FFN: 1 GEMM instead of 2 for gate+up ---
            // The attention output in `projected` is dead once the output projection has run.
            let gate_up_buf = &mut projected[..seq_len * gate_up_dim];
            layer.gate_up.matmul_bt(
                hidden,
                gate_up_buf,
                seq_len,
                hidden_size,
                gate_up_dim,
                bf16_scratch,
            );

            // Scatter fused gate+up to separate contiguous buffers. Q, K and V in
            // `scattered` are dead once attention has run.
            let (gate_buf, up_buf) =
                scattered[..seq_len * gate_up_dim].split_at_mut(seq_len * inter);
            for i in 0..seq_len {
                let gu_row = i * gate_up_dim;
                gate_buf[i * inter..(i + 1) * inter]
                    .copy_from_slice(&gate_up_buf[gu_row..gu_row + inter]);
                up_buf[i * inter..(i + 1) * inter]
                    .copy_from_slice(&gate_up_buf[gu_row + inter..gu_row + gate_up_dim]);
            }

            // SiLU + elementwise mul on contiguous buffers.
            silu_inplace(gate_buf);
            elementwise_mul(gate_buf, up_buf);

            // Down projection on contiguous gate_buf. The fused gate+up in `projected`
            // is dead once scattered into gate and up.
            let ffn_out = &mut projected[..seq_len * hidden_size];
            layer
                .down
                .matmul_bt(gate_buf, ffn_out, seq_len, inter, hidden_size, bf16_scratch);

            // Residual connection.
            for i in 0..seq_len * hidden_size {
                hidden[i] = residual[i] + ffn_out[i];
            }
            observer.record(ForwardStage::Ffn, stamp);
            observer.layer_finished(hidden);
        }

        let stamp = observer.start();
        observer.final_norm(hidden, self.weights.final_norm(), hidden_size, eps);
        observer.record(ForwardStage::FinalNorm, stamp);

        let output = observer.finish(hidden);
        #[cfg(feature = "test-utils")]
        CPU_FORWARD_COUNT.with(|count| count.set(count.get().wrapping_add(1)));
        output
    }
}

/// SHA-256 of `bytes`, formatted as lowercase hex — used for the embedding
/// cache payload integrity field, mirroring `download::sha256_hex`.
fn embedding_cache_sha256_hex(bytes: &[u8]) -> String {
    lattice_inference_core::hex_lower(&Sha256::digest(bytes))
}

/// Upper bound on a well-formed embedding cache file for the given output
/// dimension: capacity-bound payload plus the bounded manifest header.
/// Stat-checked before reading so a corrupt or hostile file cannot drive an
/// unbounded allocation.
fn max_embedding_cache_file_len(dimensions: usize) -> u64 {
    let header = 8u64 + 4; // magic + manifest_len
    let manifest_cap = u64::from(EMBEDDING_CACHE_MANIFEST_CAP);
    // Saturating throughout: a hostile or absurd `dimensions` must saturate
    // to u64::MAX rather than wrap, so the cap this feeds into
    // `read_embedding_cache_file_bounded` stays a genuine upper bound instead
    // of wrapping around to a small value that would under-reject.
    let record_len = (dimensions as u64).saturating_mul(4).saturating_add(44);
    let max_payload = (EMBEDDING_CACHE_CAP as u64).saturating_mul(record_len);
    header
        .saturating_add(manifest_cap)
        .saturating_add(max_payload)
}

/// Read an embedding cache file from disk, rejecting anything larger than
/// `max_embedding_cache_file_len`. The stat is only a fast-path; the read is
/// itself bounded so a file that grows or is swapped between the stat and the
/// read cannot drive an allocation past the cap.
fn read_embedding_cache_file(path: &Path, dimensions: usize) -> std::io::Result<Vec<u8>> {
    read_embedding_cache_file_bounded(path, max_embedding_cache_file_len(dimensions))
}

/// Read a file, enforcing `max_len` as a hard cap. The stat is only a
/// fast-path; the read itself is bounded via `take(max_len + 1)` so a file
/// that grows or is swapped between the stat and the read cannot drive an
/// allocation past the cap.
fn read_embedding_cache_file_bounded(path: &Path, max_len: u64) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    // Fast-path: stat before open. A known-oversized file is refused without
    // allocating for its contents (defence-in-depth — the read below is also
    // bounded, so this stat is an optimisation, not the enforcing check).
    let metadata = std::fs::metadata(path)?;
    if metadata.len() > max_len {
        return Err(std::io::Error::other(format!(
            "embedding cache file too large: {} bytes exceeds cap of {max_len} bytes",
            metadata.len()
        )));
    }
    // Bounded read: take max_len + 1 bytes so a file that grew after the stat
    // is still caught. If buf.len() exceeds max_len at read time, reject even
    // though the stat passed. Saturating so a max_len already at u64::MAX
    // (from a saturated `max_embedding_cache_file_len`) cannot wrap to 0 and
    // turn the bound into an unbounded read.
    let f = std::fs::File::open(path)?;
    let mut buf = Vec::new();
    f.take(max_len.saturating_add(1)).read_to_end(&mut buf)?;
    if buf.len() as u64 > max_len {
        return Err(std::io::Error::other(format!(
            "embedding cache file too large: read exceeds cap of {max_len} bytes"
        )));
    }
    Ok(buf)
}

/// Encode the embedding cache into the raw payload record stream:
/// repeated `[hash: u64 LE, dim: u32 LE, token SHA-256: 32 bytes, floats: f32 LE * dim]`.
fn serialize_embedding_cache_payload(cache: &HashMap<u64, EmbeddingCacheEntry>) -> Vec<u8> {
    let payload_cap: usize = cache.values().map(|v| 44 + v.embedding.len() * 4).sum();
    let mut buf = Vec::with_capacity(payload_cap);
    for (&hash, entry) in cache.iter() {
        buf.extend_from_slice(&hash.to_le_bytes());
        buf.extend_from_slice(&(entry.embedding.len() as u32).to_le_bytes());
        buf.extend_from_slice(&entry.token_ids_sha256);
        for &f in &entry.embedding {
            buf.extend_from_slice(&f.to_le_bytes());
        }
    }
    buf
}

/// Wrap a raw payload record stream with the embedding cache manifest
/// header: `[magic: 8][manifest_len: u32 LE][manifest JSON][payload]`.
fn wrap_embedding_cache_payload(
    version: u32,
    payload: Vec<u8>,
    base_model_rev: &str,
    tokenizer_rev: &str,
    dimensions: usize,
    entry_count: usize,
) -> Result<Vec<u8>, InferenceError> {
    let manifest = EmbeddingCacheManifest {
        version,
        payload_sha256: embedding_cache_sha256_hex(&payload),
        base_model_rev: base_model_rev.to_string(),
        tokenizer_rev: tokenizer_rev.to_string(),
        embedding_dim: dimensions,
        entry_count,
    };
    let manifest_bytes = serde_json::to_vec(&manifest).map_err(|e| {
        InferenceError::Inference(format!("embedding cache manifest serialize: {e}"))
    })?;
    if manifest_bytes.len() > EMBEDDING_CACHE_MANIFEST_CAP as usize {
        return Err(InferenceError::Inference(format!(
            "embedding cache manifest length {} exceeds cap of {EMBEDDING_CACHE_MANIFEST_CAP} bytes",
            manifest_bytes.len()
        )));
    }
    let mut file_bytes = Vec::with_capacity(8 + 4 + manifest_bytes.len() + payload.len());
    file_bytes.extend_from_slice(EMBEDDING_CACHE_MAGIC);
    file_bytes.extend_from_slice(&(manifest_bytes.len() as u32).to_le_bytes());
    file_bytes.extend_from_slice(&manifest_bytes);
    file_bytes.extend_from_slice(&payload);
    Ok(file_bytes)
}

/// Open a temp file next to `path` under a name guaranteed unique for this
/// call: `<path's file name>.tmp.<pid>.<seq>`, where `seq` comes from the
/// process-global `EMBEDDING_CACHE_TMP_SEQ` counter. Opened with
/// `File::create_new` so the open itself fails closed instead of silently
/// truncating an existing file if the name is somehow already taken (e.g. a
/// leftover from a killed process that reused both the PID and the
/// in-process sequence number); on that collision, retries with the next
/// sequence number up to `EMBEDDING_CACHE_TMP_MAX_ATTEMPTS` times.
///
/// This is what makes concurrent `cache_save` calls in the same process
/// safe: the previous `<name>.tmp.<pid>` scheme was unique across processes
/// but not within one, so two threads saving to the same shared cache path
/// could open/write/rename over each other's temp file.
fn open_unique_embedding_cache_tmp_file(
    path: &Path,
) -> Result<(std::path::PathBuf, std::fs::File), InferenceError> {
    let base_tmp_name = path
        .file_name()
        .map(std::ffi::OsStr::to_os_string)
        .unwrap_or_else(|| std::ffi::OsString::from("embedding_cache"));
    let pid = std::process::id();

    for _ in 0..EMBEDDING_CACHE_TMP_MAX_ATTEMPTS {
        let seq = EMBEDDING_CACHE_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut name = base_tmp_name.clone();
        name.push(format!(".tmp.{pid}.{seq}"));
        let candidate = path.with_file_name(name);
        match std::fs::File::create_new(&candidate) {
            Ok(file) => return Ok((candidate, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(InferenceError::Inference(format!("cache save: {e}"))),
        }
    }

    Err(InferenceError::Inference(format!(
        "cache save: exhausted {EMBEDDING_CACHE_TMP_MAX_ATTEMPTS} unique temp file name attempts for {}",
        path.display()
    )))
}

/// Atomically write `file_bytes` to `path`: create the parent directory if
/// needed, write to a call-unique temp file in the same directory (see
/// [`open_unique_embedding_cache_tmp_file`]), then `fs::rename` it over
/// `path` so a crash or kill mid-write cannot leave a truncated file at
/// `path` — the fail-closed loader would otherwise reject that truncated
/// file forever. Mirrors the temp-file + rename pattern in
/// `forward::metal_qwen35::write_merged_qkvz`.
///
/// Shared by `QwenModel::cache_save` and its concurrency test so both
/// exercise the exact same collision-safe temp-naming and write logic.
fn write_embedding_cache_file_atomic(path: &Path, file_bytes: &[u8]) -> Result<(), InferenceError> {
    use std::io::Write as _;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| InferenceError::Inference(format!("cache save: {e}")))?;
    }

    let (tmp_path, mut tmp_file) = open_unique_embedding_cache_tmp_file(path)?;

    if let Err(e) = tmp_file.write_all(file_bytes) {
        drop(tmp_file);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(InferenceError::Inference(format!("cache save: {e}")));
    }
    if let Err(e) = tmp_file.flush() {
        drop(tmp_file);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(InferenceError::Inference(format!("cache save: {e}")));
    }
    drop(tmp_file);

    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(InferenceError::Inference(format!("cache save: {e}")));
    }
    Ok(())
}

/// Parse and fully validate an embedding cache file: magic, version,
/// manifest length cap, payload SHA-256, base-model/tokenizer compatibility,
/// dimension, finiteness, and exact payload consumption. Returns `Err`
/// before any record is trusted on the first mismatch found — the cache
/// (`self.cache`) is only mutated by the caller after this returns `Ok`.
fn parse_embedding_cache_file(
    expected_version: u32,
    data: &[u8],
    dimensions: usize,
    expected_base_model_rev: &str,
    expected_tokenizer_rev: &str,
) -> Result<Vec<(u64, EmbeddingCacheEntry)>, InferenceError> {
    if data.len() < 8 || &data[..8] != EMBEDDING_CACHE_MAGIC {
        return Err(InferenceError::Inference(
            "embedding cache magic mismatch".to_string(),
        ));
    }
    if data.len() < 12 {
        return Err(InferenceError::Inference(
            "embedding cache manifest header truncated".to_string(),
        ));
    }
    // Bounds already ensured `data.len() >= 12`; copy the fixed-width field
    // without `try_into().expect()` (AGENTS.md bars `expect` in library code).
    let mut manifest_len_bytes = [0u8; 4];
    manifest_len_bytes.copy_from_slice(&data[8..12]);
    let manifest_len = u32::from_le_bytes(manifest_len_bytes);
    if manifest_len > EMBEDDING_CACHE_MANIFEST_CAP {
        return Err(InferenceError::Inference(format!(
            "embedding cache manifest length {manifest_len} exceeds cap of {EMBEDDING_CACHE_MANIFEST_CAP} bytes"
        )));
    }
    let manifest_start = 12usize;
    let manifest_end = manifest_start + manifest_len as usize;
    if data.len() < manifest_end {
        return Err(InferenceError::Inference(format!(
            "embedding cache manifest truncated: expected {manifest_len} bytes, found {}",
            data.len() - manifest_start
        )));
    }
    let manifest: EmbeddingCacheManifest =
        serde_json::from_slice(&data[manifest_start..manifest_end]).map_err(|e| {
            InferenceError::Inference(format!("embedding cache manifest parse error: {e}"))
        })?;
    if manifest.version != expected_version {
        return Err(InferenceError::Inference(format!(
            "embedding cache version mismatch: expected {expected_version}, found {}",
            manifest.version
        )));
    }

    let payload = &data[manifest_end..];
    let computed_sha256 = embedding_cache_sha256_hex(payload);
    if computed_sha256 != manifest.payload_sha256 {
        return Err(InferenceError::Inference(format!(
            "embedding cache payload_sha256 mismatch: expected {}, computed {computed_sha256}",
            manifest.payload_sha256
        )));
    }
    if manifest.base_model_rev != expected_base_model_rev {
        return Err(InferenceError::Inference(format!(
            "embedding cache base_model_rev mismatch: expected {expected_base_model_rev}, found {}",
            manifest.base_model_rev
        )));
    }
    if manifest.tokenizer_rev != expected_tokenizer_rev {
        return Err(InferenceError::Inference(format!(
            "embedding cache tokenizer_rev mismatch: expected {expected_tokenizer_rev}, found {}",
            manifest.tokenizer_rev
        )));
    }
    if manifest.embedding_dim != dimensions {
        return Err(InferenceError::Inference(format!(
            "embedding cache embedding_dim mismatch: expected {dimensions}, found {}",
            manifest.embedding_dim
        )));
    }

    if manifest.entry_count > EMBEDDING_CACHE_CAP {
        return Err(InferenceError::Inference(format!(
            "embedding cache entry_count {} exceeds cap of {EMBEDDING_CACHE_CAP}",
            manifest.entry_count
        )));
    }
    let mut entries = Vec::with_capacity(manifest.entry_count);
    let mut pos = 0usize;
    // Bounded by the manifest-declared entry count, not by payload length:
    // a payload with fewer usable bytes than declared fails as a truncated
    // record, and a payload with bytes left over after the declared entries
    // are consumed fails as trailing bytes below — a lone `entry_count`
    // mutation can no longer smuggle extra or missing records past the hash
    // check, since payload_sha256 covers the payload bytes but not this
    // count field.
    for record_index in 0..manifest.entry_count {
        if pos + 12 > payload.len() {
            return Err(InferenceError::Inference(
                "embedding cache truncated record".to_string(),
            ));
        }
        // The `pos + 12 > payload.len()` guard above ensures these fixed-width
        // slices exist; copy them without `try_into().expect()`.
        let mut hash_bytes = [0u8; 8];
        hash_bytes.copy_from_slice(&payload[pos..pos + 8]);
        let hash = u64::from_le_bytes(hash_bytes);
        let mut dim_bytes = [0u8; 4];
        dim_bytes.copy_from_slice(&payload[pos + 8..pos + 12]);
        let dim = u32::from_le_bytes(dim_bytes) as usize;
        pos += 12;
        if dim != dimensions {
            return Err(InferenceError::Inference(format!(
                "embedding cache record dimension mismatch at record {record_index}: expected {dimensions}, found {dim}"
            )));
        }
        let Some(identity_end) = pos.checked_add(32).filter(|&end| end <= payload.len()) else {
            return Err(InferenceError::Inference(
                "embedding cache truncated record".to_string(),
            ));
        };
        let mut token_ids_sha256 = [0u8; 32];
        token_ids_sha256.copy_from_slice(&payload[pos..identity_end]);
        pos = identity_end;
        let Some(float_bytes) = dim.checked_mul(4) else {
            return Err(InferenceError::Inference(
                "embedding cache truncated record".to_string(),
            ));
        };
        let Some(end) = pos.checked_add(float_bytes) else {
            return Err(InferenceError::Inference(
                "embedding cache truncated record".to_string(),
            ));
        };
        if end > payload.len() {
            return Err(InferenceError::Inference(
                "embedding cache truncated record".to_string(),
            ));
        }
        let mut floats = Vec::with_capacity(dim);
        for (float_index, chunk) in payload[pos..end].chunks_exact(4).enumerate() {
            // `chunks_exact(4)` yields four-byte chunks; copy without `expect`.
            let mut float_bytes = [0u8; 4];
            float_bytes.copy_from_slice(chunk);
            let f = f32::from_le_bytes(float_bytes);
            if !f.is_finite() {
                return Err(InferenceError::Inference(format!(
                    "embedding cache non-finite float at record {record_index}, index {float_index}"
                )));
            }
            floats.push(f);
        }
        pos = end;
        entries.push((
            hash,
            EmbeddingCacheEntry {
                token_ids_sha256,
                embedding: floats,
            },
        ));
    }
    if pos != payload.len() {
        return Err(InferenceError::Inference(
            "embedding cache trailing bytes".to_string(),
        ));
    }

    Ok(entries)
}

fn embedding_cache_token_ids_sha256(ids: &[u32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for id in ids {
        hasher.update(id.to_le_bytes());
    }
    let mut identity = [0u8; 32];
    identity.copy_from_slice(&hasher.finalize());
    identity
}

/// FNV-1a hash of token IDs — fast, deterministic, good distribution.
fn hash_token_ids(ids: &[u32]) -> u64 {
    #[cfg(test)]
    if let Some(key) = CACHE_TEST_KEY_OVERRIDE.with(std::cell::Cell::get) {
        CACHE_TEST_KEY_USES.with(|uses| uses.set(uses.get() + 1));
        return key;
    }
    let mut h: u64 = 0xcbf29ce484222325;
    for &id in ids {
        let bytes = id.to_le_bytes();
        for &b in &bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn is_qwen3_embedding_0_6b_dir(dir: &Path) -> bool {
    dir.file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.contains("0.6b") || n.contains("0_6b"))
        .unwrap_or(false)
}

#[cfg(test)]
fn parse_qwen_config(path: &Path) -> Result<QwenConfig, InferenceError> {
    let text = std::fs::read_to_string(path)?;
    QwenConfig::from_json_str(&text)
}

#[cfg(test)]
mod tests;
