//! One committed checkpoint generation of a pre-training run.
//!
//! [`save_checkpoint`] writes a generation at a complete update boundary: the masters
//! as `model.safetensors`, the moments and update count as `adam.bin`, the serving
//! `config.json` and `tokenizer.json` bytes as given, and `manifest.json`, which binds
//! every member by size and SHA-256 together with the tensor layout, the model shape,
//! the initialization, the execution plan, the sampler position and the optimizer
//! settings. The generation is written to a fresh sibling directory, synced, read back
//! and checked, renamed into place, and only then named by the `CURRENT` pointer in the
//! parent, which holds the generation name and the manifest's SHA-256. A run
//! interrupted at any point leaves `CURRENT` naming one complete generation. Before
//! anything is written, every shard of the split is hashed again through
//! [`ShardReader::verify`]; a shard whose bytes changed after it was opened refuses
//! the save, and the save reports how long the hashing took.
//!
//! [`load_checkpoint`] follows `CURRENT` and checks the whole generation against the
//! run before returning anything: every size and hash, the exact member set, the
//! layout, the shape, the plan and the settings, and that the sampler cursor sits
//! exactly where the completed updates left it. Counters are decimal strings and
//! floating-point settings are the hex digits of their bits. The manifest and the
//! weights header have one byte form, so a file that does not re-render to its own
//! bytes (a duplicate key, an extra key, another order or spacing) is refused.
//!
//! The hashes detect corruption, truncation and a mismatched run, not deliberate
//! modification: whoever can rewrite the generation can rewrite the manifest and the
//! pointer too, so a checkpoint is restored only from storage the run controls.
//! The init stream is keyed by seed alone and the update draws nothing at random, so
//! the manifest lists no live random stream.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use lattice_arch::qwen35_config::{LayerType, Qwen35Config};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::adamw::{DecayGroup, FlatAdamW, OptimError, ParamLayout};
use super::init::INIT_STREAM_VERSION;
use super::model::{EMBED, ModelError, ModelShape, PretrainModel};
use super::sampler::{ORDER_VERSION, SamplerCursor};
use super::shard::ShardReader;
use super::trainer::{TrainConfig, TrainError, Trainer, consumed_windows, updates_for_run};

/// The manifest schema this module writes and reads.
pub const SCHEMA: &str = "lattice-pretrain-checkpoint/1";
/// The pointer file in the parent directory.
pub const CURRENT: &str = "CURRENT";
/// The masters.
pub const MODEL_FILE: &str = "model.safetensors";
/// The moments and the completed-update count.
pub const ADAM_FILE: &str = "adam.bin";
/// The serving configuration, stored as given.
pub const CONFIG_FILE: &str = "config.json";
/// The tokenizer, stored as given.
pub const TOKENIZER_FILE: &str = "tokenizer.json";
/// The manifest.
pub const MANIFEST_FILE: &str = "manifest.json";
/// The name a serving loader may use for the head, which is the token table.
pub const HEAD_ALIAS: &str = "lm_head.weight";

const MEMBERS: [&str; 4] = [MODEL_FILE, ADAM_FILE, CONFIG_FILE, TOKENIZER_FILE];
const MAX_MANIFEST: u64 = 1 << 24;
const MAX_POINTER: u64 = 512;
const MAX_NAME: usize = 128;
const ATTEMPTS: u32 = 1000;

/// The points of publication after which a test may stop it, in order.
const STAGES: [&str; 8] = [
    "members written",
    "directory synced",
    "read back",
    "renamed",
    "parent synced",
    "pointer written",
    "pointer renamed",
    "pointer synced",
];

#[cfg(test)]
thread_local! {
    static CRASH_AFTER: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Why a checkpoint was not written or not restored.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CheckpointError {
    /// A file operation failed.
    #[error("could not {action} {path}: {source}")]
    Io {
        /// What was being done.
        action: &'static str,
        /// The path it was done to.
        path: PathBuf,
        /// The error the system returned.
        #[source]
        source: io::Error,
    },
    /// A generation name outside the allowed form.
    #[error(
        "generation name {0:?} is not 1 to 128 characters of letters, digits, '.', '_' and '-' that neither starts with '.' nor is CURRENT"
    )]
    BadName(String),
    /// A generation of that name already exists.
    #[error("generation {0} already exists")]
    Exists(PathBuf),
    /// A file of the generation is damaged or not in its one form.
    #[error("the checkpoint is malformed: {0}")]
    Malformed(&'static str),
    /// The generation belongs to another run, or its state is not consistent.
    #[error("the checkpoint does not match the run: {0}")]
    Mismatch(&'static str),
    /// The optimizer refused the moments or the masters.
    #[error(transparent)]
    Optim(#[from] OptimError),
    /// The model refused the shape.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// A run count could not be formed.
    #[error(transparent)]
    Train(#[from] TrainError),
    /// A shard's bytes changed after the run opened it.
    #[error("shard {path} changed after it was opened: expected SHA-256 {expected}, found {found}")]
    ShardChanged {
        /// The shard's file.
        path: PathBuf,
        /// The digest checked when the shard was opened, in hex.
        expected: String,
        /// The digest of the mapped bytes now, in hex.
        found: String,
    },
    /// A test stopped publication.
    #[cfg(test)]
    #[error("publication stopped after {0}")]
    Injected(&'static str),
}

/// The build and machine a run's numbers depend on. A generation restores only under
/// the same plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionPlan {
    /// The source revision of the trainer.
    pub source_revision: String,
    /// The build: compiler, profile and target.
    pub build: String,
    /// The CPU features the build uses.
    pub cpu_features: String,
    /// The floating-point mode.
    pub math_mode: String,
}

/// Everything a generation is checked against when it is written and when it is read.
#[derive(Debug, Clone, PartialEq)]
pub struct RunIdentity {
    /// The model shape.
    pub shape: ModelShape,
    /// The seed of the initial weights.
    pub init_seed: u64,
    /// The base standard deviation of the initial weights.
    pub init_std: f64,
    /// The run settings.
    pub train: TrainConfig,
    /// The build and machine.
    pub plan: ExecutionPlan,
    /// The sampler's order seed.
    pub sampler_seed: u64,
    /// The window length S.
    pub seq_len: u64,
    /// The epoch's window count M.
    pub windows: u64,
    /// The trailer digests of the split's shards, in order.
    pub shards: Vec<[u8; 32]>,
    /// The SHA-256 of `tokenizer.json`.
    pub tokenizer_sha256: [u8; 32],
    /// The SHA-256 of `config.json`.
    pub config_sha256: [u8; 32],
}

/// A committed save.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedGeneration {
    /// The generation's directory.
    pub dir: PathBuf,
    /// The shards hashed again before anything was written.
    pub shards_verified: usize,
    /// The wall time those hashes took.
    pub verify_time: Duration,
}

/// A restored generation, ready to rebuild the trainer and the sampler.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    /// The generation name.
    pub generation: String,
    /// The masters, the moments and the completed-update count.
    pub optimizer: FlatAdamW,
    /// The sampler position to resume from.
    pub cursor: SamplerCursor,
    /// The stored `config.json` bytes.
    pub config_json: Vec<u8>,
    /// The stored `tokenizer.json` bytes.
    pub tokenizer_json: Vec<u8>,
}

/// Write the trainer's state and `cursor` as generation `generation` under `parent`
/// and point `CURRENT` at it. `cursor` must be the sampler position the trainer's
/// completed updates left, `config_json` a Qwen3.5 configuration that describes
/// `run.shape` and both files the ones `run` names by SHA-256. `split` must be the
/// shards the cursor names, in order: every one is hashed again before anything is
/// written, and a shard whose mapped bytes no longer give the digest checked when it
/// was opened refuses the save with both digests. Nothing is written when the state
/// does not match `run`. Returns the generation's directory, the number of shards
/// hashed and the wall time the hashing took.
#[allow(clippy::too_many_arguments)]
pub fn save_checkpoint(
    parent: &Path,
    generation: &str,
    run: &RunIdentity,
    trainer: &Trainer,
    cursor: &SamplerCursor,
    split: &[ShardReader],
    config_json: &[u8],
    tokenizer_json: &[u8],
) -> Result<SavedGeneration, CheckpointError> {
    check_name(generation)?;
    if ModelRecord::of(trainer.model().shape()) != ModelRecord::of(&run.shape) {
        return Err(CheckpointError::Mismatch("the model shape"));
    }
    if !same_settings(trainer.config(), &run.train) {
        return Err(CheckpointError::Mismatch("the optimizer settings"));
    }
    if trainer.seq_len() != run.seq_len || trainer.windows() != run.windows {
        return Err(CheckpointError::Mismatch("the sampler"));
    }
    if sha256(tokenizer_json) != run.tokenizer_sha256 {
        return Err(CheckpointError::Mismatch("the tokenizer"));
    }
    if serde_json::from_slice::<Map<String, Value>>(config_json).is_err() {
        return Err(CheckpointError::Malformed(
            "config.json is not a JSON object",
        ));
    }
    check_serving_config(config_json, &run.shape)?;
    if sha256(config_json) != run.config_sha256 {
        return Err(CheckpointError::Mismatch("the serving configuration"));
    }
    if !split
        .iter()
        .map(ShardReader::shard_sha256)
        .eq(cursor.shards.iter().copied())
    {
        return Err(CheckpointError::Mismatch("the shards"));
    }
    let started = Instant::now();
    for shard in split {
        if shard.verify().is_err() {
            return Err(CheckpointError::ShardChanged {
                path: shard.path().to_path_buf(),
                expected: hex(&shard.shard_sha256()),
                found: hex(&shard.mapped_sha256()),
            });
        }
    }
    let verify_time = started.elapsed();
    let optimizer = trainer.optimizer();
    let layout = layout_entries(optimizer.layout());
    let layout_sha256 = sha256(render_layout(&layout).as_bytes());
    let weights = encode_weights(optimizer.layout(), optimizer.params())?;
    let moments = optimizer.to_bytes(layout_sha256);
    let contents: [&[u8]; 4] = [&weights, &moments, config_json, tokenizer_json];
    let files = MEMBERS
        .iter()
        .zip(contents)
        .map(|(name, bytes)| FileEntry {
            name: (*name).to_owned(),
            bytes: bytes.len() as u64,
            sha256: sha256(bytes),
        })
        .collect();
    let manifest = Manifest {
        generation: generation.to_owned(),
        files,
        layout,
        layout_sha256,
        model: ModelRecord::of(&run.shape),
        init: InitRecord::of(run),
        plan: PlanRecord::of(run),
        sampler: SamplerRecord {
            version: u64::from(cursor.version),
            seed: cursor.seed,
            seq_len: cursor.seq_len,
            shards: cursor.shards.clone(),
            windows: run.windows,
            epoch: cursor.epoch,
            next: cursor.next,
            committed_labels: cursor.committed_labels,
            budget: cursor.budget,
            group: run.train.group,
        },
        optimizer: OptimizerRecord::of(
            &run.train,
            optimizer.completed_steps(),
            trainer.total_updates(),
        )?,
    };
    check_manifest(&manifest, run, trainer.model())?;
    let text = manifest.render();
    let manifest_sha256 = sha256(text.as_bytes());

    let target = parent.join(generation);
    if fs::symlink_metadata(&target).is_ok() {
        return Err(CheckpointError::Exists(target));
    }
    let partial = create_partial_dir(parent, generation)?;
    for (name, bytes) in MEMBERS.iter().zip(contents) {
        write_synced(&partial.join(name), bytes)?;
    }
    write_synced(&partial.join(MANIFEST_FILE), text.as_bytes())?;
    crash_after(STAGES[0])?;
    sync_dir(&partial)?;
    crash_after(STAGES[1])?;
    let reread = read_bounded(&partial.join(MANIFEST_FILE), MAX_MANIFEST)?;
    if reread != text.as_bytes() {
        return Err(CheckpointError::Malformed(
            "the manifest reads back differently",
        ));
    }
    let back = read_generation(&partial, generation, &reread, run)?;
    if back.optimizer != *optimizer || back.cursor != *cursor {
        return Err(CheckpointError::Malformed(
            "the generation reads back differently",
        ));
    }
    crash_after(STAGES[2])?;
    if fs::symlink_metadata(&target).is_ok() {
        return Err(CheckpointError::Exists(target));
    }
    fs::rename(&partial, &target).map_err(io_error("rename", &partial))?;
    crash_after(STAGES[3])?;
    sync_dir(parent)?;
    crash_after(STAGES[4])?;
    let pointer = format!("{generation} {}\n", hex(&manifest_sha256));
    let pending = create_partial_file(parent, pointer.as_bytes())?;
    crash_after(STAGES[5])?;
    let current = parent.join(CURRENT);
    fs::rename(&pending, &current).map_err(io_error("rename", &pending))?;
    crash_after(STAGES[6])?;
    sync_dir(parent)?;
    crash_after(STAGES[7])?;
    Ok(SavedGeneration {
        dir: target,
        shards_verified: split.len(),
        verify_time,
    })
}

/// Read the generation `CURRENT` names under `parent` and check it against `run`
/// before returning it.
pub fn load_checkpoint(parent: &Path, run: &RunIdentity) -> Result<Checkpoint, CheckpointError> {
    let pointer = read_bounded(&parent.join(CURRENT), MAX_POINTER)?;
    let (generation, manifest_sha256) = parse_pointer(&pointer)?;
    let dir = parent.join(&generation);
    let manifest = read_bounded(&dir.join(MANIFEST_FILE), MAX_MANIFEST)?;
    if sha256(&manifest) != manifest_sha256 {
        return Err(CheckpointError::Malformed(
            "the manifest's SHA-256 differs from CURRENT",
        ));
    }
    read_generation(&dir, &generation, &manifest, run)
}

fn read_generation(
    dir: &Path,
    generation: &str,
    manifest_bytes: &[u8],
    run: &RunIdentity,
) -> Result<Checkpoint, CheckpointError> {
    let manifest = Manifest::parse(manifest_bytes)?;
    if manifest.generation != generation {
        return Err(CheckpointError::Mismatch(
            "the manifest names another generation",
        ));
    }
    check_members(dir)?;
    let model = PretrainModel::new(run.shape)?;
    check_manifest(&manifest, run, &model)?;
    let mut contents = Vec::with_capacity(MEMBERS.len());
    for entry in &manifest.files {
        let path = dir.join(&entry.name);
        let bytes = read_bounded(&path, entry.bytes)?;
        if bytes.len() as u64 != entry.bytes {
            return Err(CheckpointError::Malformed(
                "a member's size differs from the manifest",
            ));
        }
        if sha256(&bytes) != entry.sha256 {
            return Err(CheckpointError::Malformed(
                "a member's SHA-256 differs from the manifest",
            ));
        }
        contents.push(bytes);
    }
    let mut contents = contents.into_iter();
    let (Some(weights), Some(moments), Some(config_json), Some(tokenizer_json)) = (
        contents.next(),
        contents.next(),
        contents.next(),
        contents.next(),
    ) else {
        return Err(CheckpointError::Malformed("the member list"));
    };
    if sha256(&tokenizer_json) != run.tokenizer_sha256 {
        return Err(CheckpointError::Mismatch("the tokenizer"));
    }
    if sha256(&config_json) != run.config_sha256 {
        return Err(CheckpointError::Mismatch("the serving configuration"));
    }
    check_serving_config(&config_json, &run.shape)?;
    let params = decode_weights(model.layout(), &weights)?;
    let optimizer = FlatAdamW::from_bytes(
        &moments,
        model.layout().clone(),
        params,
        manifest.layout_sha256,
    )?;
    if optimizer.completed_steps() != manifest.optimizer.completed {
        return Err(CheckpointError::Mismatch(
            "the moment file's update count differs from the manifest",
        ));
    }
    let version = u32::try_from(manifest.sampler.version)
        .map_err(|_| CheckpointError::Malformed("the order version"))?;
    Ok(Checkpoint {
        generation: generation.to_owned(),
        optimizer,
        cursor: SamplerCursor {
            version,
            shards: manifest.sampler.shards,
            seed: manifest.sampler.seed,
            seq_len: manifest.sampler.seq_len,
            epoch: manifest.sampler.epoch,
            next: manifest.sampler.next,
            committed_labels: manifest.sampler.committed_labels,
            budget: manifest.sampler.budget,
        },
        config_json,
        tokenizer_json,
    })
}

/// Refuse a serving configuration that the Qwen3.5 loader would not read as `shape`.
/// The file is read through that loader, defaults included, and must give every block
/// full attention, the head tied to the token table, no experts, no multi-token head,
/// no rotation seed, no vision tower and every layer kept, with each dimension, the norm
/// epsilon, the rotary base and width and the context equal to `shape`'s. The per-layer
/// lists must have one entry per layer after loading, and a `layer_mask` the file spells
/// must already be one `true` per layer, since the loader reads a mask of another length
/// as every layer kept.
fn check_serving_config(config_json: &[u8], shape: &ModelShape) -> Result<(), CheckpointError> {
    let text = std::str::from_utf8(config_json)
        .map_err(|_| CheckpointError::Malformed("config.json is not UTF-8"))?;
    let config = Qwen35Config::from_config_json_str(text)
        .map_err(|_| CheckpointError::Malformed("config.json is not a Qwen3.5 configuration"))?;
    let raw: Map<String, Value> = serde_json::from_str(text)
        .map_err(|_| CheckpointError::Malformed("config.json is not a JSON object"))?;
    let spelled_masks_keep_every_layer = [
        raw.get("layer_mask"),
        raw.get("text_config").and_then(|t| t.get("layer_mask")),
    ]
    .into_iter()
    .flatten()
    .all(|mask| {
        mask.as_array().is_some_and(|entries| {
            entries.len() == shape.layers && entries.iter().all(|e| e.as_bool() == Some(true))
        })
    });
    let block = &shape.block;
    let describes = spelled_masks_keep_every_layer
        && config.layer_types.len() == shape.layers
        && config.layer_mask.len() == shape.layers
        && config.vocab_size == shape.vocab
        && config.num_hidden_layers == shape.layers
        && config.hidden_size == block.dim
        && config.num_attention_heads == block.q_heads
        && config.num_key_value_heads == block.kv_heads
        && config.head_dim == block.head_dim
        && config.rope_dim() == block.rope_dim
        && config.intermediate_size == block.ffn
        && config.rms_norm_eps.to_bits() == block.eps.to_bits()
        && config.rope_theta.to_bits() == shape.theta.to_bits()
        && config.max_position_embeddings == shape.context
        && config.tie_word_embeddings
        && !config.is_moe()
        && config.mtp_num_hidden_layers == 0
        && config.quarot_rotation_seed.is_none()
        && config.vision_config.is_none()
        && config.layer_mask.iter().all(|&kept| kept)
        && config
            .layer_types
            .iter()
            .all(|&kind| kind == LayerType::FullAttention);
    if !describes {
        return Err(CheckpointError::Mismatch(
            "the serving configuration does not describe the model",
        ));
    }
    Ok(())
}

/// The checks a manifest must pass against the run before any member is read.
fn check_manifest(
    manifest: &Manifest,
    run: &RunIdentity,
    model: &PretrainModel,
) -> Result<(), CheckpointError> {
    if manifest.layout != layout_entries(model.layout()) {
        return Err(CheckpointError::Mismatch("the tensor layout"));
    }
    if manifest.layout_sha256 != sha256(render_layout(&manifest.layout).as_bytes()) {
        return Err(CheckpointError::Malformed("the layout's SHA-256"));
    }
    if manifest.model != ModelRecord::of(&run.shape) {
        return Err(CheckpointError::Mismatch("the model shape"));
    }
    if manifest.init != InitRecord::of(run) {
        return Err(CheckpointError::Mismatch("the initialization"));
    }
    if manifest.plan != PlanRecord::of(run) {
        return Err(CheckpointError::Mismatch("the execution plan"));
    }
    let sampler = &manifest.sampler;
    if sampler.version != u64::from(ORDER_VERSION)
        || sampler.seed != run.sampler_seed
        || sampler.seq_len != run.seq_len
        || sampler.shards != run.shards
        || sampler.windows != run.windows
        || sampler.budget != run.train.budget
        || sampler.group != run.train.group
    {
        return Err(CheckpointError::Mismatch("the sampler"));
    }
    let completed = manifest.optimizer.completed;
    let total = updates_for_run(run.train.budget, run.windows, run.train.group, run.seq_len)?;
    if manifest.optimizer != OptimizerRecord::of(&run.train, completed, total)? {
        return Err(CheckpointError::Mismatch("the optimizer settings"));
    }
    if completed > total {
        return Err(CheckpointError::Mismatch(
            "more updates completed than the run holds",
        ));
    }
    if sampler.next > run.windows {
        return Err(CheckpointError::Mismatch("the cursor is past the epoch"));
    }
    let consumed = consumed_windows(
        completed,
        run.windows,
        run.train.group,
        run.train.budget,
        run.seq_len,
    )?;
    let position = sampler
        .epoch
        .checked_mul(run.windows)
        .and_then(|full| full.checked_add(sampler.next))
        .ok_or(CheckpointError::Malformed("the cursor overflows"))?;
    if position != consumed {
        return Err(CheckpointError::Mismatch(
            "the cursor is not where the completed updates left it",
        ));
    }
    let labels = u128::from(position) * u128::from(run.seq_len - 1);
    if u128::from(sampler.committed_labels) != labels.min(u128::from(run.train.budget)) {
        return Err(CheckpointError::Mismatch(
            "the committed label count is not the cursor's",
        ));
    }
    Ok(())
}

fn same_settings(a: &TrainConfig, b: &TrainConfig) -> bool {
    let bits = |c: &TrainConfig| {
        [
            c.peak_lr,
            c.final_lr,
            c.beta1,
            c.beta2,
            c.eps,
            c.weight_decay,
            c.clip,
        ]
        .map(f32::to_bits)
    };
    a.group == b.group
        && a.budget == b.budget
        && a.warmup == b.warmup
        && a.tile == b.tile
        && bits(a) == bits(b)
}

/// The generation's directory must hold exactly the members and the manifest, each a
/// regular file.
fn check_members(dir: &Path) -> Result<(), CheckpointError> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir).map_err(io_error("list", dir))? {
        let entry = entry.map_err(io_error("list", dir))?;
        let kind = entry
            .file_type()
            .map_err(io_error("inspect", &entry.path()))?;
        if !kind.is_file() {
            return Err(CheckpointError::Malformed(
                "the generation holds something other than a regular file",
            ));
        }
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| CheckpointError::Malformed("the generation holds a non-UTF-8 name"))?;
        found.push(name);
    }
    found.sort();
    let mut expected: Vec<&str> = MEMBERS.iter().copied().chain([MANIFEST_FILE]).collect();
    expected.sort_unstable();
    if found.iter().map(String::as_str).ne(expected) {
        return Err(CheckpointError::Malformed(
            "the generation does not hold exactly its members",
        ));
    }
    Ok(())
}

fn check_name(name: &str) -> Result<(), CheckpointError> {
    let allowed = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-');
    if name.is_empty()
        || name.len() > MAX_NAME
        || name.starts_with('.')
        || name == CURRENT
        || !name.bytes().all(allowed)
    {
        return Err(CheckpointError::BadName(name.to_owned()));
    }
    Ok(())
}

fn parse_pointer(bytes: &[u8]) -> Result<(String, [u8; 32]), CheckpointError> {
    let malformed = CheckpointError::Malformed("CURRENT is not a name, a space, a SHA-256 and LF");
    let Some(body) = bytes.strip_suffix(b"\n") else {
        return Err(malformed);
    };
    let text = std::str::from_utf8(body)
        .map_err(|_| CheckpointError::Malformed("CURRENT is not UTF-8"))?;
    let Some((name, digest)) = text.split_once(' ') else {
        return Err(malformed);
    };
    check_name(name)?;
    let digest = unhex::<32>(digest).ok_or(malformed)?;
    Ok((name.to_owned(), digest))
}

fn crash_after(stage: &'static str) -> Result<(), CheckpointError> {
    #[cfg(test)]
    if CRASH_AFTER.with(std::cell::Cell::get) == Some(stage) {
        return Err(CheckpointError::Injected(stage));
    }
    let _ = stage;
    Ok(())
}

fn io_error(action: &'static str, path: &Path) -> impl FnOnce(io::Error) -> CheckpointError {
    let path = path.to_path_buf();
    move |source| CheckpointError::Io {
        action,
        path,
        source,
    }
}

fn create_partial_dir(parent: &Path, generation: &str) -> Result<PathBuf, CheckpointError> {
    for attempt in 0..ATTEMPTS {
        let path = parent.join(format!(".{generation}.partial.{attempt}"));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(io_error("create", &path)(error)),
        }
    }
    Err(CheckpointError::Malformed(
        "too many unfinished generations in the parent",
    ))
}

fn create_partial_file(parent: &Path, bytes: &[u8]) -> Result<PathBuf, CheckpointError> {
    for attempt in 0..ATTEMPTS {
        let path = parent.join(format!(".{CURRENT}.partial.{attempt}"));
        match write_synced(&path, bytes) {
            Ok(()) => return Ok(path),
            Err(CheckpointError::Io { source, .. })
                if source.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(CheckpointError::Malformed(
        "too many unfinished pointers in the parent",
    ))
}

fn write_synced(path: &Path, bytes: &[u8]) -> Result<(), CheckpointError> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(io_error("create", path))?;
    file.write_all(bytes).map_err(io_error("write", path))?;
    file.sync_all().map_err(io_error("sync", path))
}

fn sync_dir(path: &Path) -> Result<(), CheckpointError> {
    File::open(path)
        .and_then(|dir| dir.sync_all())
        .map_err(io_error("sync", path))
}

/// Read a regular file of at most `limit` bytes.
fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, CheckpointError> {
    let meta = fs::symlink_metadata(path).map_err(io_error("read", path))?;
    if !meta.is_file() {
        return Err(CheckpointError::Malformed("a member is not a regular file"));
    }
    if meta.len() > limit {
        return Err(CheckpointError::Malformed(
            "a file is longer than its limit",
        ));
    }
    let bytes = fs::read(path).map_err(io_error("read", path))?;
    if bytes.len() as u64 > limit {
        return Err(CheckpointError::Malformed(
            "a file is longer than its limit",
        ));
    }
    Ok(bytes)
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0xf)]));
    }
    out
}

/// Exactly `2N` lowercase hex digits.
fn unhex<const N: usize>(text: &str) -> Option<[u8; N]> {
    let digit = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    };
    let raw = text.as_bytes();
    if raw.len() != 2 * N {
        return None;
    }
    let mut out = [0u8; N];
    for (slot, pair) in out.iter_mut().zip(raw.chunks_exact(2)) {
        *slot = (digit(pair[0])? << 4) | digit(pair[1])?;
    }
    Some(out)
}

/// A u64 written with no sign, no leading zero and no other characters.
fn decimal(text: &str) -> Option<u64> {
    if text.is_empty()
        || (text.len() > 1 && text.starts_with('0'))
        || !text.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    text.parse().ok()
}

// ---- the weights file ----

fn weights_header(layout: &ParamLayout) -> String {
    let mut header = String::from("{");
    for (index, slot) in layout.tensors().iter().enumerate() {
        if index > 0 {
            header.push(',');
        }
        push_string(&mut header, &slot.name);
        header.push_str(":{\"dtype\":\"F32\",\"shape\":[");
        let dims: Vec<String> = slot.shape.iter().map(ToString::to_string).collect();
        header.push_str(&dims.join(","));
        let start = 4 * slot.offset as u128;
        let end = 4 * (slot.offset as u128 + slot.len as u128);
        header.push_str(&format!("],\"data_offsets\":[{start},{end}]}}"));
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    header
}

fn encode_weights(layout: &ParamLayout, params: &[f32]) -> Result<Vec<u8>, CheckpointError> {
    let header = weights_header(layout);
    let data = params
        .len()
        .checked_mul(4)
        .ok_or(CheckpointError::Malformed("the weights overflow"))?;
    let mut out = Vec::with_capacity(8 + header.len() + data);
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for value in params {
        out.extend_from_slice(&value.to_le_bytes());
    }
    Ok(out)
}

/// The masters of a weights file with exactly the header this layout writes and
/// exactly 4N bytes of data after it.
fn decode_weights(layout: &ParamLayout, bytes: &[u8]) -> Result<Vec<f32>, CheckpointError> {
    let malformed = CheckpointError::Malformed("the weights file is not the layout's");
    let header = weights_header(layout);
    let Some(length) = bytes.get(..8) else {
        return Err(malformed);
    };
    let mut raw = [0u8; 8];
    raw.copy_from_slice(length);
    if u64::from_le_bytes(raw) != header.len() as u64 {
        return Err(malformed);
    }
    let start = 8 + header.len();
    if bytes.get(8..start) != Some(header.as_bytes()) {
        return Err(malformed);
    }
    let data = &bytes[start..];
    if data.len() as u128 != 4 * layout.scalars() as u128 {
        return Err(malformed);
    }
    Ok(data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

// ---- the manifest ----

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileEntry {
    name: String,
    bytes: u64,
    sha256: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LayoutEntry {
    name: String,
    shape: Vec<u64>,
    offset: u64,
    aliases: Vec<String>,
    decay: DecayGroup,
}

fn layout_entries(layout: &ParamLayout) -> Vec<LayoutEntry> {
    layout
        .tensors()
        .iter()
        .map(|slot| LayoutEntry {
            name: slot.name.clone(),
            shape: slot.shape.iter().map(|&dim| dim as u64).collect(),
            offset: slot.offset as u64,
            aliases: if slot.name == EMBED {
                vec![HEAD_ALIAS.to_owned()]
            } else {
                Vec::new()
            },
            decay: slot.decay,
        })
        .collect()
}

fn decay_name(decay: DecayGroup) -> &'static str {
    match decay {
        DecayGroup::Decay => "decay",
        DecayGroup::NoDecay => "none",
    }
}

fn render_layout(layout: &[LayoutEntry]) -> String {
    let mut out = String::from("[");
    for (index, entry) in layout.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let mut object = Object::open(&mut out);
        object.text("name", &entry.name);
        object.decimals("shape", &entry.shape);
        object.decimal("offset", entry.offset);
        object.text("dtype", "F32");
        object.texts("aliases", &entry.aliases);
        object.text("decay", decay_name(entry.decay));
        object.close();
    }
    out.push(']');
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ModelRecord {
    vocab: u64,
    layers: u64,
    dim: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    rope_dim: u64,
    ffn: u64,
    eps: u32,
    context: u64,
    theta: u64,
}

impl ModelRecord {
    fn of(shape: &ModelShape) -> Self {
        let block = &shape.block;
        Self {
            vocab: shape.vocab as u64,
            layers: shape.layers as u64,
            dim: block.dim as u64,
            q_heads: block.q_heads as u64,
            kv_heads: block.kv_heads as u64,
            head_dim: block.head_dim as u64,
            rope_dim: block.rope_dim as u64,
            ffn: block.ffn as u64,
            eps: block.eps.to_bits(),
            context: shape.context as u64,
            theta: shape.theta.to_bits(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct InitRecord {
    version: String,
    seed: u64,
    std: u64,
}

impl InitRecord {
    fn of(run: &RunIdentity) -> Self {
        Self {
            version: String::from_utf8_lossy(INIT_STREAM_VERSION).into_owned(),
            seed: run.init_seed,
            std: run.init_std.to_bits(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PlanRecord {
    source_revision: String,
    build: String,
    cpu_features: String,
    math_mode: String,
    tile_rows: u64,
    tile_cols: u64,
}

impl PlanRecord {
    fn of(run: &RunIdentity) -> Self {
        Self {
            source_revision: run.plan.source_revision.clone(),
            build: run.plan.build.clone(),
            cpu_features: run.plan.cpu_features.clone(),
            math_mode: run.plan.math_mode.clone(),
            tile_rows: run.train.tile.rows as u64,
            tile_cols: run.train.tile.cols as u64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SamplerRecord {
    version: u64,
    seed: u64,
    seq_len: u64,
    shards: Vec<[u8; 32]>,
    windows: u64,
    epoch: u64,
    next: u64,
    committed_labels: u64,
    budget: u64,
    group: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OptimizerRecord {
    completed: u64,
    next: u64,
    total: u64,
    warmup: u64,
    peak_lr: u32,
    final_lr: u32,
    beta1: u32,
    beta2: u32,
    eps: u32,
    weight_decay: u32,
    clip: u32,
}

impl OptimizerRecord {
    fn of(train: &TrainConfig, completed: u64, total: u64) -> Result<Self, CheckpointError> {
        Ok(Self {
            completed,
            next: completed
                .checked_add(1)
                .ok_or(CheckpointError::Malformed("the update count overflows"))?,
            total,
            warmup: train.warmup,
            peak_lr: train.peak_lr.to_bits(),
            final_lr: train.final_lr.to_bits(),
            beta1: train.beta1.to_bits(),
            beta2: train.beta2.to_bits(),
            eps: train.eps.to_bits(),
            weight_decay: train.weight_decay.to_bits(),
            clip: train.clip.to_bits(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Manifest {
    generation: String,
    files: Vec<FileEntry>,
    layout: Vec<LayoutEntry>,
    layout_sha256: [u8; 32],
    model: ModelRecord,
    init: InitRecord,
    plan: PlanRecord,
    sampler: SamplerRecord,
    optimizer: OptimizerRecord,
}

impl Manifest {
    fn render(&self) -> String {
        let mut out = String::new();
        let mut root = Object::open(&mut out);
        root.text("schema", SCHEMA);
        root.text("generation", &self.generation);
        root.key("files");
        root.out.push('[');
        for (index, file) in self.files.iter().enumerate() {
            if index > 0 {
                root.out.push(',');
            }
            let mut entry = Object::open(root.out);
            entry.text("name", &file.name);
            entry.decimal("bytes", file.bytes);
            entry.hex("sha256", &file.sha256);
            entry.close();
        }
        root.out.push(']');
        root.key("layout");
        root.out.push_str(&render_layout(&self.layout));
        root.hex("layout_sha256", &self.layout_sha256);

        root.key("model");
        let m = &self.model;
        let mut model = Object::open(root.out);
        model.decimal("vocab", m.vocab);
        model.decimal("layers", m.layers);
        model.decimal("dim", m.dim);
        model.decimal("q_heads", m.q_heads);
        model.decimal("kv_heads", m.kv_heads);
        model.decimal("head_dim", m.head_dim);
        model.decimal("rope_dim", m.rope_dim);
        model.decimal("ffn", m.ffn);
        model.bits32("eps", m.eps);
        model.decimal("context", m.context);
        model.bits64("theta", m.theta);
        model.close();

        root.key("init");
        let mut init = Object::open(root.out);
        init.text("version", &self.init.version);
        init.decimal("seed", self.init.seed);
        init.bits64("std", self.init.std);
        init.close();

        root.key("plan");
        let p = &self.plan;
        let mut plan = Object::open(root.out);
        plan.text("source_revision", &p.source_revision);
        plan.text("build", &p.build);
        plan.text("cpu_features", &p.cpu_features);
        plan.text("math_mode", &p.math_mode);
        plan.decimal("tile_rows", p.tile_rows);
        plan.decimal("tile_cols", p.tile_cols);
        plan.close();

        root.key("rng");
        root.out.push_str("[]");

        root.key("sampler");
        let s = &self.sampler;
        let mut sampler = Object::open(root.out);
        sampler.decimal("version", s.version);
        sampler.decimal("seed", s.seed);
        sampler.decimal("seq_len", s.seq_len);
        let shards: Vec<String> = s.shards.iter().map(|digest| hex(digest)).collect();
        sampler.texts("shards", &shards);
        sampler.decimal("windows", s.windows);
        sampler.decimal("epoch", s.epoch);
        sampler.decimal("next", s.next);
        sampler.decimal("committed_labels", s.committed_labels);
        sampler.decimal("budget", s.budget);
        sampler.decimal("group", s.group);
        sampler.close();

        root.key("optimizer");
        let o = &self.optimizer;
        let mut optimizer = Object::open(root.out);
        optimizer.decimal("completed", o.completed);
        optimizer.decimal("next", o.next);
        optimizer.decimal("total", o.total);
        optimizer.decimal("warmup", o.warmup);
        optimizer.bits32("peak_lr", o.peak_lr);
        optimizer.bits32("final_lr", o.final_lr);
        optimizer.bits32("beta1", o.beta1);
        optimizer.bits32("beta2", o.beta2);
        optimizer.bits32("eps", o.eps);
        optimizer.bits32("weight_decay", o.weight_decay);
        optimizer.bits32("clip", o.clip);
        optimizer.close();
        root.close();
        out.push('\n');
        out
    }

    /// Parse a manifest and require it to be in the one form [`Manifest::render`]
    /// writes.
    fn parse(bytes: &[u8]) -> Result<Self, CheckpointError> {
        let value: Value = serde_json::from_slice(bytes)
            .map_err(|_| CheckpointError::Malformed("the manifest is not JSON"))?;
        let root = Fields::of(
            &value,
            &[
                "schema",
                "generation",
                "files",
                "layout",
                "layout_sha256",
                "model",
                "init",
                "plan",
                "rng",
                "sampler",
                "optimizer",
            ],
        )?;
        if root.text("schema")? != SCHEMA {
            return Err(CheckpointError::Malformed("an unknown schema"));
        }
        if root.array("rng")?.is_empty().then_some(()).is_none() {
            return Err(CheckpointError::Malformed("a live random stream"));
        }
        let files_value = root.array("files")?;
        if files_value.len() != MEMBERS.len() {
            return Err(CheckpointError::Malformed("the member list"));
        }
        let mut files = Vec::with_capacity(MEMBERS.len());
        for (value, name) in files_value.iter().zip(MEMBERS) {
            let entry = Fields::of(value, &["name", "bytes", "sha256"])?;
            if entry.text("name")? != name {
                return Err(CheckpointError::Malformed("the member list"));
            }
            files.push(FileEntry {
                name: name.to_owned(),
                bytes: entry.decimal("bytes")?,
                sha256: entry.hex("sha256")?,
            });
        }
        let mut layout = Vec::new();
        for value in root.array("layout")? {
            let entry = Fields::of(
                value,
                &["name", "shape", "offset", "dtype", "aliases", "decay"],
            )?;
            if entry.text("dtype")? != "F32" {
                return Err(CheckpointError::Malformed("a tensor is not F32"));
            }
            let decay = match entry.text("decay")? {
                "decay" => DecayGroup::Decay,
                "none" => DecayGroup::NoDecay,
                _ => return Err(CheckpointError::Malformed("an unknown decay group")),
            };
            layout.push(LayoutEntry {
                name: entry.text("name")?.to_owned(),
                shape: entry.decimals("shape")?,
                offset: entry.decimal("offset")?,
                aliases: entry.texts("aliases")?,
                decay,
            });
        }
        let model = Fields::of(
            root.get("model")?,
            &[
                "vocab", "layers", "dim", "q_heads", "kv_heads", "head_dim", "rope_dim", "ffn",
                "eps", "context", "theta",
            ],
        )?;
        let init = Fields::of(root.get("init")?, &["version", "seed", "std"])?;
        let plan = Fields::of(
            root.get("plan")?,
            &[
                "source_revision",
                "build",
                "cpu_features",
                "math_mode",
                "tile_rows",
                "tile_cols",
            ],
        )?;
        let sampler = Fields::of(
            root.get("sampler")?,
            &[
                "version",
                "seed",
                "seq_len",
                "shards",
                "windows",
                "epoch",
                "next",
                "committed_labels",
                "budget",
                "group",
            ],
        )?;
        let optimizer = Fields::of(
            root.get("optimizer")?,
            &[
                "completed",
                "next",
                "total",
                "warmup",
                "peak_lr",
                "final_lr",
                "beta1",
                "beta2",
                "eps",
                "weight_decay",
                "clip",
            ],
        )?;
        let mut shards = Vec::new();
        for text in sampler.texts("shards")? {
            shards.push(unhex::<32>(&text).ok_or(CheckpointError::Malformed("a shard digest"))?);
        }
        let manifest = Self {
            generation: root.text("generation")?.to_owned(),
            files,
            layout,
            layout_sha256: root.hex("layout_sha256")?,
            model: ModelRecord {
                vocab: model.decimal("vocab")?,
                layers: model.decimal("layers")?,
                dim: model.decimal("dim")?,
                q_heads: model.decimal("q_heads")?,
                kv_heads: model.decimal("kv_heads")?,
                head_dim: model.decimal("head_dim")?,
                rope_dim: model.decimal("rope_dim")?,
                ffn: model.decimal("ffn")?,
                eps: model.bits32("eps")?,
                context: model.decimal("context")?,
                theta: model.bits64("theta")?,
            },
            init: InitRecord {
                version: init.text("version")?.to_owned(),
                seed: init.decimal("seed")?,
                std: init.bits64("std")?,
            },
            plan: PlanRecord {
                source_revision: plan.text("source_revision")?.to_owned(),
                build: plan.text("build")?.to_owned(),
                cpu_features: plan.text("cpu_features")?.to_owned(),
                math_mode: plan.text("math_mode")?.to_owned(),
                tile_rows: plan.decimal("tile_rows")?,
                tile_cols: plan.decimal("tile_cols")?,
            },
            sampler: SamplerRecord {
                version: sampler.decimal("version")?,
                seed: sampler.decimal("seed")?,
                seq_len: sampler.decimal("seq_len")?,
                shards,
                windows: sampler.decimal("windows")?,
                epoch: sampler.decimal("epoch")?,
                next: sampler.decimal("next")?,
                committed_labels: sampler.decimal("committed_labels")?,
                budget: sampler.decimal("budget")?,
                group: sampler.decimal("group")?,
            },
            optimizer: OptimizerRecord {
                completed: optimizer.decimal("completed")?,
                next: optimizer.decimal("next")?,
                total: optimizer.decimal("total")?,
                warmup: optimizer.decimal("warmup")?,
                peak_lr: optimizer.bits32("peak_lr")?,
                final_lr: optimizer.bits32("final_lr")?,
                beta1: optimizer.bits32("beta1")?,
                beta2: optimizer.bits32("beta2")?,
                eps: optimizer.bits32("eps")?,
                weight_decay: optimizer.bits32("weight_decay")?,
                clip: optimizer.bits32("clip")?,
            },
        };
        if manifest.render().as_bytes() != bytes {
            return Err(CheckpointError::Malformed(
                "the manifest is not in its one byte form",
            ));
        }
        Ok(manifest)
    }
}

/// Writes one JSON object with keys in call order.
struct Object<'a> {
    out: &'a mut String,
    first: bool,
}

impl<'a> Object<'a> {
    fn open(out: &'a mut String) -> Self {
        out.push('{');
        Self { out, first: true }
    }

    fn key(&mut self, key: &str) {
        if !self.first {
            self.out.push(',');
        }
        self.first = false;
        push_string(self.out, key);
        self.out.push(':');
    }

    fn text(&mut self, key: &str, value: &str) {
        self.key(key);
        push_string(self.out, value);
    }

    fn texts(&mut self, key: &str, values: &[String]) {
        self.key(key);
        self.out.push('[');
        for (index, value) in values.iter().enumerate() {
            if index > 0 {
                self.out.push(',');
            }
            push_string(self.out, value);
        }
        self.out.push(']');
    }

    fn decimal(&mut self, key: &str, value: u64) {
        self.text(key, &value.to_string());
    }

    fn decimals(&mut self, key: &str, values: &[u64]) {
        let texts: Vec<String> = values.iter().map(ToString::to_string).collect();
        self.texts(key, &texts);
    }

    fn hex(&mut self, key: &str, bytes: &[u8]) {
        self.text(key, &hex(bytes));
    }

    fn bits32(&mut self, key: &str, bits: u32) {
        self.hex(key, &bits.to_be_bytes());
    }

    fn bits64(&mut self, key: &str, bits: u64) {
        self.hex(key, &bits.to_be_bytes());
    }

    fn close(self) {
        self.out.push('}');
    }
}

fn push_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            ch if u32::from(ch) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(ch))),
            ch => out.push(ch),
        }
    }
    out.push('"');
}

/// The members of one JSON object, which must have exactly the expected keys.
struct Fields<'a> {
    map: &'a Map<String, Value>,
}

impl<'a> Fields<'a> {
    fn of(value: &'a Value, keys: &[&str]) -> Result<Self, CheckpointError> {
        let map = value.as_object().ok_or(CheckpointError::Malformed(
            "a manifest section is not an object",
        ))?;
        if map.len() != keys.len() || !keys.iter().all(|key| map.contains_key(*key)) {
            return Err(CheckpointError::Malformed(
                "a manifest section does not hold exactly its keys",
            ));
        }
        Ok(Self { map })
    }

    fn get(&self, key: &str) -> Result<&'a Value, CheckpointError> {
        self.map
            .get(key)
            .ok_or(CheckpointError::Malformed("a missing manifest key"))
    }

    fn text(&self, key: &str) -> Result<&'a str, CheckpointError> {
        self.get(key)?.as_str().ok_or(CheckpointError::Malformed(
            "a manifest value is not a string",
        ))
    }

    fn array(&self, key: &str) -> Result<&'a Vec<Value>, CheckpointError> {
        self.get(key)?
            .as_array()
            .ok_or(CheckpointError::Malformed("a manifest value is not a list"))
    }

    fn texts(&self, key: &str) -> Result<Vec<String>, CheckpointError> {
        self.array(key)?
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or(CheckpointError::Malformed(
                        "a manifest list holds a non-string",
                    ))
            })
            .collect()
    }

    fn decimal(&self, key: &str) -> Result<u64, CheckpointError> {
        decimal(self.text(key)?).ok_or(CheckpointError::Malformed("a counter is not a decimal u64"))
    }

    fn decimals(&self, key: &str) -> Result<Vec<u64>, CheckpointError> {
        self.texts(key)?
            .iter()
            .map(|text| {
                decimal(text).ok_or(CheckpointError::Malformed("a counter is not a decimal u64"))
            })
            .collect()
    }

    fn hex(&self, key: &str) -> Result<[u8; 32], CheckpointError> {
        unhex::<32>(self.text(key)?)
            .ok_or(CheckpointError::Malformed("a digest is not 64 hex digits"))
    }

    fn bits32(&self, key: &str) -> Result<u32, CheckpointError> {
        unhex::<4>(self.text(key)?)
            .map(u32::from_be_bytes)
            .ok_or(CheckpointError::Malformed(
                "an f32 setting is not 8 hex digits",
            ))
    }

    fn bits64(&self, key: &str) -> Result<u64, CheckpointError> {
        unhex::<8>(self.text(key)?)
            .map(u64::from_be_bytes)
            .ok_or(CheckpointError::Malformed(
                "an f64 setting is not 16 hex digits",
            ))
    }
}

#[cfg(test)]
mod tests;
