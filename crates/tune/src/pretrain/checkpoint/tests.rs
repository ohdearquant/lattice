use super::*;
use crate::pretrain::model::ModelShape;
use crate::pretrain::sampler::{BoundSampler, PackedSampler};
use crate::pretrain::shard::{ShardReader, ShardSpec, ShardWriter};
use crate::pretrain::trainer::StepReport;
use lattice_backward::block::BlockShape;
use lattice_backward::seq::Tile;

const TOKENIZER: &[u8] = b"{\"model\":{\"type\":\"BPE\"}}\n";
const CONFIG: &[u8] = br#"{"model_type":"qwen3_5_text","vocab_size":32,"num_hidden_layers":1,"hidden_size":8,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,"intermediate_size":12,"rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":10000.0,"partial_rotary_factor":0.5},"max_position_embeddings":4,"tie_word_embeddings":true,"layer_types":["full_attention"],"num_experts":null,"num_experts_per_tok":null,"moe_intermediate_size":null,"shared_expert_intermediate_size":null,"mtp_num_hidden_layers":0}
"#;
const A1_CONFIG: &[u8] = br#"{"model_type":"qwen3_5_text","vocab_size":260,"num_hidden_layers":2,"hidden_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":384,"rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":10000000.0,"partial_rotary_factor":0.25},"max_position_embeddings":128,"tie_word_embeddings":true,"layer_types":["full_attention","full_attention"],"num_experts":null,"num_experts_per_tok":null,"moe_intermediate_size":null,"shared_expert_intermediate_size":null,"mtp_num_hidden_layers":0}
"#;
const LEDGER: [u8; 32] = [2; 32];
const SEED: u64 = 7;
const STD: f64 = 0.02;

const SHAPE: ModelShape = ModelShape {
    vocab: 32,
    layers: 1,
    block: BlockShape {
        dim: 8,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        rope_dim: 2,
        ffn: 12,
        eps: 1e-6,
    },
    context: 4,
    theta: 1e4,
};

const A1: ModelShape = ModelShape {
    vocab: 260,
    layers: 2,
    block: BlockShape {
        dim: 128,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 32,
        rope_dim: 8,
        ffn: 384,
        eps: 1e-6,
    },
    context: 128,
    theta: 1e7,
};

fn shard(dir: &Path, name: &str, vocab: u32, eos: u32, docs: &[&[u32]]) -> ShardReader {
    let spec = ShardSpec {
        vocab_size: vocab,
        eos_id: eos,
        controls: vec![eos],
        tokenizer_sha256: sha256(TOKENIZER),
    };
    let mut writer = ShardWriter::create(&dir.join(format!("{name}.spool")), spec).expect("spool");
    for doc in docs {
        writer.push_doc(doc).expect("push");
    }
    writer.finish(LEDGER, &dir.join(name)).expect("finish")
}

/// Two shards of one document each: with S = 4 an epoch holds M = 3 windows.
fn fixture(dir: &Path) -> Vec<ShardReader> {
    vec![
        shard(dir, "first", 32, 9, &[&[10, 11, 12, 13, 14, 15]]),
        shard(dir, "second", 32, 9, &[&[20, 21, 22, 23, 24, 25]]),
    ]
}

/// Groups of 2 over epochs of 3 windows and a budget of 26 labels: 9 windows in
/// updates of 2, 1, 2, 1, 2, 1, the last window scoring 2 of its 3 labels.
fn config() -> TrainConfig {
    TrainConfig {
        group: 2,
        budget: 26,
        warmup: 1,
        peak_lr: 0.01,
        final_lr: 0.001,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.1,
        clip: 0.05,
        tile: Tile { rows: 2, cols: 5 },
    }
}

fn plan() -> ExecutionPlan {
    ExecutionPlan {
        source_revision: "0123456789abcdef0123456789abcdef01234567".to_owned(),
        build: "rustc 1.94.1 release aarch64-apple-darwin".to_owned(),
        cpu_features: "neon".to_owned(),
        math_mode: "strict".to_owned(),
    }
}

/// The serving configuration of each shape these tests train.
fn serving(shape: &ModelShape) -> &'static [u8] {
    if *shape == A1 { A1_CONFIG } else { CONFIG }
}

fn identity(
    split: &[ShardReader],
    shape: ModelShape,
    train: TrainConfig,
    seq_len: u64,
    windows: u64,
) -> RunIdentity {
    RunIdentity {
        shape,
        init_seed: SEED,
        init_std: STD,
        train,
        plan: plan(),
        sampler_seed: SEED,
        seq_len,
        windows,
        shards: split.iter().map(ShardReader::shard_sha256).collect(),
        tokenizer_sha256: sha256(TOKENIZER),
        config_sha256: sha256(serving(&shape)),
    }
}

fn small_run(split: &[ShardReader]) -> RunIdentity {
    identity(split, SHAPE, config(), 4, 3)
}

fn start<'a, const S: usize>(
    split: &'a [ShardReader],
    run: &RunIdentity,
) -> (BoundSampler<'a, S>, Trainer) {
    let bound = PackedSampler::<S>::new(run.sampler_seed, S)
        .expect("sampler")
        .bind(split, 0)
        .expect("bind");
    let model = PretrainModel::new(run.shape).expect("model");
    let params = model.init(run.init_seed, run.init_std).expect("init");
    let trainer = Trainer::new(model, params, run.train, &bound).expect("trainer");
    (bound, trainer)
}

fn resume<'a, const S: usize>(
    split: &'a [ShardReader],
    run: &RunIdentity,
    checkpoint: Checkpoint,
) -> (BoundSampler<'a, S>, Trainer) {
    let bound = PackedSampler::<S>::new(run.sampler_seed, S)
        .expect("sampler")
        .resume(split, &checkpoint.cursor, run.train.budget)
        .expect("resume");
    let model = PretrainModel::new(run.shape).expect("model");
    let trainer =
        Trainer::with_optimizer(model, checkpoint.optimizer, run.train, &bound).expect("trainer");
    (bound, trainer)
}

fn advance<const S: usize>(
    trainer: &mut Trainer,
    bound: &mut BoundSampler<'_, S>,
    updates: Option<u64>,
) -> Vec<StepReport> {
    let mut reports = Vec::new();
    while updates.is_none_or(|limit| (reports.len() as u64) < limit) {
        match trainer.step(bound).expect("step") {
            Some(report) => reports.push(report),
            None => break,
        }
    }
    reports
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn state(optimizer: &FlatAdamW) -> (Vec<u32>, Vec<u32>, Vec<u32>, u64) {
    let (m, v) = optimizer.moments();
    (
        bits(optimizer.params()),
        bits(m),
        bits(v),
        optimizer.completed_steps(),
    )
}

fn save<const S: usize>(
    parent: &Path,
    name: &str,
    run: &RunIdentity,
    trainer: &Trainer,
    bound: &BoundSampler<'_, S>,
) -> Result<PathBuf, CheckpointError> {
    let cursor = bound.cursor(run.train.budget).expect("cursor");
    save_checkpoint(
        parent,
        name,
        run,
        trainer,
        &cursor,
        bound.split(),
        serving(&run.shape),
        TOKENIZER,
    )
    .map(|saved| saved.dir)
}

/// A parent holding one generation saved after three of the small run's updates,
/// past the first epoch.
fn saved_after_three(dir: &Path, split: &[ShardReader]) -> PathBuf {
    let run = small_run(split);
    let (mut bound, mut trainer) = start::<4>(split, &run);
    assert_eq!(advance(&mut trainer, &mut bound, Some(3)).len(), 3);
    let parent = dir.join("checkpoints");
    fs::create_dir(&parent).expect("parent");
    save(&parent, "g3", &run, &trainer, &bound).expect("save");
    parent
}

fn manifest_of(parent: &Path, name: &str) -> Manifest {
    Manifest::parse(&fs::read(parent.join(name).join(MANIFEST_FILE)).expect("read")).expect("parse")
}

/// Store `manifest` as the generation's manifest and point CURRENT at it, so the
/// pointer and the manifest agree whatever the manifest says.
fn repoint(parent: &Path, name: &str, manifest: &[u8]) {
    fs::write(parent.join(name).join(MANIFEST_FILE), manifest).expect("manifest");
    let pointer = format!("{name} {}\n", hex(&sha256(manifest)));
    fs::write(parent.join(CURRENT), pointer).expect("pointer");
}

/// Apply `edit` to the generation's manifest, record the members' current sizes and
/// hashes in it, and repoint: a change made this way is consistent everywhere.
fn rewrite(parent: &Path, name: &str, edit: impl FnOnce(&mut Manifest)) {
    let mut manifest = manifest_of(parent, name);
    edit(&mut manifest);
    for entry in &mut manifest.files {
        let bytes = fs::read(parent.join(name).join(&entry.name)).expect("member");
        entry.bytes = bytes.len() as u64;
        entry.sha256 = sha256(&bytes);
    }
    repoint(parent, name, manifest.render().as_bytes());
}

fn edit_member(parent: &Path, name: &str, member: &str, edit: impl FnOnce(&mut Vec<u8>)) {
    let path = parent.join(name).join(member);
    let mut bytes = fs::read(&path).expect("member");
    edit(&mut bytes);
    fs::write(&path, bytes).expect("member");
}

fn crash_after_stage(stage: Option<&'static str>) {
    CRASH_AFTER.with(|cell| cell.set(stage));
}

fn entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .expect("list")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .into_string()
                .expect("name")
        })
        .collect();
    names.sort();
    names
}

#[test]
fn a_restored_run_continues_bit_for_bit() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let run = small_run(&split);
    let (mut bound, mut trainer) = start::<4>(&split, &run);
    assert_eq!(trainer.total_updates(), 6);
    let reference = advance(&mut trainer, &mut bound, None);
    let summary: Vec<(u64, u64, u64, u64, u64)> = reference
        .iter()
        .map(|r| (r.update, r.epoch, r.first, r.windows, r.valid))
        .collect();
    assert_eq!(
        summary,
        vec![
            (1, 0, 0, 2, 6),
            (2, 0, 2, 1, 3),
            (3, 1, 0, 2, 6),
            (4, 1, 2, 1, 3),
            (5, 2, 0, 2, 6),
            (6, 2, 2, 1, 2),
        ]
    );
    let finished = state(trainer.optimizer());

    for k in [0usize, 3, 6] {
        let parent = dir.path().join(format!("run-{k}"));
        fs::create_dir(&parent).expect("parent");
        let (mut bound, mut trainer) = start::<4>(&split, &run);
        assert_eq!(
            advance(&mut trainer, &mut bound, Some(k as u64)),
            reference[..k]
        );
        let name = format!("g{k}");
        let path = save(&parent, &name, &run, &trainer, &bound).expect("save");
        assert_eq!(path, parent.join(&name));
        let at_save = state(trainer.optimizer());
        drop((bound, trainer));

        let checkpoint = load_checkpoint(&parent, &run).expect("load");
        assert_eq!(checkpoint.generation, name);
        assert_eq!(checkpoint.config_json, CONFIG);
        assert_eq!(checkpoint.tokenizer_json, TOKENIZER);
        assert_eq!(state(&checkpoint.optimizer), at_save);
        let (mut bound, mut trainer) = resume::<4>(&split, &run, checkpoint);
        assert_eq!(advance(&mut trainer, &mut bound, None), reference[k..]);
        assert_eq!(state(trainer.optimizer()), finished);
        assert_eq!(entries(&parent), vec![CURRENT.to_owned(), name]);
    }
}

#[test]
fn the_generation_holds_the_members_and_a_canonical_manifest() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let parent = saved_after_three(dir.path(), &split);
    let generation = parent.join("g3");
    assert_eq!(
        entries(&generation),
        vec![
            ADAM_FILE,
            CONFIG_FILE,
            MANIFEST_FILE,
            MODEL_FILE,
            TOKENIZER_FILE
        ]
    );
    assert_eq!(
        fs::read(generation.join(CONFIG_FILE)).expect("config"),
        CONFIG
    );
    let bytes = fs::read(generation.join(MANIFEST_FILE)).expect("manifest");
    let pointer = fs::read(parent.join(CURRENT)).expect("pointer");
    assert_eq!(
        pointer,
        format!("g3 {}\n", hex(&sha256(&bytes))).into_bytes()
    );
    let text = std::str::from_utf8(&bytes).expect("utf8");
    assert!(
        text.starts_with("{\"schema\":\"lattice-pretrain-checkpoint/1\",\"generation\":\"g3\",")
    );
    assert!(text.ends_with("}\n"));
    for needle in [
        "\"sampler\":{\"version\":\"1\",\"seed\":\"7\",\"seq_len\":\"4\",",
        "\"windows\":\"3\",\"epoch\":\"1\",\"next\":\"2\",\"committed_labels\":\"15\",\"budget\":\"26\",\"group\":\"2\"}",
        "\"optimizer\":{\"completed\":\"3\",\"next\":\"4\",\"total\":\"6\",\"warmup\":\"1\",",
        "\"clip\":\"3d4ccccd\"}",
        "\"init\":{\"version\":\"I1v1\",\"seed\":\"7\",\"std\":\"3f947ae147ae147b\"}",
        "\"aliases\":[\"lm_head.weight\"]",
        "\"rng\":[]",
    ] {
        assert!(text.contains(needle), "the manifest lacks {needle}");
    }
    let manifest = manifest_of(&parent, "g3");
    assert_eq!(manifest.render().as_bytes(), bytes.as_slice());
    let weights = fs::read(generation.join(MODEL_FILE)).expect("weights");
    let adam = fs::read(generation.join(ADAM_FILE)).expect("adam");
    let scalars = PretrainModel::new(SHAPE).expect("model").layout().scalars();
    assert_eq!(adam.len(), 56 + 8 * scalars);
    let header = u64::from_le_bytes(weights[..8].try_into().expect("length")) as usize;
    assert_eq!(header % 8, 0);
    assert_eq!(weights.len(), 8 + header + 4 * scalars);
}

#[test]
fn a_damaged_member_or_pointer_is_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let parent = saved_after_three(dir.path(), &split);
    let run = small_run(&split);
    let generation = parent.join("g3");
    for member in [
        MODEL_FILE,
        ADAM_FILE,
        CONFIG_FILE,
        TOKENIZER_FILE,
        MANIFEST_FILE,
    ] {
        let path = generation.join(member);
        let original = fs::read(&path).expect("member");
        let mut damaged = original.clone();
        let last = damaged.len() - 1;
        damaged[last] ^= 1;
        fs::write(&path, &damaged).expect("damage");
        let error = load_checkpoint(&parent, &run).expect_err(member);
        assert!(
            matches!(error, CheckpointError::Malformed(m) if m.contains("SHA-256")),
            "{member}: {error}"
        );
        fs::write(&path, &original).expect("restore");
    }
    load_checkpoint(&parent, &run).expect("restored");

    let pointer = fs::read(parent.join(CURRENT)).expect("pointer");
    let text = String::from_utf8(pointer.clone()).expect("utf8");
    let flipped = if text.ends_with("0\n") { "1\n" } else { "0\n" };
    let damaged = [
        format!("{}{flipped}", &text[..text.len() - 2]),
        text.trim_end().to_owned(),
        format!("{text}\n"),
        text.replacen(' ', "  ", 1),
        text.to_uppercase().replace("G3", "g3"),
        text.replace("g3", "g4"),
        text.replace("g3", "../g3"),
    ];
    for (index, bad) in damaged.iter().enumerate() {
        fs::write(parent.join(CURRENT), bad).expect("pointer");
        assert!(
            load_checkpoint(&parent, &run).is_err(),
            "pointer {index}: {bad:?}"
        );
    }
    fs::write(parent.join(CURRENT), &pointer).expect("pointer");
    load_checkpoint(&parent, &run).expect("restored");
}

#[test]
fn a_consistent_rewrite_the_run_did_not_leave_is_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let parent = saved_after_three(dir.path(), &split);
    let run = small_run(&split);
    let pristine: Vec<(String, Vec<u8>)> = entries(&parent.join("g3"))
        .into_iter()
        .map(|name| {
            let bytes = fs::read(parent.join("g3").join(&name)).expect("member");
            (name, bytes)
        })
        .collect();
    let pointer = fs::read(parent.join(CURRENT)).expect("pointer");
    let reset = || {
        for (name, bytes) in &pristine {
            fs::write(parent.join("g3").join(name), bytes).expect("member");
        }
        fs::write(parent.join(CURRENT), &pointer).expect("pointer");
    };

    // An earlier position the sampler alone would accept: three windows in, with the
    // labels those windows commit, while the moments say three updates are done.
    rewrite(&parent, "g3", |m| {
        m.sampler.epoch = 1;
        m.sampler.next = 0;
        m.sampler.committed_labels = 9;
    });
    let earlier = load_checkpoint(&parent, &run).expect_err("earlier cursor");
    assert!(
        matches!(earlier, CheckpointError::Mismatch(m) if m.contains("cursor")),
        "{earlier}"
    );
    reset();

    rewrite(&parent, "g3", |m| m.sampler.committed_labels = 14);
    assert!(matches!(
        load_checkpoint(&parent, &run),
        Err(CheckpointError::Mismatch(m)) if m.contains("label")
    ));
    reset();

    // The update count in the manifest and in the moment file must agree.
    rewrite(&parent, "g3", |m| {
        m.optimizer.completed = 2;
        m.optimizer.next = 3;
        m.sampler.epoch = 0;
        m.sampler.next = 3;
        m.sampler.committed_labels = 9;
    });
    assert!(matches!(
        load_checkpoint(&parent, &run),
        Err(CheckpointError::Mismatch(m)) if m.contains("update count")
    ));
    reset();

    rewrite(&parent, "g3", |m| m.optimizer.total = 7);
    assert!(matches!(
        load_checkpoint(&parent, &run),
        Err(CheckpointError::Mismatch("the optimizer settings"))
    ));
    reset();

    edit_member(&parent, "g3", TOKENIZER_FILE, |b| {
        *b = b"{\"model\":{\"type\":\"WordPiece\"}}\n".to_vec();
    });
    rewrite(&parent, "g3", |_| {});
    assert!(matches!(
        load_checkpoint(&parent, &run),
        Err(CheckpointError::Mismatch("the tokenizer"))
    ));
    reset();

    edit_member(&parent, "g3", ADAM_FILE, |b| b.truncate(b.len() - 4));
    rewrite(&parent, "g3", |_| {});
    assert!(matches!(
        load_checkpoint(&parent, &run),
        Err(CheckpointError::Optim(OptimError::BadState(_)))
    ));
    reset();

    edit_member(&parent, "g3", MODEL_FILE, |b| b.extend_from_slice(&[0; 4]));
    rewrite(&parent, "g3", |_| {});
    assert!(matches!(
        load_checkpoint(&parent, &run),
        Err(CheckpointError::Malformed(m)) if m.contains("weights")
    ));
    reset();

    edit_member(&parent, "g3", MODEL_FILE, |b| b.truncate(b.len() - 4));
    rewrite(&parent, "g3", |_| {});
    assert!(matches!(
        load_checkpoint(&parent, &run),
        Err(CheckpointError::Malformed(m)) if m.contains("weights")
    ));
    reset();

    // A nonfinite master in an otherwise consistent generation.
    edit_member(&parent, "g3", MODEL_FILE, |b| {
        let at = b.len() - 4;
        b[at..].copy_from_slice(&f32::NAN.to_le_bytes());
    });
    rewrite(&parent, "g3", |_| {});
    assert!(matches!(
        load_checkpoint(&parent, &run),
        Err(CheckpointError::Optim(OptimError::NonFinite(_)))
    ));
    reset();

    fs::write(parent.join("g3").join("notes.txt"), b"x").expect("extra");
    assert!(matches!(
        load_checkpoint(&parent, &run),
        Err(CheckpointError::Malformed(m)) if m.contains("exactly its members")
    ));
    fs::remove_file(parent.join("g3").join("notes.txt")).expect("remove");
    load_checkpoint(&parent, &run).expect("restored");
}

#[test]
fn a_manifest_outside_its_one_form_is_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let parent = saved_after_three(dir.path(), &split);
    let run = small_run(&split);
    let original = fs::read(parent.join("g3").join(MANIFEST_FILE)).expect("manifest");
    let text = String::from_utf8(original.clone()).expect("utf8");
    let schema = "\"schema\":\"lattice-pretrain-checkpoint/1\",";
    let variants = [
        (
            "a duplicate key",
            text.replacen(schema, &format!("{schema}{schema}"), 1),
        ),
        (
            "an extra key",
            text.replacen(schema, &format!("{schema}\"note\":\"x\","), 1),
        ),
        ("a missing key", text.replacen("\"rng\":[],", "", 1)),
        (
            "spacing",
            text.replacen("\"generation\":", "\"generation\": ", 1),
        ),
        ("no final LF", text.trim_end().to_owned()),
        (
            "an overflowing counter",
            text.replacen(
                "\"completed\":\"3\"",
                "\"completed\":\"18446744073709551616\"",
                1,
            ),
        ),
        (
            "a leading zero",
            text.replacen("\"completed\":\"3\"", "\"completed\":\"03\"", 1),
        ),
        (
            "a signed counter",
            text.replacen("\"completed\":\"3\"", "\"completed\":\"+3\"", 1),
        ),
        (
            "a JSON number",
            text.replacen("\"completed\":\"3\"", "\"completed\":3", 1),
        ),
        (
            "an uppercase digest",
            text.replacen("\"clip\":\"3d4ccccd\"", "\"clip\":\"3D4CCCCD\"", 1),
        ),
        (
            "another schema",
            text.replacen("checkpoint/1", "checkpoint/2", 1),
        ),
        (
            "a live random stream",
            text.replacen("\"rng\":[]", "\"rng\":[\"1\"]", 1),
        ),
        (
            "another generation",
            text.replacen("\"generation\":\"g3\"", "\"generation\":\"g2\"", 1),
        ),
    ];
    for (what, variant) in &variants {
        assert_ne!(
            variant.as_bytes(),
            original.as_slice(),
            "{what} changed nothing"
        );
        repoint(&parent, "g3", variant.as_bytes());
        let error = load_checkpoint(&parent, &run).expect_err(what);
        assert!(
            matches!(
                error,
                CheckpointError::Malformed(_) | CheckpointError::Mismatch(_)
            ),
            "{what}: {error}"
        );
    }
    repoint(&parent, "g3", &original);
    load_checkpoint(&parent, &run).expect("restored");
}

#[test]
fn a_generation_of_another_run_is_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let parent = saved_after_three(dir.path(), &split);
    let run = small_run(&split);
    let mut cases: Vec<(&str, RunIdentity)> = Vec::new();
    let mut other = run.clone();
    other.plan.source_revision.push('0');
    cases.push(("the execution plan", other));
    let mut other = run.clone();
    other.plan.math_mode = "fast".to_owned();
    cases.push(("the execution plan", other));
    let mut other = run.clone();
    other.train.tile = Tile { rows: 4, cols: 5 };
    cases.push(("the execution plan", other));
    let mut other = run.clone();
    other.init_seed = 8;
    cases.push(("the initialization", other));
    let mut other = run.clone();
    other.init_std = 0.021;
    cases.push(("the initialization", other));
    let mut other = run.clone();
    other.train.clip = 0.06;
    cases.push(("the optimizer settings", other));
    let mut other = run.clone();
    other.train.warmup = 2;
    cases.push(("the optimizer settings", other));
    let mut other = run.clone();
    other.sampler_seed = 8;
    cases.push(("the sampler", other));
    let mut other = run.clone();
    other.shards.reverse();
    cases.push(("the sampler", other));
    let mut other = run.clone();
    other.train.budget = 27;
    cases.push(("the sampler", other));
    let mut other = run.clone();
    other.shape.block.eps = 1e-5;
    cases.push(("the model shape", other));
    let mut other = run.clone();
    other.shape.vocab = 33;
    cases.push(("the tensor layout", other));
    let mut other = run.clone();
    other.tokenizer_sha256[0] ^= 1;
    cases.push(("the tokenizer", other));
    let mut other = run.clone();
    other.config_sha256[0] ^= 1;
    cases.push(("the serving configuration", other));
    for (expected, other) in &cases {
        let error = load_checkpoint(&parent, other).expect_err(expected);
        assert!(
            matches!(error, CheckpointError::Mismatch(m) if m == *expected),
            "expected {expected}, got {error}"
        );
    }
    load_checkpoint(&parent, &run).expect("the run's own");
}

#[test]
fn save_refuses_before_writing_anything() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let run = small_run(&split);
    let (mut bound, mut trainer) = start::<4>(&split, &run);
    advance(&mut trainer, &mut bound, Some(3));
    let parent = dir.path().join("checkpoints");
    fs::create_dir(&parent).expect("parent");
    let cursor = bound.cursor(run.train.budget).expect("cursor");

    for name in [
        "",
        ".g",
        "CURRENT",
        "a/b",
        "a b",
        "..",
        "g\u{e9}",
        "g".repeat(129).as_str(),
    ] {
        assert!(
            matches!(
                save_checkpoint(
                    &parent, name, &run, &trainer, &cursor, &split, CONFIG, TOKENIZER
                ),
                Err(CheckpointError::BadName(_))
            ),
            "{name:?}"
        );
    }
    let mut earlier = cursor.clone();
    earlier.epoch = 1;
    earlier.next = 0;
    earlier.committed_labels = 9;
    assert!(matches!(
        save_checkpoint(&parent, "g", &run, &trainer, &earlier, &split, CONFIG, TOKENIZER),
        Err(CheckpointError::Mismatch(m)) if m.contains("cursor")
    ));
    let mut other = run.clone();
    other.train.clip = 0.06;
    assert!(matches!(
        save_checkpoint(
            &parent, "g", &other, &trainer, &cursor, &split, CONFIG, TOKENIZER
        ),
        Err(CheckpointError::Mismatch("the optimizer settings"))
    ));
    let mut other = run.clone();
    other.windows = 4;
    assert!(matches!(
        save_checkpoint(
            &parent, "g", &other, &trainer, &cursor, &split, CONFIG, TOKENIZER
        ),
        Err(CheckpointError::Mismatch("the sampler"))
    ));
    assert!(matches!(
        save_checkpoint(&parent, "g", &run, &trainer, &cursor, &split, CONFIG, b"{}"),
        Err(CheckpointError::Mismatch("the tokenizer"))
    ));
    let mut other = run.clone();
    other.config_sha256 = sha256(b"{}");
    assert!(matches!(
        save_checkpoint(
            &parent, "g", &other, &trainer, &cursor, &split, CONFIG, TOKENIZER
        ),
        Err(CheckpointError::Mismatch("the serving configuration"))
    ));
    for config in [&b"[]"[..], b"{", b"\"text\"", b""] {
        let mut other = run.clone();
        other.config_sha256 = sha256(config);
        assert!(
            matches!(
                save_checkpoint(
                    &parent, "g", &other, &trainer, &cursor, &split, config, TOKENIZER
                ),
                Err(CheckpointError::Malformed(
                    "config.json is not a JSON object"
                ))
            ),
            "{config:?}"
        );
    }
    assert!(entries(&parent).is_empty());

    save_checkpoint(
        &parent, "g", &run, &trainer, &cursor, &split, CONFIG, TOKENIZER,
    )
    .expect("save");
    let before = entries(&parent);
    assert!(matches!(
        save_checkpoint(
            &parent, "g", &run, &trainer, &cursor, &split, CONFIG, TOKENIZER
        ),
        Err(CheckpointError::Exists(_))
    ));
    assert_eq!(entries(&parent), before);
}

#[test]
fn an_interrupted_save_leaves_current_naming_a_whole_generation() {
    assert_eq!(STAGES.len(), 8);
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let run = small_run(&split);
    for (index, stage) in STAGES.iter().copied().enumerate() {
        let parent = dir.path().join(format!("stage-{index}"));
        fs::create_dir(&parent).expect("parent");
        let (mut bound, mut trainer) = start::<4>(&split, &run);
        save(&parent, "g0", &run, &trainer, &bound).expect("first");
        advance(&mut trainer, &mut bound, Some(1));
        crash_after_stage(Some(stage));
        let stopped = save(&parent, "g1", &run, &trainer, &bound);
        crash_after_stage(None);
        assert!(
            matches!(stopped, Err(CheckpointError::Injected(s)) if s == stage),
            "{stage}: {stopped:?}"
        );
        let published = index >= 6;
        let loaded = load_checkpoint(&parent, &run).expect(stage);
        assert_eq!(
            loaded.generation,
            if published { "g1" } else { "g0" },
            "{stage}"
        );
        assert_eq!(
            loaded.optimizer.completed_steps(),
            u64::from(published),
            "{stage}"
        );
        assert_eq!(parent.join("g1").exists(), index >= 3, "{stage}");

        let retry = save(&parent, "g1", &run, &trainer, &bound);
        if index >= 3 {
            assert!(matches!(retry, Err(CheckpointError::Exists(_))), "{stage}");
            if !published {
                save(&parent, "g1b", &run, &trainer, &bound).expect("another name");
            }
        } else {
            retry.expect("retry");
        }
        let resumed = load_checkpoint(&parent, &run).expect("resumed");
        assert_eq!(resumed.optimizer.completed_steps(), 1, "{stage}");
    }

    let empty = dir.path().join("empty");
    fs::create_dir(&empty).expect("parent");
    let (bound, trainer) = start::<4>(&split, &run);
    crash_after_stage(Some(STAGES[5]));
    let stopped = save(&empty, "g0", &run, &trainer, &bound);
    crash_after_stage(None);
    assert!(stopped.is_err());
    assert!(matches!(
        load_checkpoint(&empty, &run),
        Err(CheckpointError::Io { .. })
    ));
}

#[cfg(feature = "safetensors")]
#[test]
fn the_weights_file_reads_as_safetensors() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let parent = saved_after_three(dir.path(), &split);
    let run = small_run(&split);
    let loaded = load_checkpoint(&parent, &run).expect("load");
    let bytes = fs::read(parent.join("g3").join(MODEL_FILE)).expect("weights");
    let tensors = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
    let layout = loaded.optimizer.layout();
    assert_eq!(tensors.len(), layout.tensors().len());
    for slot in layout.tensors() {
        let view = tensors.tensor(&slot.name).expect("tensor");
        assert_eq!(view.dtype(), safetensors::Dtype::F32);
        assert_eq!(view.shape(), slot.shape.as_slice());
        let expected: Vec<u8> = loaded.optimizer.params()[slot.offset..slot.offset + slot.len]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(view.data(), expected.as_slice());
    }
}

fn edited(config: &[u8], edit: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
    let mut value: serde_json::Value = serde_json::from_slice(config).expect("config");
    edit(&mut value);
    serde_json::to_vec(&value).expect("render")
}

#[test]
fn a_serving_configuration_that_does_not_describe_the_model_is_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let run = small_run(&split);
    let (mut bound, mut trainer) = start::<4>(&split, &run);
    assert_eq!(advance(&mut trainer, &mut bound, Some(1)).len(), 1);
    let cursor = bound.cursor(run.train.budget).expect("cursor");
    let parent = dir.path().join("checkpoints");
    fs::create_dir(&parent).expect("parent");
    let attempt = |name: &str, config: &[u8]| {
        let mut other = run.clone();
        other.config_sha256 = sha256(config);
        save_checkpoint(
            &parent, name, &other, &trainer, &cursor, &split, config, TOKENIZER,
        )
    };

    // The control: the fixture rendered again with nothing changed is accepted.
    attempt("control", &edited(CONFIG, |_| {})).expect("the model's own configuration");
    let saved = entries(&parent);

    type Edit = Box<dyn Fn(&mut serde_json::Value)>;
    let refused: [(&str, Edit); 15] = [
        ("vocabulary", Box::new(|c| c["vocab_size"] = 64.into())),
        ("width", Box::new(|c| c["hidden_size"] = 16.into())),
        (
            "depth",
            Box::new(|c| {
                c["num_hidden_layers"] = 2.into();
                c["layer_types"] = serde_json::json!(["full_attention", "full_attention"]);
            }),
        ),
        (
            "query heads",
            Box::new(|c| c["num_attention_heads"] = 2.into()),
        ),
        (
            "key and value heads",
            Box::new(|c| c["num_key_value_heads"] = 1.into()),
        ),
        ("head width", Box::new(|c| c["head_dim"] = 8.into())),
        (
            "rotary width",
            Box::new(|c| c["rope_parameters"]["partial_rotary_factor"] = 1.0.into()),
        ),
        (
            "rotary base",
            Box::new(|c| c["rope_parameters"]["rope_theta"] = 1e6.into()),
        ),
        (
            "ffn width",
            Box::new(|c| c["intermediate_size"] = 24.into()),
        ),
        (
            "norm epsilon",
            Box::new(|c| c["rms_norm_eps"] = 1e-5.into()),
        ),
        (
            "context",
            Box::new(|c| c["max_position_embeddings"] = 8.into()),
        ),
        (
            "untied head",
            Box::new(|c| c["tie_word_embeddings"] = false.into()),
        ),
        (
            "linear attention",
            Box::new(|c| c["layer_types"] = serde_json::json!(["linear_attention"])),
        ),
        ("experts", Box::new(|c| c["num_experts"] = 4.into())),
        (
            "multi-token head",
            Box::new(|c| c["mtp_num_hidden_layers"] = 1.into()),
        ),
    ];
    for (what, edit) in refused {
        let config = edited(CONFIG, |c| edit(c));
        assert!(
            matches!(
                attempt("g", &config),
                Err(CheckpointError::Mismatch(
                    "the serving configuration does not describe the model"
                ))
            ),
            "{what}"
        );
    }
    for (what, config) in [
        ("no dimensions", b"{}".to_vec()),
        (
            "another family",
            edited(CONFIG, |c| c["model_type"] = "llama".into()),
        ),
    ] {
        assert!(
            matches!(
                attempt("g", &config),
                Err(CheckpointError::Malformed(
                    "config.json is not a Qwen3.5 configuration"
                ))
            ),
            "{what}"
        );
    }
    assert_eq!(entries(&parent), saved);

    // A generation whose stored configuration was replaced, with every hash and the
    // run's digest made to agree, is refused when it is read.
    let load = dir.path().join("load");
    fs::create_dir(&load).expect("load");
    let parent = saved_after_three(&load, &split);
    let bad = edited(CONFIG, |c| c["hidden_size"] = 16.into());
    edit_member(&parent, "g3", CONFIG_FILE, |bytes| *bytes = bad.clone());
    rewrite(&parent, "g3", |_| {});
    let mut other = run.clone();
    other.config_sha256 = sha256(&bad);
    assert!(matches!(
        load_checkpoint(&parent, &other),
        Err(CheckpointError::Mismatch(
            "the serving configuration does not describe the model"
        ))
    ));
    edit_member(&parent, "g3", CONFIG_FILE, |bytes| *bytes = CONFIG.to_vec());
    rewrite(&parent, "g3", |_| {});
    load_checkpoint(&parent, &run).expect("restored");
}

#[test]
fn a_save_hashes_every_shard_again_and_reports_the_time() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let run = small_run(&split);
    let (mut bound, mut trainer) = start::<4>(&split, &run);
    assert_eq!(advance(&mut trainer, &mut bound, Some(1)).len(), 1);
    let cursor = bound.cursor(run.train.budget).expect("cursor");
    let parent = dir.path().join("checkpoints");
    fs::create_dir(&parent).expect("parent");

    let saved = save_checkpoint(
        &parent, "g", &run, &trainer, &cursor, &split, CONFIG, TOKENIZER,
    )
    .expect("save");
    assert_eq!(saved.dir, parent.join("g"));
    assert_eq!(saved.shards_verified, split.len());
    assert!(split.len() > 1);

    // A split that is not the cursor's, here one shard short, is refused first.
    assert!(matches!(
        save_checkpoint(
            &parent,
            "h",
            &run,
            &trainer,
            &cursor,
            &split[1..],
            CONFIG,
            TOKENIZER
        ),
        Err(CheckpointError::Mismatch("the shards"))
    ));
    assert!(!parent.join("h").exists());
}

#[cfg(unix)]
#[test]
fn a_shard_changed_after_it_was_opened_refuses_the_save() {
    use std::io::{Seek, SeekFrom};
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let run = small_run(&split);
    let (mut bound, mut trainer) = start::<4>(&split, &run);
    assert_eq!(advance(&mut trainer, &mut bound, Some(1)).len(), 1);
    let cursor = bound.cursor(run.train.budget).expect("cursor");
    let parent = dir.path().join("checkpoints");
    fs::create_dir(&parent).expect("parent");

    // Rewrite one byte of the last shard's payload in place; the mapping sees it.
    let changed = split.last().expect("a shard");
    let path = changed.path().to_path_buf();
    let len = fs::metadata(&path).expect("metadata").len();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).expect("writable");
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .expect("open");
    let at = len - 33;
    file.seek(SeekFrom::Start(at)).expect("seek");
    let mut byte = [0u8; 1];
    std::io::Read::read_exact(&mut file, &mut byte).expect("read");
    file.seek(SeekFrom::Start(at)).expect("seek");
    file.write_all(&[byte[0] ^ 0x01]).expect("write");
    file.sync_all().expect("sync");
    drop(file);

    let expected = hex(&changed.shard_sha256());
    match save_checkpoint(
        &parent, "g", &run, &trainer, &cursor, &split, CONFIG, TOKENIZER,
    ) {
        Err(CheckpointError::ShardChanged {
            path: named,
            expected: e,
            found,
        }) => {
            assert_eq!(named, path);
            assert_eq!(e, expected);
            assert_ne!(found, expected);
            assert_eq!(found.len(), 64);
        }
        other => panic!("expected a changed shard, got {other:?}"),
    }
    assert!(entries(&parent).is_empty());
}

#[test]
fn per_layer_lists_of_another_length_are_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let run = small_run(&split);
    let (mut bound, mut trainer) = start::<4>(&split, &run);
    assert_eq!(advance(&mut trainer, &mut bound, Some(1)).len(), 1);
    let cursor = bound.cursor(run.train.budget).expect("cursor");
    let parent = dir.path().join("checkpoints");
    fs::create_dir(&parent).expect("parent");
    let attempt = |name: &str, config: &[u8]| {
        let mut other = run.clone();
        other.config_sha256 = sha256(config);
        save_checkpoint(
            &parent, name, &other, &trainer, &cursor, &split, config, TOKENIZER,
        )
    };

    // The control: a mask with one kept entry per layer is accepted.
    attempt(
        "control",
        &edited(CONFIG, |c| c["layer_mask"] = serde_json::json!([true])),
    )
    .expect("one kept entry per layer");
    let saved = entries(&parent);

    for (what, mask) in [
        ("empty mask", serde_json::json!([])),
        ("long mask", serde_json::json!([true, true])),
        ("dropped layer", serde_json::json!([false])),
    ] {
        let config = edited(CONFIG, |c| c["layer_mask"] = mask.clone());
        assert!(
            matches!(
                attempt("g", &config),
                Err(CheckpointError::Mismatch(
                    "the serving configuration does not describe the model"
                ))
            ),
            "{what}"
        );
    }
    for (what, key, value) in [
        ("empty layer types", "layer_types", serde_json::json!([])),
        (
            "long layer types",
            "layer_types",
            serde_json::json!(["full_attention", "full_attention"]),
        ),
        ("mask not a list", "layer_mask", serde_json::json!(true)),
    ] {
        let config = edited(CONFIG, |c| c[key] = value.clone());
        assert!(
            matches!(
                attempt("g", &config),
                Err(CheckpointError::Malformed(
                    "config.json is not a Qwen3.5 configuration"
                ))
            ),
            "{what}"
        );
    }
    assert_eq!(entries(&parent), saved);
}

/// The A1 restart check: S = 128, M = 96, groups of 16 and a budget of 12,066
/// labels give U = 6 with the last window scoring one label. Three updates, a save, a
/// restore and three more end bit for bit where six uninterrupted updates do.
#[test]
#[ignore = "trains A1 for twelve updates of up to 16 windows; run with --release -- --ignored"]
fn a1_restarts_bit_for_bit_after_three_updates() {
    let dir = tempfile::tempdir().expect("dir");
    let cycle: Vec<u32> = (4..=131).collect();
    let doc: Vec<u32> = cycle
        .iter()
        .copied()
        .cycle()
        .take(cycle.len() * 96)
        .collect();
    let split = vec![shard(dir.path(), "a1", 260, 2, &[doc.as_slice()])];
    let train = TrainConfig {
        group: 16,
        budget: 12_066,
        warmup: 3,
        peak_lr: 0.001,
        final_lr: 0.0001,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.1,
        clip: 1.0,
        tile: Tile {
            rows: 128,
            cols: 260,
        },
    };
    let run = identity(&split, A1, train, 128, 96);
    let (mut bound, mut trainer) = start::<128>(&split, &run);
    assert_eq!(bound.windows(), 96);
    assert_eq!(trainer.total_updates(), 6);
    let reference = advance(&mut trainer, &mut bound, None);
    assert_eq!(reference.len(), 6);
    assert_eq!(reference[5].windows, 16);
    assert_eq!(reference[5].valid, 15 * 127 + 1);
    let finished = state(trainer.optimizer());

    let parent = dir.path().join("checkpoints");
    fs::create_dir(&parent).expect("parent");
    let (mut bound, mut trainer) = start::<128>(&split, &run);
    assert_eq!(advance(&mut trainer, &mut bound, Some(3)), reference[..3]);
    save(&parent, "g3", &run, &trainer, &bound).expect("save");
    drop((bound, trainer));
    let checkpoint = load_checkpoint(&parent, &run).expect("load");
    let (mut bound, mut trainer) = resume::<128>(&split, &run, checkpoint);
    assert_eq!(advance(&mut trainer, &mut bound, None), reference[3..]);
    assert_eq!(state(trainer.optimizer()), finished);
}
