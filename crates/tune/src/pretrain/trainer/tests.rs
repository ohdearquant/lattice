use super::*;
use crate::pretrain::model::{ModelError, ModelShape, PretrainModel};
use crate::pretrain::sampler::PackedSampler;
use crate::pretrain::schedule::{ScheduleError, lr_at};
use crate::pretrain::shard::{ShardReader, ShardSpec, ShardWriter};
use lattice_backward::block::BlockShape;
use std::path::Path;

const LEDGER: [u8; 32] = [2; 32];
const TILE: Tile = Tile { rows: 2, cols: 5 };
const CLIP: f32 = 0.05;

const fn shape(vocab: usize, context: usize) -> ModelShape {
    ModelShape {
        vocab,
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
        context,
        theta: 1e4,
    }
}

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
        tokenizer_sha256: [1; 32],
    };
    let mut writer = ShardWriter::create(&dir.join(format!("{name}.spool")), spec).expect("spool");
    for doc in docs {
        writer.push_doc(doc).expect("push");
    }
    writer.finish(LEDGER, &dir.join(name)).expect("finish")
}

/// Two shards of one document each; with S = 4, L = 14 and M = 3. Seed 7 serves
/// source windows 2, 1, 0 in epoch 0.
fn fixture(dir: &Path) -> Vec<ShardReader> {
    vec![
        shard(dir, "first", 32, 9, &[&[10, 11, 12, 13, 14, 15]]),
        shard(dir, "second", 32, 9, &[&[20, 21, 22, 23, 24, 25]]),
    ]
}

fn config(group: u64, budget: u64) -> TrainConfig {
    TrainConfig {
        group,
        budget,
        warmup: 1,
        peak_lr: 0.01,
        final_lr: 0.001,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.1,
        clip: CLIP,
        tile: TILE,
    }
}

fn trainer(shape: ModelShape, config: TrainConfig, sampler: &BoundSampler<'_, 4>) -> Trainer {
    let model = PretrainModel::new(shape).expect("model");
    let params = model.init(7, 0.02).expect("init");
    Trainer::new(model, params, config, sampler).expect("trainer")
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn state(trainer: &Trainer) -> (Vec<u32>, Vec<u32>, Vec<u32>, u64) {
    let optimizer = trainer.optimizer();
    let (m, v) = optimizer.moments();
    (
        bits(optimizer.params()),
        bits(m),
        bits(v),
        optimizer.completed_steps(),
    )
}

fn run(trainer: &mut Trainer, sampler: &mut BoundSampler<'_, 4>) -> Vec<StepReport> {
    let mut reports = Vec::new();
    while let Some(report) = trainer.step(sampler).expect("step") {
        reports.push(report);
    }
    reports
}

#[test]
fn the_update_count_follows_the_budget_the_epoch_and_the_group() {
    assert_eq!(
        updates_for_run(200_000_000, 1_000_000, 16, 1024),
        Ok(12_219)
    );
    assert_eq!(updates_for_run(95 * 127 + 1, 96, 16, 128), Ok(6));
    assert_eq!(updates_for_run(7, 3, 1, 4), Ok(3));
    assert_eq!(updates_for_run(7, 3, 3, 4), Ok(1));
    // 25 windows over epochs of 10 in groups of 4: two epochs of 4, 4, 2, then 4, 1.
    assert_eq!(updates_for_run(75, 10, 4, 4), Ok(8));
    assert_eq!(updates_for_run(18, 3, 2, 4), Ok(4));
    for (budget, windows, group, seq_len) in [(0, 3, 1, 4), (7, 3, 0, 4), (7, 3, 1, 1)] {
        assert!(matches!(
            updates_for_run(budget, windows, group, seq_len),
            Err(TrainError::BadConfig(_))
        ));
    }
    assert_eq!(
        updates_for_run(7, 0, 1, 4),
        Err(TrainError::Data(DataError::EmptyEpoch))
    );
}

#[test]
fn a_budget_of_seven_scores_three_three_and_one_targets() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let mut bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    let mut trainer = trainer(shape(32, 4), config(1, 7), &bound);
    assert_eq!(trainer.total_updates(), 3);
    let reports = run(&mut trainer, &mut bound);
    let summary: Vec<(u64, u64, u64, u64)> = reports
        .iter()
        .map(|r| (r.update, r.first, r.windows, r.valid))
        .collect();
    assert_eq!(summary, vec![(1, 0, 1, 3), (2, 1, 1, 3), (3, 2, 1, 1)]);
    for report in &reports {
        let lr = lr_at(report.update, 1, 3, 0.01, 0.001).expect("rate");
        assert_eq!(report.lr.to_bits(), lr.to_bits());
        assert!(report.loss.is_finite() && report.grad_norm.is_finite());
    }
    assert_eq!(trainer.optimizer().completed_steps(), 3);
    assert_eq!(bound.position(), 3);
    assert_eq!(trainer.step(&mut bound), Ok(None));
}

#[test]
fn an_update_is_the_ordered_mean_clipped_once_at_the_upcoming_rate() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let mut bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    let mut trainer = trainer(shape(32, 4), config(2, 7), &bound);
    assert_eq!(trainer.total_updates(), 2);
    let model = trainer.model().clone();
    let mut manual = trainer.optimizer().clone();
    let windows: Vec<[u32; 4]> = (0..3).map(|q| bound.window(q).expect("window")).collect();
    assert_eq!(
        windows,
        vec![[21, 22, 23, 24], [14, 15, 9, 20], [10, 11, 12, 13]]
    );
    let masks = [
        [true, true, true, false],
        [true, true, true, false],
        [true, false, false, false],
    ];
    let manual_update = |optimizer: &mut FlatAdamW, ordinals: &[usize], lr: f32| {
        let mut accumulator = GradAccumulator::new(optimizer.params().len());
        for &q in ordinals {
            let ids = windows[q];
            let targets = [ids[1], ids[2], ids[3], 0];
            let out = model
                .loss_and_grad(optimizer.params(), &ids, &targets, &masks[q], TILE)
                .expect("loss");
            accumulator
                .add(q as u64, &out.grad, out.nll_sum, out.valid)
                .expect("add");
        }
        let mut mean = accumulator.finish().expect("mean");
        let norm = clip_grad_norm(&mut mean.grad, CLIP).expect("clip");
        optimizer
            .step(
                &mean.grad,
                &AdamWConfig {
                    lr,
                    beta1: 0.9,
                    beta2: 0.95,
                    eps: 1e-8,
                    weight_decay: 0.1,
                },
            )
            .expect("step");
        (mean.loss, norm)
    };
    for (ordinals, lr) in [(&[0usize, 1][..], 0.01f32), (&[2usize][..], 0.001)] {
        let (loss, norm) = manual_update(&mut manual, ordinals, lr);
        let report = trainer.step(&mut bound).expect("step").expect("an update");
        assert!(
            report.grad_norm > f64::from(CLIP),
            "the clip must act for this check"
        );
        assert_eq!(report.loss.to_bits(), loss.to_bits());
        assert_eq!(report.grad_norm.to_bits(), norm.to_bits());
        assert_eq!(report.lr.to_bits(), lr.to_bits());
        let (m, v) = manual.moments();
        assert_eq!(
            state(&trainer),
            (
                bits(manual.params()),
                bits(m),
                bits(v),
                manual.completed_steps()
            )
        );
    }
    assert_eq!(trainer.step(&mut bound), Ok(None));
}

#[test]
fn an_epoch_that_ends_inside_a_group_ends_the_update() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let mut bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    let mut trainer = trainer(shape(32, 4), config(2, 18), &bound);
    assert_eq!(trainer.total_updates(), 4);
    let summary: Vec<(u64, u64, u64, u64, u64)> = run(&mut trainer, &mut bound)
        .iter()
        .map(|r| (r.update, r.epoch, r.first, r.windows, r.valid))
        .collect();
    assert_eq!(
        summary,
        vec![
            (1, 0, 0, 2, 6),
            (2, 0, 2, 1, 3),
            (3, 1, 0, 2, 6),
            (4, 1, 2, 1, 3)
        ]
    );
    assert_eq!((bound.epoch(), bound.position()), (1, 3));
}

#[test]
fn a_budget_that_ends_inside_a_later_epoch_counts_the_earlier_ones() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    // Epochs of three windows of three labels: 14 labels fill epoch 0 and leave
    // 3 and 2 for epoch 1.
    let later = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 1)
        .expect("bind");
    let quotas: Vec<u64> = (0..3)
        .map(|q| later.window_labels(q, 14).expect("labels"))
        .collect();
    assert_eq!(quotas, vec![3, 2, 0]);
    assert_eq!(later.committed_labels(0, 14), Ok(9));
    assert_eq!(later.committed_labels(3, 14), Ok(14));
    let mut bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    let mut trainer = trainer(shape(32, 4), config(1, 14), &bound);
    assert_eq!(trainer.total_updates(), 5);
    let summary: Vec<(u64, u64, u64, u64, u64)> = run(&mut trainer, &mut bound)
        .iter()
        .map(|r| (r.update, r.epoch, r.first, r.windows, r.valid))
        .collect();
    assert_eq!(
        summary,
        vec![
            (1, 0, 0, 1, 3),
            (2, 0, 1, 1, 3),
            (3, 0, 2, 1, 3),
            (4, 1, 0, 1, 3),
            (5, 1, 1, 1, 2)
        ]
    );
    assert_eq!((bound.epoch(), bound.position()), (1, 2));
    assert_eq!(trainer.consumed_after(5), Ok(5));
    assert_eq!(trainer.step(&mut bound), Ok(None));
}

#[test]
fn a_budget_that_ends_inside_a_group_stops_the_cursor_there() {
    let dir = tempfile::tempdir().expect("dir");
    let doc: Vec<u32> = (10..40).collect();
    // 30 ids and the separator: L = 31 and M = 7 windows of 4.
    let split = vec![shard(dir.path(), "long", 64, 9, &[doc.as_slice()])];
    let mut bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    assert_eq!(bound.windows(), 7);
    let mut trainer = trainer(shape(64, 4), config(3, 12), &bound);
    assert_eq!(trainer.total_updates(), 2);
    let summary: Vec<(u64, u64, u64, u64)> = run(&mut trainer, &mut bound)
        .iter()
        .map(|r| (r.update, r.first, r.windows, r.valid))
        .collect();
    assert_eq!(summary, vec![(1, 0, 3, 9), (2, 3, 1, 3)]);
    assert_eq!(bound.position(), 4);
    assert_eq!(trainer.consumed_after(2), Ok(4));
    assert_eq!(trainer.step(&mut bound), Ok(None));
}

#[test]
fn a_refused_update_changes_nothing_and_replays_the_same_windows() {
    let dir = tempfile::tempdir().expect("dir");
    // Source windows [20, 21, 22, 23], [24, 25, 9, 10], [11, 12, 13, 14]; seed 7
    // serves them 2, 1, 0, so the second window of the first update holds ids the
    // 24-token model refuses.
    let split = vec![
        shard(dir.path(), "first", 32, 9, &[&[20, 21, 22, 23, 24, 25]]),
        shard(dir.path(), "second", 32, 9, &[&[10, 11, 12, 13, 14, 15]]),
    ];
    let mut bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    assert_eq!(bound.window(0), Ok([11, 12, 13, 14]));
    assert_eq!(bound.window(1), Ok([24, 25, 9, 10]));
    let mut trainer = trainer(shape(24, 4), config(2, 9), &bound);
    let before = state(&trainer);
    let first = trainer
        .step(&mut bound)
        .expect_err("an id outside the vocabulary");
    assert!(
        matches!(
            first,
            TrainError::Model(ModelError::Token { vocab: 24, .. })
        ),
        "{first:?}"
    );
    assert_eq!(state(&trainer), before);
    assert_eq!((bound.epoch(), bound.position()), (0, 0));
    let again = trainer
        .step(&mut bound)
        .expect_err("the same windows again");
    assert_eq!(again, first);
    assert_eq!(state(&trainer), before);
}

#[test]
fn a_refused_optimizer_step_leaves_the_cursor_where_it_was() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let mut bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    let mut bad = config(1, 7);
    bad.beta1 = 1.0;
    let mut trainer = trainer(shape(32, 4), bad, &bound);
    let before = state(&trainer);
    assert_eq!(
        trainer.step(&mut bound),
        Err(TrainError::Optim(OptimError::BadConfig(
            "a beta is outside [0, 1)"
        )))
    );
    assert_eq!(state(&trainer), before);
    assert_eq!((bound.epoch(), bound.position()), (0, 0));
}

#[test]
fn a_refused_update_at_an_epoch_boundary_leaves_the_cursor_at_the_epoch_end() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let mut reference_bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    let mut reference = trainer(shape(32, 4), config(1, 18), &reference_bound);
    let expected = run(&mut reference, &mut reference_bound);
    assert_eq!(expected.len(), 6);

    let mut bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    let mut trainer = trainer(shape(32, 4), config(1, 18), &bound);
    for report in &expected[..3] {
        assert_eq!(trainer.step(&mut bound), Ok(Some(report.clone())));
    }
    assert_eq!((bound.epoch(), bound.position()), (0, 3));
    let before = state(&trainer);
    trainer.config.beta1 = 1.0;
    assert_eq!(
        trainer.step(&mut bound),
        Err(TrainError::Optim(OptimError::BadConfig(
            "a beta is outside [0, 1)"
        )))
    );
    assert_eq!(state(&trainer), before);
    assert_eq!((bound.epoch(), bound.position()), (0, 3));
    trainer.config.beta1 = 0.9;
    for report in &expected[3..] {
        assert_eq!(trainer.step(&mut bound), Ok(Some(report.clone())));
    }
    assert_eq!(trainer.step(&mut bound), Ok(None));
}

#[test]
fn a_cursor_or_a_sampler_the_run_did_not_leave_is_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let mut bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    let mut trainer = trainer(shape(32, 4), config(1, 7), &bound);
    let before = state(&trainer);
    bound.seek(1).expect("seek");
    assert_eq!(
        trainer.step(&mut bound),
        Err(TrainError::Cursor {
            expected: 0,
            found: 1
        })
    );
    assert_eq!(state(&trainer), before);
    assert_eq!(bound.position(), 1);

    let mut three = PackedSampler::<3>::new(7, 3)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    assert_eq!(
        trainer.step(&mut three),
        Err(TrainError::Sampler {
            expected_len: 4,
            expected_windows: 3,
            found_len: 3,
            found_windows: 4
        })
    );
    assert_eq!(state(&trainer), before);

    bound.seek(0).expect("seek");
    let report = trainer.step(&mut bound).expect("step").expect("an update");
    assert_eq!((report.update, report.first), (1, 0));
    assert_eq!(
        trainer.consumed_after(trainer.optimizer().completed_steps()),
        Ok(1)
    );
}

#[test]
fn bad_settings_are_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    let model = || PretrainModel::new(shape(32, 4)).expect("model");
    let params = model().init(7, 0.02).expect("init");
    let build = |model: PretrainModel, params: Vec<f32>, config: TrainConfig| {
        Trainer::new(model, params, config, &bound).map(|_| ())
    };

    assert_eq!(
        build(model(), params.clone(), config(3, 7)),
        Err(TrainError::Schedule(ScheduleError::BadWarmup {
            warmup: 1,
            total: 1
        }))
    );
    let mut no_clip = config(1, 7);
    no_clip.clip = 0.0;
    assert_eq!(
        build(model(), params.clone(), no_clip),
        Err(TrainError::BadConfig(
            "the clip norm is not finite and positive"
        ))
    );
    let short = PretrainModel::new(shape(32, 3)).expect("model");
    let short_params = short.init(7, 0.02).expect("init");
    assert_eq!(
        build(short, short_params, config(1, 7)),
        Err(TrainError::BadConfig(
            "the window is longer than the model's context"
        ))
    );
    let other = PretrainModel::new(shape(30, 4)).expect("model");
    let foreign = FlatAdamW::new(other.layout().clone(), other.init(7, 0.02).expect("init"))
        .expect("optimizer");
    assert_eq!(
        Trainer::with_optimizer(model(), foreign, config(1, 7), &bound).map(|_| ()),
        Err(TrainError::BadConfig(
            "the optimizer's layout is not the model's"
        ))
    );
    assert_eq!(build(model(), params, config(1, 7)), Ok(()));
}

/// The A1 qualification run through the sampler and the trainer: the repeating tokens
/// 4 to 131 in windows of 65, one window per update at a constant rate of 0.001, reach
/// a mean NLL under 0.1 within 500 updates.
#[test]
#[ignore = "trains for up to 500 updates; run with --release -- --ignored"]
fn a1_learns_a_repeating_sequence_through_the_trainer() {
    let dir = tempfile::tempdir().expect("dir");
    let cycle: Vec<u32> = (4..=131).collect();
    let doc: Vec<u32> = cycle
        .iter()
        .copied()
        .cycle()
        .take(cycle.len() * 255)
        .collect();
    let split = vec![shard(dir.path(), "a1", 260, 2, &[doc.as_slice()])];
    let mut bound = PackedSampler::<65>::new(7, 65)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    assert_eq!(bound.windows(), 502);
    let model = PretrainModel::new(A1).expect("model");
    let params = model.init(7, 0.02).expect("init");
    let config = TrainConfig {
        group: 1,
        budget: 500 * 64,
        warmup: 1,
        peak_lr: 0.001,
        final_lr: 0.001,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.0,
        clip: 1.0,
        tile: Tile {
            rows: 65,
            cols: 260,
        },
    };
    let mut trainer = Trainer::new(model, params, config, &bound).expect("trainer");
    assert_eq!(trainer.total_updates(), 500);
    let mut reached = None;
    while let Some(report) = trainer.step(&mut bound).expect("step") {
        assert_eq!(report.lr.to_bits(), 0.001f32.to_bits());
        if report.loss < 0.1 {
            reached = Some((report.update, report.loss));
            break;
        }
    }
    let (update, loss) = reached.expect("the mean NLL stayed at or above 0.1 for 500 updates");
    eprintln!("A1 through the trainer reached a mean NLL of {loss} at update {update}");
}
