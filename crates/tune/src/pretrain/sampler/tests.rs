use super::*;
use crate::pretrain::shard::{ShardSpec, ShardWriter};
use std::path::Path;

const LEDGER: [u8; 32] = [2; 32];

fn spec() -> ShardSpec {
    ShardSpec {
        vocab_size: 32,
        eos_id: 9,
        controls: vec![9],
        tokenizer_sha256: [1; 32],
    }
}

fn shard(dir: &Path, name: &str, docs: &[&[u32]]) -> ShardReader {
    let mut writer =
        ShardWriter::create(&dir.join(format!("{name}.spool")), spec()).expect("spool");
    for doc in docs {
        writer.push_doc(doc).expect("push");
    }
    writer.finish(LEDGER, &dir.join(name)).expect("finish")
}

/// Two shards of one document each; with S = 4, L = 14 and M = 3.
fn fixture(dir: &Path) -> Vec<ShardReader> {
    vec![
        shard(dir, "first", &[&[10, 11, 12, 13, 14, 15]]),
        shard(dir, "second", &[&[20, 21, 22, 23, 24, 25]]),
    ]
}

/// Three shards, five documents; with S = 3, L = 21 and M = 7.
fn longer(dir: &Path) -> Vec<ShardReader> {
    vec![
        shard(dir, "c", &[&[10, 11, 12, 13], &[14, 15]]),
        shard(dir, "d", &[&[16, 17, 18, 19, 20]]),
        shard(dir, "e", &[&[21, 22], &[23, 24, 25]]),
    ]
}

fn served<const S: usize>(sampler: BoundSampler<'_, S>) -> Vec<[u32; S]> {
    sampler.map(|window| window.expect("window")).collect()
}

#[test]
fn the_fixture_windows_partition_the_stream_prefix() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    assert_eq!(bound.stream_len(), 14);
    assert_eq!(bound.windows(), 3);
    let by_source: Vec<[u32; 4]> = (0..3).map(|i| bound.read(i).expect("read")).collect();
    assert_eq!(
        by_source,
        vec![[10, 11, 12, 13], [14, 15, 9, 20], [21, 22, 23, 24]]
    );
    let stream: Vec<u32> = by_source.iter().flatten().copied().collect();
    assert_eq!(&stream[..7], &[10, 11, 12, 13, 14, 15, 9]);
    let pairs: Vec<(u32, u32)> = by_source
        .iter()
        .flat_map(|ids| ids.windows(2).map(|pair| (pair[0], pair[1])))
        .collect();
    assert_eq!(pairs.len(), 9);
    assert!(pairs.contains(&(9, 20)));

    let mut epoch = served(bound);
    assert!(epoch.iter().flatten().all(|&id| id != 25));
    epoch.sort_unstable();
    let mut expected = by_source;
    expected.sort_unstable();
    assert_eq!(epoch, expected);
}

#[test]
fn seed_seven_draws_the_specified_partners() {
    for (epoch, swap) in [(0, 2), (0, 1), (1, 2), (1, 1)] {
        let limit = rejection_limit(swap + 1).expect("limit");
        assert!(u128::from(draw(7, epoch, swap, 0)) < limit);
    }
    let partner = |epoch, swap: u64| draw(7, epoch, swap, 0) % (swap + 1);
    assert_eq!((partner(0, 2), partner(0, 1)), (0, 1));
    assert_eq!((partner(1, 2), partner(1, 1)), (2, 1));
    assert_eq!(permutation(7, 0, 3), Ok(vec![2, 1, 0]));
    assert_eq!(permutation(7, 1, 3), Ok(vec![0, 1, 2]));
    assert_eq!(permutation(7, 0, 1), Ok(vec![0]));
    assert_eq!(permutation(7, 0, 0), Ok(vec![]));
}

#[test]
fn a_rejected_draw_is_retried_with_the_next_attempt() {
    assert_eq!(rejection_limit(3), Ok(u128::from(u64::MAX)));
    assert_eq!(rejection_limit(2), Ok(1u128 << 64));
    let mut calls = Vec::new();
    let order = shuffle(3, |swap, attempt| {
        calls.push((swap, attempt));
        match (swap, attempt) {
            (2, 0) => u64::MAX,
            (2, 1) => 0,
            _ => 1,
        }
    })
    .expect("order");
    assert_eq!(calls, vec![(2, 0), (2, 1), (1, 0)]);
    assert_eq!(order, vec![2, 1, 0]);
}

#[test]
fn the_epochs_follow_the_seeded_order() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let mut bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    assert_eq!(
        bound.advance_epoch(),
        Err(DataError::EpochUnfinished {
            served: 0,
            windows: 3
        })
    );
    assert_eq!(bound.source_window(0), Some(2));
    assert_eq!(bound.source_window(3), None);
    let first: Vec<[u32; 4]> = bound.by_ref().map(|w| w.expect("window")).collect();
    assert_eq!(
        first,
        vec![[21, 22, 23, 24], [14, 15, 9, 20], [10, 11, 12, 13]]
    );
    bound.advance_epoch().expect("next epoch");
    assert_eq!(bound.epoch(), 1);
    assert_eq!(
        served(bound),
        vec![[10, 11, 12, 13], [14, 15, 9, 20], [21, 22, 23, 24]]
    );
}

#[test]
fn the_window_count_follows_the_stream_length() {
    let dir = tempfile::tempdir().expect("dir");
    let below = [shard(dir.path(), "below", &[&[10, 11]])];
    let at = [shard(dir.path(), "at", &[&[10, 11, 12]])];
    let above = [shard(dir.path(), "above", &[&[10, 11, 12, 13]])];
    let sampler = PackedSampler::<4>::new(1, 4).expect("sampler");

    let empty = sampler.bind(&below, 0).expect("bind");
    assert_eq!((empty.stream_len(), empty.windows()), (3, 0));
    assert_eq!(empty.committed_labels(0, 10), Err(DataError::EmptyEpoch));
    assert_eq!(empty.cursor(10), Err(DataError::EmptyEpoch));
    assert!(served(empty).is_empty());

    assert_eq!(
        served(sampler.bind(&at, 0).expect("bind")),
        vec![[10, 11, 12, 9]]
    );
    assert_eq!(
        served(sampler.bind(&above, 0).expect("bind")),
        vec![[10, 11, 12, 13]]
    );
}

#[test]
fn the_budget_assigns_labels_by_global_ordinal() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let mut bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    let labels: Vec<u64> = (0..3)
        .map(|q| bound.window_labels(q, 7).expect("labels"))
        .collect();
    assert_eq!(labels, vec![3, 3, 1]);
    assert_eq!(bound.budget_windows(7), Ok(3));
    assert_eq!(bound.committed_labels(3, 7), Ok(7));
    assert_eq!(
        bound.window_labels(3, 7),
        Err(DataError::PastEpoch {
            ordinal: 3,
            windows: 3
        })
    );

    let single: Vec<(u64, [u32; 4])> = (0..3)
        .map(|q| (q, bound.window(q).expect("window")))
        .collect();
    for workers in 1..=5u64 {
        let mut merged = Vec::new();
        for rank in 0..workers {
            for q in (0..3).filter(|&q| owner(q, workers) == Some(rank)) {
                merged.push((q, bound.window(q).expect("window")));
            }
        }
        merged.sort_by_key(|&(q, _)| q);
        assert_eq!(merged, single, "{workers} workers");
    }
    assert_eq!(owner(4, 0), None);

    bound.seek(3).expect("seek");
    bound.advance_epoch().expect("next epoch");
    assert_eq!(bound.committed_labels(0, 7), Ok(7));
    assert_eq!(bound.window_labels(0, 7), Ok(0));
    assert_eq!(bound.window_labels(0, 100), Ok(3));
}

#[test]
fn a_cursor_is_written_only_where_resume_accepts_it() {
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let sampler = PackedSampler::<4>::new(7, 4).expect("sampler");
    let mut bound = sampler.bind(&split, 0).expect("bind");
    assert_eq!(bound.budget_windows(1), Ok(1));
    bound.seek(1).expect("seek");
    let cursor = bound.cursor(1).expect("cursor at the end of the budget");
    let resumed = sampler.resume(&split, &cursor, 1).expect("resume");
    assert_eq!(resumed.position(), 1);
    bound.seek(2).expect("seek");
    assert_eq!(
        bound.cursor(1),
        Err(DataError::PastBudget {
            run_window: 2,
            budget_windows: 1
        })
    );
}

#[test]
fn every_checkpoint_cut_resumes_the_uninterrupted_order() {
    let dir = tempfile::tempdir().expect("dir");
    let split = longer(dir.path());
    let sampler = PackedSampler::<3>::new(11, 3).expect("sampler");
    let full = served(sampler.bind(&split, 0).expect("bind"));
    assert_eq!(full.len(), 7);
    for cut in 0..=7u64 {
        let mut first = sampler.bind(&split, 0).expect("bind");
        for _ in 0..cut {
            first.next().expect("window").expect("read");
        }
        let cursor = first.cursor(100).expect("cursor");
        assert_eq!(cursor.next, cut);
        assert_eq!(cursor.committed_labels, 2 * cut);
        let resumed = sampler.resume(&split, &cursor, 100).expect("resume");
        assert_eq!(served(resumed), full[cut as usize..].to_vec(), "cut {cut}");
    }
}

#[test]
fn a_failed_step_replays_the_same_ids() {
    let dir = tempfile::tempdir().expect("dir");
    let split = longer(dir.path());
    let sampler = PackedSampler::<3>::new(5, 3).expect("sampler");
    let mut bound = sampler.bind(&split, 0).expect("bind");
    bound.next().expect("window").expect("read");
    let committed = bound.cursor(12).expect("cursor");
    let attempt: Vec<[u32; 3]> = bound.by_ref().take(2).map(|w| w.expect("window")).collect();
    let mut again = sampler.resume(&split, &committed, 12).expect("resume");
    let replay: Vec<[u32; 3]> = again.by_ref().take(2).map(|w| w.expect("window")).collect();
    assert_eq!(replay, attempt);
}

#[test]
fn a_cursor_from_another_run_is_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let split = longer(dir.path());
    let sampler = PackedSampler::<3>::new(11, 3).expect("sampler");
    let mut bound = sampler.bind(&split, 0).expect("bind");
    bound.seek(2).expect("seek");
    let cursor = bound.cursor(9).expect("cursor");
    assert_eq!(cursor.committed_labels, 4);
    assert!(sampler.resume(&split, &cursor, 9).is_ok());
    assert_eq!(
        sampler.resume(&split, &cursor, 10).err(),
        Some(DataError::CursorMismatch("budget"))
    );
    let refused = |change: &dyn Fn(&mut SamplerCursor)| {
        let mut stale = cursor.clone();
        change(&mut stale);
        sampler.resume(&split, &stale, 9).err()
    };
    let mismatch = |what| Some(DataError::CursorMismatch(what));
    assert_eq!(refused(&|c| c.shards[0][0] ^= 1), mismatch("shard digests"));
    assert_eq!(refused(&|c| c.shards.reverse()), mismatch("shard digests"));
    assert_eq!(
        refused(&|c| c.shards.truncate(2)),
        mismatch("shard digests")
    );
    assert_eq!(refused(&|c| c.version = 2), mismatch("order version"));
    assert_eq!(refused(&|c| c.seed = 12), mismatch("seed"));
    assert_eq!(refused(&|c| c.budget = 10), mismatch("budget"));
    assert_eq!(refused(&|c| c.seq_len = 4), mismatch("window length"));
    assert_eq!(
        refused(&|c| c.committed_labels = 3),
        mismatch("committed label count")
    );
    assert_eq!(
        refused(&|c| {
            c.next = 6;
            c.committed_labels = 9;
        }),
        mismatch("next ordinal")
    );
    assert_eq!(
        refused(&|c| c.next = 8),
        Some(DataError::PastEpoch {
            ordinal: 8,
            windows: 7
        })
    );
}

#[test]
fn the_window_length_is_checked() {
    assert_eq!(
        PackedSampler::<4>::new(1, 3),
        Err(DataError::SeqLenMismatch {
            expected: 4,
            found: 3
        })
    );
    assert_eq!(
        PackedSampler::<0>::new(1, 0),
        Err(DataError::SeqLenTooShort { minimum: 1 })
    );
    let dir = tempfile::tempdir().expect("dir");
    let split = fixture(dir.path());
    let one = PackedSampler::<1>::new(1, 1)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    assert_eq!(one.windows(), 14);
    assert_eq!(
        one.committed_labels(0, 1),
        Err(DataError::SeqLenTooShort { minimum: 2 })
    );
}
