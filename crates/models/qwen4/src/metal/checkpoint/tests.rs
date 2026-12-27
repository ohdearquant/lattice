use lattice_metal_runtime::measurement::gpu_test_lock;

use super::super::tests::{device, load, read, reference, same};
use super::*;

fn scores(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn inputs(n: usize, salt: usize) -> Vec<StepInput> {
    (0..n)
        .map(|i| StepInput {
            token: ((i * 13 + salt) % 97) as u32,
            position: [i, 2 * i + salt, 3 * i + 2 * salt],
        })
        .collect()
}

pub(in crate::metal) fn matching(d: &Decoder, a: &Sequence, b: &Sequence) {
    assert_eq!(a.tokens(), b.tokens());
    assert!(!a.failed && !b.failed);
    assert_eq!(a.before, b.before);
    assert_eq!(
        bytemuck::cast_slice::<_, u32>(&a.group_turns),
        bytemuck::cast_slice::<_, u32>(&b.group_turns)
    );
    let n = a.tokens();
    let s = &d.config.sparse_attention;
    let bytes = d.kernels.attention.format().bytes();
    let check = |what: &str, x: &Buffer, y: &Buffer, count: usize| {
        assert_eq!(x.length(), y.length());
        let left = read(x, count);
        let right = read(y, count);
        if let Some(i) = left
            .iter()
            .zip(&right)
            .position(|(u, v)| u.to_bits() != v.to_bits())
        {
            panic!("{what} at {n}, word {i}");
        }
    };
    assert_eq!(a.layers.len(), b.layers.len());
    for (live, clean) in a.layers.iter().zip(&b.layers) {
        match (&live.ngram, &clean.ngram, &d.config.ngram) {
            (Some(x), Some(y), Some(table)) => {
                let rows = (table.conv_kernel - 1) * table.max_ngram;
                check("n-gram", x, y, n.min(rows) * d.config.residual_width());
            }
            (None, None, _) => {}
            _ => panic!("mismatched n-gram layer"),
        }
        match (&live.mixer, &clean.mixer) {
            (MixerState::Linear(x), MixerState::Linear(y)) => {
                check(
                    "linear memory",
                    &x.memory,
                    &y.memory,
                    x.memory.length() as usize / 4,
                );
                // The earliest cut has already filled the three-row ring.
                check(
                    "linear filter",
                    &x.filter,
                    &y.filter,
                    x.filter.length() as usize / 4,
                );
            }
            (MixerState::Sparse(x), MixerState::Sparse(y)) => {
                let words = n * s.num_kv_heads * s.head_dim * bytes / 4;
                check("keys", &x.keys, &y.keys, words);
                check("values", &x.values, &y.values, words);
                check(
                    "index",
                    &x.index,
                    &y.index,
                    n / s.group_size * s.index_head_dim * bytes / 4,
                );
                check(
                    "open",
                    &x.open,
                    &y.open,
                    (n % s.group_size) * (s.index_query_heads + 1) * s.index_head_dim,
                );
            }
            _ => panic!("mismatched mixer"),
        }
    }
}

/// Where the live tails and the room for saved ones are, whichever is which.
fn places(sequence: &Sequence) -> Vec<usize> {
    let live = sequence.layers.iter().flat_map(tails);
    let mut places: Vec<_> = live
        .chain(&sequence.spare)
        .map(|buffer| buffer.contents() as usize)
        .collect();
    places.sort_unstable();
    places
}

#[test]
fn one_position_survives_other_sequences_and_different_suffixes() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    for format in [HistoryFormat::F16, HistoryFormat::F32] {
        let mut d = load(&device, reference(), format);
        assert_eq!(d.config.sparse_attention.token_budget, 8);
        assert_eq!(d.config.sparse_attention.group_size, 4);
        let discarded = inputs(23, 35);
        for first in (4..16).step_by(3) {
            let cuts = [first, first + 1, first + 2];
            let data = cuts.map(|k| inputs(k + 16, k));
            let mut live = cuts.map(|_| d.sequence(40).unwrap());
            let mut clean = cuts.map(|_| d.sequence(40).unwrap());
            let at_cut: [_; 3] = std::array::from_fn(|i| {
                let prefix = &data[i][..cuts[i]];
                let expected = d.prefill(&mut clean[i], prefix).unwrap();
                assert!(clean[i].saved.is_none());
                assert!(live[i].restore().is_err());
                assert!(d.prefill_and_save(&mut live[i], &[]).is_err());
                assert!(live[i].spare.is_empty());
                let (raw, choices) = d.prefill_and_save(&mut live[i], prefix).unwrap();
                assert_eq!(choices, expected.choices);
                let bits = scores(&expected.logits);
                assert_eq!(scores(raw), bits);
                assert_eq!(scores(live[i].restore().unwrap()), bits);
                let invalid = StepInput::text(97, cuts[i]);
                assert!(d.prefill_and_save(&mut live[i], &[invalid]).is_err());
                assert_eq!(scores(live[i].restore().unwrap()), bits);
                matching(&d, &live[i], &clean[i]);
                // Two 4096-word memories, three 768-word rings and two 320-word open groups.
                let bytes: u64 = live[i].spare.iter().map(|b| b.length()).sum();
                assert_eq!((live[i].spare.len(), bytes), (7, 44_544));
                bits
            });
            let kept = live.each_ref().map(places);

            for grouped_first in [false, true] {
                for q in &mut live {
                    if grouped_first {
                        d.prefill(q, &discarded[..11]).unwrap();
                        d.step(q, discarded[11]).unwrap();
                    } else {
                        d.step(q, discarded[0]).unwrap();
                        d.prefill(q, &discarded[1..12]).unwrap();
                    }
                }
                for i in [2, 0, 1] {
                    let q = &mut live[i];
                    let expected: Vec<_> = q.spare.iter().map(|b| b.contents()).collect();
                    assert_eq!(scores(q.restore().unwrap()), at_cut[i]);
                    let now: Vec<_> = q
                        .layers
                        .iter()
                        .flat_map(tails)
                        .map(|b| b.contents())
                        .collect();
                    assert_eq!(now, expected);
                    assert_eq!(scores(q.restore().unwrap()), at_cut[i]);
                    matching(&d, q, &clean[i]);
                }
            }

            for i in [1, 2, 0] {
                let (q, b) = (&mut live[i], &mut clean[i]);
                let next = &data[i][cuts[i]..];
                let a_step = d.step(q, next[0]).unwrap();
                let b_step = d.step(b, next[0]).unwrap();
                same(&a_step, &b_step, 0.0, "step after restore");
                matching(&d, q, b);
                let a_group = d.prefill(q, &next[1..11]).unwrap();
                let b_group = d.prefill(b, &next[1..11]).unwrap();
                same(&a_group, &b_group, 0.0, "prompt after restore");
                matching(&d, q, b);
                let replaced = d.step(b, next[11]).unwrap();
                let (raw, choices) = d.prefill_and_save(q, &next[11..12]).unwrap();
                assert_eq!(choices, replaced.choices);
                assert_eq!(scores(raw), scores(&replaced.logits));
                d.step(q, discarded[13]).unwrap();
                assert_eq!(scores(q.restore().unwrap()), scores(&replaced.logits));
                matching(&d, q, b);
                q.reset();
                assert!(q.restore().is_err());
                assert!(q.saved.is_none());
                assert_eq!(q.tokens(), 0);
                assert_eq!(places(q), kept[i]);
                // The same room serves the next position.
                let (raw, _) = d.prefill_and_save(q, &data[i][..cuts[i]]).unwrap();
                assert_eq!(scores(raw), at_cut[i]);
                assert_eq!(places(q), kept[i]);
            }
        }
    }
}

#[test]
fn retry_before_submission_and_refuse_a_lost_sequence() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let mut d = load(&device, reference(), HistoryFormat::F32);
    let data = inputs(23, 17);
    // The first save runs beside a prompt that still reads the state of earlier tokens.
    let mut q = d.sequence(data.len()).unwrap();
    let mut clean = d.sequence(data.len()).unwrap();
    for sequence in [&mut q, &mut clean] {
        d.prefill(sequence, &data[..3]).unwrap();
    }
    let expected = scores(&d.prefill(&mut clean, &data[3..6]).unwrap().logits);
    let (raw, _) = d.prefill_and_save(&mut q, &data[3..6]).unwrap();
    assert_eq!(scores(raw), expected);
    matching(&d, &q, &clean);
    d.step(&mut q, data[6]).unwrap();
    assert_eq!(scores(q.restore().unwrap()), expected);

    // Refuse the copy before the first command. No suffix may have been published.
    let first = std::mem::replace(
        &mut q.spare[0],
        floats(&device, "short copy", &[1]).unwrap(),
    );
    assert!(d.step(&mut q, data[6]).is_err());
    assert!(!q.failed);
    assert_eq!(q.tokens(), 6);
    assert_eq!(scores(q.restore().unwrap()), expected);
    q.spare[0] = first;
    d.step(&mut q, data[6]).unwrap();
    assert_eq!(scores(q.restore().unwrap()), expected);

    // Scoring fails after the linear layers have already been submitted.
    if d.kernels.products.is_some() && context::COMMANDS > 1 {
        q.scores = floats(&device, "short scores", &[1]).unwrap();
        assert!(d.prefill_and_save(&mut q, &data[6..]).is_err());
        assert!(q.failed);
        assert!(q.restore().is_err());
    }
}
