use super::*;
use std::io::Cursor;

fn trace(rows: &[(usize, usize, &[usize])]) -> Cursor<Vec<u8>> {
    let mut data = Vec::new();
    for (step, layer, ids) in rows {
        let row = serde_json::json!({"token_idx": step, "layer_idx": layer, "selected_ids": ids});
        serde_json::to_writer(&mut data, &row).unwrap();
        data.push(b'\n');
    }
    Cursor::new(data)
}

fn simulate(ids: &[usize]) -> Vec<ReadReport> {
    let rows: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| (i, 0, std::slice::from_ref(id)))
        .collect();
    replay_reads(
        vec![trace(&rows)],
        SimConfig {
            num_slots: 1,
            top_k: 1,
        },
        10,
    )
    .unwrap()
}

#[test]
fn hot_set_uses_only_the_prefix_and_breaks_ties_by_id() {
    let reports = simulate(&[6, 3, 3, 6, 6, 6, 6, 3]);
    // The prefix ties, so 3 stays pinned. Counting the suffix too would pin 6.
    let hot = &reports[1];
    assert!(matches!(hot.policy, Policy::FixedHot));
    assert_eq!(hot.total_bytes, 30);
    assert_eq!(hot.per_layer[0].distinct.hit_rate, 0.25);
    assert_eq!(simulate(&[2, 5, 5, 5, 5, 2])[1].total_bytes, 10);
}

#[test]
fn shared_training_requests_vote_once_and_idle_sessions_do_not_add_tokens() {
    let a = trace(&[
        (0, 0, &[1]),
        (1, 0, &[2]),
        (2, 0, &[2]),
        (3, 0, &[2]),
        (4, 0, &[2]),
        (5, 0, &[2]),
    ]);
    let b = trace(&[(0, 0, &[1]), (4, 0, &[2])]);
    let all = replay_reads(
        vec![a, b.clone(), b],
        SimConfig {
            num_slots: 1,
            top_k: 1,
        },
        60,
    )
    .unwrap();
    // Three simultaneous requests for 1 cost one read. Two steps using 2 cost two.
    let hot = &all[1];
    assert_eq!(hot.training_steps, 3);
    assert_eq!(hot.measured_tokens, 5);
    assert_eq!(hot.total_bytes, 0);
    assert_eq!(hot.per_layer[0].distinct.hits, 3);
    assert_eq!(all[2].total_bytes, 180);
}

#[test]
fn bypass_does_not_displace_the_first_resident() {
    let reports = simulate(&[4, 2, 9, 4]);
    // Load 4, bypass 2 during training, then read 9 but retain 4.
    assert!(matches!(reports[2].policy, Policy::Bypass));
    assert_eq!(reports[2].total_bytes, 10);
    assert_eq!(reports[0].total_bytes, 20);
}

#[test]
fn offline_can_bypass_and_cannot_prefetch_unseen_experts() {
    let reports = simulate(&[0, 1, 1, 0, 2, 0]);
    // Keep 0 from training. Read 2 once and bypass it, then hit 0 again.
    let offline = &reports[3];
    assert!(matches!(offline.policy, Policy::Offline));
    assert_eq!(offline.total_bytes, 10);
    assert_eq!(offline.per_layer[0].distinct.hits, 2);
    assert_eq!(reports[0].total_bytes, 30);
    assert_eq!(simulate(&[0, 1, 2, 2])[3].total_bytes, 10);
}

#[test]
fn shares_only_among_requesters_and_sums_the_layers_before_taking_percentiles() {
    let a = trace(&[
        (2, 1, &[4]),
        (0, 0, &[9]),
        (2, 0, &[9]),
        (0, 1, &[4]),
        (1, 0, &[1, 2]),
        (1, 1, &[1]),
    ]);
    let b = trace(&[(0, 0, &[8]), (0, 1, &[3]), (1, 0, &[2, 1]), (1, 1, &[4])]);
    let c = trace(&[(1, 1, &[1, 6]), (1, 0, &[2])]);
    let all = replay_reads(
        vec![a, b, c],
        SimConfig {
            num_slots: 0,
            top_k: 2,
        },
        60,
    )
    .unwrap();
    for report in all {
        // Step 1 needs two experts in layer 0 and three in layer 1. Of its 300 bytes
        // A owes 30+20+30, B owes 30+20+60 and C owes 20+30+60. A alone spends 120 at step 2.
        assert_eq!(
            (
                report.training_steps,
                report.measured_steps,
                report.measured_tokens
            ),
            (1, 2, 4)
        );
        assert_eq!(
            (
                report.total_bytes,
                report.mean_bytes_per_step,
                report.p99_bytes_per_step
            ),
            (420, 210.0, 300)
        );
        assert_eq!(
            (report.mean_bytes_per_token, report.p99_bytes_per_token),
            (105.0, 120.0)
        );
        assert_eq!(
            report
                .per_session
                .iter()
                .map(|s| (s.logical.misses, s.bytes))
                .collect::<Vec<_>>(),
            [(5, 200.0), (3, 110.0), (3, 110.0)]
        );
        assert_eq!(report.per_layer[0].distinct.misses, 3);
        assert_eq!(report.per_layer[1].distinct.misses, 4);
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["per_layer"][0]["per_session"][0]["bytes"], 110.0);
        assert_eq!(json["per_layer"][1]["per_session"][2]["misses"], 2);
    }
}

#[test]
fn residency_is_sampled_before_anyone_evicts_and_new_hits_are_not_fabricated() {
    let a = trace(&[(0, 0, &[9]), (1, 0, &[1]), (2, 0, &[1])]);
    let b = trace(&[(0, 0, &[9]), (1, 0, &[9]), (2, 0, &[1])]);
    let reports = replay_reads(
        vec![a, b],
        SimConfig {
            num_slots: 1,
            top_k: 1,
        },
        100,
    )
    .unwrap();
    let lru = &reports[0];
    // 9 hits while 1 misses. They tie in recency and 1 survives. Both then hit 1.
    assert_eq!(lru.total_bytes, 100);
    assert_eq!(lru.per_layer[0].distinct.hits, 2);
    assert_eq!(lru.per_session[1].logical.hits, 2);
    assert_eq!(lru.per_session[1].bytes, 0.0);
    assert_eq!(lru.p99_bytes_per_token, 100.0);
    // A stale next-use time for the hit on 9 would evict 1, the only future use.
    assert_eq!(reports[3].total_bytes, 100);
}

#[test]
fn one_read_across_up_to_eight_sessions_and_nearest_rank_at_the_boundary() {
    for n in 1..=8 {
        let files = (0..n)
            .map(|_| trace(&[(11, 3, &[0]), (17, 3, &[1])]))
            .collect();
        for r in replay_reads(
            files,
            SimConfig {
                num_slots: 1,
                top_k: 1,
            },
            840,
        )
        .unwrap()
        {
            assert_eq!(r.per_layer[0].distinct.misses, 1);
            assert_eq!(r.p99_bytes_per_step, 840);
            assert_eq!(r.p99_bytes_per_token, 840.0 / n as f64);
            assert!(r.per_session.iter().all(|s| s.logical.misses == 1));
        }
    }
    assert_eq!(p99((1..=100).rev().collect()), 99);
    assert_eq!(p99((1..=101).collect()), 100);
}

#[test]
fn refuses_ambiguous_or_incomplete_steps_and_overflow() {
    let cfg = SimConfig {
        num_slots: 0,
        top_k: 2,
    };
    let bad = |rows: &[_]| replay_reads(vec![trace(rows)], cfg, 10).is_err();
    assert!(bad(&[]));
    assert!(bad(&[(0, 0, &[1])]));
    assert!(bad(&[(0, 0, &[1]), (0, 0, &[2]), (1, 0, &[3])]));
    assert!(bad(&[(0, 0, &[1]), (1, 0, &[3]), (1, 1, &[2])]));
    for ids in [&[][..], &[1, 1], &[1, 2, 3]] {
        assert!(bad(&[(0, 0, &[1]), (1, 0, ids)]));
    }
    let file = trace(&[(0, 0, &[1]), (1, 0, &[1, 2])]);
    assert!(replay_reads(vec![file.clone(); 9], cfg, 1).is_err());
    assert!(replay_reads(vec![file.clone()], cfg, 0).is_err());
    assert!(replay_reads(vec![file], cfg, u64::MAX).is_err());
}

// Independent finite-state search. Every subset of old residents plus current
// demand is a legal next cache, including a subset that rejects all the misses.
fn best(eligible: u8, steps: &[u8], slots: u32) -> u32 {
    let Some((&now, rest)) = steps.split_first() else {
        return 0;
    };
    (0u8..8)
        .filter(|set| set & !eligible == 0 && set.count_ones() <= slots)
        .map(|set| (now & !set).count_ones() + best(set | now, rest, slots))
        .min()
        .unwrap()
}

#[test]
fn offline_matches_exhaustive_placement_with_simultaneous_demands() {
    for mut sequence in 0..7usize.pow(4) {
        let masks = std::array::from_fn::<_, 4, _>(|_| {
            let mask = (sequence % 7 + 1) as u8;
            sequence /= 7;
            mask
        });
        let batches = masks
            .iter()
            .enumerate()
            .map(|(i, &mask)| {
                (
                    i,
                    Batch {
                        active: 1,
                        picks: members(mask).map(|id| (id, 1)).collect(),
                    },
                )
            })
            .collect();
        for slots in 0..=3 {
            let mut row = Layer {
                layer: 0,
                distinct: Counts::default(),
                per_session: sessions(1),
            };
            replay_layer(
                Policy::Offline,
                &batches,
                slots,
                &mut [Cost::default(), Cost::default()],
                &mut row,
            );
            let optimum = best(masks[0] | masks[1], &masks[2..], slots as u32);
            assert_eq!(
                row.distinct.misses,
                u64::from(optimum),
                "{masks:?}, {slots} slots"
            );
        }
    }
}
