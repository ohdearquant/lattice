use super::*;
use std::io::Cursor;

fn record(text: &mut String, token: usize, layer: u32, ids: &[u32]) {
    let row = serde_json::json!({"token_idx": token, "layer_idx": layer, "group_ids": ids});
    text.push_str(&row.to_string());
    text.push('\n');
}

#[test]
fn misses_see_the_pre_token_snapshot_at_every_cut() {
    let mut text = String::new();
    for i in 0..8 {
        let start = i * 512 + 1;
        record(
            &mut text,
            9992 + i as usize,
            7,
            &(start..start + 512).collect::<Vec<_>>(),
        );
    }
    // Introducing 0 before processing 1 must not evict 1 from this query.
    for token in 10000..=10001 {
        record(
            &mut text,
            token,
            7,
            &[0, 1, 2048, 2049, 3072, 3073, 3584, 3585, 4096],
        );
    }
    let report = replay(Cursor::new(&text), Some(10000)).unwrap();
    assert_eq!(report.trace_start, 9992);
    let layer = &report.per_layer[&7];
    assert_eq!(layer.per_token.len(), 2);
    assert_eq!(layer.per_token[0].missing_groups, [7, 5, 3, 1]);
    assert_eq!(layer.per_token[1].missing_groups, [0; 4]);
    for (s, n) in layer.summary.iter().zip([7u32, 5, 3, 1]) {
        assert_eq!(
            (s.mean_groups, s.p50_groups, s.p99_groups),
            (f64::from(n) / 2., 0, n)
        );
        assert_eq!(
            (s.mean_bytes, s.p50_bytes, s.p99_bytes),
            (f64::from(n) * 4096., 0, n * 8192)
        );
    }
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(
        json["capacities"],
        serde_json::json!([512, 1024, 2048, 4096])
    );
    assert_eq!(json["positions_per_group"], 4);
    assert_eq!(json["bytes_per_group"], 8192);
    assert_eq!(json["measured_start"], 10000);
    let first = &json["per_layer"]["7"]["per_token"][0];
    assert_eq!(first["token_idx"], 10000);
    assert_eq!(first["selected_groups"], 9);
    assert_eq!(
        first["missing_bytes"],
        serde_json::json!([57344, 40960, 24576, 8192])
    );
    assert_eq!(json["all_layers"], json["per_layer"]["7"]);
    assert!(
        report
            .to_string()
            .contains("all  4096  0.500 0 1  4096.00 0 8192")
    );
}

#[test]
fn aggregates_the_same_token_before_taking_nearest_ranks() {
    for n in [100, 101] {
        let mut text = String::new();
        for layer in [39, 3] {
            for i in 0..n {
                let ids: &[u32] = if i == usize::from(layer == 3) {
                    &[1]
                } else {
                    &[]
                };
                record(&mut text, 32768 + i, layer, ids);
            }
        }
        let report = replay(Cursor::new(text), None).unwrap();
        for layer in report.per_layer.values() {
            assert_eq!(layer.summary[0].p99_groups, 0);
            assert_eq!(layer.summary[0].mean_groups, 1. / n as f64);
        }
        let series = &report.all_layers;
        assert_eq!(series.per_token[1].token_idx, 32769);
        assert_eq!(series.per_token[0].missing_groups, [1; 4]);
        assert_eq!(series.per_token[0].selected_groups, 1);
        assert_eq!(series.per_token[1].selected_groups, 1);
        assert_eq!(series.per_token[1].missing_groups, [1; 4]);
        assert_eq!(series.per_token[2].missing_groups, [0; 4]);
        assert_eq!(series.summary[0].p99_groups, 1);
        assert_eq!(series.summary[0].p50_groups, 0);
        assert_eq!(series.summary[0].p99_bytes, 8192);
        assert_eq!(series.summary[0].mean_bytes, 16384. / n as f64);
    }
}

#[test]
fn a_full_cold_query_charges_ten_separate_layers() {
    let mut text = String::new();
    let ids: Vec<_> = (0..512).collect();
    for layer in (3..40).step_by(4) {
        record(&mut text, 100000, layer, &ids);
    }
    let report = replay(Cursor::new(&text), None).unwrap();
    let total = &report.all_layers.per_token[0];
    assert_eq!(total.selected_groups, 5120);
    assert_eq!(total.missing_groups, [5120; 4]);
    assert_eq!(total.missing_bytes, [41_943_040; 4]);
    record(&mut text, 100000, 0, &ids);
    assert!(replay(Cursor::new(text), None).is_err());
}

#[test]
fn refreshes_hits_and_drops_exactly_the_oldest_distinct_groups() {
    // The oracle keeps every group's latest occurrence, without a bounded cache.
    let mut layer = Layer::default();
    let mut seen = BTreeMap::<u32, (usize, usize)>::new();
    for token_idx in 0..36 {
        let mut ids: Vec<_> = (0..512)
            .map(|i| (i * 53 + (token_idx as u32).pow(2) * 113) % 4781)
            .collect();
        ids.sort_unstable();
        let mut ranked: Vec<_> = seen.iter().map(|(&id, &time)| (time, id)).collect();
        ranked.sort_unstable_by(|a, b| b.cmp(a));
        let required: std::collections::BTreeSet<_> = ids.iter().copied().collect();
        let mut misses = [512; 4];
        for (rank, (_, id)) in ranked.into_iter().enumerate() {
            if required.contains(&id) {
                for (m, cap) in misses.iter_mut().zip([512, 1024, 2048, 4096]) {
                    *m -= u32::from(rank < cap);
                }
            }
        }
        for (j, &id) in ids.iter().enumerate() {
            seen.insert(id, (token_idx, j));
        }
        layer
            .record(
                Row {
                    token_idx,
                    layer_idx: 3,
                    group_ids: ids,
                },
                0,
                0,
            )
            .unwrap();
        assert_eq!(
            layer.measured[token_idx].missing_groups, misses,
            "step {token_idx}"
        );
        assert_eq!(layer.recent.len(), seen.len().min(4096));
    }
}

#[test]
fn rejects_incomplete_or_ambiguous_history() {
    let make = |rows: &[(usize, u32)]| {
        let mut text = String::new();
        for &(token, layer) in rows {
            record(&mut text, token, layer, &[2]);
        }
        text
    };
    for rows in [
        &[][..],
        &[(0, 3), (0, 3)],
        &[(1, 3), (0, 3)],
        &[(0, 3), (2, 3)],
        &[(0, 3), (0, 7), (1, 7)],
        &[(0, 3), (0, 7), (1, 3)],
        &[(0, 3), (1, 7)],
        &[(0, 3), (1, 3), (1, 7)],
        &[(usize::MAX, 3), (0, 3)],
    ] {
        assert!(replay(Cursor::new(make(rows)), None).is_err(), "{rows:?}");
    }
    for start in [6, 9] {
        assert!(replay(Cursor::new(make(&[(7, 3), (8, 3)])), Some(start)).is_err());
    }
    for ids in [
        vec![2, 2],
        vec![3, 2],
        vec![u32::MAX],
        vec![536870911],
        (0..513).collect(),
    ] {
        let mut text = make(&[(0, 3)]);
        record(&mut text, 1, 3, &ids);
        assert!(
            replay(Cursor::new(text), None)
                .err()
                .unwrap()
                .contains("line 2")
        );
    }
    for suffix in [
        "[1,3,[2]]",
        r#"{"token_idx":1,"layer_idx":3,"group_ids":[0.5]}"#,
        r#"{"token_idx":1,"layer_idx":3,"selected_ids":[0]}"#,
        r#"{"token_idx":1,"layer_idx":3,"group_ids":[-1]}"#,
        r#"{"token_idx":1,"layer_idx":3,"group_ids":[0],"group_ids":[1]}"#,
        r#"{"token_idx":1,"layer_idx":3,"group_ids":[0],"selected_ids":[1]}"#,
        "{",
    ] {
        let bad = make(&[(0, 3)]) + "\n" + suffix;
        assert!(
            replay(Cursor::new(bad), None)
                .err()
                .unwrap()
                .contains("line 3")
        );
    }
    assert!(replay(Cursor::new([0xff]), None).is_err());
    assert!(replay(Cursor::new(make(&[(usize::MAX, 3)])), None).is_ok());
    let mut high = String::new();
    record(&mut high, 0, 3, &[536870910]);
    assert!(replay(Cursor::new(high), None).is_ok());
}
