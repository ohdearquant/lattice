use super::{GenerateConfig, sample_from_candidates, sample_token};
use crate::sampling::Candidate;

#[test]
fn compact_top_one_preserves_rng() {
    let mut cfg = GenerateConfig::default();
    cfg.temperature = 0.7;
    cfg.top_k = 1;
    cfg.top_p = 1.0;
    cfg.repetition_penalty = 1.0;
    let only = [Candidate {
        token_id: 7,
        logit: 0.0,
    }];
    let mut rng = 42;
    assert_eq!(sample_from_candidates(&only, &cfg, &[], &mut rng), 7);
    assert_eq!(rng, 42, "compact top-1 must not advance the sampler");
}

#[test]
fn compact_and_complete_rows_leave_the_same_random_state() {
    let mut cfg = GenerateConfig::default();
    cfg.temperature = 0.7;
    cfg.top_k = 4;
    cfg.top_p = 0.9;
    cfg.repetition_penalty = 1.0;
    let rows = [
        ("sound", [1.0, 0.5, 3.0, 2.0], true),
        ("NaN", [1.0, f32::NAN, 3.0, 2.0], false),
        ("infinite maximum", [1.0, 0.5, f32::INFINITY, 2.0], false),
        (
            "nothing above minus infinity",
            [f32::NEG_INFINITY; 4],
            false,
        ),
    ];
    for (name, row, draws) in rows {
        let candidates: Vec<Candidate> = (0..)
            .zip(row)
            .map(|(token_id, logit)| Candidate { token_id, logit })
            .collect();
        for min_p in [0.0, 0.05] {
            cfg.min_p = min_p;
            let seed = 0x1234_5678_9abc_def0;
            let (mut compact_rng, mut complete_rng) = (seed, seed);
            let compact = sample_from_candidates(&candidates, &cfg, &[], &mut compact_rng);
            let complete = sample_token(&row, &cfg, &[], &mut complete_rng);
            assert_eq!(compact, complete, "{name}, min_p {min_p}");
            assert_eq!(compact_rng, complete_rng, "{name}, min_p {min_p}");
            assert_eq!(compact_rng != seed, draws, "{name}, min_p {min_p}");
        }
    }
}

#[test]
fn compact_metal_candidate_path_applies_min_p() {
    let candidates = [
        Candidate {
            token_id: 7,
            logit: 0.0,
        },
        Candidate {
            token_id: 8,
            logit: 0.49_f32.ln(),
        },
    ];
    let mut disabled = GenerateConfig::default();
    disabled.min_p = 0.0;
    disabled.temperature = 1.0;
    disabled.top_p = 1.0;
    disabled.repetition_penalty = 1.0;
    let mut enabled = disabled.clone();
    enabled.min_p = 0.5;
    let mut saw_tail_without_min_p = false;

    for seed in [0x1234_5678_9abc_def0, 0xabad_1dea_dead_beef] {
        let mut control_rng = seed;
        saw_tail_without_min_p |=
            sample_from_candidates(&candidates, &disabled, &[], &mut control_rng) == 8;

        let mut expected = seed;
        crate::sampling::xorshift64_next(&mut expected);
        assert_eq!(control_rng, expected);
        let mut filtered_rng = seed;
        assert_eq!(
            sample_from_candidates(&candidates, &enabled, &[], &mut filtered_rng),
            7,
            "compact Metal candidates below min_p * max_probability must be removed"
        );
        assert_eq!(filtered_rng, expected);
    }

    assert!(
        saw_tail_without_min_p,
        "control seeds must exercise the tail candidate or the min-p assertion is vacuous"
    );
}
