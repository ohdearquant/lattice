//! Rows scored after a shared prefix in one packed batch, against the same rows
//! scored one at a time.

use super::*;
use crate::forward::batch_prefill::{
    packed_rows_working_set, take_scoring_batches, take_scoring_buffer_sets,
    take_scoring_capacities,
};

/// The option positions ordered by logit, highest first.
fn ranking(logits: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    order
}

/// A shared state followed by one suffix per row, each row with its own options.
fn rows_after_state(seed: u64, suffix_lens: &[usize]) -> (Vec<u32>, Vec<Vec<u32>>, Vec<Vec<u32>>) {
    drop(take_scoring_batches());
    let mut rng = seed;
    let state = random_prompt(&mut rng, 40);
    let prompts = suffix_lens
        .iter()
        .map(|&len| [state.as_slice(), random_prompt(&mut rng, len).as_slice()].concat())
        .collect();
    let letters = suffix_lens
        .iter()
        .enumerate()
        .map(|(row, _)| {
            (0..2 + row % 4)
                .map(|i| (row * 7 + i * 3 + 1) as u32)
                .collect()
        })
        .collect();
    (state, prompts, letters)
}

fn as_rows<'a>(prompts: &'a [Vec<u32>], letters: &'a [Vec<u32>]) -> Vec<(&'a [u32], &'a [u32])> {
    prompts
        .iter()
        .zip(letters)
        .map(|(p, l)| (p.as_slice(), l.as_slice()))
        .collect()
}

#[test]
fn packed_rows_keep_every_rows_scores_decision_and_ranking_in_request_order() {
    let model = build_model(test_config(), 0x0A71_0C31);
    let (state, prompts, letters) = rows_after_state(0x5EED_0C31, &[3, 1, 9, 2, 6]);
    let rows = as_rows(&prompts, &letters);
    let prefix = model.prefill_scoring_prefix(&state).expect("prefix");

    let packed = model
        .score_option_rows_after_prefix_with_cancel(&prefix, &rows, &mut || false)
        .expect("scores")
        .expect("not cancelled");
    assert_eq!(take_scoring_batches(), [5]);

    assert_eq!(packed.len(), rows.len());
    for (index, ((prompt_ids, letter_ids), scores)) in rows.iter().zip(&packed).enumerate() {
        let alone = model
            .score_option_letters_after_prefix(&prefix, prompt_ids, letter_ids)
            .expect("alone");
        assert_eq!(scores.logits.len(), letter_ids.len(), "row {index} options");
        assert_scores_close(&alone, scores, &format!("row {index}"));
        assert_eq!(
            ranking(&scores.logits),
            ranking(&alone.logits),
            "row {index} ranking"
        );
    }
}

#[test]
fn releasing_idle_rows_preserves_packed_scores_in_order() {
    use crate::forward::batch_prefill::CpuOptionScorer;

    let model = build_model(test_config(), 0x0A71_0C31);
    let (_, prompts, letters) = rows_after_state(0x5EED_0C31, &[3, 1, 9, 2, 6]);
    let rows = as_rows(&prompts, &letters);
    let expected = model.score_option_rows_shared_prefix(&rows).unwrap();
    assert_eq!(take_scoring_batches(), [5]);
    let scorer = CpuOptionScorer::new(std::sync::Arc::new(model));
    scorer.reserve_rows([1, 40].into_iter());
    let prefix = scorer
        .prepare_shared_bounded(&rows, &mut || false, 0)
        .unwrap()
        .unwrap()
        .unwrap();
    let actual = scorer
        .model()
        .score_option_rows_after_prefix_with_cancel(&prefix, &rows, &mut || false)
        .unwrap()
        .unwrap();
    assert_eq!(take_scoring_batches(), [5]);
    assert_eq!(actual, expected);
    for (got, want) in actual.iter().zip(&expected) {
        assert_eq!(logit_bits(got), logit_bits(want));
    }
}

fn score_with_budget(
    model: &Qwen35Model,
    prefix: &ScoringPrefix,
    rows: &[(&[u32], &[u32])],
    budget: usize,
    batches: &[usize],
) -> Vec<OptionScores> {
    let scores = model
        .score_option_rows_in_batches(prefix, rows, budget, &mut || false)
        .expect("scores")
        .expect("not cancelled");
    assert_eq!(take_scoring_batches().as_slice(), batches);
    assert_eq!(scores.len(), rows.len());
    scores
}

#[test]
fn rows_beyond_the_batch_budget_split_into_batches_and_a_lone_row_is_scored_alone() {
    let model = build_model(test_config(), 0x0A71_0C32);
    let (state, prompts, letters) = rows_after_state(0x5EED_0C32, &[2, 2, 2, 2, 2]);
    let rows = as_rows(&prompts, &letters);
    let prefix = model.prefill_scoring_prefix(&state).expect("prefix");
    let cached = prefix.kv_cache.seq_len;
    let two = packed_rows_working_set(&model.config, cached, &[2, 2]).expect("two rows");
    let three = packed_rows_working_set(&model.config, cached, &[2, 2, 2]).expect("three rows");
    assert!(two < three);
    let whole = score_with_budget(&model, &prefix, &rows, usize::MAX, &[5]);
    let split = score_with_budget(&model, &prefix, &rows, two, &[2, 2, 1]);
    // Below one row, every row is scored alone.
    let alone = score_with_budget(&model, &prefix, &rows, 1, &[1; 5]);

    for (index, ((a, b), c)) in whole.iter().zip(&split).zip(&alone).enumerate() {
        assert_scores_close(c, a, &format!("row {index}, one batch"));
        assert_scores_close(c, b, &format!("row {index}, split"));
    }
}

#[test]
fn a_longer_row_joining_a_batch_counts_its_length_against_the_budget() {
    let model = build_model(test_config(), 0x0A71_0C35);
    let (state, prompts, letters) = rows_after_state(0x5EED_0C35, &[2, 6, 2]);
    let rows = as_rows(&prompts, &letters);
    let prefix = model.prefill_scoring_prefix(&state).expect("prefix");
    let cached = prefix.kv_cache.seq_len;
    let first_two = packed_rows_working_set(&model.config, cached, &[2, 6]).expect("two rows");
    let two_short = packed_rows_working_set(&model.config, cached, &[2, 2]).expect("short");
    let all = packed_rows_working_set(&model.config, cached, &[2, 6, 2]).expect("three rows");
    assert!(two_short < first_two && first_two < all);

    let alone = score_with_budget(&model, &prefix, &rows, first_two - 1, &[1; 3]);
    let split = score_with_budget(&model, &prefix, &rows, first_two, &[2, 1]);

    for (index, (a, b)) in alone.iter().zip(&split).enumerate() {
        assert_scores_close(a, b, &format!("row {index}"));
    }
}

/// Batches that shrink and grow again, so a buffer sized by an earlier batch, or one that kept
/// something an earlier batch wrote, would show.
#[test]
fn batches_of_a_request_share_one_set_of_buffers_and_keep_every_bit() {
    let model = build_model(test_config(), 0x0A71_0C36);
    let (state, prompts, letters) = rows_after_state(0x5EED_0C36, &[7, 23, 2, 70, 1, 9]);
    let rows = as_rows(&prompts, &letters);
    let prefix = model.prefill_scoring_prefix(&state).expect("prefix");

    // A row scored through its own call runs in buffers of its own size.
    drop(take_scoring_capacities());
    let own: Vec<OptionScores> = rows
        .iter()
        .map(|(prompt_ids, letter_ids)| {
            model
                .score_option_letters_after_prefix(&prefix, prompt_ids, letter_ids)
                .expect("own call")
        })
        .collect();
    assert_eq!(take_scoring_batches(), [1; 6]);
    let own_capacities = take_scoring_capacities();
    let largest = own_capacities[3];
    for (row, capacities) in own_capacities.iter().enumerate() {
        for (own, most) in capacities.iter().zip(&largest) {
            assert!(own < most || row == 3, "row {row}: {capacities:?}");
        }
    }

    take_scoring_buffer_sets();
    let shared = score_with_budget(&model, &prefix, &rows, 1, &[1; 6]);
    assert_eq!(take_scoring_buffer_sets(), 1);
    assert_eq!(take_scoring_capacities(), [largest; 6]);
    for (row, (got, want)) in shared.iter().zip(&own).enumerate() {
        assert_eq!(logit_bits(got), logit_bits(want), "row {row}");
    }

    // Several rows to a batch: still one set, whatever the batch.
    let cached = prefix.kv_cache.seq_len;
    let two = packed_rows_working_set(&model.config, cached, &[7, 23]).expect("two rows");
    score_with_budget(&model, &prefix, &rows, two, &[2, 1, 1, 2]);
    assert_eq!(take_scoring_buffer_sets(), 1);
    assert_eq!(take_scoring_capacities(), [largest; 4]);
}

#[test]
fn a_request_without_rows_scores_nothing_and_makes_no_buffers() {
    let model = build_model(test_config(), 0x0A71_0C37);
    let (state, _, _) = rows_after_state(0x5EED_0C37, &[]);
    let prefix = model.prefill_scoring_prefix(&state).expect("prefix");

    take_scoring_buffer_sets();
    assert!(score_with_budget(&model, &prefix, &[], usize::MAX, &[]).is_empty());
    assert_eq!(take_scoring_buffer_sets(), 0);
}

#[test]
fn a_single_row_reuses_only_an_explicit_prefix() {
    let model = build_model(test_config(), 0x0A71_0C33);
    let (state, prompts, letters) = rows_after_state(0x5EED_0C33, &[4]);
    let rows = as_rows(&prompts, &letters);
    let prefix = model.prefill_scoring_prefix(&state).expect("prefix");

    model
        .score_option_rows_shared_prefix(&rows)
        .expect("one row");
    assert!(take_scoring_batches().is_empty());
    for n in [1, 2, 17] {
        let repeated = vec![rows[0]; n];
        model
            .score_option_rows_after_prefix_with_cancel(&prefix, &repeated, &mut || false)
            .expect("repeated rows")
            .expect("not cancelled");
        assert_eq!(take_scoring_batches(), [n]);
    }
}

#[test]
fn packed_rows_refuse_a_row_that_does_not_continue_the_prefix_before_any_forward() {
    let model = build_model(test_config(), 0x0A71_0C34);
    let (state, prompts, letters) = rows_after_state(0x5EED_0C34, &[2, 3]);
    let prefix = model.prefill_scoring_prefix(&state).expect("prefix");
    let mut rows = as_rows(&prompts, &letters);
    rows.push((&state, &letters[0]));
    let refused = model.score_option_rows_after_prefix_with_cancel(&prefix, &rows, &mut || false);
    assert!(matches!(refused, Err(InferenceError::InvalidInput(_))));
    assert!(take_scoring_batches().is_empty());
}
