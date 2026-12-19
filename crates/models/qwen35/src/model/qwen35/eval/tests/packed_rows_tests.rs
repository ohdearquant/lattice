//! Rows scored after a shared prefix in one packed batch, against the same rows
//! scored one at a time.

use super::*;
use crate::forward::batch_prefill::packed_row_calls;

/// The option positions ordered by logit, highest first.
fn ranking(logits: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    order
}

/// A shared state followed by one suffix per row, each row with its own options.
fn rows_after_state(seed: u64, suffix_lens: &[usize]) -> (Vec<u32>, Vec<Vec<u32>>, Vec<Vec<u32>>) {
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

    let before = packed_row_calls();
    let packed = model
        .score_option_rows_after_prefix_with_cancel(&prefix, &rows, &mut || false)
        .expect("scores")
        .expect("not cancelled");
    assert_eq!(
        packed_row_calls() - before,
        1,
        "five small rows are one batch"
    );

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
fn rows_beyond_the_batch_budget_split_into_batches_and_a_lone_row_is_scored_alone() {
    let model = build_model(test_config(), 0x0A71_0C32);
    let (state, prompts, letters) = rows_after_state(0x5EED_0C32, &[2, 2, 2, 2, 2]);
    let rows = as_rows(&prompts, &letters);
    let prefix = model.prefill_scoring_prefix(&state).expect("prefix");
    let cached = prefix.kv_cache.seq_len;
    let two = packed_rows_working_set(&model.config, cached, &[2, 2]).expect("two rows");
    let three = packed_rows_working_set(&model.config, cached, &[2, 2, 2]).expect("three rows");
    assert!(two < three);
    let whole = model
        .score_option_rows_in_batches(&prefix, &rows, usize::MAX, &mut || false)
        .expect("one batch")
        .expect("not cancelled");

    // Two rows fit and three do not: batches of two, two and one, the last
    // scored alone.
    let before = packed_row_calls();
    let split = model
        .score_option_rows_in_batches(&prefix, &rows, two, &mut || false)
        .expect("batches")
        .expect("not cancelled");
    assert_eq!(packed_row_calls() - before, 2);
    // Below one row, every row is scored alone.
    let before = packed_row_calls();
    let alone = model
        .score_option_rows_in_batches(&prefix, &rows, 1, &mut || false)
        .expect("alone")
        .expect("not cancelled");
    assert_eq!(packed_row_calls(), before);

    for (index, ((a, b), c)) in whole.iter().zip(&split).zip(&alone).enumerate() {
        assert_scores_close(c, a, &format!("row {index}, one batch"));
        assert_scores_close(c, b, &format!("row {index}, split"));
    }
}

#[test]
fn a_single_row_never_enters_the_packed_batch() {
    let model = build_model(test_config(), 0x0A71_0C33);
    let (state, prompts, letters) = rows_after_state(0x5EED_0C33, &[4]);
    let rows = as_rows(&prompts, &letters);
    let prefix = model.prefill_scoring_prefix(&state).expect("prefix");

    let before = packed_row_calls();
    model
        .score_option_rows_shared_prefix(&rows)
        .expect("one row");
    model
        .score_option_rows_after_prefix_with_cancel(&prefix, &rows, &mut || false)
        .expect("one row")
        .expect("not cancelled");
    assert_eq!(packed_row_calls(), before);

    // Control: the same row twice is one packed batch.
    let twice = [rows[0], rows[0]];
    model
        .score_option_rows_after_prefix_with_cancel(&prefix, &twice, &mut || false)
        .expect("two rows")
        .expect("not cancelled");
    assert_eq!(packed_row_calls(), before + 1);
}

#[test]
fn packed_rows_refuse_a_row_that_does_not_continue_the_prefix_before_any_forward() {
    let model = build_model(test_config(), 0x0A71_0C34);
    let (state, prompts, letters) = rows_after_state(0x5EED_0C34, &[2, 3]);
    let prefix = model.prefill_scoring_prefix(&state).expect("prefix");
    let mut rows = as_rows(&prompts, &letters);
    rows.push((&state, &letters[0]));
    let before = packed_row_calls();
    let refused = model.score_option_rows_after_prefix_with_cancel(&prefix, &rows, &mut || false);
    assert!(matches!(refused, Err(InferenceError::InvalidInput(_))));
    assert_eq!(packed_row_calls(), before);
}
