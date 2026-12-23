use super::{ServingRuntime, WorkerFailure};
use crate::serve::route::ServedRoute;
use crate::serving_cpu::{qwen_generate_framed_traced, qwen_generate_streaming_framed_traced};
use crate::serving_runtime_contract::{RuntimeInput, TextGenerationEntry};
use crate::serving_worker::{ScoreOutcome, ScoreRow};
use lattice_inference::generation::{GenerateConfig, GenerateOutput};
use lattice_inference::model::qwen35::{Qwen35Model, ScoringPrefix};
use lattice_model_qwen35::forward::batch_prefill::CpuOptionScorer;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

pub(crate) struct QwenCpuRuntime<'a> {
    model: &'a Qwen35Model,
    scorer: &'a CpuOptionScorer,
    vision: Arc<AtomicBool>,
    /// The prefix the current scoring request's rows share, prefilled once.
    /// The CPU host creates a runtime per request, so it is dropped with it.
    prefix: Option<ScoringPrefix>,
}

impl<'a> QwenCpuRuntime<'a> {
    pub(crate) fn new(scorer: &'a CpuOptionScorer) -> Self {
        Self {
            model: scorer.model(),
            scorer,
            vision: Arc::new(AtomicBool::new(false)),
            prefix: None,
        }
    }
}

impl ServingRuntime for QwenCpuRuntime<'_> {
    fn execute(
        &mut self,
        input: RuntimeInput<'_>,
        cfg: &GenerateConfig,
        http_stream: bool,
        on_token: &mut dyn FnMut(&str, u32) -> bool,
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<GenerateOutput, WorkerFailure> {
        let RuntimeInput::PreparedText { prompt, entry } = input else {
            return Err(WorkerFailure::Failed(
                "chat messages are not supported by the prepared CPU runtime".to_owned(),
            ));
        };
        let (output, evidence) = match entry {
            TextGenerationEntry::Complete => {
                qwen_generate_framed_traced(self.model, prompt, cfg)
                    .map_err(|error| WorkerFailure::Failed(error.to_string()))?
            }
            TextGenerationEntry::StreamingWithCancel => qwen_generate_streaming_framed_traced(
                self.model,
                prompt,
                cfg,
                |delta| on_token(delta, 0),
                should_cancel,
            )
            .map_err(|error| WorkerFailure::Failed(error.to_string()))?,
        };
        eprintln!(
            "{}",
            ServedRoute::QWEN35_CPU.request_marker(http_stream, evidence)
        );
        Ok(output)
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    fn control(
        &mut self,
        _command: crate::serving_worker::AdapterCommand,
    ) -> Result<crate::serve::lora::AdapterControlResult, crate::serve::lora::AdapterControlError>
    {
        Err(crate::serve::lora::AdapterControlError::InvalidAdapter(
            "runtime LoRA adapters are not supported for this model".to_owned(),
        ))
    }

    fn vision_supported(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.vision)
    }

    fn begin_option_rows(
        &mut self,
        rows: &[ScoreRow],
        hung_up: &mut dyn FnMut() -> bool,
    ) -> Option<Result<(), String>> {
        self.prefix = None;
        let pairs: Vec<(&[u32], &[u32])> = rows
            .iter()
            .map(|row| (row.ids.as_slice(), row.labels.as_slice()))
            .collect();
        match self
            .model
            .prepare_shared_scoring_prefix_with_cancel(&pairs, hung_up)
        {
            Ok(Some(prefix)) => {
                self.prefix = prefix;
                Some(Ok(()))
            }
            Ok(None) => None,
            Err(error) => Some(Err(error.to_string())),
        }
    }

    fn scores_all_rows_in_one_call(&self) -> bool {
        true
    }

    /// The rows that continue the shared prefix are scored together from it;
    /// every other row is scored alone. The logits come back in row order.
    fn score_option_rows(
        &mut self,
        rows: &[ScoreRow],
        hung_up: &mut dyn FnMut() -> bool,
    ) -> Option<ScoreOutcome> {
        let mut logits: Vec<Option<Vec<f32>>> = vec![None; rows.len()];
        if let Some(prefix) = &self.prefix {
            let indices: Vec<usize> = rows
                .iter()
                .enumerate()
                .filter(|(_, row)| continues(prefix.ids(), &row.ids))
                .map(|(index, _)| index)
                .collect();
            let pairs: Vec<(&[u32], &[u32])> = indices
                .iter()
                .map(|&index| (rows[index].ids.as_slice(), rows[index].labels.as_slice()))
                .collect();
            if !pairs.is_empty() {
                match self
                    .model
                    .score_option_rows_after_prefix_with_cancel(prefix, &pairs, hung_up)
                {
                    Ok(Some(scores)) => {
                        for (index, scores) in indices.into_iter().zip(scores) {
                            logits[index] = Some(scores.logits);
                        }
                    }
                    Ok(None) => return None,
                    Err(error) => return Some(Err(error.to_string())),
                }
            }
        }
        self.scorer.reserve_rows(
            logits
                .iter()
                .zip(rows)
                .filter(|(slot, _)| slot.is_none())
                .map(|(_, row)| row.ids.len()),
        );
        for (slot, row) in logits.iter_mut().zip(rows) {
            if slot.is_some() {
                continue;
            }
            match self.scorer.score(&row.ids, &row.labels, hung_up) {
                Ok(Some(scores)) => *slot = Some(scores.logits),
                Ok(None) => return None,
                Err(error) => return Some(Err(error.to_string())),
            }
        }
        Some(Ok(logits.into_iter().flatten().collect()))
    }
}

/// Whether `ids` is `prefix` followed by at least one more token.
pub(super) fn continues(prefix: &[u32], ids: &[u32]) -> bool {
    ids.len() > prefix.len() && ids.starts_with(prefix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving_runtime::{ScoreEnd, score_rows_within};
    use crate::serving_runtime_contract::TextGenerationEntry;
    use std::cell::Cell;
    use std::time::Duration;

    fn zero_scorer() -> CpuOptionScorer {
        CpuOptionScorer::new(Arc::new(
            lattice_inference::model::qwen35::test_support::tiny_zero_model_with_context(64),
        ))
    }

    #[test]
    fn completion_uses_the_non_cancellable_generation_entry() {
        let scorer = zero_scorer();
        let mut runtime = QwenCpuRuntime::new(&scorer);
        let config = {
            let mut c = GenerateConfig::default();
            c.max_new_tokens = 2;
            c
        };
        let output = runtime
            .execute(
                RuntimeInput::PreparedText {
                    prompt: "hello",
                    entry: TextGenerationEntry::Complete,
                },
                &config,
                false,
                &mut |_, _| true,
                &mut || true,
            )
            .expect("completion succeeds despite a true cancellation predicate");
        assert_ne!(
            output.stop_reason,
            Some(lattice_inference::StopReason::Interrupt)
        );
    }

    #[test]
    fn option_rows_are_scored_as_raw_logits_one_row_each() {
        let scorer = zero_scorer();
        let mut runtime = QwenCpuRuntime::new(&scorer);
        let rows = vec![
            ScoreRow {
                ids: vec![1, 2, 3],
                labels: vec![4, 5, 6],
            },
            ScoreRow {
                ids: vec![6],
                labels: vec![0, 1],
            },
        ];
        let logits = score(&mut runtime, &rows).expect("scores");
        // The zero model's logits are all 0.0 while its option softmax is
        // uniform, so this also tells raw logits from probabilities.
        assert_eq!(logits, vec![vec![0.0; 3], vec![0.0; 2]]);
    }

    #[test]
    fn a_row_the_model_refuses_fails_the_request() {
        let scorer = zero_scorer();
        let mut runtime = QwenCpuRuntime::new(&scorer);
        let rows = vec![
            ScoreRow {
                ids: vec![1, 2],
                labels: vec![4, 5],
            },
            ScoreRow {
                ids: Vec::new(),
                labels: vec![4, 5],
            },
        ];
        assert!(score(&mut runtime, &rows).is_err());
    }

    fn rows(ids: &[&[u32]]) -> Vec<ScoreRow> {
        ids.iter()
            .map(|ids| ScoreRow {
                ids: ids.to_vec(),
                labels: vec![4, 5],
            })
            .collect()
    }

    /// Begin `rows` for a caller that does not hang up.
    fn begin(runtime: &mut QwenCpuRuntime<'_>, rows: &[ScoreRow]) -> Result<(), String> {
        runtime
            .begin_option_rows(rows, &mut || false)
            .expect("the caller did not hang up")
    }

    /// Score `rows` for a caller that does not hang up.
    fn score(runtime: &mut QwenCpuRuntime<'_>, rows: &[ScoreRow]) -> ScoreOutcome {
        runtime
            .score_option_rows(rows, &mut || false)
            .expect("the caller did not hang up")
    }

    /// A hang-up check that counts its calls and answers true from call
    /// `hangs_up_on` on.
    fn hang_up_on(hangs_up_on: usize, calls: &Cell<usize>) -> impl FnMut() -> bool + '_ {
        move || {
            calls.set(calls.get() + 1);
            calls.get() >= hangs_up_on
        }
    }

    #[test]
    fn the_prefill_asks_about_a_hang_up_before_each_of_its_layers() {
        let scorer = zero_scorer();
        assert_eq!(scorer.model().config().num_hidden_layers, 4);
        let mut runtime = QwenCpuRuntime::new(&scorer);
        let shared = rows(&[&[1, 2, 3, 4], &[1, 2, 3, 5]]);
        let calls = Cell::new(0);
        assert_eq!(
            runtime.begin_option_rows(&shared, &mut hang_up_on(usize::MAX, &calls)),
            Some(Ok(()))
        );
        assert_eq!(calls.get(), 4);
        calls.set(0);
        assert!(
            runtime
                .score_option_rows(&shared[..1], &mut hang_up_on(usize::MAX, &calls))
                .is_some()
        );
        assert_eq!(calls.get(), 4);
    }

    #[test]
    fn the_host_hands_its_hang_up_check_to_the_prefill() {
        let scorer = zero_scorer();
        let mut runtime = QwenCpuRuntime::new(&scorer);
        let shared = rows(&[&[1, 2, 3, 4], &[1, 2, 3, 5]]);
        let calls = Cell::new(0);
        // One check before the preparation, then one per layer of the shared
        // prefix: the fourth call falls inside the prefix prefill.
        assert_eq!(
            score_rows_within(&mut runtime, &shared, None, &mut hang_up_on(4, &calls)),
            ScoreEnd::HungUp
        );
        assert_eq!(calls.get(), 4);
        assert!(
            runtime.prefix.is_none(),
            "the hang-up stopped the prefix prefill, so no prefix was kept"
        );
    }

    #[test]
    fn a_stop_at_the_time_limit_inside_the_prefix_leaves_the_runtime_scoring_like_a_fresh_one() {
        let scorer = zero_scorer();
        let shared = rows(&[&[1, 2, 3, 4], &[1, 2, 3, 5]]);
        let limit = Duration::from_millis(500);
        let calls = Cell::new(0);
        let mut runtime = QwenCpuRuntime::new(&scorer);
        // The fourth check falls inside the shared prefix prefill and waits
        // past the limit, so the deadline check right after it stops the run.
        let end = score_rows_within(&mut runtime, &shared, Some(limit), &mut || {
            calls.set(calls.get() + 1);
            if calls.get() == 4 {
                std::thread::sleep(limit + Duration::from_millis(100));
            }
            false
        });
        assert_eq!(end, ScoreEnd::TimeLimit(limit));
        assert_eq!(calls.get(), 4);
        assert!(
            runtime.prefix.is_none(),
            "the stop came inside the prefix prefill, so no prefix was kept"
        );
        let next = score_rows_within(&mut runtime, &shared, None, &mut || false);
        let fresh = score_rows_within(
            &mut QwenCpuRuntime::new(&scorer),
            &shared,
            None,
            &mut || false,
        );
        assert!(matches!(fresh, ScoreEnd::Scored(Ok(_))), "{fresh:?}");
        assert_eq!(next, fresh);
    }

    #[test]
    fn a_hang_up_inside_the_shared_prefix_prefill_stops_it() {
        let scorer = zero_scorer();
        let mut runtime = QwenCpuRuntime::new(&scorer);
        let shared = rows(&[&[1, 2, 3, 4], &[1, 2, 3, 5]]);
        let calls = Cell::new(0);
        // Two layers run; the caller has hung up before the third.
        assert_eq!(
            runtime.begin_option_rows(&shared, &mut hang_up_on(3, &calls)),
            None
        );
        assert_eq!(calls.get(), 3);
        assert!(runtime.prefix.is_none());
    }

    #[test]
    fn a_cancelled_first_row_has_room_for_the_remaining_independent_rows() {
        let scorer = zero_scorer();
        let mut runtime = QwenCpuRuntime::new(&scorer);
        let batch = rows(&[&[1; 3], &[2; 31], &[3; 7]]);
        begin(&mut runtime, &batch).unwrap();
        let calls = Cell::new(0);
        assert_eq!(
            runtime.score_option_rows(&batch, &mut hang_up_on(1, &calls)),
            None
        );
        assert_eq!(calls.get(), 1);
        assert_eq!(scorer.retained_tokens(), Some(31));
        assert_eq!(score(&mut runtime, &batch).unwrap(), vec![vec![0.0; 2]; 3]);
    }

    #[test]
    fn a_hang_up_inside_a_row_stops_it() {
        let scorer = zero_scorer();
        let mut runtime = QwenCpuRuntime::new(&scorer);
        let calls = Cell::new(0);
        assert_eq!(
            runtime.score_option_rows(&rows(&[&[1, 2, 3]]), &mut hang_up_on(3, &calls)),
            None
        );
        assert_eq!(calls.get(), 3);
        // A row continuing the shared prefix stops the same way.
        let shared = rows(&[&[1, 2, 3, 4], &[1, 2, 3, 5]]);
        begin(&mut runtime, &shared).expect("begins");
        assert!(runtime.prefix.is_some());
        calls.set(0);
        assert_eq!(
            runtime.score_option_rows(&shared, &mut hang_up_on(3, &calls)),
            None
        );
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn beginning_a_request_prefills_the_prefix_its_rows_share() {
        let scorer = zero_scorer();
        let mut runtime = QwenCpuRuntime::new(&scorer);
        let shared = rows(&[&[1, 2, 3, 4], &[1, 2, 3, 5, 6], &[1, 2, 3]]);
        begin(&mut runtime, &shared).expect("begins");
        assert_eq!(
            runtime.prefix.as_ref().map(ScoringPrefix::ids),
            Some(&[1, 2][..])
        );
        let logits = score(&mut runtime, &shared).expect("scores");
        assert_eq!(logits, vec![vec![0.0; 2]; 3]);
        // A row the prefix does not reach is scored on its own.
        let other = rows(&[&[3, 2, 1]]);
        assert_eq!(
            score(&mut runtime, &other).expect("scores"),
            vec![vec![0.0; 2]]
        );
        // The next request replaces the prefix, or clears it when its rows
        // share none.
        begin(&mut runtime, &rows(&[&[1, 2], &[3, 4]])).expect("begins");
        assert!(runtime.prefix.is_none());
        begin(&mut runtime, &rows(&[&[1, 2, 3]])).expect("begins");
        assert!(runtime.prefix.is_none());
    }

    #[test]
    fn rows_continuing_the_shared_prefix_score_as_each_row_alone() {
        let scorer = CpuOptionScorer::new(Arc::new(
            lattice_inference::model::qwen35::test_support::tiny_seeded_model_with_context(
                256,
                0x0A71_2872,
            ),
        ));
        // The rows share a 40-token state and their suffixes differ in length,
        // so a row scored from the wrong state, at the wrong position or with
        // the wrong suffix gives other logits on these non-zero weights.
        let state: Vec<u32> = (0..40).map(|i| (i * 7 % 90 + 1) as u32).collect();
        let suffixes: [&[u32]; 3] = [&[11], &[23, 5, 61], &[2, 89, 34, 17, 50, 8]];
        let labels: [&[u32]; 3] = [&[33, 8, 90], &[1, 2], &[64, 65, 66, 67]];
        let shared: Vec<ScoreRow> = suffixes
            .iter()
            .zip(labels)
            .map(|(suffix, labels)| ScoreRow {
                ids: [state.as_slice(), suffix].concat(),
                labels: labels.to_vec(),
            })
            .collect();
        let mut runtime = QwenCpuRuntime::new(&scorer);
        begin(&mut runtime, &shared).expect("begins");
        assert_eq!(
            runtime.prefix.as_ref().map(ScoringPrefix::ids),
            Some(state.as_slice())
        );
        let from_prefix = score(&mut runtime, &shared).expect("scores");
        assert_eq!(scorer.retained_tokens(), None);
        let alone = score(&mut QwenCpuRuntime::new(&scorer), &shared).expect("scores");
        assert_eq!(from_prefix.len(), shared.len());
        assert_eq!(alone.len(), shared.len());
        for (index, (prefix_row, alone_row)) in from_prefix.iter().zip(&alone).enumerate() {
            assert_eq!(prefix_row.len(), alone_row.len(), "row {index}");
            assert!(
                prefix_row.iter().chain(alone_row).all(|v| v.is_finite()),
                "row {index}: {prefix_row:?} {alone_row:?}"
            );
            let scale = alone_row.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            assert!(scale > 0.0, "row {index}: the seeded model scores non-zero");
            let diff = prefix_row
                .iter()
                .zip(alone_row)
                .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                diff <= 1e-4 * scale,
                "row {index}: logits differ by {diff} at scale {scale}"
            );
        }
    }

    #[test]
    fn rows_inside_and_outside_the_shared_prefix_come_back_in_row_order() {
        let scorer = CpuOptionScorer::new(Arc::new(
            lattice_inference::model::qwen35::test_support::tiny_seeded_model_with_context(
                256,
                0x0A71_2872,
            ),
        ));
        let state: Vec<u32> = (0..24).map(|i| (i * 5 % 80 + 1) as u32).collect();
        let row = |ids: Vec<u32>, labels: &[u32]| ScoreRow {
            ids,
            labels: labels.to_vec(),
        };
        // The second and fourth rows do not continue the 24-token state, so
        // they are scored alone between rows that are scored together.
        let mixed = vec![
            row([state.as_slice(), &[11, 3]].concat(), &[33, 8, 90]),
            row(vec![7, 7, 7, 7], &[1, 2]),
            row([state.as_slice(), &[23, 5, 61, 9, 40]].concat(), &[64, 65]),
            row(state[..10].to_vec(), &[2, 3, 4, 5]),
            row([state.as_slice(), &[2]].concat(), &[12, 13, 14]),
        ];
        let mut runtime = QwenCpuRuntime::new(&scorer);
        assert!(runtime.scores_all_rows_in_one_call());
        runtime.prefix = Some(
            scorer
                .model()
                .prefill_scoring_prefix(&state)
                .expect("the state prefills"),
        );
        let together = score(&mut runtime, &mixed).expect("scores");
        assert_eq!(scorer.retained_tokens(), Some(10));
        assert_eq!(together.len(), mixed.len());
        for (index, (row, together_row)) in mixed.iter().zip(&together).enumerate() {
            let alone = score(&mut QwenCpuRuntime::new(&scorer), std::slice::from_ref(row))
                .expect("scores");
            let alone_row = &alone[0];
            assert_eq!(together_row.len(), row.labels.len(), "row {index}");
            let scale = alone_row.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            assert!(scale > 0.0, "row {index}: the seeded model scores non-zero");
            let diff = together_row
                .iter()
                .zip(alone_row)
                .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                diff <= 1e-4 * scale,
                "row {index}: logits differ by {diff} at scale {scale}"
            );
        }
    }

    #[test]
    fn a_stop_inside_the_rows_scored_together_returns_the_stop_and_no_scores() {
        let scorer = zero_scorer();
        assert_eq!(scorer.model().config().num_hidden_layers, 4);
        let shared = rows(&[&[1, 2, 3, 4], &[1, 2, 3, 5]]);
        // One check before the preparation, one per layer of the shared prefix
        // (calls 2 to 5), one before the single scoring call (6), then one per
        // layer of the rows scored together: the eighth call falls inside it.
        let calls = Cell::new(0);
        let mut runtime = QwenCpuRuntime::new(&scorer);
        assert_eq!(
            score_rows_within(&mut runtime, &shared, None, &mut hang_up_on(8, &calls)),
            ScoreEnd::HungUp
        );
        assert_eq!(calls.get(), 8);
        let limit = Duration::from_millis(500);
        let calls = Cell::new(0);
        let mut runtime = QwenCpuRuntime::new(&scorer);
        let end = score_rows_within(&mut runtime, &shared, Some(limit), &mut || {
            calls.set(calls.get() + 1);
            if calls.get() == 8 {
                std::thread::sleep(limit + Duration::from_millis(100));
            }
            false
        });
        assert_eq!(end, ScoreEnd::TimeLimit(limit));
        assert_eq!(calls.get(), 8);
    }

    #[test]
    fn a_prefix_the_model_refuses_fails_the_request() {
        let scorer = zero_scorer();
        let mut runtime = QwenCpuRuntime::new(&scorer);
        let out_of_vocab = rows(&[&[1, 500, 3], &[1, 500, 4]]);
        assert!(begin(&mut runtime, &out_of_vocab).is_err());
        assert!(runtime.prefix.is_none());
    }

    #[test]
    fn a_refused_later_row_fails_the_request_before_the_prefix_prefill() {
        let scorer = zero_scorer();
        let mut runtime = QwenCpuRuntime::new(&scorer);
        let shared = rows(&[&[1, 2, 3, 4], &[1, 2, 3, 500]]);
        let calls = Cell::new(0);
        let begun = runtime.begin_option_rows(&shared, &mut hang_up_on(usize::MAX, &calls));
        assert!(matches!(begun, Some(Err(_))), "{begun:?}");
        assert_eq!(calls.get(), 0, "no layer of the shared prefix ran");
        assert!(runtime.prefix.is_none());
    }

    #[test]
    fn continues_needs_the_prefix_and_one_more_token() {
        assert!(continues(&[1, 2], &[1, 2, 3]));
        assert!(!continues(&[1, 2], &[1, 2]));
        assert!(!continues(&[1, 2], &[1, 3, 3]));
        assert!(!continues(&[1, 2], &[1]));
    }
}
