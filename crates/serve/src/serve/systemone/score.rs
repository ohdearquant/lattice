//! Calibrate the public scorer's or HTTP worker's raw logits one row at a time.
//! The reference normally scores one question per prompt from a fresh state.
//! Softmax over its first `nopts` temperature-scaled logits equals masking
//! the remaining labels. Both paths pass the probabilities to [`assemble`]
//! unchanged. A caller can supply a CPU, Metal or test scorer.

use super::answer::assemble;
use super::{PreparedSystemOne, SystemOneError, SystemOneResponse};

/// A failure while scoring a request: either the request is refused (the
/// reference's 422 class) or the scorer itself failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ScoreFailure<E> {
    /// The request or its rows are refused before or after scoring.
    #[error(transparent)]
    Refused(#[from] SystemOneError),
    /// The scorer returned an error for a row.
    #[error("scoring row {row} failed: {error}")]
    Scorer {
        /// The planned row the scorer failed on.
        row: usize,
        /// The scorer's error.
        error: E,
    },
}

/// The softmax of `logits / temperature`, computed in f64.
///
/// # Errors
///
/// Refuses an empty row, a temperature that is not a positive finite number,
/// a non-finite logit, and a logit that overflows when divided by the
/// temperature.
pub fn calibrated_probabilities(
    logits: &[f32],
    temperature: f64,
) -> Result<Vec<f64>, SystemOneError> {
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(SystemOneError::Refused(format!(
            "the checkpoint temperature must be a positive finite number, got {temperature}"
        )));
    }
    if logits.is_empty() {
        return Err(SystemOneError::Refused(
            "a row has no option logits".to_string(),
        ));
    }
    if let Some(index) = logits.iter().position(|logit| !logit.is_finite()) {
        return Err(SystemOneError::Refused(format!(
            "option logit {index} is not finite"
        )));
    }
    let scaled: Vec<f64> = logits
        .iter()
        .map(|&logit| f64::from(logit) / temperature)
        .collect();
    if scaled.iter().any(|value| !value.is_finite()) {
        return Err(SystemOneError::Refused(format!(
            "an option logit divided by the temperature {temperature} is not finite"
        )));
    }
    let max = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|value| (value - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    Ok(exps.into_iter().map(|value| value / sum).collect())
}

pub(super) fn row_labels(ids: &[u32], row: usize, nopts: usize) -> Result<&[u32], SystemOneError> {
    ids.get(..nopts).ok_or_else(|| {
        SystemOneError::Refused(format!(
            "row {row} has {nopts} options, the label table holds {}",
            ids.len()
        ))
    })
}

/// Score every row of a prepared request and build the response.
///
/// `score_row(ids, label_ids)` must return one raw logit per label id, in the
/// order given, read at the last position of `ids` after a prefill from a
/// fresh state. The label ids are the first `nopts` entries of the table the
/// request was prepared against ([`PreparedSystemOne::label_ids`]).
///
/// `score_row` is called at most once per row of the prepared prompt, in row
/// order, and the first error or refusal ends the loop; on success it has been
/// called once for every row. A caller that scored the rows ahead of time may
/// therefore answer each call with the next row it holds.
///
/// # Errors
///
/// [`ScoreFailure::Refused`] when a row needs more labels than the table holds,
/// when the scorer returns the wrong number of logits, when
/// [`calibrated_probabilities`] refuses a row (including a logit that
/// overflows when divided by the temperature), or when [`assemble`] refuses;
/// [`ScoreFailure::Scorer`] with the row index when the scorer fails.
pub fn score_prepared<E>(
    prepared: &PreparedSystemOne,
    mut score_row: impl FnMut(&[u32], &[u32]) -> Result<Vec<f32>, E>,
) -> Result<SystemOneResponse, ScoreFailure<E>> {
    let prompts = prepared.prompt.rows.iter().enumerate();
    let logits = prompts.map(|(row, prompt)| {
        let labels = row_labels(&prepared.label_ids, row, prompt.nopts)?;
        let logits =
            score_row(&prompt.ids, labels).map_err(|error| ScoreFailure::Scorer { row, error })?;
        if logits.len() != labels.len() {
            return Err(SystemOneError::Refused(format!(
                "the scorer returned {} logits for row {row}, which has {} options",
                logits.len(),
                labels.len()
            ))
            .into());
        }
        Ok(logits)
    });
    response_from_logits(prepared, logits)
}

pub(super) fn response_from_logits<E>(
    prepared: &PreparedSystemOne,
    rows: impl ExactSizeIterator<Item = Result<Vec<f32>, ScoreFailure<E>>>,
) -> Result<SystemOneResponse, ScoreFailure<E>> {
    let temperature = prepared.config.temperature;
    let mut probs = Vec::with_capacity(rows.len());
    for logits in rows {
        probs.push(calibrated_probabilities(&logits?, temperature)?);
    }
    let assembled = assemble(
        &prepared.rendered,
        &prepared.index,
        &probs,
        prepared.input_tokens,
    )?;
    Ok(SystemOneResponse {
        model: SystemOneResponse::keyword_for(&prepared.config),
        answers: assembled.answers,
        input_tokens: assembled.unique_tokens,
        output_tokens: 0,
    })
}

#[cfg(test)]
mod tests;
