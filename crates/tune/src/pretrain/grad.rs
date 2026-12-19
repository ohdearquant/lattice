//! One token mean per update.
//!
//! Each microbatch hands in its raw gradient, summed over its scored targets, its
//! summed loss and its count of scored targets, under the global ordinal of its first
//! window. [`GradAccumulator::finish`] folds the partials in ordinal order, whatever
//! order they arrived in, and divides each total once by the update's count of scored
//! targets. Averaging per-microbatch means instead would weight short microbatches
//! more than their targets.

use std::collections::BTreeMap;

/// Why a gradient could not be accumulated.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum GradError {
    /// A gradient has the wrong length.
    #[error("a gradient of {found} values, expected {expected}")]
    Length {
        /// The parameter count.
        expected: usize,
        /// The length given.
        found: usize,
    },
    /// Two partials share an ordinal.
    #[error("ordinal {0} was added twice")]
    DuplicateOrdinal(u64),
    /// A gradient, loss or total is not finite.
    #[error("{0} is not finite")]
    NonFinite(&'static str),
    /// The update scored no target.
    #[error("the update scored no target")]
    NoTargets,
    /// A count overflows.
    #[error("the target count overflows")]
    Overflow,
}

#[derive(Debug, Clone)]
struct Partial {
    grad: Vec<f32>,
    loss: f32,
    valid: u64,
}

/// The summed partials of one update.
#[derive(Debug, Clone)]
pub struct GradAccumulator {
    len: usize,
    partials: BTreeMap<u64, Partial>,
}

/// The mean gradient and loss of one update.
#[derive(Debug, Clone, PartialEq)]
pub struct MeanGrad {
    /// The gradient divided by the update's scored targets.
    pub grad: Vec<f32>,
    /// The loss divided by the update's scored targets.
    pub loss: f32,
    /// The update's scored targets.
    pub valid: u64,
}

impl GradAccumulator {
    /// An empty accumulator for `len` parameters.
    pub fn new(len: usize) -> Self {
        Self {
            len,
            partials: BTreeMap::new(),
        }
    }

    /// Add the raw gradient `raw_grad` and summed loss `loss_sum` of `valid` scored
    /// targets, under ordinal `ordinal`. A contribution with no scored target is
    /// skipped; a zero gradient with scored targets counts. A refused contribution
    /// leaves the accumulator unchanged.
    pub fn add(
        &mut self,
        ordinal: u64,
        raw_grad: &[f32],
        loss_sum: f32,
        valid: u64,
    ) -> Result<(), GradError> {
        if raw_grad.len() != self.len {
            return Err(GradError::Length {
                expected: self.len,
                found: raw_grad.len(),
            });
        }
        if valid == 0 {
            return Ok(());
        }
        if self.partials.contains_key(&ordinal) {
            return Err(GradError::DuplicateOrdinal(ordinal));
        }
        if !loss_sum.is_finite() {
            return Err(GradError::NonFinite("a loss"));
        }
        if !raw_grad.iter().all(|value| value.is_finite()) {
            return Err(GradError::NonFinite("a gradient"));
        }
        self.valid()?
            .checked_add(valid)
            .ok_or(GradError::Overflow)?;
        self.partials.insert(
            ordinal,
            Partial {
                grad: raw_grad.to_vec(),
                loss: loss_sum,
                valid,
            },
        );
        Ok(())
    }

    /// The scored targets added so far.
    pub fn valid(&self) -> Result<u64, GradError> {
        self.partials
            .values()
            .try_fold(0u64, |total, partial| total.checked_add(partial.valid))
            .ok_or(GradError::Overflow)
    }

    /// Fold the partials in ordinal order and divide by the scored targets.
    pub fn finish(self) -> Result<MeanGrad, GradError> {
        let valid = self.valid()?;
        if valid == 0 {
            return Err(GradError::NoTargets);
        }
        let mut grad = vec![0.0f32; self.len];
        let mut loss = 0.0f32;
        for partial in self.partials.values() {
            for (total, value) in grad.iter_mut().zip(&partial.grad) {
                *total += value;
            }
            loss += partial.loss;
        }
        let count = valid as f32;
        for total in &mut grad {
            *total /= count;
        }
        loss /= count;
        if !loss.is_finite() {
            return Err(GradError::NonFinite("the summed loss"));
        }
        if !grad.iter().all(|value| value.is_finite()) {
            return Err(GradError::NonFinite("the summed gradient"));
        }
        Ok(MeanGrad { grad, loss, valid })
    }
}

#[cfg(test)]
mod tests;
