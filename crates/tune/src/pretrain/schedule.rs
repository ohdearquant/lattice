//! A learning rate indexed by update number: linear warmup, then cosine decay.
//!
//! The rate of update t, counted from 1, is `P t / W` through the warmup W and
//! `F + (P - F)(1 + cos(pi (t - W) / (U - W))) / 2` after it, reaching exactly P at W
//! and F at the final update U. It depends on t alone, so a run resumed after k
//! completed updates continues with the rate of update k + 1, and an aborted attempt
//! consumes no entry. The arithmetic is f64 with one cast to f32.

use std::f64::consts::PI;

/// Why a schedule input was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ScheduleError {
    /// The warmup is zero or not below the total.
    #[error("the warmup {warmup} must be at least 1 and below the total {total}")]
    BadWarmup {
        /// W.
        warmup: u64,
        /// U.
        total: u64,
    },
    /// The update number is outside `1..=U`.
    #[error("update {update} is outside 1..={total}")]
    OutOfRange {
        /// t.
        update: u64,
        /// U.
        total: u64,
    },
    /// The peak and floor are not finite with peak at least floor at least zero.
    #[error("the peak and floor rates must be finite with peak >= floor >= 0")]
    BadRates,
    /// A budget input is zero or a count overflows.
    #[error("bad budget: {0}")]
    BadBudget(&'static str),
}

/// The learning rate of update `update` for warmup `warmup`, total `total`, peak
/// `peak` and floor `floor`.
pub fn lr_at(
    update: u64,
    warmup: u64,
    total: u64,
    peak: f32,
    floor: f32,
) -> Result<f32, ScheduleError> {
    if warmup == 0 || warmup >= total {
        return Err(ScheduleError::BadWarmup { warmup, total });
    }
    if update == 0 || update > total {
        return Err(ScheduleError::OutOfRange { update, total });
    }
    if !peak.is_finite() || !floor.is_finite() || floor < 0.0 || peak < floor {
        return Err(ScheduleError::BadRates);
    }
    if update == warmup {
        return Ok(peak);
    }
    if update == total {
        return Ok(floor);
    }
    let (peak, floor) = (f64::from(peak), f64::from(floor));
    let rate = if update < warmup {
        peak * update as f64 / warmup as f64
    } else {
        let progress = (update - warmup) as f64 / (total - warmup) as f64;
        floor + (peak - floor) * (1.0 + (PI * progress).cos()) / 2.0
    };
    Ok(rate as f32)
}

/// The number of updates U that spends a budget of `labels` next-id labels with
/// `group` windows of `seq_len` ids per update: `ceil(labels / (group (seq_len - 1)))`.
pub fn updates_for_budget(labels: u64, group: u64, seq_len: u64) -> Result<u64, ScheduleError> {
    if labels == 0 || group == 0 || seq_len < 2 {
        return Err(ScheduleError::BadBudget(
            "the budget and group must be positive and the window at least 2",
        ));
    }
    let per_update = group
        .checked_mul(seq_len - 1)
        .ok_or(ScheduleError::BadBudget("labels per update overflow"))?;
    Ok(labels.div_ceil(per_update))
}

/// The proposed warmup for `total` updates, two percent rounded up: `ceil(U / 50)`.
pub fn default_warmup(total: u64) -> u64 {
    total.div_ceil(50)
}

#[cfg(test)]
mod tests;
