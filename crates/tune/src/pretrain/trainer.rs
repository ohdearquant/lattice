//! One pre-training update at a time over the packed sampler.
//!
//! An update takes the bound sampler's next windows in global ordinal order, up to the
//! group size and never past the end of the epoch. Window q scores the first
//! [`window_labels`](BoundSampler::window_labels) of its S - 1 next-id targets under
//! the run's label budget; its last row has no target and is never scored. The raw
//! gradients and summed losses are folded in ordinal order and divided once by the
//! update's scored targets, the mean gradient is clipped once, and AdamW takes the
//! learning rate of the upcoming update number. The sampler cursor moves only after
//! the optimizer has committed, so a refused update leaves the weights, the moments,
//! the update count and the cursor where they were, and a retry reads the same ids.
//!
//! An epoch that ends inside a group ends that update; the next update starts the
//! next epoch. The run's update count U follows from the budget, the epoch's window
//! count and the group under that rule, and the schedule is laid out over U. Before
//! each update the cursor is checked against the windows the completed updates
//! consumed, so a sampler at any other position is refused before anything changes.

use lattice_backward::seq::Tile;

use super::adamw::{AdamWConfig, FlatAdamW, OptimError, clip_grad_norm};
use super::grad::{GradAccumulator, GradError};
use super::model::{ModelError, PretrainModel};
use super::sampler::{BoundSampler, DataError};
use super::schedule::{ScheduleError, lr_at};

/// Why an update or a trainer was refused.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum TrainError {
    /// The model refused a window.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// The optimizer or the clip refused the update.
    #[error(transparent)]
    Optim(#[from] OptimError),
    /// The accumulator refused a contribution or the mean.
    #[error(transparent)]
    Grad(#[from] GradError),
    /// The sampler refused a read or a move.
    #[error(transparent)]
    Data(#[from] DataError),
    /// The schedule refused its settings.
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    /// A run setting is out of its range.
    #[error("bad training setting: {0}")]
    BadConfig(&'static str),
    /// The sampler is not the one the trainer was built for.
    #[error(
        "the sampler serves {found_len} ids in {found_windows} windows per epoch, the trainer was built for {expected_len} ids in {expected_windows}"
    )]
    Sampler {
        /// The window length the trainer was built for.
        expected_len: u64,
        /// The epoch's window count the trainer was built for.
        expected_windows: u64,
        /// The sampler's window length.
        found_len: u64,
        /// The sampler's window count.
        found_windows: u64,
    },
    /// The cursor is not where the completed updates left it.
    #[error("the cursor is at run window {found}, the completed updates consumed {expected}")]
    Cursor {
        /// Run windows the completed updates consumed.
        expected: u64,
        /// The cursor's run window `eM + q`.
        found: u64,
    },
    /// A count does not fit its integer type.
    #[error("{0} overflows")]
    Overflow(&'static str),
}

/// The settings of one run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainConfig {
    /// Windows per update, at least 1.
    pub group: u64,
    /// The run's label budget T, at least 1.
    pub budget: u64,
    /// Warmup updates W, at least 1 and below the run's update count.
    pub warmup: u64,
    /// The peak learning rate P.
    pub peak_lr: f32,
    /// The final learning rate F, at most P.
    pub final_lr: f32,
    /// The first-moment decay.
    pub beta1: f32,
    /// The second-moment decay.
    pub beta2: f32,
    /// The denominator floor.
    pub eps: f32,
    /// Decoupled weight decay on the matrices.
    pub weight_decay: f32,
    /// The limit C on the update's global gradient norm.
    pub clip: f32,
    /// The head's tile of rows and vocabulary.
    pub tile: Tile,
}

/// What one committed update did.
#[derive(Debug, Clone, PartialEq)]
pub struct StepReport {
    /// The update number t, counted from 1.
    pub update: u64,
    /// The epoch its windows came from.
    pub epoch: u64,
    /// The global ordinal of its first window.
    pub first: u64,
    /// The windows it took.
    pub windows: u64,
    /// The targets it scored.
    pub valid: u64,
    /// The mean loss over those targets, at the weights before the update.
    pub loss: f32,
    /// The mean gradient's norm before clipping.
    pub grad_norm: f64,
    /// The learning rate it used.
    pub lr: f32,
}

/// The number of updates U a run of `budget` labels takes over epochs of `windows`
/// windows of `seq_len` ids, `group` windows per update, when an epoch that ends
/// inside a group ends that update.
pub fn updates_for_run(
    budget: u64,
    windows: u64,
    group: u64,
    seq_len: u64,
) -> Result<u64, TrainError> {
    if budget == 0 || group == 0 {
        return Err(TrainError::BadConfig(
            "the budget and the group must be positive",
        ));
    }
    if seq_len < 2 {
        return Err(TrainError::BadConfig("a window needs at least 2 ids"));
    }
    if windows == 0 {
        return Err(DataError::EmptyEpoch.into());
    }
    let assigned = budget.div_ceil(seq_len - 1);
    let per_epoch = windows.div_ceil(group);
    (assigned / windows)
        .checked_mul(per_epoch)
        .and_then(|full| full.checked_add((assigned % windows).div_ceil(group)))
        .ok_or(TrainError::Overflow("the update count"))
}

/// The run windows `eM + q` that the first `updates` updates of a run consume, under
/// the rule of [`updates_for_run`] and capped at the budget's `ceil(T / (S - 1))`.
pub fn consumed_windows(
    updates: u64,
    windows: u64,
    group: u64,
    budget: u64,
    seq_len: u64,
) -> Result<u64, TrainError> {
    if group == 0 {
        return Err(TrainError::BadConfig("the group must be positive"));
    }
    if seq_len < 2 {
        return Err(TrainError::BadConfig("a window needs at least 2 ids"));
    }
    if windows == 0 {
        return Err(DataError::EmptyEpoch.into());
    }
    let per_epoch = windows.div_ceil(group);
    let epochs = updates / per_epoch;
    let within = (updates % per_epoch)
        .checked_mul(group)
        .ok_or(TrainError::Overflow("the consumed window count"))?
        .min(windows);
    let consumed = epochs
        .checked_mul(windows)
        .and_then(|full| full.checked_add(within))
        .ok_or(TrainError::Overflow("the consumed window count"))?;
    Ok(consumed.min(budget.div_ceil(seq_len - 1)))
}

/// The model, its optimizer state and the run settings.
#[derive(Debug, Clone)]
pub struct Trainer {
    model: PretrainModel,
    optimizer: FlatAdamW,
    config: TrainConfig,
    seq_len: u64,
    windows: u64,
    total: u64,
}

impl Trainer {
    /// A trainer starting from the masters `params` with zero moments, for the windows
    /// `sampler` serves.
    pub fn new<const S: usize>(
        model: PretrainModel,
        params: Vec<f32>,
        config: TrainConfig,
        sampler: &BoundSampler<'_, S>,
    ) -> Result<Self, TrainError> {
        let optimizer = FlatAdamW::new(model.layout().clone(), params)?;
        Self::with_optimizer(model, optimizer, config, sampler)
    }

    /// A trainer continuing from `optimizer`, whose layout must be the model's.
    pub fn with_optimizer<const S: usize>(
        model: PretrainModel,
        optimizer: FlatAdamW,
        config: TrainConfig,
        sampler: &BoundSampler<'_, S>,
    ) -> Result<Self, TrainError> {
        if optimizer.layout() != model.layout() {
            return Err(TrainError::BadConfig(
                "the optimizer's layout is not the model's",
            ));
        }
        if S > model.shape().context {
            return Err(TrainError::BadConfig(
                "the window is longer than the model's context",
            ));
        }
        if !config.clip.is_finite() || config.clip <= 0.0 {
            return Err(TrainError::BadConfig(
                "the clip norm is not finite and positive",
            ));
        }
        let seq_len = u64::try_from(S).map_err(|_| TrainError::Overflow("the window length"))?;
        let windows = sampler.windows();
        let total = updates_for_run(config.budget, windows, config.group, seq_len)?;
        lr_at(1, config.warmup, total, config.peak_lr, config.final_lr)?;
        if optimizer.completed_steps() > total {
            return Err(TrainError::BadConfig(
                "the optimizer has completed more updates than the run holds",
            ));
        }
        Ok(Self {
            model,
            optimizer,
            config,
            seq_len,
            windows,
            total,
        })
    }

    /// The model.
    pub fn model(&self) -> &PretrainModel {
        &self.model
    }

    /// The masters, moments and completed-update count.
    pub fn optimizer(&self) -> &FlatAdamW {
        &self.optimizer
    }

    /// The run settings.
    pub fn config(&self) -> &TrainConfig {
        &self.config
    }

    /// The run's update count U.
    pub fn total_updates(&self) -> u64 {
        self.total
    }

    /// The window length S.
    pub fn seq_len(&self) -> u64 {
        self.seq_len
    }

    /// The epoch's window count M.
    pub fn windows(&self) -> u64 {
        self.windows
    }

    /// The run windows `eM + q` that the first `updates` updates consume.
    pub fn consumed_after(&self, updates: u64) -> Result<u64, TrainError> {
        consumed_windows(
            updates,
            self.windows,
            self.config.group,
            self.config.budget,
            self.seq_len,
        )
    }

    /// Run the next update on `sampler`'s next windows and commit it, or return `None`
    /// once the run's U updates are done.
    pub fn step<const S: usize>(
        &mut self,
        sampler: &mut BoundSampler<'_, S>,
    ) -> Result<Option<StepReport>, TrainError> {
        let found_len = u64::try_from(S).map_err(|_| TrainError::Overflow("the window length"))?;
        if found_len != self.seq_len || sampler.windows() != self.windows {
            return Err(TrainError::Sampler {
                expected_len: self.seq_len,
                expected_windows: self.windows,
                found_len,
                found_windows: sampler.windows(),
            });
        }
        let done = self.optimizer.completed_steps();
        let expected = self.consumed_after(done)?;
        let found = sampler
            .epoch()
            .checked_mul(self.windows)
            .and_then(|full| full.checked_add(BoundSampler::position(sampler)))
            .ok_or(TrainError::Overflow("the cursor's run window"))?;
        if found != expected {
            return Err(TrainError::Cursor { expected, found });
        }
        if done >= self.total {
            return Ok(None);
        }
        let update = done + 1;
        let advanced = BoundSampler::position(sampler) == self.windows;
        if advanced {
            sampler.advance_epoch()?;
        }
        match self.commit_update(sampler, update) {
            Ok(report) => Ok(Some(report)),
            Err(error) => {
                if advanced {
                    sampler.retreat_epoch()?;
                }
                Err(error)
            }
        }
    }

    /// Read the group starting at the cursor, step the optimizer and move the cursor.
    /// On an error before the optimizer commits, nothing has changed.
    fn commit_update<const S: usize>(
        &mut self,
        sampler: &mut BoundSampler<'_, S>,
        update: u64,
    ) -> Result<StepReport, TrainError> {
        let first = BoundSampler::position(sampler);
        let end = first.saturating_add(self.config.group).min(self.windows);
        let mut accumulator = GradAccumulator::new(self.optimizer.params().len());
        let mut taken = 0u64;
        for ordinal in first..end {
            let quota = sampler.window_labels(ordinal, self.config.budget)?;
            if quota == 0 {
                break;
            }
            let ids = sampler.window(ordinal)?;
            let (targets, mask) = targets_and_mask(&ids, quota);
            let out = self.model.loss_and_grad(
                self.optimizer.params(),
                &ids,
                &targets,
                &mask,
                self.config.tile,
            )?;
            accumulator.add(ordinal, &out.grad, out.nll_sum, out.valid)?;
            taken += 1;
        }
        let mean = accumulator.finish()?;
        let mut grad = mean.grad;
        let grad_norm = clip_grad_norm(&mut grad, self.config.clip)?;
        let lr = lr_at(
            update,
            self.config.warmup,
            self.total,
            self.config.peak_lr,
            self.config.final_lr,
        )?;
        let next = first + taken;
        self.optimizer.step(
            &grad,
            &AdamWConfig {
                lr,
                beta1: self.config.beta1,
                beta2: self.config.beta2,
                eps: self.config.eps,
                weight_decay: self.config.weight_decay,
            },
        )?;
        sampler.seek(next)?;
        Ok(StepReport {
            update,
            epoch: sampler.epoch(),
            first,
            windows: taken,
            valid: mean.valid,
            loss: mean.loss,
            grad_norm,
            lr,
        })
    }
}

/// The next-id targets of a window and the mask scoring its first `quota` rows. The
/// last row has no target; it holds 0 and is never scored.
pub(super) fn targets_and_mask(ids: &[u32], quota: u64) -> (Vec<u32>, Vec<bool>) {
    let rows = ids.len();
    let mut targets = vec![0u32; rows];
    if rows > 1 {
        targets[..rows - 1].copy_from_slice(&ids[1..]);
    }
    let mask = (0..rows)
        .map(|row| row + 1 < rows && (row as u64) < quota)
        .collect();
    (targets, mask)
}

#[cfg(test)]
pub(super) mod tests;
