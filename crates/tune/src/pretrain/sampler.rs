//! Packed training windows in a seeded order that a cursor can resume.
//!
//! The bound split is an ordered list of shards, each already checked against the
//! caller's manifest. Their ids, end-of-text separators included, are read as one
//! stream X of length L. Window i is `X[iS..(i+1)S]` for i below `M = floor(L/S)`,
//! so a window may cross a document or a shard boundary, and the last `L mod S` ids
//! are never served. Epoch e serves the M windows in the order of a Fisher-Yates
//! permutation whose draws are SHA-256 of `LT-PERM-1`, the seed, e, the swap index
//! and an attempt counter, with rejection so every partner is equally likely. The
//! order depends only on the seed, the epoch and M: a cursor holding the next global
//! ordinal rebuilds the remaining order, and the worker count never changes it.
//!
//! A window of S ids carries S - 1 next-id labels. Under a label budget T the labels
//! committed before global ordinal q of epoch e are `c(q) = min(T, (eM + q)(S - 1))`.

use sha2::{Digest, Sha256};

use super::shard::{ShardError, ShardReader};

/// The version of the order rule, recorded in every cursor.
pub const ORDER_VERSION: u32 = 1;

const ORDER_DOMAIN: &[u8] = b"LT-PERM-1";

/// Why windows could not be produced or a cursor was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum DataError {
    /// A shard read failed.
    #[error(transparent)]
    Shard(#[from] ShardError),
    /// The sequence length is not the window length the sampler was built for.
    #[error("sequence length {found}, the sampler's window length is {expected}")]
    SeqLenMismatch {
        /// The window length S.
        expected: usize,
        /// The sequence length given.
        found: usize,
    },
    /// The window length is below what the operation needs.
    #[error("the window length must be at least {minimum}")]
    SeqLenTooShort {
        /// The smallest window length the operation accepts.
        minimum: usize,
    },
    /// A count or position does not fit its integer type.
    #[error("{0} overflows")]
    Overflow(&'static str),
    /// The split holds no complete window, so it cannot train.
    #[error("the split holds no complete window")]
    EmptyEpoch,
    /// An ordinal is past the end of the epoch.
    #[error("ordinal {ordinal} is past the epoch's {windows} windows")]
    PastEpoch {
        /// The ordinal asked for.
        ordinal: u64,
        /// The epoch's window count M.
        windows: u64,
    },
    /// The next epoch was asked for before the current one was served.
    #[error("{served} of {windows} windows served; the epoch is not finished")]
    EpochUnfinished {
        /// Windows served so far.
        served: u64,
        /// The epoch's window count M.
        windows: u64,
    },
    /// A cursor does not belong to this sampler and split.
    #[error("the cursor's {0} does not match")]
    CursorMismatch(&'static str),
    /// The position is past the windows the label budget assigns, so no cursor is
    /// written for it.
    #[error("run window {run_window} is past the {budget_windows} windows the budget assigns")]
    PastBudget {
        /// The run-wide window number `eM + q` of the position.
        run_window: u128,
        /// The windows the budget assigns, `ceil(T / (S - 1))`.
        budget_windows: u64,
    },
}

/// The permutation of `windows` window indices served in `epoch`.
pub fn permutation(seed: u64, epoch: u64, windows: u64) -> Result<Vec<u64>, DataError> {
    shuffle(windows, |swap, attempt| draw(seed, epoch, swap, attempt))
}

/// The worker rank that owns global ordinal `ordinal` among `workers`, or `None` when
/// there are no workers.
pub fn owner(ordinal: u64, workers: u64) -> Option<u64> {
    ordinal.checked_rem(workers)
}

fn draw(seed: u64, epoch: u64, swap: u64, attempt: u64) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(ORDER_DOMAIN);
    for value in [seed, epoch, swap, attempt] {
        hasher.update(value.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut first = [0u8; 8];
    first.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(first)
}

/// The largest multiple of `bound` not above 2^64; a draw at or above it is rejected.
fn rejection_limit(bound: u64) -> Result<u128, DataError> {
    let bound = u128::from(bound);
    ((1u128 << 64) / bound)
        .checked_mul(bound)
        .ok_or(DataError::Overflow("the rejection bound"))
}

fn shuffle(windows: u64, mut draw: impl FnMut(u64, u64) -> u64) -> Result<Vec<u64>, DataError> {
    let len = usize::try_from(windows).map_err(|_| DataError::Overflow("the window count"))?;
    let mut order = Vec::new();
    order
        .try_reserve_exact(len)
        .map_err(|_| DataError::Overflow("the permutation size"))?;
    order.extend(0..windows);
    for swap in (1..len).rev() {
        let index = swap as u64;
        let bound = index + 1;
        let limit = rejection_limit(bound)?;
        let mut attempt = 0u64;
        let value = loop {
            let value = draw(index, attempt);
            if u128::from(value) < limit {
                break value;
            }
            attempt = attempt
                .checked_add(1)
                .ok_or(DataError::Overflow("the draw attempt"))?;
        };
        let partner =
            usize::try_from(value % bound).map_err(|_| DataError::Overflow("the swap partner"))?;
        order.swap(swap, partner);
    }
    Ok(order)
}

fn window_len<const S: usize>() -> Result<u64, DataError> {
    u64::try_from(S).map_err(|_| DataError::Overflow("the window length"))
}

/// Packs a split into windows of `S` ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedSampler<const S: usize> {
    seed: u64,
}

impl<const S: usize> PackedSampler<S> {
    /// A sampler for windows of `S` ids. `seq_len` must equal `S`, and `S` must be
    /// positive.
    pub fn new(seed: u64, seq_len: usize) -> Result<Self, DataError> {
        if S == 0 {
            return Err(DataError::SeqLenTooShort { minimum: 1 });
        }
        if seq_len != S {
            return Err(DataError::SeqLenMismatch {
                expected: S,
                found: seq_len,
            });
        }
        Ok(Self { seed })
    }

    /// The seed of the order.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Bind the split, in manifest order, and an epoch. Every shard must have been
    /// opened against the same manifest.
    pub fn bind<'a>(
        &self,
        split: &'a [ShardReader],
        epoch: u64,
    ) -> Result<BoundSampler<'a, S>, DataError> {
        let mut starts = Vec::with_capacity(split.len() + 1);
        let mut total = 0u64;
        starts.push(total);
        for shard in split {
            total = total
                .checked_add(shard.tokens())
                .ok_or(DataError::Overflow("the stream length"))?;
            starts.push(total);
        }
        let windows = total / window_len::<S>()?;
        let order = permutation(self.seed, epoch, windows)?;
        Ok(BoundSampler {
            split,
            starts,
            seed: self.seed,
            epoch,
            windows,
            order,
            cursor: 0,
        })
    }

    /// Bind the split again at a cursor written by [`BoundSampler::cursor`], after
    /// checking that the cursor belongs to this seed, window length and split, and
    /// that it was written under the run's label budget `budget`.
    pub fn resume<'a>(
        &self,
        split: &'a [ShardReader],
        cursor: &SamplerCursor,
        budget: u64,
    ) -> Result<BoundSampler<'a, S>, DataError> {
        if cursor.version != ORDER_VERSION {
            return Err(DataError::CursorMismatch("order version"));
        }
        if cursor.budget != budget {
            return Err(DataError::CursorMismatch("budget"));
        }
        if cursor.seed != self.seed {
            return Err(DataError::CursorMismatch("seed"));
        }
        if cursor.seq_len != window_len::<S>()? {
            return Err(DataError::CursorMismatch("window length"));
        }
        if !cursor
            .shards
            .iter()
            .copied()
            .eq(split.iter().map(ShardReader::shard_sha256))
        {
            return Err(DataError::CursorMismatch("shard digests"));
        }
        let mut bound = self.bind(split, cursor.epoch)?;
        if cursor.next > bound.windows {
            return Err(DataError::PastEpoch {
                ordinal: cursor.next,
                windows: bound.windows,
            });
        }
        let budget_windows = bound.budget_windows(budget)?;
        if bound.global(cursor.next)? > u128::from(budget_windows) {
            return Err(DataError::CursorMismatch("next ordinal"));
        }
        if cursor.committed_labels != bound.committed_labels(cursor.next, budget)? {
            return Err(DataError::CursorMismatch("committed label count"));
        }
        bound.cursor = cursor.next;
        Ok(bound)
    }
}

/// The restart point of a sampler: everything needed to rebuild the remaining order
/// and to check that a checkpoint belongs to the same run. The ordered shard digests
/// cover each shard's header, so they also pin the tokenizer and ledger digests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamplerCursor {
    /// [`ORDER_VERSION`] at the time of writing.
    pub version: u32,
    /// The trailer digests of the split's shards, in order.
    pub shards: Vec<[u8; 32]>,
    /// The order seed.
    pub seed: u64,
    /// The window length S.
    pub seq_len: u64,
    /// The zero-based epoch.
    pub epoch: u64,
    /// The next global ordinal to serve, at most M.
    pub next: u64,
    /// Labels committed before `next`.
    pub committed_labels: u64,
    /// The run's label budget T.
    pub budget: u64,
}

/// A sampler bound to a split and an epoch, serving windows in global ordinal order.
#[derive(Debug)]
pub struct BoundSampler<'a, const S: usize> {
    split: &'a [ShardReader],
    starts: Vec<u64>,
    seed: u64,
    epoch: u64,
    windows: u64,
    order: Vec<u64>,
    cursor: u64,
}

impl<const S: usize> BoundSampler<'_, S> {
    /// The zero-based epoch.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The window count M of every epoch.
    pub fn windows(&self) -> u64 {
        self.windows
    }

    /// The stream length L, separators included.
    pub fn stream_len(&self) -> u64 {
        self.starts.last().copied().unwrap_or(0)
    }

    /// The next global ordinal the iterator serves.
    pub fn position(&self) -> u64 {
        self.cursor
    }

    /// The source window index served at global ordinal `ordinal`, if it is below M.
    pub fn source_window(&self, ordinal: u64) -> Option<u64> {
        usize::try_from(ordinal)
            .ok()
            .and_then(|ordinal| self.order.get(ordinal))
            .copied()
    }

    /// The ids served at global ordinal `ordinal`.
    pub fn window(&self, ordinal: u64) -> Result<[u32; S], DataError> {
        let source = self.source_window(ordinal).ok_or(DataError::PastEpoch {
            ordinal,
            windows: self.windows,
        })?;
        self.read(source)
    }

    /// Move the iterator to global ordinal `ordinal`, at most M.
    pub fn seek(&mut self, ordinal: u64) -> Result<(), DataError> {
        if ordinal > self.windows {
            return Err(DataError::PastEpoch {
                ordinal,
                windows: self.windows,
            });
        }
        self.cursor = ordinal;
        Ok(())
    }

    /// Start the next epoch at ordinal zero. Refused until every window of the current
    /// epoch has been served; whether another pass runs is the caller's policy.
    pub fn advance_epoch(&mut self) -> Result<(), DataError> {
        if self.cursor < self.windows {
            return Err(DataError::EpochUnfinished {
                served: self.cursor,
                windows: self.windows,
            });
        }
        let epoch = self
            .epoch
            .checked_add(1)
            .ok_or(DataError::Overflow("the epoch"))?;
        self.order = permutation(self.seed, epoch, self.windows)?;
        self.epoch = epoch;
        self.cursor = 0;
        Ok(())
    }

    /// Undo [`Self::advance_epoch`] before any window of the new epoch is committed,
    /// returning to the end of the previous epoch.
    pub(super) fn retreat_epoch(&mut self) -> Result<(), DataError> {
        let epoch = self
            .epoch
            .checked_sub(1)
            .ok_or(DataError::Overflow("the epoch"))?;
        self.order = permutation(self.seed, epoch, self.windows)?;
        self.epoch = epoch;
        self.cursor = self.windows;
        Ok(())
    }

    /// The number of windows a budget of `budget` labels assigns over the whole run,
    /// `ceil(T / (S - 1))`.
    pub fn budget_windows(&self, budget: u64) -> Result<u64, DataError> {
        Ok(budget.div_ceil(self.labels_per_window()?))
    }

    /// Labels committed before global ordinal `ordinal` of this epoch under a budget
    /// of `budget` labels: `min(T, (eM + q)(S - 1))`.
    pub fn committed_labels(&self, ordinal: u64, budget: u64) -> Result<u64, DataError> {
        let per_window = self.labels_per_window()?;
        if ordinal > self.windows {
            return Err(DataError::PastEpoch {
                ordinal,
                windows: self.windows,
            });
        }
        let labels = self
            .global(ordinal)?
            .checked_mul(u128::from(per_window))
            .ok_or(DataError::Overflow("the label count"))?;
        let committed = labels.min(u128::from(budget));
        u64::try_from(committed).map_err(|_| DataError::Overflow("the label count"))
    }

    /// The labels scored at global ordinal `ordinal`: the first ones of its S - 1, up
    /// to the budget, and none once the budget is spent.
    pub fn window_labels(&self, ordinal: u64, budget: u64) -> Result<u64, DataError> {
        if ordinal >= self.windows {
            return Err(DataError::PastEpoch {
                ordinal,
                windows: self.windows,
            });
        }
        let before = self.committed_labels(ordinal, budget)?;
        let after = self.committed_labels(ordinal + 1, budget)?;
        Ok(after - before)
    }

    /// The split this sampler reads, in order.
    pub fn split(&self) -> &[ShardReader] {
        self.split
    }

    /// The cursor at the current position under a budget of `budget` labels. A
    /// position past the windows the budget assigns is refused, the same bound
    /// [`PackedSampler::resume`] checks, so every cursor written here resumes.
    pub fn cursor(&self, budget: u64) -> Result<SamplerCursor, DataError> {
        let budget_windows = self.budget_windows(budget)?;
        let run_window = self.global(self.cursor)?;
        if run_window > u128::from(budget_windows) {
            return Err(DataError::PastBudget {
                run_window,
                budget_windows,
            });
        }
        Ok(SamplerCursor {
            version: ORDER_VERSION,
            shards: self.split.iter().map(ShardReader::shard_sha256).collect(),
            seed: self.seed,
            seq_len: window_len::<S>()?,
            epoch: self.epoch,
            next: self.cursor,
            committed_labels: self.committed_labels(self.cursor, budget)?,
            budget,
        })
    }

    fn labels_per_window(&self) -> Result<u64, DataError> {
        if S < 2 {
            return Err(DataError::SeqLenTooShort { minimum: 2 });
        }
        if self.windows == 0 {
            return Err(DataError::EmptyEpoch);
        }
        Ok(window_len::<S>()? - 1)
    }

    /// The run-wide window number `eM + q`.
    fn global(&self, ordinal: u64) -> Result<u128, DataError> {
        (u128::from(self.epoch) * u128::from(self.windows))
            .checked_add(u128::from(ordinal))
            .ok_or(DataError::Overflow("the global window number"))
    }

    /// Shard index and within-shard offset of an id in the unpermuted stream.
    pub(super) fn locate(&self, position: u64) -> Result<(usize, u64), DataError> {
        let index = self
            .starts
            .partition_point(|&start| start <= position)
            .saturating_sub(1);
        if index >= self.split.len() {
            return Err(DataError::Overflow("the window position"));
        }
        Ok((index, position - self.starts[index]))
    }

    /// The ids of source window `source`, read across shard boundaries.
    fn read(&self, source: u64) -> Result<[u32; S], DataError> {
        let mut out = [0u32; S];
        let mut position = source
            .checked_mul(window_len::<S>()?)
            .ok_or(DataError::Overflow("the window position"))?;
        let mut filled = 0usize;
        while filled < S {
            let (index, offset) = self.locate(position)?;
            let shard = &self.split[index];
            let take = usize::try_from(shard.tokens() - offset)
                .map_or(S - filled, |available| available.min(S - filled));
            shard.copy_tokens(offset, &mut out[filled..filled + take])?;
            filled += take;
            position += take as u64;
        }
        Ok(out)
    }
}

impl<const S: usize> Iterator for BoundSampler<'_, S> {
    type Item = Result<[u32; S], DataError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.windows {
            return None;
        }
        let ordinal = self.cursor;
        self.cursor += 1;
        Some(self.window(ordinal))
    }
}

#[cfg(test)]
mod tests;
