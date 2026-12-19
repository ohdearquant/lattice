//! Public API for the embedding-model migration state machine.
//!
//! It exposes plans, serializable lifecycle state, progress accounting, permanent skips,
//! and transition errors without choosing application routing policy.
//!
//! See [docs/migration.md](../../docs/migration.md) for the complete transition model.

mod controller;
mod types;

#[cfg(test)]
mod tests;

pub use controller::MigrationController;
pub use types::{MigrationError, MigrationPlan, MigrationProgress, MigrationState, SkipReason};

/// Reject overflow while retaining representable counts above the plan total.
pub(crate) fn checked_progress(current: usize, increment: usize) -> Result<usize, MigrationError> {
    current
        .checked_add(increment)
        .ok_or(MigrationError::ProgressOverflow { current, increment })
}
