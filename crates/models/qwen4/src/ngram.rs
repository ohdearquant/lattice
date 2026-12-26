//! Row layout and hash multipliers of the n-gram table.
//!
//! Each token reads one row per head. A head's row is the hash of the latest two or three tokens
//! modulo the head's own prime size, plus the head's offset into the shared table.

use crate::config::{NgramConfig, Qwen4TextConfig};

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Row layout and hash multipliers of the n-gram table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramTable {
    /// Rows owned by each head: consecutive primes from the configured base upwards.
    pub head_rows: Vec<u64>,
    /// First row of each head in the shared table.
    pub head_offsets: Vec<u64>,
    /// Rows of the stored table, padded up to the configured multiple.
    pub table_rows: u64,
    /// Odd multipliers applied to the current token and the ones before it, newest first.
    pub multipliers: Vec<i64>,
}

impl Qwen4TextConfig {
    /// Row layout and hash multipliers of the n-gram table, if the model has one.
    pub fn ngram_table(&self) -> Option<NgramTable> {
        self.ngram
            .as_ref()
            .map(|ngram| NgramTable::new(ngram, self.vocab_size))
    }
}

impl NgramTable {
    /// `config` and `vocab_size` come from one validated configuration.
    pub(crate) fn new(config: &NgramConfig, vocab_size: usize) -> Self {
        let heads = config.num_heads();
        let mut head_rows = Vec::with_capacity(heads);
        let mut head_offsets = Vec::with_capacity(heads);
        let mut rows = 0u64;
        let mut candidate = config.rows_base as u64;
        while head_rows.len() < heads {
            if is_prime(candidate) {
                head_offsets.push(rows);
                head_rows.push(candidate);
                rows += candidate;
            }
            candidate += 1;
        }
        Self {
            head_rows,
            head_offsets,
            table_rows: rows.next_multiple_of(config.rows_multiple as u64),
            multipliers: multipliers(config, vocab_size),
        }
    }
}

/// The bound keeps `token * multiplier` inside a signed 64-bit integer for every token.
fn multipliers(config: &NgramConfig, vocab_size: usize) -> Vec<i64> {
    let largest = i64::MAX as u64 / vocab_size as u64;
    let half_bound = (largest / 2).max(1);
    (1..=config.max_ngram as u64)
        .map(|index| {
            let state = config.seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index));
            (2 * (splitmix64(state) % half_bound) + 1) as i64
        })
        .collect()
}

fn splitmix64(state: u64) -> u64 {
    let mut value = state.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn is_prime(value: u64) -> bool {
    if value < 4 {
        return value >= 2;
    }
    if value.is_multiple_of(2) {
        return false;
    }
    (3..)
        .step_by(2)
        .take_while(|divisor| divisor * divisor <= value)
        .all(|divisor| !value.is_multiple_of(divisor))
}
