//! Validation metrics in epoch-zero sampler order (ADR-116). The caller supplies
//! admitted validation shards and the byte vocabulary of their tokenizer. This
//! reader checks their alignment, without selecting a checkpoint or opening test data.

use std::collections::{BTreeMap, BTreeSet};

use lattice_backward::seq::Tile;
use sha2::{Digest, Sha256};

use super::encode::{EncodeError, check_byte_ends};
use super::ledger::{AdmissionPolicy, Ledger, LedgerError, Split, check_shard};
use super::model::{ModelError, PretrainModel};
use super::sampler::{BoundSampler, DataError};
use super::trainer::targets_and_mask;

/// One physical shard's metadata in manifest order.
pub struct ValidationShard<'a> {
    /// The name expected by the manifest.
    pub name: &'a str,
    /// Document intervals, family assignments and reviewed content hashes.
    pub ledger: &'a Ledger,
    /// Exclusive UTF-8 byte ends in shard order, restarting at each document.
    pub byte_ends: &'a [u64],
    /// Independently recorded lengths of the cleaned documents, in bytes.
    pub text_lengths: &'a [u64],
}

/// The metadata for a sampler bound to a single validation split.
pub struct Validation<'a> {
    /// One entry for each reader, in the same order.
    pub shards: &'a [ValidationShard<'a>],
    /// The bytes of each token, indexed by id.
    pub vocab: &'a [Vec<u8>],
    /// Requirements for admitting each ledger row.
    pub policy: &'a AdmissionPolicy,
}

/// Loss and coverage of scored ordinary tokens only.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct TextTotals {
    /// Sum of the natural-log losses of the tokens covering these bytes.
    pub nll_sum: f64,
    /// Canonical UTF-8 bytes covered by those targets.
    pub bytes: u64,
}

/// Token perplexity and text bits per byte for the same scored windows.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    /// Sum of negative log probabilities, including end-of-text targets.
    pub nll_sum: f64,
    /// Number of scored targets including end-of-text.
    pub valid: u64,
    /// Exponential of the mean per-target loss.
    pub perplexity: f64,
    /// The two totals used for bits per byte, excluding controls.
    pub text: TextTotals,
    /// Scored text loss in bits per covered byte.
    pub text_bpb: f64,
    /// Text totals per family, across documents and shards.
    pub families: BTreeMap<String, TextTotals>,
}

/// Why a validation pass could not produce a complete result.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EvalError {
    /// The sampler or a shard refused a read.
    #[error(transparent)]
    Data(#[from] DataError),
    /// The validation ledger did not match.
    #[error(transparent)]
    Ledger(#[from] LedgerError),
    /// A byte span did not match the encoded text.
    #[error(transparent)]
    Encode(#[from] EncodeError),
    /// The model refused a window.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// The requested split, budget or metadata cannot cover the evaluation.
    #[error("invalid validation input: {0}")]
    Invalid(&'static str),
    /// A metric would not be finite.
    #[error("non-finite validation metric")]
    NonFinite,
}

use EvalError::Invalid;

impl Validation<'_> {
    fn check<const S: usize>(
        &self,
        sampler: &BoundSampler<'_, S>,
        vocab: usize,
    ) -> Result<(), EvalError> {
        let readers = sampler.split();
        let spec = readers.first().ok_or(Invalid("empty split"))?.spec();
        if readers.len() != self.shards.len()
            || vocab != self.vocab.len()
            || spec.vocab_size as usize != vocab
        {
            return Err(Invalid("shard count or vocabulary mismatch"));
        }
        let mut editions = BTreeSet::new();
        let mut ids = Vec::new();
        for (reader, shard) in readers.iter().zip(self.shards) {
            if reader.spec() != spec
                || reader.tokens() != shard.byte_ends.len() as u64
                || shard.ledger.rows.len() != shard.text_lengths.len()
            {
                return Err(Invalid("tokenizer or sidecar mismatch"));
            }
            check_shard(
                shard.ledger,
                shard.name,
                reader,
                Split::Validation,
                self.policy,
            )?;
            reader.verify().map_err(DataError::from)?;
            for (row, &len) in shard.ledger.rows.iter().zip(shard.text_lengths) {
                if !editions.insert(&row.edition_id) {
                    return Err(Invalid("repeated validation edition"));
                }
                let ends = &shard.byte_ends[row.token_start as usize..row.token_end as usize];
                ids.resize(ends.len(), 0);
                reader
                    .copy_tokens(row.token_start, &mut ids)
                    .map_err(DataError::from)?;
                check_byte_ends(&ids, ends, len, self.vocab, spec)?;
                // Lengths alone cannot detect a different token spelling of the same size.
                let mut digest = Sha256::new();
                for &id in &ids[..ids.len() - 1] {
                    digest.update(&self.vocab[id as usize]);
                }
                if <[u8; 32]>::from(digest.finalize()) != row.cleaned_sha256 {
                    return Err(Invalid("token bytes differ from the reviewed text"));
                }
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Totals<'a> {
    nll_sum: f64,
    valid: u64,
    text: TextTotals,
    families: BTreeMap<&'a str, TextTotals>,
}

impl<'a> Totals<'a> {
    fn record(&mut self, family: &'a str, bytes: u64, loss: f32) -> Result<(), EvalError> {
        let nll = f64::from(loss);
        self.nll_sum += nll;
        self.valid += 1;
        // Validation requires every ordinary id to cover bytes and EOT to cover none.
        if bytes != 0 {
            self.text.bytes = self
                .text
                .bytes
                .checked_add(bytes)
                .ok_or(Invalid("text byte count overflow"))?;
            self.text.nll_sum += nll;
            let group = self.families.entry(family).or_default();
            group.bytes += bytes;
            group.nll_sum += nll;
        }
        Ok(())
    }

    fn finish(self, budget: u64) -> Result<Evaluation, EvalError> {
        if self.valid != budget || self.text.bytes == 0 {
            return Err(Invalid("incomplete target or text coverage"));
        }
        let perplexity = (self.nll_sum / self.valid as f64).exp();
        let text_bpb = self.text.nll_sum / (std::f64::consts::LN_2 * self.text.bytes as f64);
        if !perplexity.is_finite() || !text_bpb.is_finite() {
            return Err(EvalError::NonFinite);
        }
        Ok(Evaluation {
            nll_sum: self.nll_sum,
            valid: self.valid,
            perplexity,
            text: self.text,
            text_bpb,
            families: self
                .families
                .into_iter()
                .map(|(name, sums)| (name.to_owned(), sums))
                .collect(),
        })
    }
}

/// Score exactly `budget` validation labels from logical window zero. A budget
/// beyond epoch zero, missing spans or no scored text are errors. Neither the
/// sampler position nor the parameter plane is changed.
pub fn heldout_perplexity<const S: usize>(
    model: &PretrainModel,
    params: &[f32],
    sampler: &BoundSampler<'_, S>,
    data: &Validation<'_>,
    budget: u64,
    tile: Tile,
) -> Result<Evaluation, EvalError> {
    let mut totals = Totals::default();
    visit_rows(
        model,
        params,
        sampler,
        data,
        budget,
        tile,
        |_, _, family, bytes, loss| totals.record(family, bytes, loss),
    )?;
    totals.finish(budget)
}

fn visit_rows<'a, const S: usize>(
    model: &PretrainModel,
    params: &[f32],
    sampler: &BoundSampler<'_, S>,
    data: &'a Validation<'_>,
    budget: u64,
    tile: Tile,
    mut visit: impl FnMut(u64, u32, &'a str, u64, f32) -> Result<(), EvalError>,
) -> Result<(), EvalError> {
    let windows = sampler.budget_windows(budget)?;
    if sampler.epoch() != 0 || budget == 0 || windows > sampler.windows() {
        return Err(Invalid("expected a nonempty budget within epoch zero"));
    }
    data.check(sampler, model.shape().vocab)?;
    for q in 0..windows {
        let source = sampler
            .source_window(q)
            .ok_or(Invalid("missing source window"))?;
        let ids = sampler.window(q)?;
        let quota = sampler.window_labels(q, budget)?;
        let (targets, mask) = targets_and_mask(&ids, quota);
        let losses = model.row_nll(params, &ids, &targets, &mask, tile)?;
        if losses.len() as u64 != quota {
            return Err(Invalid("missing scored rows"));
        }
        for (expected, (row, loss)) in losses.into_iter().enumerate() {
            if row != expected {
                return Err(Invalid("scored rows do not match the mask"));
            }
            let (position, family, bytes) = target(sampler, data, source, row)?;
            visit(position, targets[row], family, bytes, loss)?;
        }
    }
    Ok(())
}

fn target<'a, const S: usize>(
    sampler: &BoundSampler<'_, S>,
    data: &'a Validation<'_>,
    source: u64,
    row: usize,
) -> Result<(u64, &'a str, u64), EvalError> {
    let position = source * S as u64 + row as u64 + 1;
    let (index, offset) = sampler.locate(position)?;
    let shard = &data.shards[index];
    let rows = &shard.ledger.rows;
    let document = rows.partition_point(|doc| doc.token_end <= offset);
    let doc = rows.get(document).ok_or(Invalid("target outside ledger"))?;
    let i = offset as usize;
    let start = if offset == doc.token_start {
        0
    } else {
        shard.byte_ends[i - 1]
    };
    let bytes = shard.byte_ends[i] - start;
    Ok((position, &doc.family, bytes))
}

#[cfg(test)]
mod tests;
