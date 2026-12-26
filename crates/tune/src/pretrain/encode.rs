//! Checks on one encoded document, its evaluation byte ends, and the order and
//! packing of documents into shards.
//!
//! [`byte_ends`] takes a document's cleaned text and the ordinary ids the tokenizer
//! returned for it, refuses a control or unknown id, an id with no bytes, and any
//! difference between the concatenated token bytes and the text, and returns one
//! exclusive byte end per id plus a repeat of the last end for the end-of-text id.
//! Ends count bytes of the document's cleaned UTF-8 from zero, so a token may end
//! inside a scalar. [`write_sidecar`] and [`read_sidecar`] store a shard's ends as
//! u64 little-endian, one per shard token.
//!
//! [`Packer`] assigns documents to shards in ordinal order: a document whose ids and
//! end-of-text id would take a nonempty shard past the cap starts the next shard, and
//! a document larger than the cap gets a shard of its own. [`Reorder`] releases
//! documents finished out of order by parallel workers in ordinal order, holding at
//! most a fixed number of them.

use std::collections::BTreeMap;

use super::shard::ShardSpec;

/// Why a document, its byte ends, or its place was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum EncodeError {
    /// The tokenizer returned no ids.
    #[error("the document encodes to no ids")]
    Empty,
    /// A control id or an id outside the vocabulary.
    #[error("id {id} at position {position} is not an ordinary id")]
    NotOrdinary {
        /// Index of the id in the document.
        position: usize,
        /// The id.
        id: u32,
    },
    /// An ordinary id with no bytes in the cached vocabulary.
    #[error("id {id} has no bytes")]
    NoBytes {
        /// The id.
        id: u32,
    },
    /// The token bytes differ from the text starting at this token.
    #[error("the token bytes differ from the text at byte {at}")]
    Mismatch {
        /// Byte offset of the first differing token.
        at: u64,
    },
    /// The token bytes end before the text does.
    #[error("the token bytes end at byte {got} of {expected}")]
    Short {
        /// Bytes the tokens cover.
        got: u64,
        /// Bytes in the text.
        expected: u64,
    },
    /// Stored byte ends that do not follow from the ids.
    #[error("the byte ends are inconsistent: {0}")]
    BadEnds(&'static str),
    /// A sidecar whose length is not eight bytes per token.
    #[error("the sidecar holds {found} bytes, expected {expected}")]
    SidecarLength {
        /// Eight times the shard token count.
        expected: u64,
        /// The sidecar length.
        found: u64,
    },
    /// A shard token cap of zero.
    #[error("the shard token cap is zero")]
    ZeroCap,
    /// A count that does not fit its integer.
    #[error("a count overflowed")]
    Overflow,
    /// An ordinal already released or already waiting.
    #[error("document ordinal {0} was already handed in")]
    DuplicateOrdinal(u64),
    /// More finished documents waiting than the queue holds.
    #[error("the reorder queue is full at {0} documents")]
    QueueFull(usize),
}

fn ordinary(spec: &ShardSpec, id: u32) -> bool {
    id < spec.vocab_size && !spec.controls.contains(&id)
}

fn token_bytes(vocab: &[Vec<u8>], id: u32) -> Result<&[u8], EncodeError> {
    vocab
        .get(id as usize)
        .map(Vec::as_slice)
        .filter(|bytes| !bytes.is_empty())
        .ok_or(EncodeError::NoBytes { id })
}

fn widen(n: usize) -> Result<u64, EncodeError> {
    u64::try_from(n).map_err(|_| EncodeError::Overflow)
}

/// Check that `ids` encode `text` exactly and return its byte ends: one exclusive end
/// per id, then the last end again for the end-of-text id. `vocab` holds the bytes of
/// every id, indexed by id, as the tokenizer's vocabulary returns them.
pub fn byte_ends(
    text: &str,
    ids: &[u32],
    vocab: &[Vec<u8>],
    spec: &ShardSpec,
) -> Result<Vec<u64>, EncodeError> {
    if ids.is_empty() {
        return Err(EncodeError::Empty);
    }
    let text = text.as_bytes();
    let mut ends = Vec::with_capacity(ids.len() + 1);
    let mut at = 0usize;
    for (position, &id) in ids.iter().enumerate() {
        if !ordinary(spec, id) {
            return Err(EncodeError::NotOrdinary { position, id });
        }
        let bytes = token_bytes(vocab, id)?;
        let end = at.checked_add(bytes.len()).ok_or(EncodeError::Overflow)?;
        if text.get(at..end) != Some(bytes) {
            return Err(EncodeError::Mismatch { at: widen(at)? });
        }
        at = end;
        ends.push(widen(at)?);
    }
    if at != text.len() {
        return Err(EncodeError::Short {
            got: widen(at)?,
            expected: widen(text.len())?,
        });
    }
    ends.push(widen(at)?);
    Ok(ends)
}

/// Check stored byte ends against a document's shard ids, which end with the
/// end-of-text id, and the length of its cleaned text in bytes.
pub fn check_byte_ends(
    ids: &[u32],
    ends: &[u64],
    text_len: u64,
    vocab: &[Vec<u8>],
    spec: &ShardSpec,
) -> Result<(), EncodeError> {
    let Some((&last, ordinary_ids)) = ids.split_last() else {
        return Err(EncodeError::Empty);
    };
    if last != spec.eos_id {
        return Err(EncodeError::BadEnds(
            "the document does not end with the end-of-text id",
        ));
    }
    if ordinary_ids.is_empty() {
        return Err(EncodeError::Empty);
    }
    if ends.len() != ids.len() {
        return Err(EncodeError::BadEnds("there is not one end per id"));
    }
    let mut at = 0u64;
    for (position, (&id, &end)) in ordinary_ids.iter().zip(ends).enumerate() {
        if !ordinary(spec, id) {
            return Err(EncodeError::NotOrdinary { position, id });
        }
        let len = widen(token_bytes(vocab, id)?.len())?;
        at = at.checked_add(len).ok_or(EncodeError::Overflow)?;
        if end != at {
            return Err(EncodeError::BadEnds(
                "an end is not the sum of the token lengths",
            ));
        }
    }
    if ends[ids.len() - 1] != at {
        return Err(EncodeError::BadEnds(
            "the end-of-text end does not repeat the last end",
        ));
    }
    if at != text_len {
        return Err(EncodeError::BadEnds("the last end is not the text length"));
    }
    Ok(())
}

/// The sidecar bytes for a shard: every document's ends in shard order, u64 LE.
pub fn write_sidecar<'a>(documents: impl IntoIterator<Item = &'a [u64]>) -> Vec<u8> {
    let mut out = Vec::new();
    for ends in documents {
        for end in ends {
            out.extend_from_slice(&end.to_le_bytes());
        }
    }
    out
}

/// Read a sidecar written for a shard of `tokens` tokens.
pub fn read_sidecar(bytes: &[u8], tokens: u64) -> Result<Vec<u64>, EncodeError> {
    let expected = tokens.checked_mul(8).ok_or(EncodeError::Overflow)?;
    let found = widen(bytes.len())?;
    if found != expected {
        return Err(EncodeError::SidecarLength { expected, found });
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| {
            let mut word = [0u8; 8];
            word.copy_from_slice(chunk);
            u64::from_le_bytes(word)
        })
        .collect())
}

/// Assigns documents, in ordinal order, to shards under a token cap.
#[derive(Debug, Clone)]
pub struct Packer {
    cap: u64,
    shard: u64,
    used: u64,
}

impl Packer {
    /// A packer for shards of at most `cap` tokens, end-of-text ids included,
    /// except a shard holding one document larger than the cap.
    pub fn new(cap: u64) -> Result<Self, EncodeError> {
        if cap == 0 {
            return Err(EncodeError::ZeroCap);
        }
        Ok(Self {
            cap,
            shard: 0,
            used: 0,
        })
    }

    /// Place the next document, given its number of ordinary ids, and return the
    /// index of its shard. A document with no ordinary ids is refused, as
    /// [`byte_ends`] refuses it, and leaves the packer unchanged.
    pub fn place(&mut self, ordinary_ids: u64) -> Result<u64, EncodeError> {
        if ordinary_ids == 0 {
            return Err(EncodeError::Empty);
        }
        let need = ordinary_ids.checked_add(1).ok_or(EncodeError::Overflow)?;
        let fits = self
            .used
            .checked_add(need)
            .is_some_and(|total| total <= self.cap);
        if self.used > 0 && !fits {
            self.shard = self.shard.checked_add(1).ok_or(EncodeError::Overflow)?;
            self.used = 0;
        }
        self.used = self.used.checked_add(need).ok_or(EncodeError::Overflow)?;
        Ok(self.shard)
    }
}

/// An item [`Reorder::push`] did not take, handed back with the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused<T> {
    /// Why the item was not taken.
    pub error: EncodeError,
    /// The item, unchanged, for the caller to keep or hand in again.
    pub item: T,
}

/// Releases items handed in by ordinal in ordinal order, from zero.
#[derive(Debug, Clone)]
pub struct Reorder<T> {
    next: u64,
    waiting: BTreeMap<u64, T>,
    limit: usize,
}

impl<T> Reorder<T> {
    /// A queue that holds at most `limit` items waiting for an earlier ordinal.
    pub fn new(limit: usize) -> Self {
        Self {
            next: 0,
            waiting: BTreeMap::new(),
            limit,
        }
    }

    /// Hand in the item for `ordinal` and return every item now ready, in order.
    /// A refused item comes back in the error, so a full queue loses nothing.
    pub fn push(&mut self, ordinal: u64, item: T) -> Result<Vec<T>, Refused<T>> {
        let error = if ordinal < self.next || self.waiting.contains_key(&ordinal) {
            Some(EncodeError::DuplicateOrdinal(ordinal))
        } else if ordinal == u64::MAX {
            // The last ordinal is refused so that `next` can always move past a
            // released item.
            Some(EncodeError::Overflow)
        } else if ordinal != self.next && self.waiting.len() >= self.limit {
            Some(EncodeError::QueueFull(self.limit))
        } else {
            None
        };
        if let Some(error) = error {
            return Err(Refused { error, item });
        }
        self.waiting.insert(ordinal, item);
        let mut ready = Vec::new();
        while let Some(item) = self.waiting.remove(&self.next) {
            ready.push(item);
            self.next += 1;
        }
        Ok(ready)
    }

    /// The next ordinal to be released.
    pub fn next_ordinal(&self) -> u64 {
        self.next
    }

    /// Items waiting for an earlier ordinal.
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }
}

#[cfg(test)]
mod tests;
