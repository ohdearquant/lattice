//! Vocabulary pieces kept in one string instead of one allocation each.

use crate::common::invert_vocab;
use lattice_inference_core::InferenceError;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hash, RandomState};

/// Row numbers found by the hash of their key. At most half of the slots are used.
#[derive(Debug, Clone)]
pub(crate) struct RowIndex {
    slots: Vec<u32>,
    /// Random for each table, so a file cannot be made whose keys all meet in one slot.
    hasher: RandomState,
}

impl RowIndex {
    /// Marks a free slot, so a table has fewer than `u32::MAX` rows.
    const FREE: u32 = u32::MAX;

    pub(crate) fn for_rows(rows: usize) -> Self {
        Self {
            slots: vec![Self::FREE; (rows * 2).next_power_of_two()],
            hasher: RandomState::new(),
        }
    }

    /// The row `is_key` accepts, or the free slot where it would go.
    fn probe(&self, key: impl Hash, is_key: impl Fn(u32) -> bool) -> Result<u32, usize> {
        let mask = self.slots.len() - 1;
        let mut slot = self.hasher.hash_one(key) as usize & mask;
        loop {
            match self.slots[slot] {
                Self::FREE => return Err(slot),
                row if is_key(row) => return Ok(row),
                _ => slot = (slot + 1) & mask,
            }
        }
    }

    pub(crate) fn get(&self, key: impl Hash, is_key: impl Fn(u32) -> bool) -> Option<u32> {
        self.probe(key, is_key).ok()
    }

    /// Adds `row` and returns true, or returns false when its key is already there.
    pub(crate) fn insert(
        &mut self,
        key: impl Hash,
        row: u32,
        is_key: impl Fn(u32) -> bool,
    ) -> bool {
        match self.probe(key, is_key) {
            Ok(_) => false,
            Err(slot) => {
                self.slots[slot] = row;
                true
            }
        }
    }
}

/// A vocabulary in id order: the piece of an id, and the id of a piece.
#[derive(Debug, Clone)]
pub(crate) struct PieceTable {
    text: String,
    /// Where the piece of each id ends in `text`. An id without a piece has an empty one.
    ends: Vec<u32>,
    index: RowIndex,
    len: usize,
}

impl PieceTable {
    /// `None` for a vocabulary [`Self::from_vocab`] has to judge: a repeated id or piece, or ids
    /// too sparse for a table.
    pub(crate) fn from_rows(text: &str, mut rows: Vec<PieceRow>) -> Option<Self> {
        rows.sort_unstable_by_key(|row| row.id);
        let max_id = rows.last()?.id as usize;
        if max_id >= rows.len().saturating_mul(16) {
            return None;
        }
        let len = rows.len();
        let pieces = rows
            .iter()
            .map(|row| (row.id, &text[row.start as usize..row.end as usize]));
        Self::from_sorted(pieces, max_id, len)
    }

    pub(crate) fn from_vocab(vocab: &HashMap<String, u32>) -> Result<Self, InferenceError> {
        let pieces = invert_vocab(vocab)?;
        let max_id = pieces.len() - 1;
        Self::from_sorted(
            (0..).zip(pieces.iter().map(String::as_str)),
            max_id,
            vocab.len(),
        )
        .ok_or_else(|| InferenceError::Tokenizer("vocabulary exceeds u32 range".into()))
    }

    fn from_sorted<'a>(
        pieces: impl Iterator<Item = (u32, &'a str)>,
        max_id: usize,
        len: usize,
    ) -> Option<Self> {
        let mut table = Self {
            text: String::new(),
            ends: Vec::with_capacity(max_id + 1),
            index: RowIndex::for_rows(max_id + 1),
            len,
        };
        for (id, piece) in pieces {
            if (id as usize) < table.ends.len() {
                return None;
            }
            let start = u32::try_from(table.text.len()).ok()?;
            table.ends.resize(id as usize, start);
            table.text.push_str(piece);
            table.ends.push(u32::try_from(table.text.len()).ok()?);
            if !piece.is_empty() {
                let Self {
                    text, ends, index, ..
                } = &mut table;
                let is_piece = |row| piece_at(text, ends, row as usize) == Some(piece);
                if !index.insert(piece, id, is_piece) {
                    return None;
                }
            }
        }
        table.text.shrink_to_fit();
        Some(table)
    }

    /// The id of `piece`. An empty piece is never found.
    pub(crate) fn id(&self, piece: &str) -> Option<u32> {
        self.index.get(piece, |row| self.piece(row) == Some(piece))
    }

    /// The piece of `id`, empty for an unused id below [`Self::slots`].
    pub(crate) fn piece(&self, id: u32) -> Option<&str> {
        piece_at(&self.text, &self.ends, id as usize)
    }

    /// One more than the largest id.
    pub(crate) fn slots(&self) -> usize {
        self.ends.len()
    }

    /// How many pieces the vocabulary lists.
    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

fn piece_at<'a>(text: &'a str, ends: &[u32], id: usize) -> Option<&'a str> {
    let end = *ends.get(id)? as usize;
    let start = id.checked_sub(1).map_or(0, |before| ends[before] as usize);
    text.get(start..end)
}

/// One vocabulary entry as read: its bytes in the text it was read into, and its id.
pub(crate) struct PieceRow {
    pub(crate) start: u32,
    pub(crate) end: u32,
    pub(crate) id: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(entries: &[(&str, u32)]) -> Option<PieceTable> {
        let mut text = String::new();
        let rows = entries
            .iter()
            .map(|&(piece, id)| {
                let start = text.len() as u32;
                text.push_str(piece);
                PieceRow {
                    start,
                    end: text.len() as u32,
                    id,
                }
            })
            .collect();
        PieceTable::from_rows(&text, rows)
    }

    #[test]
    fn pieces_and_ids_are_found_both_ways_whatever_the_file_order() {
        let entries = [("b", 3), ("", 1), ("▁", 0), ("ab", 6), ("a", 4)];
        let vocab = entries.iter().map(|&(p, id)| (p.to_owned(), id)).collect();
        for table in [
            rows(&entries).unwrap(),
            PieceTable::from_vocab(&vocab).unwrap(),
        ] {
            assert_eq!((table.slots(), table.len()), (7, 5));
            for (piece, id) in entries {
                assert_eq!(table.piece(id), Some(piece));
                assert_eq!(table.id(piece), (!piece.is_empty()).then_some(id));
            }
            assert_eq!(table.piece(2), Some(""));
            assert_eq!(table.piece(7), None);
            assert_eq!(table.id("abb"), None);
        }
    }

    #[test]
    fn two_tables_put_the_same_keys_in_different_slots() {
        let slots = || {
            let mut index = RowIndex::for_rows(64);
            for row in 0..64 {
                assert!(index.insert(row, row, |other| other == row));
            }
            index.slots
        };
        assert_ne!(slots(), slots());
    }

    #[test]
    fn a_vocabulary_that_needs_judging_is_left_to_the_map() {
        assert!(rows(&[]).is_none());
        assert!(rows(&[("a", 0), ("b", 0)]).is_none());
        assert!(rows(&[("a", 0), ("a", 1)]).is_none());
        assert!(rows(&[("a", 16)]).is_none());
        assert!(rows(&[("a", 15)]).is_some());
    }
}
