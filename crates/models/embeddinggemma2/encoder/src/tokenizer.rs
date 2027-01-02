//! A merge can cross a space. Keep the original positions until a whole span is done.
use crate::{Error, MAX_PIECES, WORDS};
use lattice_encoder::Pieces;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub(crate) const MERGES: usize = 514_906;
pub(crate) const SHIFT: u32 = 18;
const MASK: u64 = (1 << SHIFT) - 1;
pub(crate) const RIGHT: u32 = SHIFT + 19;

// These marks are recognized on the original spelling, before spaces become U+2581.
pub(crate) const MARKS: [(&str, u32); 24] = [
    ("<pad>", 0),
    ("<eos>", 1),
    ("<bos>", 2),
    ("<unk>", 3),
    ("<mask>", 4),
    ("<|tool>", 46),
    ("<tool|>", 47),
    ("<|tool_call>", 48),
    ("<tool_call|>", 49),
    ("<|tool_response>", 50),
    ("<tool_response|>", 51),
    ("<|\"|>", 52),
    ("<|think|>", 98),
    ("<|channel>", 100),
    ("<channel|>", 101),
    ("<|turn>", 105),
    ("<turn|>", 106),
    ("<|image>", 255999),
    ("<|audio>", 256000),
    ("<|image|>", 258880),
    ("<|audio|>", 258881),
    ("<image|>", 258882),
    ("<audio|>", 258883),
    ("<|video|>", 258884),
];

pub(crate) struct Tables {
    pub(crate) alphabet: Vec<u64>,
    pub(crate) bytes: Vec<u32>,
    pub(crate) starts: Vec<u32>,
    pub(crate) pairs: Vec<u64>,
}

fn rank(pair: u64) -> u32 {
    ((pair >> SHIFT) & 0x7ffff) as u32
}

impl Tables {
    pub(crate) fn check(&self) -> Result<(), Error> {
        let bad = Error::File("invalid BPE tables");
        if self.bytes.len() != 256
            || self.bytes.iter().any(|&id| id as usize >= WORDS)
            || self.alphabet.is_empty()
            || self.alphabet.len() > WORDS
            || self.starts.len() != WORDS + 1
            || self.starts[0] != 0
            || self.pairs.len() != MERGES
            || self.starts[WORDS] as usize != MERGES
        {
            return Err(bad);
        }
        let mut last = None;
        for &entry in &self.alphabet {
            let code = entry >> SHIFT;
            if code > 0x10ffff
                || char::from_u32(code as u32).is_none()
                || last.is_some_and(|old| old >= code)
            {
                return Err(bad);
            }
            last = Some(code);
        }
        let mut seen = vec![false; MERGES];
        for edge in self.starts.windows(2) {
            let Some(block) = self.pairs.get(edge[0] as usize..edge[1] as usize) else {
                return Err(bad);
            };
            let mut last = None;
            for &pair in block {
                let right = pair >> RIGHT;
                let r = rank(pair) as usize;
                if right > MASK || last.is_some_and(|old| old >= right) || r >= MERGES || seen[r] {
                    return Err(bad);
                }
                last = Some(right);
                seen[r] = true;
            }
        }
        Ok(())
    }

    fn single(&self, ch: char) -> Option<u32> {
        self.alphabet
            .binary_search_by_key(&u64::from(ch as u32), |x| x >> SHIFT)
            .ok()
            .map(|i| (self.alphabet[i] & MASK) as u32)
    }

    fn rule(&self, syms: &[Symbol], i: usize) -> Option<(u32, u32)> {
        let a = syms.get(i)?;
        if a.id == u32::MAX {
            return None;
        }
        let right = syms.get(a.next)?.id;
        let k = a.id as usize;
        let choices = &self.pairs[self.starts[k] as usize..self.starts[k + 1] as usize];
        let at = choices
            .binary_search_by_key(&u64::from(right), |pair| pair >> RIGHT)
            .ok()?;
        let pair = choices[at];
        Some((rank(pair), (pair & MASK) as u32))
    }

    fn finish(
        &self,
        syms: &mut Vec<Symbol>,
        heap: &mut BinaryHeap<Reverse<(u32, usize)>>,
        out: &mut Pieces,
    ) {
        let offer = |syms: &[Symbol], heap: &mut BinaryHeap<_>, i| {
            if let Some((r, _)) = self.rule(syms, i) {
                heap.push(Reverse((r, i)));
            }
        };
        for i in 0..syms.len().saturating_sub(1) {
            offer(syms, heap, i);
        }
        // Lower rank wins, then the earlier position. A merge changes only its two
        // neighbors. An old heap entry has to earn its rank again at the same position.
        while let Some(Reverse((r, i))) = heap.pop() {
            let Some((active, id)) = self.rule(syms, i) else {
                continue;
            };
            if active != r {
                continue;
            }
            let j = syms[i].next;
            let next = syms[j].next;
            syms[j].id = u32::MAX;
            syms[i].id = id;
            syms[i].next = next;
            if let Some(right) = syms.get_mut(next) {
                right.prev = i;
            }
            offer(syms, heap, syms[i].prev);
            offer(syms, heap, i);
        }
        for atom in syms.drain(..) {
            if atom.id != u32::MAX {
                emit(out, atom.id);
            }
        }
    }

    pub(crate) fn pieces(&self, mut text: &str) -> Pieces {
        let mut out = Pieces {
            ids: Vec::with_capacity(text.len().saturating_add(2).min(MAX_PIECES)),
            count: 0,
        };
        emit(&mut out, 2);
        let mut syms = Vec::with_capacity(text.len().min(MAX_PIECES));
        let mut heap = BinaryHeap::new();
        while let Some(c) = text.chars().next() {
            if c == '<'
                && let Some(&(mark, id)) = MARKS
                    .iter()
                    .filter(|(s, _)| text.starts_with(*s))
                    .max_by_key(|(s, _)| s.len())
            {
                self.finish(&mut syms, &mut heap, &mut out);
                emit(&mut out, id);
                text = &text[mark.len()..];
                continue;
            }
            text = &text[c.len_utf8()..];
            let normalized = if c == ' ' { '\u{2581}' } else { c };
            let mut push = |id| {
                let i = syms.len();
                syms.push(Symbol {
                    id,
                    prev: i.wrapping_sub(1),
                    next: i + 1,
                });
            };
            if let Some(id) = self.single(normalized) {
                push(id);
            } else {
                for &b in normalized.encode_utf8(&mut [0; 4]).as_bytes() {
                    push(self.bytes[usize::from(b)]);
                }
            }
        }
        self.finish(&mut syms, &mut heap, &mut out);
        emit(&mut out, CLOSE);
        out
    }
}

/// The mark after the last piece.
pub(crate) const CLOSE: u32 = 1;

struct Symbol {
    id: u32,
    prev: usize,
    next: usize,
}

fn emit(out: &mut Pieces, id: u32) {
    out.count += 1;
    if out.ids.len() < MAX_PIECES {
        out.ids.push(id);
    }
}
