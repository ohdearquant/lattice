//! SentencePiece for multilingual-e5-small.

/// The most bytes that the normalization puts in for one part of a text.
const MOST_PUT_IN: usize = 1024;

const META: char = '\u{2581}';

/// The tables of the tokenizer.
pub struct Tokenizer<'a> {
    /// The normalization: a double-array trie over UTF-8 bytes.
    pub units: &'a [u32],
    /// What the normalization puts in, each with a zero byte after it.
    pub pool: &'a str,
    /// First character, last character and grapheme class of each range, in order.
    pub classes: &'a [[u32; 3]],
    /// Where the edges of each node of the piece trie start, and where the last ones end.
    pub child_start: &'a [u32],
    /// The byte of each edge, in order within a node.
    pub edge_byte: &'a [u8],
    /// The node that each edge leads to.
    pub edge_child: &'a [u32],
    /// The piece that ends at each node, or `u32::MAX`.
    pub terminal: &'a [u32],
    /// The score of each piece.
    pub scores: &'a [f32],
    /// Tokens that are found in a text before it is normalized.
    pub added: &'a [(String, u32)],
    /// The lowest score of a piece.
    pub min_score: f32,
    /// The mark at the start.
    pub bos: u32,
    /// The mark at the end.
    pub eos: u32,
    /// The piece for a text that is in no other piece.
    pub unk: u32,
}

const OTHER: u8 = 0;
const EXTEND: u8 = 1;
const PREPEND: u8 = 2;
const CONTROL: u8 = 3;
const SPACING: u8 = 4;
const ZWJ: u8 = 5;
const PICTO: u8 = 6;
const CONSONANT: u8 = 7;
const LINKER: u8 = 8;
const ZWNJ: u8 = 9;
const L: u8 = 10;
const V: u8 = 11;
const T: u8 = 12;
const LV: u8 = 13;
const LVT: u8 = 14;
const RI: u8 = 15;
const CR: u8 = 16;
const LF: u8 = 17;

#[derive(Default)]
struct Cluster {
    prev: u8,
    indic: u8,
    pictograph: bool,
    joined: bool,
    odd_ri: bool,
}

impl Cluster {
    fn continues(&mut self, next: u8) -> bool {
        let join = match (self.prev, next) {
            (CR, LF) => true,
            (CONTROL | CR | LF, _) | (_, CONTROL | CR | LF) => false,
            (L, L | V | LV | LVT) | (LV | V, V | T) | (LVT | T, T) => true,
            (_, EXTEND | LINKER | ZWNJ | ZWJ | SPACING) | (PREPEND, _) => true,
            (_, CONSONANT) => self.indic == 2,
            (ZWJ, PICTO) => self.joined,
            (RI, RI) => self.odd_ri,
            _ => false,
        };
        // Unicode 17: InCB Extend includes ZWJ, but excludes ZWNJ and linkers.
        self.indic = match next {
            CONSONANT => 1,
            LINKER if self.indic != 0 => 2,
            EXTEND | ZWJ => self.indic,
            _ => 0,
        };
        self.joined = next == ZWJ && self.pictograph;
        self.pictograph =
            next == PICTO || self.pictograph && matches!(next, EXTEND | LINKER | ZWNJ);
        self.odd_ri = next == RI && !self.odd_ri;
        self.prev = next;
        join
    }
}

pub(crate) struct Pieces {
    pub(crate) ids: Vec<u32>,
    pub(crate) count: usize,
}

impl Pieces {
    fn push(&mut self, id: u32) {
        // Exact counts can exceed the window. Their excess IDs will never be read.
        self.count += 1;
        if self.count <= crate::file::POSITIONS {
            self.ids.push(id);
        }
    }
}

pub(super) const TRIE: &str = "the piece trie is not in order or deeper than 255 bytes";
// For a packed trie, the top 11 bits of a start and 10 of a terminal store one child.
// The low 21 bits hold the original value, with MASK standing for no piece.
pub(super) const BITS: u32 = 21;
pub(super) const CHILD_LOW: u32 = u32::BITS - BITS;
pub(super) const MASK: u32 = (1 << BITS) - 1;

impl Tokenizer<'_> {
    fn mask(&self) -> u32 {
        if self.edge_child.is_empty() && !self.edge_byte.is_empty() {
            MASK
        } else {
            u32::MAX
        }
    }

    fn child(&self, i: usize) -> Option<usize> {
        if self.edge_child.is_empty() {
            let low = *self.child_start.get(i)? >> BITS;
            let high = *self.terminal.get(i)? >> BITS;
            Some((low | (high << CHILD_LOW)) as usize)
        } else {
            Some(*self.edge_child.get(i)? as usize)
        }
    }

    /// Refuses tables that could make a text grow without a limit or a walk run without an end.
    pub(crate) fn check(&self) -> Result<(), &'static str> {
        if self.pool.split('\0').any(|text| text.len() > MOST_PUT_IN) {
            return Err("a replacement is too long");
        }
        let mut next = 0;
        for &[first, last, class] in self.classes {
            let known = last <= u32::from(char::MAX) && class <= u32::from(LF);
            if first < next || last < first || !known {
                return Err("the character ranges are not in order");
            }
            next = last + 1;
        }
        if !self.trie_is_in_order() {
            return Err(TRIE);
        }
        Ok(())
    }

    /// Whether the edges of each node are in the order of their bytes and lead to later nodes, and
    /// no node is more than 255 edges away from the first.
    fn trie_is_in_order(&self) -> bool {
        let mask = self.mask();
        let starts = || self.child_start.iter().map(|v| (v & mask) as usize);
        if starts().next() != Some(0)
            || starts().next_back() != Some(self.edge_byte.len())
            || !starts().is_sorted()
        {
            return false;
        }
        let mut depths = vec![0_u8; self.terminal.len()];
        self.child_start.windows(2).enumerate().all(|(node, ends)| {
            let mut edges = (ends[0] & mask) as usize..(ends[1] & mask) as usize;
            let below = depths[node].checked_add(1);
            self.edge_byte[edges.clone()].is_sorted_by(|a, b| a < b)
                && edges.all(|i| {
                    let Some(child) = self.child(i) else {
                        return false;
                    };
                    match (below, depths.get_mut(child)) {
                        (Some(below), Some(depth)) if child > node => {
                            *depth = below.max(*depth);
                            true
                        }
                        _ => false,
                    }
                })
        })
    }

    fn class(&self, ch: char) -> u8 {
        match ch {
            '\r' => CR,
            '\n' => LF,
            _ if ch.is_ascii_control() => CONTROL,
            _ if ch.is_ascii() => OTHER,
            '\u{ac00}'..='\u{d7a3}' => {
                if (ch as u32 - 0xac00).is_multiple_of(28) {
                    LV
                } else {
                    LVT
                }
            }
            _ => {
                let cp = ch as u32;
                let i = self.classes.partition_point(|r| r[1] < cp);
                self.classes
                    .get(i)
                    .filter(|r| r[0] <= cp)
                    .map_or(OTHER, |r| r[2] as u8)
            }
        }
    }

    fn replacement(&self, text: &str) -> Option<&str> {
        let offset = |unit: u32| ((unit >> 10) << ((unit & 512) >> 6)) as usize;
        let mut base = offset(*self.units.first()?);
        for byte in text.bytes() {
            if byte == 0 {
                break;
            }
            let at = base ^ usize::from(byte);
            let unit = *self.units.get(at)?;
            if (unit & 0x8000_00ff) != u32::from(byte) {
                return None;
            }
            base = at ^ offset(unit);
            if unit & 256 != 0 {
                let index = (*self.units.get(base)? & 0x7fff_ffff) as usize;
                return self.pool.get(index..)?.split_once('\0').map(|pair| pair.0);
            }
        }
        None
    }

    fn normalize(&self, text: &str, out: &mut String) {
        out.clear();
        out.push(META);
        let mut space = true;
        let mut emit = |value: &str| {
            for ch in value.chars() {
                if ch != ' ' {
                    out.push(ch);
                } else if !space {
                    out.push(META);
                }
                space = ch == ' ';
            }
        };
        let mut state = Cluster::default();
        let mut start = 0;
        for end in text
            .char_indices()
            .filter_map(|(i, c)| (!state.continues(self.class(c)) && i != 0).then_some(i))
            .chain(std::iter::once(text.len()))
        {
            let part = &text[start..end];
            start = end;
            if part.len() < 6 {
                if let Some(mapped) = self.replacement(part) {
                    emit(mapped);
                    continue;
                }
                if part.chars().nth(1).is_none() {
                    emit(part);
                    continue;
                }
            }
            for ch in part.chars() {
                let mut bytes = [0; 4];
                let scalar: &str = ch.encode_utf8(&mut bytes);
                emit(self.replacement(scalar).unwrap_or(scalar));
            }
        }
        if space {
            out.truncate(out.trim_end_matches(META).len());
        }
    }

    fn matches(&self, bytes: &[u8]) -> impl Iterator<Item = (usize, u32)> {
        let mask = self.mask();
        let mut node = 0_usize;
        bytes
            .iter()
            .enumerate()
            .map_while(move |(i, b)| {
                let lo = (*self.child_start.get(node)? & mask) as usize;
                let hi = (*self.child_start.get(node + 1)? & mask) as usize;
                let at = lo + self.edge_byte.get(lo..hi)?.binary_search(b).ok()?;
                node = self.child(at)?;
                Some((i + 1, *self.terminal.get(node)? & mask))
            })
            .filter(move |&(_, id)| id != mask)
    }

    fn piece(&self, bytes: &[u8]) -> u32 {
        self.matches(bytes)
            .find_map(|(n, id)| (n == bytes.len()).then_some(id))
            .unwrap_or(self.unk)
    }

    fn encode_segment(
        &self,
        text: &str,
        most: usize,
        path: &mut Vec<u8>,
        ids: &mut Pieces,
    ) -> Result<(), &'static str> {
        // A boundary can be reached only from the preceding 255 bytes. The sums are f64: rounded to
        // f32, they would make the pieces of a word depend on the text before it.
        let bytes = text.as_bytes();
        let mut scores = [f64::NEG_INFINITY; 256];
        scores[0] = 0.0;
        path.clear();
        path.resize(bytes.len(), 0);
        for (start, ch) in text.char_indices() {
            let base = std::mem::replace(&mut scores[start % 256], f64::NEG_INFINITY);
            if !base.is_finite() {
                continue;
            }
            let mut single = false;
            let mut offer = |len: u8, cost: f32| {
                let end = start + usize::from(len);
                let score = base + f64::from(cost);
                if score > scores[end % 256] {
                    scores[end % 256] = score;
                    path[end - 1] = len;
                }
            };
            for (n, id) in self.matches(&bytes[start..]) {
                let score = *self.scores.get(id as usize).ok_or("invalid piece id")?;
                offer(
                    u8::try_from(n).map_err(|_| "piece exceeds 255 bytes")?,
                    score,
                );
                single |= n == ch.len_utf8();
            }
            if !single {
                offer(ch.len_utf8() as u8, self.min_score - 10.0);
            }
        }

        // Flip the winning links in place. Only the first `most` pieces need ids, and `ids` starts
        // with a mark.
        let mut end = bytes.len();
        while end > 0 {
            let n = path[end - 1];
            if n == 0 {
                return Err("no finite tokenization");
            }
            end -= usize::from(n);
            path[end] = n;
        }
        let mut start = 0;
        let mut last_known = 0;
        while start < bytes.len() && ids.count <= most {
            let end = start + usize::from(path[start]);
            let id = self.piece(&bytes[start..end]);
            if id != self.unk {
                if last_known != start {
                    ids.push(self.piece(&bytes[last_known..start]));
                }
                if ids.count <= most {
                    ids.push(id);
                }
                last_known = end;
            }
            start = end;
        }
        if last_known < start && ids.count <= most {
            ids.push(self.piece(&bytes[last_known..start]));
        }
        Ok(())
    }

    /// Count up to `most` pieces plus both marks, retaining at most one model window.
    pub(crate) fn tokenize(&self, mut text: &str, most: usize) -> Result<Pieces, &'static str> {
        let mut ids = Pieces {
            ids: vec![self.bos],
            count: 1,
        };
        let mut normalized = String::new();
        let mut path = Vec::new();
        while !text.is_empty() && ids.count <= most {
            let hit = text.char_indices().find_map(|(i, _)| {
                self.added
                    .iter()
                    .filter(|(s, _)| !s.is_empty() && text[i..].starts_with(s))
                    .max_by_key(|(s, _)| s.len())
                    .map(|(s, id)| (i, s.len(), *id))
            });
            let len = hit.map_or(text.len(), |(i, _, _)| i);
            if len != 0 {
                self.normalize(&text[..len], &mut normalized);
                self.encode_segment(&normalized, most, &mut path, &mut ids)?;
            }
            let Some((i, n, id)) = hit else {
                break;
            };
            if ids.count <= most {
                ids.push(id);
            }
            text = &text[i + n..];
        }
        ids.push(self.eos);
        Ok(ids)
    }
}
