//! Canonical normalization for WordPiece and byte-level BPE, pinned to Unicode 9.0.0.

use std::borrow::Cow;

mod tables;

#[cfg(test)]
mod tests;

const MAYBE: u32 = 2;
const T_BASE: u32 = 0x11a7;
const T_COUNT: u32 = 28;
const V_COUNT: u32 = 21;
const S_BASE: u32 = 0xac00;

const PAGE_BITS: u32 = 7;
const PAGES: usize = 0x3400 >> PAGE_BITS;
const BLOCKS: usize = 0x3400 >> 6;

/// First row at or after each page of 128 scalars, so a lookup searches one page.
static PROPS_PAGES: [u16; PAGES + 1] = {
    let mut starts = [0; PAGES + 1];
    let mut page = 0;
    let mut row = 0;
    while page <= PAGES {
        while tables::PROPS[row] >> 10 < (page as u32) << PAGE_BITS {
            row += 1;
        }
        starts[page] = row as u16;
        page += 1;
    }
    starts
};

/// The properties of the combining diacritical marks, U+0300..=U+036F.
static DIACRITICS: [u16; 0x70] = {
    let mut flags = [0; 0x70];
    let mut row = 0;
    let mut i = 0;
    while i < flags.len() {
        while tables::PROPS[row] >> 10 < 0x300 + i as u32 {
            row += 1;
        }
        flags[i] = (tables::PROPS[row] & 1023) as u16;
        i += 1;
    }
    flags
};

/// For each block of 64 scalars, which have a row in `INDEX` and the first of these rows.
static INDEX_BLOCKS: [(u64, u16); BLOCKS] = {
    let mut blocks = [(0, 0); BLOCKS];
    let mut row = 0;
    let mut block = 0;
    while block < BLOCKS {
        blocks[block].1 = row as u16;
        while tables::INDEX[row] >> 20 == block as u32 {
            blocks[block].0 |= 1 << (tables::INDEX[row] >> 14 & 63);
            row += 1;
        }
        block += 1;
    }
    blocks
};

#[inline]
fn properties(ch: char) -> u32 {
    let cp = u32::from(ch);
    if let Some(&flags) = DIACRITICS.get(cp.wrapping_sub(0x300) as usize) {
        return u32::from(flags);
    }
    if matches!(ch, '\0'..='\u{2ff}' | '\u{3400}'..='\u{9fff}' | '\u{ac00}'..='\u{d7a3}' | '\u{1f000}'..='\u{2f7ff}' | '\u{2fa1e}'..)
    {
        return 0;
    }
    let page = ((cp >> PAGE_BITS) as usize).min(PAGES);
    let first = usize::from(PROPS_PAGES[page]);
    let end = (PROPS_PAGES.get(page + 1)).map_or(tables::PROPS.len(), |&end| usize::from(end));
    // Each run ends at its stored scalar, inclusive.
    let i = first + tables::PROPS[first..end].partition_point(|word| word >> 10 < cp);
    tables::PROPS[i] & 1023
}

/// The row of a scalar in `INDEX`. Hangul syllables have none.
#[inline]
fn index_row(ch: char) -> Option<usize> {
    let cp = u32::from(ch);
    if let Some(&(set, first)) = INDEX_BLOCKS.get((cp >> 6) as usize) {
        let bit = 1 << (cp & 63);
        return (set & bit != 0)
            .then(|| usize::from(first) + (set & (bit - 1)).count_ones() as usize);
    }
    if matches!(ch, '\u{3400}'..='\u{9fff}' | '\u{1f000}'..='\u{2f7ff}' | '\u{2fa1e}'..) {
        return None;
    }
    tables::INDEX
        .binary_search_by_key(&cp, |word| word >> 14)
        .ok()
}

fn decompose(ch: char, mut emit: impl FnMut(char)) {
    if matches!(ch, '\u{ac00}'..='\u{d7a3}') {
        let s = u32::from(ch) - S_BASE;
        let lv = s / T_COUNT;
        let t = s % T_COUNT;
        let jamo = [0x1100 + lv / V_COUNT, 0x1161 + lv % V_COUNT, T_BASE + t];
        for &cp in &jamo[..2 + usize::from(t != 0)] {
            if let Some(part) = char::from_u32(cp) {
                emit(part);
            }
        }
        return;
    }
    if let Some(i) = index_row(ch) {
        let offset = |i: usize| (tables::INDEX[i] & 0x3fff) as usize;
        tables::VALUES[offset(i)..offset(i + 1)]
            .chars()
            .for_each(emit);
    } else {
        emit(ch);
    }
}

fn compose(a: char, b: char) -> Option<char> {
    let (a, b) = (u32::from(a), u32::from(b));
    if (0x1100..=0x1112).contains(&a) && (0x1161..=0x1175).contains(&b) {
        return char::from_u32(S_BASE + ((a - 0x1100) * V_COUNT + b - 0x1161) * T_COUNT);
    }
    if (S_BASE..=0xd7a3).contains(&a)
        && (a - S_BASE).is_multiple_of(T_COUNT)
        && (0x11a8..=0x11c2).contains(&b)
    {
        return char::from_u32(a + b - T_BASE);
    }
    let key = u64::from(a) << 21 | u64::from(b);
    let i = tables::PAIRS
        .binary_search_by_key(&key, |word| word >> 21)
        .ok()?;
    char::from_u32((tables::PAIRS[i] & 0x1f_ffff) as u32)
}

type Mark = (char, u8);

#[derive(Default)]
struct Marks {
    local: [Mark; 8],
    overflow: Vec<Mark>,
    len: usize,
}

impl Marks {
    fn push(&mut self, mark: Mark) {
        if self.len < self.local.len() {
            self.local[self.len] = mark;
        } else {
            if self.len == self.local.len() {
                self.overflow.clear();
                self.overflow.extend_from_slice(&self.local);
            }
            self.overflow.push(mark);
        }
        self.len += 1;
    }

    /// Empties the run and returns it in canonical order.
    fn take(&mut self) -> &mut [Mark] {
        let n = std::mem::take(&mut self.len);
        let marks = if n <= self.local.len() {
            &mut self.local[..n]
        } else {
            &mut self.overflow[..n]
        };
        if n > 1 {
            marks.sort_by_key(|m| m.1);
        }
        marks
    }
}

#[derive(Default)]
struct Segment {
    starter: Option<char>,
    marks: Marks,
}

impl Segment {
    fn accept(&mut self, next: Option<char>, emit: &mut impl FnMut(char)) {
        let flags = next.map_or(0, properties);
        let class = (flags >> 2) as u8;
        if let Some(ch) = next
            && class != 0
        {
            self.marks.push((ch, class));
            return;
        }
        let marks = self.marks.take();
        let n = marks.len();
        let mut keep = n;
        if let Some(mut first) = self.starter {
            keep = 0;
            let mut last = 0;
            for i in 0..n {
                let (ch, class) = marks[i];
                if last < class
                    && let Some(joined) = compose(first, ch)
                {
                    first = joined;
                } else {
                    marks[keep] = (ch, class);
                    keep += 1;
                    last = class;
                }
            }
            // A new starter can itself finish a pair, including a Hangul syllable.
            if keep == 0
                && flags & MAYBE != 0
                && let Some(ch) = next
                && let Some(joined) = compose(first, ch)
            {
                self.starter = Some(joined);
                return;
            }
            emit(first);
        }
        for &(ch, _) in &marks[..keep] {
            emit(ch);
        }
        self.starter = next;
    }
}

fn compose_text(text: &str, mut emit: impl FnMut(char)) {
    let mut segment = Segment::default();
    for ch in text.chars() {
        decompose(ch, |part| segment.accept(Some(part), &mut emit));
    }
    segment.accept(None, &mut emit);
}

/// Emits the canonical decomposition of `text` without the scalars that `skip` accepts.
/// A starter goes out at once; only marks wait, for their canonical order.
pub(super) fn nfd(text: &str, skip: impl Fn(char) -> bool, mut emit: impl FnMut(char)) {
    let mut marks = Marks::default();
    for ch in text.chars() {
        decompose(ch, |part| {
            let skipped = skip(part);
            // While marks wait, a skipped starter still ends their run.
            if skipped && marks.len == 0 {
                return;
            }
            let class = (properties(part) >> 2) as u8;
            if class != 0 {
                if !skipped {
                    marks.push((part, class));
                }
                return;
            }
            if marks.len != 0 {
                marks.take().iter().for_each(|m| emit(m.0));
            }
            if !skipped {
                emit(part);
            }
        });
    }
    marks.take().iter().for_each(|m| emit(m.0));
}

#[inline]
pub(super) fn nfc(text: &str, enabled: bool) -> Cow<'_, str> {
    if !enabled || text.is_ascii() {
        return Cow::Borrowed(text);
    }
    let mut last = 0;
    for ch in text.chars() {
        let flags = properties(ch);
        let class = flags >> 2;
        if flags & 3 != 0 || (class != 0 && class < last) {
            return recompose(text);
        }
        last = class;
    }
    Cow::Borrowed(text)
}

fn recompose(text: &str) -> Cow<'_, str> {
    // Maybe is common in already normalized text. Allocate only at the first difference.
    let mut prefix = 0;
    let mut out = String::new();
    compose_text(text, |ch| {
        if out.is_empty() {
            if text[prefix..].starts_with(ch) {
                prefix += ch.len_utf8();
                return;
            }
            out.reserve(text.len());
            out.push_str(&text[..prefix]);
        }
        out.push(ch);
    });
    if out.is_empty() {
        Cow::Borrowed(&text[..prefix])
    } else {
        Cow::Owned(out)
    }
}
