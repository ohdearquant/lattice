//! Extended grapheme clusters, the units the precompiled normalizer replaces.
//!
//! The rules are those of UAX #29 and the table holds Unicode 17.0.0. The class numbers are also
//! the ones an encoder file stores.

mod tables;
#[cfg(test)]
mod tests;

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

fn class(c: char) -> u8 {
    match c {
        '\r' => CR,
        '\n' => LF,
        _ if c.is_ascii_control() => CONTROL,
        _ if c.is_ascii() => OTHER,
        '\u{ac00}'..='\u{d7a3}' if (c as u32 - 0xac00).is_multiple_of(28) => LV,
        '\u{ac00}'..='\u{d7a3}' => LVT,
        _ => listed(c),
    }
}

/// The class the table gives, which leaves out ASCII and the Hangul syllables.
pub(super) fn listed(c: char) -> u8 {
    let n = c as usize;
    let page = match n >> 8 {
        page @ ..0x200 => page,
        // Of the higher planes only the start of plane 14 has classes.
        page @ 0xe00..0xe10 => page - 0xe00 + 0x200,
        _ => return OTHER,
    };
    let row = usize::from(tables::ROWS[usize::from(tables::PAGES[page])][(n >> 4) & 15]);
    (tables::GROUPS[row] >> (4 * (n & 15))) as u8 & 15
}

#[derive(Default)]
struct Cluster {
    prev: u8,
    /// 1 after a consonant, 2 when a linker followed it.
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
        // InCB=Extend includes ZWJ, but excludes ZWNJ and linkers.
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

/// The length in bytes of the first cluster of `text`.
fn first_len(text: &str) -> usize {
    // A cluster that starts and ends in ASCII is one character or a line end.
    if let [first, rest @ ..] = text.as_bytes()
        && first.is_ascii()
        && rest.first().is_none_or(u8::is_ascii)
    {
        return if text.starts_with("\r\n") { 2 } else { 1 };
    }
    // Nothing before a boundary changes where the next one is, so each cluster starts afresh.
    let mut state = Cluster::default();
    text.char_indices()
        .find(|&(at, c)| !state.continues(class(c)) && at != 0)
        .map_or(text.len(), |(at, _)| at)
}

pub(super) fn clusters(mut text: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        let (cluster, rest) = text.split_at(first_len(text));
        text = rest;
        (!cluster.is_empty()).then_some(cluster)
    })
}
