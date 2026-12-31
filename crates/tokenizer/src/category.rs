//! The five category predicates used by WordPiece and the BPE fallback.
//! Changing their Unicode version can change token IDs for existing checkpoints.

mod tables;

const OTHER: u8 = 1;
const NONSPACING: u8 = 2;
const OTHER_MARK: u8 = 3;
const OTHER_SYMBOL: u8 = 4;
const PUNCTUATION: u8 = 5;

#[inline]
fn class(c: char) -> u8 {
    match c as usize {
        n @ 0..=0x1ffff => {
            let page = usize::from(tables::PAGES[n >> 8]);
            let row = usize::from(tables::ROWS[page][(n >> 4) & 15]);
            (tables::GROUPS[row] >> (4 * (n & 15))) as u8 & 15
        }
        // Beyond plane 1 only tags, variation selectors and private use match in Unicode 8.
        0xe0001 | 0xe0020..=0xe007f | 0xf0000..=0xffffd | 0x100000..=0x10fffd => OTHER,
        0xe0100..=0xe01ef => NONSPACING,
        _ => 0,
    }
}

pub(super) fn is_other(c: char) -> bool {
    class(c) == OTHER
}

pub(super) fn is_mark_nonspacing(c: char) -> bool {
    class(c) == NONSPACING
}

pub(super) fn is_mark(c: char) -> bool {
    matches!(class(c), NONSPACING | OTHER_MARK)
}

pub(super) fn is_symbol_other(c: char) -> bool {
    class(c) == OTHER_SYMBOL
}

pub(super) fn is_punctuation(c: char) -> bool {
    class(c) == PUNCTUATION
}

#[test]
fn matches_legacy_categories_on_every_scalar() {
    use unicode_categories::UnicodeCategories;

    let mut count = 0;
    for c in '\0'..=char::MAX {
        let got = [
            is_other(c),
            is_mark_nonspacing(c),
            is_mark(c),
            is_symbol_other(c),
            is_punctuation(c),
        ];
        let expected = [
            c.is_other(),
            c.is_mark_nonspacing(),
            c.is_mark(),
            c.is_symbol_other(),
            c.is_punctuation(),
        ];
        assert_eq!(got, expected, "U+{:04X}", u32::from(c));
        count += 1;
    }
    assert_eq!(count, 1_112_064);
}
