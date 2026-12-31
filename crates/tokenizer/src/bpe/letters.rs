//! The `\p{L}` and `\p{M}` classes the declared `Split` patterns name.
//!
//! The tables hold Unicode 16.0.0, the version the `regex` crate compiles the same classes from,
//! so the hand-written splitters agree with a declared pattern on every scalar value.

mod tables;

const LETTER: u8 = 1;
const MARK: u8 = 2;

#[inline]
fn class(c: char) -> u8 {
    let n = c as usize;
    let Some(&page) = tables::PAGES.get(n >> 8) else {
        // Beyond plane 3 only the variation selectors match.
        return if (0xe0100..=0xe01ef).contains(&n) {
            MARK
        } else {
            0
        };
    };
    let row = usize::from(tables::ROWS[usize::from(page)][(n >> 4) & 15]);
    (tables::GROUPS[row] >> (2 * (n & 15))) as u8 & 3
}

/// `\p{L}`.
pub(super) fn is_letter(c: char) -> bool {
    class(c) == LETTER
}

/// `[\p{L}\p{M}]`.
pub(super) fn is_letter_or_mark(c: char) -> bool {
    class(c) != 0
}
