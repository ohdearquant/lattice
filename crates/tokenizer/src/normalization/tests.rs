use super::*;
use crate::category::is_mark_nonspacing;
use sha2::{Digest, Sha256};
use unicode_normalization_alignments::{self as reference, UnicodeNormalization};

fn decomposed(s: &str) -> String {
    let mut out = String::new();
    nfd(s, |_| false, |ch| out.push(ch));
    out
}

fn without_nonspacing_marks(s: &str) -> String {
    let mut out = String::new();
    nfd(s, is_mark_nonspacing, |ch| out.push(ch));
    out
}

fn check(input: &str, case: usize) -> (Cow<'_, str>, String) {
    let c = nfc(input, true);
    let d = decomposed(input);
    let is_nfc = matches!(c, Cow::Borrowed(_));
    let old_c: String = input.nfc().map(|(ch, _)| ch).collect();
    let old_d: String = input.nfd().map(|(ch, _)| ch).collect();
    let old_is = reference::is_nfc(input);
    assert!(
        c == old_c && d == old_d && is_nfc == old_is && is_nfc == (c == input),
        "case {case}, input {}, NFC {c:?} vs {old_c:?}, NFD {d:?} vs {old_d:?}, is_nfc {is_nfc} vs {old_is}",
        input.escape_unicode()
    );
    assert!(
        without_nonspacing_marks(input)
            .chars()
            .eq(old_d.chars().filter(|&ch| !is_mark_nonspacing(ch))),
        "case {case}, NFD without nonspacing marks, input {}",
        input.escape_unicode()
    );
    assert_eq!(nfc(&c, true), c, "NFC idempotence {input:?}");
    assert_eq!(decomposed(&d), d, "NFD idempotence {input:?}");
    (c, d)
}

#[test]
fn stable_order_and_blocking() {
    for (input, expected) in [
        ("", ""),
        ("\u{bf}\u{c0}", "\u{bf}\u{c0}"),
        ("A\u{304}", "\u{100}"),
        ("\u{2fa1d}\u{2fa1e}", "\u{2a600}\u{2fa1e}"),
        ("x\u{301}\u{300}", "x\u{301}\u{300}"),
        ("x\u{301}\u{300}\u{323}", "x\u{323}\u{301}\u{300}"),
        ("\u{301}\u{300}\u{323}", "\u{323}\u{301}\u{300}"),
        ("A\u{305}\u{30a}", "A\u{305}\u{30a}"),
        ("\u{c5}\u{323}", "\u{1ea0}\u{30a}"),
        ("A\u{30a}\u{301}", "\u{1fa}"),
        ("\u{915}\u{93c}", "\u{915}\u{93c}"),
        ("\u{9c7}\u{9be}", "\u{9cb}"),
        ("\u{9c7}\u{301}\u{9be}", "\u{9c7}\u{301}\u{9be}"),
        ("\u{11099}\u{110ba}", "\u{1109a}"),
        ("\u{ac00}\u{11a7}", "\u{ac00}\u{11a7}"),
        ("\u{ac00}\u{11a8}", "\u{ac01}"),
        ("\u{1112}\u{1175}\u{11c2}", "\u{d7a3}"),
    ] {
        assert_eq!(check(input, 0).0, expected);
        assert!(matches!(nfc(input, false), Cow::Borrowed(s) if s == input));
    }
    for n in [7, 8, 9, 31, 512, 4096] {
        let marks = "\u{301}".repeat(n);
        check(
            &format!("{marks}\u{323}中文x{marks}A\u{30a}{marks}\u{323}"),
            n,
        );
    }
}

#[test]
fn skipped_marks_keep_the_order_of_the_others() {
    for (input, expected) in [
        // The nonspacing starter U+102E ends the run, so the classes 224 and 216 stay as written.
        ("x\u{302e}\u{102e}\u{1d165}", "x\u{302e}\u{1d165}"),
        // The nonspacing mark U+0301 does not end it.
        ("x\u{302e}\u{301}\u{1d165}", "x\u{1d165}\u{302e}"),
    ] {
        assert_eq!(without_nonspacing_marks(input), expected);
        check(input, 0);
    }
}

#[test]
fn pairs_and_exclusions() {
    assert_eq!(reference::UNICODE_VERSION, (9, 0, 0));
    assert_eq!(compose('\u{ac00}', '\u{11a7}'), None);
    assert_eq!(compose('\u{915}', '\u{93c}'), None);
    let scalar = |v: u64| char::from_u32((v & 0x1f_ffff) as u32).unwrap();
    for &word in &tables::PAIRS {
        let (a, b, c) = (scalar(word >> 42), scalar(word >> 21), scalar(word));
        assert_eq!(reference::char::compose(a, b), Some(c));
        assert_eq!(compose(a, b), Some(c));
        assert_eq!(check(&format!("{a}{b}"), 0).0, c.to_string());
    }
    let mut count = 0;
    for entries in tables::INDEX.windows(2) {
        let ch = char::from_u32(entries[0] >> 14).unwrap();
        if properties(ch) & 3 == 1 {
            let s = ch.to_string();
            assert_ne!(check(&s, count).0, s);
            count += 1;
        }
    }
    assert_eq!(count, 1120);
}

#[test]
#[ignore = "requires the unmodified Unicode 9.0.0 NormalizationTest.txt"]
fn unicode_conformance() {
    let bytes = std::fs::read(std::env::var_os("LATTICE_NORMALIZATION_TEST").unwrap()).unwrap();
    assert_eq!(
        lattice_inference_core::hex_lower(&Sha256::digest(&bytes)),
        "2d48d848656b3cf889df59980ab13551988950c4ca8c5190a17c691a17f8b9bb"
    );
    let mut seen = vec![false; 0x110000];
    let mut counts = [0; 4];
    let mut part = 4usize;
    for (line_no, line) in std::str::from_utf8(&bytes).unwrap().lines().enumerate() {
        let row = line.split('#').next().unwrap().trim();
        if row.is_empty() {
            continue;
        }
        if let Some(index) = row.strip_prefix("@Part") {
            part = index.parse().unwrap();
            continue;
        }
        let mut fields = row.split(';');
        let cells: [String; 5] = std::array::from_fn(|_| {
            fields
                .next()
                .unwrap()
                .split_whitespace()
                .map(|s| char::from_u32(u32::from_str_radix(s, 16).unwrap()).unwrap())
                .collect()
        });
        if part == 1 {
            let ch = cells[0].parse::<char>().unwrap();
            assert!(!std::mem::replace(&mut seen[ch as usize], true));
        }
        counts[part] += 1;
        for (j, text) in cells.iter().enumerate() {
            let (c, d) = check(text, line_no + 1);
            let k = if j < 3 { 1 } else { 3 };
            assert_eq!(c, cells[k], "NFC line {} column {}", line_no + 1, j + 1);
            assert_eq!(d, cells[k + 1], "NFD line {} column {}", line_no + 1, j + 1);
        }
    }
    assert_eq!(counts, [25, 16_894, 1628, 175]);
    let mut total = 0;
    let mut outside = 0;
    for ch in '\0'..=char::MAX {
        let p = properties(ch);
        assert_eq!(
            (p >> 2) as u8,
            reference::char::canonical_combining_class(ch)
        );
        let quick = match reference::is_nfc_quick(std::iter::once(ch)) {
            reference::IsNormalized::Yes => 0,
            reference::IsNormalized::No => 1,
            reference::IsNormalized::Maybe => MAYBE,
        };
        assert_eq!(p & 3, quick, "quick check for {ch:?}");
        let s = ch.to_string();
        let (c, d) = check(&s, total);
        if !seen[ch as usize] {
            assert_eq!(c, s);
            assert_eq!(d, s);
            outside += 1;
        }
        total += 1;
    }
    assert_eq!((total, outside), (1_112_064, 1_095_170));
}

const SEED: u64 = 0x5543_4439_0000_0001;

fn draw(state: &mut u64, modulus: usize) -> usize {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) % modulus as u64) as usize
}

#[test]
#[ignore = "million-sequence parity check for normalization changes and releases"]
fn mixed_sequences() {
    let mut marks = vec![];
    let mut maybe = vec![];
    for ch in '\0'..=char::MAX {
        if reference::char::canonical_combining_class(ch) != 0 {
            marks.push(ch);
        }
        if reference::is_nfc_quick(std::iter::once(ch)) == reference::IsNormalized::Maybe {
            maybe.push(ch);
        }
    }
    let jamo: Vec<_> = ('\u{1100}'..='\u{1112}')
        .chain('\u{1161}'..='\u{1175}')
        .chain('\u{11a8}'..='\u{11c2}')
        .collect();
    assert_eq!((marks.len(), maybe.len(), jamo.len()), (814, 110, 67));
    let starters = [
        'A',
        'x',
        '\u{c5}',
        '\u{915}',
        '\u{ac00}',
        '\u{d7a3}',
        '\u{20000}',
    ];
    let mut state = SEED;
    let mut s = String::new();
    eprintln!("SplitMix64 seed {SEED:#x}, zero-based case numbers");
    for case in 0..1_048_576 {
        let ordinary = 1 + draw(&mut state, 64);
        let len = match case % 1024 {
            1022 => 512,
            1023 => 4096,
            _ => ordinary,
        };
        s.clear();
        for _ in 0..len {
            let pool: &[char] = match draw(&mut state, 10) {
                0..=4 => &marks,
                5..=6 => &maybe,
                7..=8 => &jamo,
                _ => &starters,
            };
            s.push(pool[draw(&mut state, pool.len())]);
        }
        check(&s, case);
    }
}
