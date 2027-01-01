use super::clusters;
use unicode_segmentation::UnicodeSegmentation;

fn assert_same(text: &str) {
    assert!(
        clusters(text).eq(text.graphemes(true)),
        "{:?} for {}",
        clusters(text).collect::<Vec<_>>(),
        text.escape_unicode()
    );
}

/// Two or more characters of each class.
const SAMPLES: [char; 38] = [
    'a',
    ' ',
    '\0',
    '\t',
    '\r',
    '\n',
    '\u{85}',
    '\u{feff}',
    '\u{e0001}',
    '中',
    '\u{301}',
    '\u{e0100}',
    '\u{600}',
    '\u{110bd}',
    '\u{903}',
    '\u{e33}',
    '\u{200d}',
    '\u{200c}',
    '©',
    '\u{1f600}',
    '\u{1f3fb}',
    'क',
    'ক',
    '\u{94d}',
    '\u{9cd}',
    '\u{11f42}',
    '\u{1100}',
    '\u{a960}',
    '\u{1161}',
    '\u{d7b0}',
    '\u{11a8}',
    '\u{d7cb}',
    '가',
    '각',
    '\u{1f1e6}',
    '\u{1f1ff}',
    '\u{93c}',
    '\u{2f800}',
];

#[test]
fn clusters_match_the_reference_on_every_class_sequence() {
    assert_same("");
    let mut text = String::new();
    for a in SAMPLES {
        for b in SAMPLES {
            for c in SAMPLES {
                text.clear();
                text.extend([a, b, c]);
                assert_same(&text);
            }
        }
    }
}

#[test]
fn clusters_match_the_reference_on_long_mixed_text() {
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut text = String::new();
    for _ in 0..20_000 {
        text.clear();
        for _ in 0..24 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            text.push(SAMPLES[(seed >> 32) as usize % SAMPLES.len()]);
        }
        assert_same(&text);
    }
}

#[test]
fn every_scalar_has_the_reference_class() {
    let mut text = String::new();
    for c in '\0'..=char::MAX {
        // Each line puts the scalar where another class would move a boundary.
        text.clear();
        text.extend(['a', c, 'a', '\n']);
        text.extend(['क', c, 'क', '\n', 'क', '\u{94d}', c, 'क', '\n']);
        text.extend(['©', c, '\u{200d}', '©', '\n', '©', '\u{200d}', c, '\n']);
        text.extend(['\u{1f1e6}', c, '\u{1f1e6}', '\n']);
        text.extend(['\u{1100}', c, '\u{1161}', c, '\u{11a8}', c, '\n']);
        assert_same(&text);
    }
}
