use super::decode;
use ::base64::{Engine as _, engine::general_purpose::STANDARD};

fn compare(text: &str) -> bool {
    let mut ours = vec![7];
    let accepted = decode(text, &mut ours).is_ok();
    let reference = STANDARD.decode(text);
    assert_eq!(accepted, reference.is_ok(), "{text:?}");
    if let Ok(reference) = reference {
        assert_eq!(ours[1..], reference, "{text:?}");
    }
    accepted
}

#[test]
fn short_strings_are_accepted_and_refused_like_the_reference() {
    // First and last value of each run, both padding cases, the URL alphabet, space and newline.
    let symbols = b"ABQgwZaz09+/=-_ \n";
    let (mut accepted, mut refused) = (0, 0);
    for len in 0..=5_u32 {
        for mut n in 0..symbols.len().pow(len) {
            let text: String = (0..len)
                .map(|_| {
                    let symbol = symbols[n % symbols.len()];
                    n /= symbols.len();
                    char::from(symbol)
                })
                .collect();
            if compare(&text) {
                accepted += 1;
            } else {
                refused += 1;
            }
        }
    }
    assert!(
        accepted > 20_000 && refused > 1_000_000,
        "{accepted} {refused}"
    );
}

#[test]
fn padding_is_accepted_only_at_the_end() {
    for text in [
        "QQ==", "QUI=", "QUJD", "QUJDQQ==", "QQ==QUJD", "QUI=QUJD", "====", "A===", "QUJD====",
        "QUJD=", "QR==", "QUJ=", "é===",
    ] {
        compare(text);
    }
}

#[test]
fn every_symbol_and_every_byte_round_trips() {
    for symbol in 0..=127_u8 {
        compare(&format!("{0}A{0}A", char::from(symbol)));
        compare(&format!("A{0}A{0}", char::from(symbol)));
        compare(&format!("A{}==", char::from(symbol)));
        compare(&format!("AA{}=", char::from(symbol)));
    }
    for first in 0..=255_u8 {
        for second in 0..=255_u8 {
            assert!(compare(&STANDARD.encode([first, second])));
        }
        assert!(compare(&STANDARD.encode([first])));
    }
    let mut seed = 5_u32;
    let long: Vec<u8> = (0..100_000)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        })
        .collect();
    for len in [long.len() - 2, long.len() - 1, long.len()] {
        assert!(compare(&STANDARD.encode(&long[..len])));
    }
}
