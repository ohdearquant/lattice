use super::*;
use crate::Tokenizer;
use crate::bpe::merge;

/// The test-only end-of-word marker of the Sennrich fixtures, the first id after the
/// bytes; learned ids start one later.
const MARKER: u32 = FIRST_MERGE_ID;

fn marked_fitter(words: &[(&str, u64)]) -> Fitter {
    let mut symbols = byte_symbols();
    symbols.push(b"</w>".to_vec());
    let (ids, freqs): (Vec<Vec<u32>>, Vec<u64>) = words
        .iter()
        .map(|(word, freq)| {
            let mut ids: Vec<u32> = word.bytes().map(byte_id).collect();
            ids.push(MARKER);
            (ids, *freq)
        })
        .unzip();
    Fitter::new(symbols, HashSet::new(), ids, freqs).expect("fixture fits")
}

fn plain_fitter(words: &[(&str, u64)]) -> Fitter {
    let (ids, freqs): (Vec<Vec<u32>>, Vec<u64>) = words
        .iter()
        .map(|(word, freq)| (word.bytes().map(byte_id).collect(), *freq))
        .unzip();
    Fitter::new(byte_symbols(), HashSet::new(), ids, freqs).expect("fixture fits")
}

fn text(fitter: &Fitter, id: u32) -> String {
    String::from_utf8_lossy(&fitter.symbols[id as usize]).into_owned()
}

/// Every tracked pair counted from scratch over the current words.
fn recount(fitter: &Fitter) -> HashMap<(u32, u32), u64> {
    let mut counts = HashMap::new();
    for (word, &freq) in fitter.words.iter().zip(&fitter.freqs) {
        for pair in word.windows(2) {
            let key = (pair[0], pair[1]);
            if fitter.tracks(key) {
                *counts.entry(key).or_insert(0) += freq;
            }
        }
    }
    counts
}

fn assert_counts_match(fitter: &Fitter, step: usize) {
    let live: HashMap<(u32, u32), u64> = fitter
        .pairs
        .iter()
        .map(|(&key, stat)| (key, stat.count))
        .collect();
    assert_eq!(
        live,
        recount(fitter),
        "pair counts drifted after step {step}"
    );
    assert_eq!(
        fitter.order.len(),
        fitter.pairs.len(),
        "order size after step {step}"
    );
    for &(Reverse(count), a, b) in &fitter.order {
        assert_eq!(
            fitter.pairs[&(a, b)].count,
            count,
            "order key after step {step}"
        );
    }
}

/// Run to exhaustion, recounting after every step, and return the learned spellings.
fn run_checked(fitter: &mut Fitter) -> Vec<(String, String, u64)> {
    assert_counts_match(fitter, 0);
    let mut learned = Vec::new();
    while let Some((a, b, count)) = fitter.step().expect("step") {
        learned.push((text(fitter, a), text(fitter, b), count));
        assert_counts_match(fitter, learned.len());
    }
    learned
}

fn corpus() -> Vec<String> {
    const WORDS: [&str; 24] = [
        "the",
        "lower",
        "newest",
        "widest",
        "low",
        "tokenizer",
        "merges",
        "bytes",
        "pair",
        "count",
        "order",
        "Every",
        "document",
        "is",
        "counted",
        "once",
        "and",
        "then",
        "learned",
        "in",
        "a",
        "fixed",
        "sequence",
        "2026",
    ];
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut documents = Vec::new();
    for _ in 0..40 {
        let mut document = String::new();
        for position in 0..30 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            if position > 0 {
                document.push_str(if state.is_multiple_of(11) {
                    ",\n  "
                } else {
                    " "
                });
            }
            document.push_str(WORDS[(state >> 33) as usize % WORDS.len()]);
        }
        document.push_str(".\n");
        documents.push(document);
    }
    documents
}

fn trained(vocab_size: u32) -> String {
    let documents = corpus();
    train_bpe(
        documents.iter().map(String::as_str),
        vocab_size,
        SpecialTokens::v1(),
    )
    .expect("the corpus fits")
}

#[test]
fn sennrich_fixture_learns_merges_in_the_specified_order() {
    let mut fitter = marked_fitter(&[("low", 5), ("lower", 2), ("newest", 6), ("widest", 3)]);
    assert_counts_match(&fitter, 0);
    let expected = [
        ("e", "s", 9),
        ("t", "</w>", 9),
        ("es", "t</w>", 9),
        ("l", "o", 7),
        ("lo", "w", 7),
        ("e", "w", 6),
        ("n", "ew", 6),
        ("new", "est</w>", 6),
        ("low", "</w>", 5),
        ("d", "est</w>", 3),
    ];
    for (step, (left, right, count)) in expected.into_iter().enumerate() {
        let (a, b, got) = fitter.step().expect("step").expect("a pair is left");
        assert_eq!(
            (text(&fitter, a).as_str(), text(&fitter, b).as_str(), got),
            (left, right, count),
            "merge {step}"
        );
        assert_eq!(fitter.symbols.len() as u32, MARKER + 2 + step as u32);
        assert_counts_match(&fitter, step + 1);
    }
}

#[test]
fn sennrich_figure_one_ranks_replay_to_the_published_segmentation() {
    let ranks = merge::build_ranks(
        [("r", "#"), ("l", "o"), ("lo", "w"), ("e", "r#")]
            .into_iter()
            .map(|(left, right)| (left.to_owned(), right.to_owned()))
            .collect(),
    );
    let symbols = ["l", "o", "w", "e", "r", "#"].map(str::to_owned);
    assert_eq!(merge::apply(&ranks, symbols), ["low", "er#"]);
}

#[test]
fn an_overlapping_run_counts_every_start_and_merges_once_per_pair() {
    let mut fitter = plain_fitter(&[("aaa", 1)]);
    let a = byte_id(b'a');
    assert_eq!(fitter.pairs[&(a, a)].count, 2);
    let (left, right, count) = fitter.step().expect("step").expect("a pair is left");
    assert_eq!((left, right, count), (a, a, 2));
    assert_eq!(fitter.words[0], [FIRST_MERGE_ID, a]);
    assert_counts_match(&fitter, 1);
}

#[test]
fn generated_tie_and_overlap_fixtures_keep_exact_counts_at_every_step() {
    let fixed = [
        ("aaaa", 3),
        ("aaab", 2),
        ("abab", 4),
        ("baaa", 1),
        ("bbbb", 2),
        ("abba", 4),
        ("ba", 4),
    ];
    run_checked(&mut plain_fitter(&fixed));

    let mut state: u64 = 7;
    let mut words = Vec::new();
    for _ in 0..200 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let len = 1 + (state >> 60) as usize % 9;
        let word: String = (0..len)
            .map(|i| char::from(b"abc"[((state >> (2 * i + 3)) % 3) as usize]))
            .collect();
        words.push((word, 1 + (state >> 40) % 5));
    }
    let borrowed: Vec<(&str, u64)> = words.iter().map(|(w, f)| (w.as_str(), *f)).collect();
    let learned = run_checked(&mut plain_fitter(&borrowed));
    assert!(!learned.is_empty());
}

#[test]
fn no_learned_entry_is_longer_than_the_cap() {
    let long = "a".repeat(600);
    let mut fitter = plain_fitter(&[(long.as_str(), 1)]);
    run_checked(&mut fitter);
    let longest = fitter.symbols.iter().map(Vec::len).max().unwrap_or(0);
    assert_eq!(longest, MAX_SYMBOL_BYTES);
    let rebuilt: Vec<u8> = fitter.words[0]
        .iter()
        .flat_map(|&id| fitter.symbols[id as usize].iter().copied())
        .collect();
    assert_eq!(rebuilt, long.as_bytes());
}

#[test]
fn a_pair_spelling_an_existing_entry_is_skipped() {
    let mut symbols = byte_symbols();
    symbols.push(b"bc".to_vec());
    let (a, b, c, bc) = (byte_id(b'a'), byte_id(b'b'), byte_id(b'c'), FIRST_MERGE_ID);
    let mut fitter = Fitter::new(
        symbols,
        HashSet::new(),
        vec![vec![a, b, c], vec![a, bc]],
        vec![5, 3],
    )
    .expect("fixture fits");
    assert_eq!(fitter.step().expect("step"), Some((a, b, 5)));
    assert_eq!(
        fitter.step().expect("step"),
        Some((FIRST_MERGE_ID + 1, c, 5))
    );
    assert_eq!(
        fitter.step().expect("step"),
        None,
        "a + bc spells abc again"
    );
    assert_eq!(fitter.merges.len(), 2);
}

#[test]
fn a_pair_spelling_a_control_name_is_skipped() {
    let (a, b) = (byte_id(b'a'), byte_id(b'b'));
    let reserved = HashSet::from([b"ab".to_vec()]);
    let mut fitter = Fitter::new(
        byte_symbols(),
        reserved,
        vec![vec![a, b], vec![b, a]],
        vec![5, 1],
    )
    .expect("fixture fits");
    assert_eq!(fitter.step().expect("step"), Some((b, a, 1)));
    assert_eq!(fitter.step().expect("step"), None);
}

#[test]
fn the_written_file_loads_and_round_trips_hard_text() {
    let json = trained(320);
    assert!(json.ends_with("}\n") && !json.ends_with("\n\n"));
    assert!(!json.starts_with('\u{feff}'));
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(&json).expect("loads");
    assert_eq!(tokenizer.vocab_size(), 320);

    let nines = "9".repeat(5_000);
    let samples = [
        "",
        "the lower newest widest",
        "   leading spaces",
        "line one\r\nline two\n\n",
        "\t\tindented\ttabs ",
        "nul\0inside",
        "a \"quote\" and a back\\slash",
        "e\u{301} and \u{e9}",
        "\u{202e}bidi\u{202c} \u{fffd} \u{ffff} \u{10ffff}",
        "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467} family",
        "\u{4e2d}\u{6587}\u{5b57}\u{7b26}",
        "mixed 12a34 \u{0663}\u{0664} 5.6",
        "<|endoftext|><pad><bos><unk>",
        "<|endoftext|><|endoftext|>",
        nines.as_str(),
    ];
    for sample in samples {
        let ids = tokenizer
            .encode_ordinary(sample)
            .expect("ordinary text encodes");
        assert!(
            ids.iter().all(|&id| (4..320).contains(&id)),
            "{sample:?} produced a control or out-of-range id: {ids:?}"
        );
        assert_eq!(
            tokenizer.decode(&ids).as_deref(),
            Some(sample),
            "{sample:?}"
        );
    }
    assert_eq!(
        tokenizer.encode_ordinary("e\u{301}").expect("encodes"),
        [105, 208, 133]
    );
    assert_eq!(
        tokenizer.encode_ordinary(&nines).expect("encodes"),
        vec![61; 5_000],
        "each digit is its own piece and the encoding is not truncated"
    );
}

#[test]
fn ordinary_encoding_refuses_ids_that_do_not_spell_the_input() {
    let json = trained(280).replacen(r#""normalizer":null"#, r#""normalizer":{"type":"NFC"}"#, 1);
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(&json).expect("an NFC file loads");
    assert!(tokenizer.encode_ordinary("\u{e9}").is_ok());
    assert!(
        tokenizer.encode_ordinary("e\u{301}").is_err(),
        "NFC composes the input, so its ids spell different bytes"
    );
}

#[test]
fn every_byte_keeps_its_own_entry() {
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(&trained(280)).expect("loads");
    for byte in 0..=255u8 {
        assert_eq!(
            tokenizer.token_bytes_for_id(byte_id(byte)),
            Some(vec![byte]),
            "byte {byte}"
        );
    }
    for control in 0..4 {
        assert_eq!(
            tokenizer.token_bytes_for_id(control),
            None,
            "control {control}"
        );
    }
}

#[test]
fn ingestion_order_does_not_change_the_file() {
    let documents = corpus();
    let forward = train_bpe(
        documents.iter().map(String::as_str),
        330,
        SpecialTokens::v1(),
    )
    .expect("fits");
    let reversed = train_bpe(
        documents.iter().rev().map(String::as_str),
        330,
        SpecialTokens::v1(),
    )
    .expect("fits");
    assert_eq!(forward, reversed);

    let mut trainer = BpeTrainer::new(330, SpecialTokens::v1()).expect("trainer");
    for document in documents.iter().rev() {
        trainer.observe(document).expect("counts");
    }
    assert_eq!(trainer.finish().expect("fits"), forward);
}

#[test]
fn the_written_file_is_canonical_and_names_its_controls() {
    let json = trained(300);
    assert_eq!(check_byte_bpe_v1(&json), Ok(SpecialTokens::v1()));
    assert!(json.starts_with(
        r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":0,"content":"<pad>","#
    ));
    assert!(json.contains(r#""vocab":{"<pad>":0,"<bos>":1,"<|endoftext|>":2,"<unk>":3,"Ā":4,"#));
    assert!(json.contains(r#""Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?"#));
}

fn first_merge(json: &str) -> &str {
    let start = json.find(r#""merges":["#).expect("merges") + r#""merges":["#.len();
    let end = start + json[start..].find(']').expect("merge end") + 1;
    &json[start..end]
}

fn assert_invalid(text: &str, needle: &str) {
    match check_byte_bpe_v1(text) {
        Err(TrainError::InvalidFile(reason)) => {
            assert!(reason.contains(needle), "{reason:?} lacks {needle:?}");
        }
        other => panic!("expected InvalidFile containing {needle:?}, got {other:?}"),
    }
}

#[test]
fn the_file_check_rejects_every_departure_from_the_recipe() {
    let json = trained(300);
    let differs = "differs from the canonical text";
    for (from, to) in [
        (r#""byte_fallback":false"#, r#""byte_fallback":true"#),
        (r#""normalizer":null"#, r#""normalizer":{"type":"NFC"}"#),
        (r#""add_prefix_space":false"#, r#""add_prefix_space":true"#),
        (r#""special":true"#, r#""special":false"#),
        (r#""unk_token":null"#, r#""unk_token":"<unk>""#),
        (r#","Ā":4"#, ""),
    ] {
        assert!(json.contains(from), "{from}");
        assert_invalid(&json.replacen(from, to, 1), differs);
    }
    assert_invalid(json.trim_end_matches('\n'), differs);
    assert_invalid(&format!("{json}\n"), differs);

    let merge = first_merge(&json);
    let repeated = json.replacen("]]}}\n", &format!("],{merge}]}}}}\n"), 1);
    assert_invalid(&repeated, "spells an existing entry");
    let flat = merge.trim_matches(['[', ']']).replacen(r#"",""#, " ", 1);
    assert_invalid(&json.replacen(merge, &flat, 1), "not a two-string array");
}

#[test]
fn the_file_check_rejects_future_parents_and_overlong_entries() {
    let table = bytes_to_unicode();
    let special = SpecialTokens::v1();
    let (a, b, c) = (byte_id(b'a'), byte_id(b'b'), byte_id(b'c'));

    let mut symbols = byte_symbols();
    symbols.push(b"abc".to_vec());
    symbols.push(b"bc".to_vec());
    let future = write_json(
        &special,
        &symbols,
        &[(a, FIRST_MERGE_ID + 1), (b, c)],
        &table,
    );
    assert_invalid(&future, "which is not an earlier entry");

    let mut symbols = byte_symbols();
    let mut merges = Vec::new();
    let mut last = byte_id(b'a');
    for doubling in 1..=9 {
        symbols.push(vec![b'a'; 1 << doubling]);
        merges.push((last, last));
        last = FIRST_MERGE_ID + doubling - 1;
    }
    let overlong = write_json(&special, &symbols, &merges, &table);
    assert_invalid(&overlong, "more than 256");
}

#[test]
fn fits_refuse_bad_settings_and_short_corpora() {
    assert_eq!(
        BpeTrainer::new(259, SpecialTokens::v1()).err(),
        Some(TrainError::VocabTooSmall { vocab_size: 259 })
    );
    for special in [
        SpecialTokens {
            pad: String::new(),
            ..SpecialTokens::v1()
        },
        SpecialTokens {
            bos: "<pad>".into(),
            ..SpecialTokens::v1()
        },
        SpecialTokens {
            unk: "a".into(),
            ..SpecialTokens::v1()
        },
    ] {
        assert!(matches!(
            BpeTrainer::new(300, special),
            Err(TrainError::BadSpecialTokens(_))
        ));
    }
    assert_eq!(
        train_bpe(["ab"].into_iter(), 262, SpecialTokens::v1()),
        Err(TrainError::Exhausted {
            learned: 1,
            wanted: 2
        })
    );
    assert!(train_bpe(std::iter::empty(), 260, SpecialTokens::v1()).is_ok());
}

#[test]
fn json_strings_escape_quote_backslash_and_controls_only() {
    let mut out = String::new();
    push_json_string(&mut out, "a\"b\\c\u{1}\u{1f}\u{7f}\u{e9}");
    assert_eq!(out, "\"a\\\"b\\\\c\\u0001\\u001f\u{7f}\u{e9}\"");
}
