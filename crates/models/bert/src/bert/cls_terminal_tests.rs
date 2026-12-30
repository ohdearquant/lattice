use super::*;
use sha2::{Digest, Sha256};
use std::cell::RefCell;

#[derive(Default)]
pub(super) struct Trace {
    pub(super) picks: Vec<usize>,
    pub(super) products: Vec<(usize, usize, usize, bool)>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(super) fn observe(f: impl FnOnce(&mut Trace)) {
    TRACE.with_borrow_mut(|slot| {
        if let Some(trace) = slot {
            f(trace);
        }
    });
}

#[test]
fn compact_rows_keep_order_and_require_real_cls_tokens() {
    let mut hidden: Vec<_> = (0..40).map(|i| i as f32).collect();
    cls_terminal::gather(&mut hidden, &[0, 1, 12, 15, 20], 2);
    assert_eq!(hidden, [0., 1., 2., 3., 24., 25., 30., 31.]);
    let token = TokenizedInput {
        input_ids: vec![101, 102],
        attention_mask: vec![1, 1],
        token_type_ids: vec![0, 0],
        real_length: 2,
        pre_truncation_len: 2,
    };
    let mut inputs = vec![token; 17];
    let cu: Vec<_> = (0..=34).step_by(2).collect();
    for n in [0, 1, 16, 17] {
        assert_eq!(cls_terminal::admitted(&inputs[..n], &cu[..=n]), n == 17);
    }
    assert!(!cls_terminal::admitted(&inputs, &cu[..17]));
    for (ids, mask, types, length) in [
        (102, 1, 0, 2),
        (101, 0, 0, 2),
        (101, 1, 1, 2),
        (101, 1, 0, 0),
        (101, 1, 0, 513),
    ] {
        inputs[1].input_ids[0] = ids;
        inputs[1].attention_mask[0] = mask;
        inputs[1].token_type_ids[0] = types;
        inputs[1].real_length = length;
        assert!(!cls_terminal::admitted(&inputs, &cu));
    }
}

const FIRST_17: [usize; 17] = [
    12, 17, 24, 30, 38, 47, 60, 70, 87, 105, 12, 17, 25, 30, 40, 47, 59,
];

fn apple_silicon() -> bool {
    (std::env::consts::OS, std::env::consts::ARCH) == ("macos", "aarch64")
}

#[test]
fn selects_compact_only_on_apple_silicon_for_the_pinned_shape() {
    let mut cu = vec![0];
    let inputs = FIRST_17.map(|len| {
        cu.push(cu.last().unwrap() + len);
        let mut input_ids = vec![103; len];
        input_ids[0] = 101;
        input_ids[len - 1] = 102;
        TokenizedInput {
            input_ids,
            attention_mask: vec![1; len],
            token_type_ids: vec![0; len],
            real_length: len,
            pre_truncation_len: len,
        }
    });
    assert!(cls_terminal::admitted(&inputs, &cu));
    let selected =
        |pool, identified| cls_terminal::select(pool, &inputs, &cu, || identified).is_some();
    assert_eq!(selected(BertPooling::CLS, true), apple_silicon());
    assert!(!selected(BertPooling::Mean, true));
    assert!(!selected(BertPooling::CLS, false));
}

fn pinned_texts() -> Vec<String> {
    let words: Vec<_> = "river stone market window engine letter garden signal harbor winter
copper ledger bridge lantern meadow orbit packet violin tunnel candle forest
answer mirror saddle thread anchor button cellar dragon ember falcon glacier
hammer island jacket kettle ladder magnet needle oyster pillow quarry ribbon
salmon timber umbrella valley walnut yellow zipper barley cotton donkey eleven
fabric gravel hollow insect jungle"
        .split_ascii_whitespace()
        .collect();
    let lengths = [6, 11, 17, 24, 32, 41, 53, 64, 78, 96];
    let mut seed = 20261222_u32;
    (0..128)
        .map(|i| {
            let mut row = Vec::new();
            for _ in 0..lengths[i % lengths.len()] {
                seed = seed.wrapping_mul(1103515245).wrapping_add(12345) & 0x7fff_ffff;
                row.push(words[(seed >> 8) as usize % words.len()]);
            }
            format!("Row {i}: {}.", row.join(" "))
        })
        .collect()
}

fn check(model: &mut BertModel, texts: &[&str], eligible: bool) {
    let counts: Vec<_> = texts
        .iter()
        .map(|text| model.embedding_token_counts(text))
        .collect();
    let mut starts = Vec::new();
    let mut total = 0;
    for count in &counts {
        starts.push(total);
        total += count.embedded;
    }
    if texts.len() >= 17 {
        assert_eq!(
            counts[..17].iter().map(|c| c.embedded).collect::<Vec<_>>(),
            FIRST_17
        );
        assert_eq!(
            total,
            match texts.len() {
                17 => 720,
                32 => 1497,
                128 => 6166,
                _ => unreachable!(),
            }
        );
    }
    let compact = apple_silicon() && eligible;
    let report = model.load_report.take();
    TRACE.set(Some(Trace::default()));
    let full = model.encode_batch(texts).unwrap();
    let reference = TRACE.take().unwrap();
    assert!(reference.picks.is_empty());
    assert_eq!(
        reference.products,
        [(total, 384, 1536, false), (total, 1536, 384, false)].repeat(12)
    );
    model.load_report = report;
    TRACE.set(Some(Trace::default()));
    let mut actual_counts = Vec::new();
    let actual = model
        .encode_batch_reporting(texts, |count| {
            actual_counts.push(count);
            Ok(())
        })
        .unwrap();
    let trace = TRACE.take().unwrap();
    assert_eq!(actual_counts, counts);
    assert_eq!(
        trace.picks.as_slice(),
        if compact { starts.as_slice() } else { &[] },
        "CLS sources"
    );
    assert_eq!(trace.products.len(), 24);
    for (layer, pair) in trace.products.chunks_exact(2).enumerate() {
        let m = if compact && layer == 11 {
            texts.len()
        } else {
            total
        };
        assert_eq!(
            pair,
            [(m, 384, 1536, false), (m, 1536, 384, false)],
            "FFN layer {layer}, tokens {total}"
        );
    }
    assert_eq!(full.len(), texts.len());
    assert_eq!(actual.len(), texts.len(), "output rows");
    for (row, (a, b)) in full.iter().zip(&actual).enumerate() {
        assert_eq!((a.len(), b.len()), (384, 384));
        for (col, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(x.is_finite() && y.is_finite());
            assert_eq!(x.to_bits(), y.to_bits(), "normalized row {row} col {col}");
        }
    }
}

#[test]
#[ignore = "requires the pinned BGE-small-en-v1.5 directory in LATTICE_INFERENCE_MODEL_DIR"]
fn terminal_cls_matches_full_packed_rows_bitwise() {
    let dir = std::env::var_os("LATTICE_INFERENCE_MODEL_DIR").unwrap();
    assert!(Path::new(&dir).is_absolute());
    let mut model = BertModel::from_directory_with_report(Path::new(&dir)).unwrap();
    assert!(cls_terminal::identified(&model));
    model.set_pooling(BertPooling::CLS);
    let batch = pinned_texts();
    let rows: Vec<_> = batch.iter().map(String::as_str).collect();
    let samples = [
        "one",
        "blue sky",
        "Café 東京",
        "one",
        "A longer line of plain text.",
        "词向量",
        "🌎",
    ];
    let limits = [509, 510, 511].map(|n| vec!["a"; n].join(" "));
    let limits = limits.each_ref().map(String::as_str);
    let query = "Represent this sentence for searching relevant passages: ";
    let groups = [
        ("fixed-1", "generic", "", &samples[..1]),
        ("pair-32", "generic", "", &rows[..32]),
        ("pair-128", "generic", "", rows.as_slice()),
        ("limits", "generic", "", &limits[..]),
        ("repeats", "generic", "", &samples[..]),
        ("query", "query", query, &samples[..4]),
        ("passage", "passage", "", &samples[..4]),
    ];
    let mut bytes = serde_json::to_vec(&groups).unwrap();
    bytes.push(b'\n');
    assert_eq!(bytes.len(), 51_342);
    assert_eq!(
        lattice_inference_core::hex_lower(&Sha256::digest(bytes)),
        "5c68b171a863986704898a9e5fc9e79cae2488bcbe674a49cb7bc86530b0a8dc"
    );
    for (_, _, prefix, texts) in groups {
        let inputs: Vec<_> = texts.iter().map(|s| format!("{prefix}{s}")).collect();
        let batch: Vec<_> = inputs.iter().map(String::as_str).collect();
        check(&mut model, &batch, matches!(batch.len(), 32 | 128));
    }
    for n in [1, 16, 17] {
        check(&mut model, &rows[..n], n == 17);
    }
    model.set_pooling(BertPooling::Mean);
    check(&mut model, &rows[..17], false);
    model.set_pooling(BertPooling::CLS);
    model.limit_input_tokens(511).unwrap();
    check(&mut model, &rows[..17], false);
}
