use super::*;
use tokenizer::{MARKS, MERGES, RIGHT, SHIFT};

const RULES: &[(u32, u32, u32)] = &[
    (5, 5, 20),
    (6, 7, 21),
    (5, 21, 22),
    (20, 5, 23),
    (20, 20, 24),
    (8, 5, 25),
    (7, 20, 26),
    (5, 6, 27),
    (6, 5, 28),
    (27, 7, 22),
];

fn tables() -> Tables {
    let mut starts = vec![0; WORDS + 1];
    let mut pairs = Vec::new();
    for left in 0..=28 {
        let offset = pairs.len();
        starts[left] = offset as u32;
        for (r, &(a, b, out)) in RULES.iter().enumerate() {
            if a as usize == left {
                pairs.push((u64::from(b) << RIGHT) | ((r as u64) << SHIFT) | u64::from(out));
            }
        }
        pairs[offset..].sort_unstable();
    }
    starts[29..].fill(pairs.len() as u32);
    let alphabet = "abc▁"
        .chars()
        .enumerate()
        .map(|(i, c)| ((c as u64) << SHIFT) | (i as u64 + 5))
        .collect();
    Tables {
        alphabet,
        bytes: (1000..1256).collect(),
        starts,
        pairs,
    }
}

fn reference(mut v: Vec<u32>) -> Vec<u32> {
    loop {
        let best = v
            .windows(2)
            .enumerate()
            .filter_map(|(i, pair)| {
                RULES
                    .iter()
                    .enumerate()
                    .find(|&(_, &(a, b, _))| pair == [a, b])
                    .map(|(r, &(_, _, id))| (r, i, id))
            })
            .min();
        let Some((_, i, id)) = best else {
            break;
        };
        v[i] = id;
        v.remove(i + 1);
    }
    let mut out = vec![2];
    out.extend(v);
    out.push(1);
    out
}

#[test]
fn adjacent_and_overlapping_merges_match_full_rescans() {
    let t = tables();
    for n in 0..=7 {
        for mut code in 0..4usize.pow(n) {
            let mut text = String::new();
            let mut input = Vec::new();
            for _ in 0..n {
                let k = code % 4;
                text.push(['a', 'b', 'c', ' '][k]);
                input.push(5 + k as u32);
                code /= 4;
            }
            let out = t.pieces(&text);
            assert_eq!(out.ids, reference(input), "{text:?}");
            assert_eq!(out.count, out.ids.len());
        }
    }
}

#[test]
fn literal_marks_cut_merges_and_bytes_stay_in_order() {
    let t = tables();
    for (name, id) in MARKS {
        let s = format!("a{name}{name}a");
        assert_eq!(t.pieces(&s).ids, [2, 5, id, id, 5, 1]);
    }
    assert_eq!(t.pieces(" a▁a").ids, [2, 25, 25, 1]);
    for s in ["<|tool", "<|Turn>", "\0", "形🙂", "\t\n\r", "\u{10ffff}"] {
        let mut expected = vec![2];
        expected.extend(s.bytes().map(|b| 1000 + u32::from(b)));
        expected.push(1);
        assert_eq!(t.pieces(s).ids, expected, "{s:?}");
    }
}

#[test]
fn counts_include_marks_beyond_the_limit() {
    let t = tables();
    for n in [MAX_PIECES - 2, MAX_PIECES - 1, 3 * MAX_PIECES] {
        let p = t.pieces(&"<pad>".repeat(n));
        assert_eq!(p.count, n + 2);
        assert_eq!(p.ids.len(), (n + 2).min(MAX_PIECES));
        assert_eq!(p.ids.last() == Some(&1), n + 2 <= MAX_PIECES);
    }
    let p = t.pieces(&"a".repeat(4 * MAX_PIECES));
    assert_eq!(p.count, MAX_PIECES + 2);
}

#[test]
fn refuses_bad_offsets_ranks_alphabet_and_fallback() {
    let mut t = tables();
    assert!(t.check().is_err());
    t.starts.fill(MERGES as u32);
    t.starts[0] = 0;
    t.starts[1] = WORDS as u32;
    t.pairs = (0..MERGES as u64)
        .map(|r| ((r % WORDS as u64) << RIGHT) | (r << SHIFT))
        .collect();
    t.check().unwrap();
    t.starts[1] = u32::MAX;
    assert!(t.check().is_err());
    t.starts[1] = WORDS as u32;
    let saved = t.pairs[1];
    t.pairs[1] = 1 << RIGHT;
    assert!(t.check().is_err());
    t.pairs[1] = 1 << SHIFT;
    assert!(t.check().is_err());
    t.pairs[1] = saved;
    t.bytes[42] = WORDS as u32;
    assert!(t.check().is_err());
    t.bytes[42] = 1042;
    t.alphabet[1] = t.alphabet[0];
    assert!(t.check().is_err());
}

#[test]
fn scale_selected_rows_exactly_once_and_check_ids_before_access() {
    let mut data = vec![0; 2 * W * 2];
    data[2 * W..][..2].copy_from_slice(&0x3f80u16.to_le_bytes());
    data[2 * W - 2..2 * W].copy_from_slice(&0xbf80u16.to_le_bytes());
    let words = Words::Snapshot(data);
    let rows = scaled_rows(&words, &[1, 0, 1]).unwrap();
    assert_eq!(rows.len(), 3 * W);
    assert_eq!(rows[0], (W as f32).sqrt());
    assert_eq!(rows[2 * W - 1], -rows[0]);
    assert_eq!(rows[2 * W], rows[0]);
    assert!(scaled_rows(&words, &[0]).is_err());
    assert!(scaled_rows(&words, &[0, WORDS as u32]).is_err());
    assert!(scaled_rows(&words, &vec![0; MAX_PIECES + 1]).is_err());
}

#[test]
fn model_label_and_sources_match_the_published_pair() {
    let p = pin(123, [9; 32]);
    assert_eq!((p.bytes, p.sha256, p.dimension), (123, [9; 32], 512));
    assert_eq!(p.query_prefix, "task: search result | query: ");
    assert_eq!(p.passage_prefix, "title: none | text: ");
    assert_eq!(
        file::sources(),
        concat!(
            "model.safetensors sha256=197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79\n",
            "tokenizer.json sha256=4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"
        )
    );
}
