use crate::file::widen;
use crate::forward::{Shape, layers};
use crate::kernels::{Output, PANEL, Rows, gelu, product, weigh, weigh_turned};
use crate::lanes::{Lanes, Plain, forward};
use crate::write::{Dense, Layer, Parts, narrow, write};
use crate::{Encoder, Error, MAX_PIECES, Role, Tokenizer};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;

#[cfg(target_arch = "aarch64")]
type Fast = crate::lanes::Neon<false>;
#[cfg(not(target_arch = "aarch64"))]
type Fast = Plain;

/// A head is two panels wide, as in the published model.
const SHAPE: Shape = Shape {
    width: 64,
    layers: 2,
    heads: 2,
    feed_forward: 48,
    eps: 1e-12,
};

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|x| x.to_bits()).collect()
}

fn digest(values: impl IntoIterator<Item = u32>) -> u64 {
    values.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, x| {
        (hash ^ u64::from(x)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Values from -1 to 1 that are the same on every machine and exact in half precision.
struct Noise(u32);

impl Noise {
    fn values(&mut self, count: usize) -> Vec<f32> {
        (0..count)
            .map(|_| {
                self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (self.0 >> 21) as f32 / 1024.0 - 1.0
            })
            .collect()
    }
}

const PIECES: [&str; 11] = [
    "<s>",
    "<pad>",
    "</s>",
    "<unk>",
    "\u{2581}",
    "a",
    "b",
    "ab",
    "\u{2581}a",
    ":",
    "é",
];

fn small_model() -> Vec<u8> {
    write_small_model(|_| {}).unwrap()
}

/// The bytes of a small model with random weights, after `edit` has changed its parts.
fn write_small_model(edit: impl FnOnce(&mut Parts<'_>)) -> std::io::Result<Vec<u8>> {
    let mut noise = Noise(7);
    let (width, wide) = (SHAPE.width, SHAPE.feed_forward);
    let values = noise.values(SHAPE.weights() - 2 * width);
    let mut rest = values.as_slice();
    let mut take = |count| {
        let (head, tail) = rest.split_at(count);
        rest = tail;
        head
    };
    let mut dense = |inputs, outputs| Dense {
        weight: take(inputs * outputs),
        bias: take(outputs),
    };
    let layers: Vec<_> = (0..SHAPE.layers)
        .map(|_| {
            let [query, key, value, output] = [(); 4].map(|()| dense(width, width));
            let (up, down) = (dense(width, wide), dense(wide, width));
            let [first, second] = [(); 2].map(|()| dense(1, width));
            Layer {
                query,
                key,
                value,
                output,
                attention_norm: [first.weight, first.bias],
                up,
                down,
                output_norm: [second.weight, second.bias],
            }
        })
        .collect();

    assert!(rest.is_empty());

    // Every beginning of a piece is one node of the trie.
    let mut nodes = BTreeMap::from([(&b""[..], u32::MAX)]);
    for piece in PIECES {
        for end in 1..=piece.len() {
            nodes.entry(&piece.as_bytes()[..end]).or_insert(u32::MAX);
        }
    }
    for (id, piece) in PIECES.iter().enumerate() {
        nodes.insert(piece.as_bytes(), id as u32);
    }
    let (mut child_start, mut edge_byte, mut edge_child) = (vec![0], vec![], vec![]);
    for node in nodes.keys() {
        for (child, path) in nodes.keys().enumerate() {
            if let Some((byte, parent)) = path.split_last()
                && parent == *node
            {
                edge_byte.push(*byte);
                edge_child.push(child as u32);
            }
        }
        child_start.push(edge_byte.len() as u32);
    }
    let terminal: Vec<u32> = nodes.into_values().collect();
    let scores: Vec<f32> = (0..PIECES.len()).map(|id| -(id as f32)).collect();

    let norm = noise.values(2 * width);
    let mut words = noise.values(PIECES.len() * width);
    words[0] = 0.25;
    let mut parts = Parts {
        space: "small mean l2",
        sources: "noise",
        query_prefix: "a: ",
        passage_prefix: "b: ",
        width,
        heads: SHAPE.heads,
        feed_forward: wide,
        eps: SHAPE.eps,
        words: &words,
        positions: &noise.values(512 * width),
        embedding_norm: [&norm[..width], &norm[width..]],
        layers,
        tokenizer: Tokenizer {
            units: &[0],
            pool: "x\0",
            classes: &[[0x300, 0x36f, 1]],
            child_start: &child_start,
            edge_byte: &edge_byte,
            edge_child: &edge_child,
            terminal: &terminal,
            scores: &scores,
            added: &[("<pad>".into(), 1)],
            min_score: -10.0,
            bos: 0,
            eos: 2,
            unk: 3,
        },
    };
    edit(&mut parts);
    let mut bytes = Vec::new();
    let result = write(&parts, &mut bytes);
    assert!(result.is_ok() || bytes.is_empty());
    result.map(|()| bytes)
}

/// `values` with another first value.
fn with_first(first: f32, values: &[f32]) -> &'static [f32] {
    let mut values = values.to_vec();
    values[0] = first;
    values.leak()
}

fn file(bytes: &[u8]) -> File {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let name = format!(
        "lattice-encoder-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    );
    let path = std::env::temp_dir().join(name);
    let mut file = File::options()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    std::fs::remove_file(path).unwrap();
    file.write_all(bytes).unwrap();
    file
}

fn small_encoder() -> Encoder {
    Encoder::open(file(&small_model())).unwrap()
}

/// Why a file is refused that has these bytes and then a hole of `more` bytes, which takes no space
/// on the disk.
fn refused(bytes: &[u8], more: u64) -> &'static str {
    let file = file(bytes);
    file.set_len(bytes.len() as u64 + more).unwrap();
    match Encoder::open(file) {
        Err(Error::File(what)) => what,
        Err(error) => panic!("{error}"),
        Ok(_) => panic!("opened"),
    }
}

const REPLACEMENT: &str = "a replacement is too long";
const RANGES: &str = "the character ranges are not in order";
const TRIE: &str = "the piece trie is not in order or deeper than 255 bytes";

#[test]
fn the_crate_has_no_dependency() {
    // The word stands in the heading of a table, or before the equals sign of a line.
    for line in include_str!("../Cargo.toml").lines() {
        let heading = line.trim_start().starts_with('[');
        let key = line.split('=').next().unwrap();
        let name = if heading { line } else { key };
        assert!(!name.contains("dependencies"), "{line}");
    }
}

#[test]
fn only_the_lanes_allow_the_unsafe_lint() {
    let lint = concat!("unsafe", "_code");
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    for entry in std::fs::read_dir(source).unwrap() {
        let path = entry.unwrap().path();
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().filter(|line| line.contains(lint)).collect();
        match path.file_name().and_then(|name| name.to_str()) {
            Some("lib.rs") => assert_eq!(lines, [format!("#![deny({lint})]")]),
            Some("lanes.rs") => assert!(!lines.is_empty()),
            name => assert!(lines.is_empty(), "{name:?}: {lines:?}"),
        }
    }
}

#[test]
fn a_piece_crosses_two_blocks_of_children() {
    const BLOCK: usize = 1 << 14;
    let bytes = write_small_model(|parts| {
        // The path for abb uses edges 0, BLOCK-1 and BLOCK, in that order.
        let mut starts: Vec<_> = (0..=BLOCK as u32 + 1).collect();
        starts.extend([BLOCK as u32 + 1; 2]);
        let mut labels = vec![b'b'; BLOCK + 1];
        labels[0] = b'a';
        let mut children = vec![BLOCK as u32 + 1; BLOCK + 1];
        children[0] = BLOCK as u32 - 1;
        children[BLOCK - 1] = BLOCK as u32;
        children[BLOCK] = BLOCK as u32 + 2;
        let mut terminal = vec![u32::MAX; BLOCK + 3];
        terminal[BLOCK - 1] = 5;
        terminal[BLOCK] = 6;
        terminal[BLOCK + 2] = 7;
        let t = &mut parts.tokenizer;
        t.child_start = starts.leak();
        t.edge_byte = labels.leak();
        t.edge_child = children.leak();
        t.terminal = terminal.leak();
    })
    .unwrap();
    let encoder = Encoder::open(file(&bytes)).unwrap();
    assert_eq!(encoder.edge_child.capacity(), 0);
    assert_eq!(
        encoder.tokenizer().tokenize("abb", 10).unwrap().ids,
        [0, 3, 7, 2]
    );
}

#[test]
fn a_shared_child_can_require_separate_storage() {
    let bytes = write_small_model(|parts| {
        let t = &mut parts.tokenizer;
        t.child_start = &[0, 3, 3];
        t.edge_byte = b"abc";
        t.edge_child = &[1, 1, 1];
        t.terminal = &[u32::MAX, 5];
    })
    .unwrap();
    let open = Encoder::open(file(&bytes));
    assert!(open.is_ok());
    let encoder = open.unwrap();
    assert_eq!(encoder.edge_child, [1, 1, 1]);
    assert_eq!(
        encoder.tokenizer().tokenize("cab", 10).unwrap().ids,
        [0, 3, 5, 5, 5, 2]
    );
}

#[test]
fn bad_indices_stop_in_their_own_block() {
    let good = small_model();
    let size = |i: usize| u32::from_le_bytes(good[8 + 4 * i..][..4].try_into().unwrap());
    let (edges, nodes, pieces) = (size(7), size(10), size(11));
    let starts = 80 + (size(5) + size(6) + edges + 4 * size(8) + 12 * size(9)) as usize;
    let children = starts + 4 * (nodes as usize + 1);
    let ids = children + 4 * edges as usize;
    let after = ids + 4 * nodes as usize;
    let missing = "a piece has no word row";
    for (at, bad, stop, reason) in [
        (starts, edges + 1, children, TRIE),
        (children, nodes, ids, TRIE),
        (ids, pieces, after, missing),
        (starts, 1 << 21, children, TRIE),
        (children, (1 << 21) | 1, ids, TRIE),
        (ids, (1 << 21) | 5, after, missing),
    ] {
        let mut bytes = good.clone();
        bytes[at..at + 4].copy_from_slice(&bad.to_le_bytes());
        let mut read = 0;
        let result = Encoder::read_file(file(&bytes), None, |chunk| read += chunk.len());
        assert!(matches!(result, Err(Error::File(what)) if what == reason));
        assert_eq!(read, stop, "at {at}");
    }
}

#[test]
fn a_model_file_has_the_recorded_bytes() {
    // Recorded once. Every machine has to write these bytes.
    let bytes = small_model().into_iter().map(u32::from);
    assert_eq!(digest(bytes), 0x73fa_ef81_9f5b_7887);
}

#[test]
fn a_vector_has_the_recorded_bits() {
    let encoder = small_encoder();
    assert_eq!(encoder.space(), "small mean l2");
    assert_eq!(encoder.sources(), "noise");
    assert_eq!(
        encoder.tokenize(Role::Query, "ab  é<pad>x").unwrap(),
        [0, 8, 9, 4, 7, 4, 10, 1, 4, 3, 2]
    );
    // Recorded once. Every processor has to give these bits.
    let digests = [
        (Role::Query, "ab  é<pad>x"),
        (Role::Passage, ""),
        (Role::Passage, &*"ab a".repeat(40)),
    ]
    .map(|(role, text)| {
        let vector = encoder.encode(role, text).unwrap();
        let length: f32 = vector.iter().map(|x| x * x).sum();
        assert!((length - 1.0).abs() < 1e-6);
        digest(bits(&vector))
    });
    assert_eq!(
        digests,
        [
            0xf8e9_f858_1020_6bc1,
            0x72d9_6209_4dcd_cf34,
            0x2d6c_f4d8_8534_912e
        ],
        "{digests:#x?}"
    );
}

#[test]
fn both_sides_of_the_feed_forward_split_keep_the_recorded_bits() {
    let digests = [192, 193].map(|count| {
        let mut noise = Noise(7);
        let weights = noise.values(SHAPE.weights());
        let hidden = noise.values(count * SHAPE.width);
        let sum = forward(SHAPE, &weights, hidden, Output::Sum, &mut || false).unwrap();
        digest(bits(&sum))
    });
    assert_eq!(
        digests,
        [0xa67f_e035_054a_b0cb, 0xd3fd_b2e5_02af_106a],
        "{digests:#x?}"
    );
}

#[test]
fn many_narrow_heads_leave_room_for_the_output_projection() {
    // One block of the output projection takes more room here than the keys and scores of a head.
    let shape = Shape {
        width: 384,
        heads: 24,
        feed_forward: 16,
        layers: 1,
        ..SHAPE
    };
    let mut noise = Noise(7);
    let weights = noise.values(shape.weights());
    let hidden = noise.values(193 * shape.width);
    let sum = forward(shape, &weights, hidden, Output::Sum, &mut || false).unwrap();
    assert_eq!(sum.len(), shape.width);
    assert!(sum.iter().all(|x| x.is_finite()));
}

#[test]
fn a_vector_of_another_length_is_an_error() {
    let mut encoder = small_encoder();
    let shift = encoder.weights.len() - SHAPE.width;
    // The last normalization gives its shift for every piece. Squares near 1e-45 lose their digits,
    // and those below it are 0.
    encoder.weights[shift - SHAPE.width..].fill(0.0);
    for (x, fits) in [
        (1e-3, true),
        (1e-23, false),
        (1e-30, false),
        (f32::NAN, false),
    ] {
        encoder.weights[shift..][..2].copy_from_slice(&[x, -x]);
        let result = encoder.encode(Role::Passage, "");
        assert_eq!(result.is_ok(), fits, "{x}: {result:?}");
    }
}

#[test]
fn threads_that_share_one_encoder_get_the_bits_of_one_thread() {
    let encoder = small_encoder();
    let texts: Vec<String> = (1..40).map(|n| "ab a é".repeat(n)).collect();
    let encode = || -> Vec<_> {
        texts
            .iter()
            .map(|text| bits(&encoder.encode(Role::Passage, text).unwrap()))
            .collect()
    };
    let alone = encode();
    std::thread::scope(|scope| {
        let threads = [(); 4].map(|()| scope.spawn(encode));
        for thread in threads {
            assert_eq!(thread.join().unwrap(), alone);
        }
    });
}

#[test]
fn a_long_text_is_cut_after_510_pieces() {
    let encoder = small_encoder();
    // The prefix is "\u{2581}", "b", ":", "\u{2581}", and then every letter is one piece.
    let text = "b".repeat(506);
    let longer = format!("{text}é");
    let pieces = encoder.tokenize(Role::Passage, &longer).unwrap();
    assert_eq!(pieces.len(), 512);
    assert_eq!(pieces[510..], [6, 2]);
    let vector = |text: &str| bits(&encoder.encode(Role::Passage, text).unwrap());
    assert_eq!(vector(&longer), vector(&text));
    assert_ne!(vector(&text), vector(&text[1..]));
    let count = |text: &str| encoder.pieces(Role::Passage, text).unwrap();
    assert_eq!(MAX_PIECES, 510);
    assert_eq!(count(&text), 510);
    assert_eq!(count(&longer), 511);
}

#[test]
fn the_pieces_of_a_word_do_not_depend_on_the_text_before_it() {
    // "ab" costs a little more than "a" and "b". After 400 pieces f32 has no digit for so little.
    let bytes = write_small_model(|parts| {
        let mut scores = parts.tokenizer.scores.to_vec();
        scores[5..8].copy_from_slice(&[-1.0, -2.0, -3.00001]);
        parts.tokenizer.scores = scores.leak();
    });
    let encoder = Encoder::open(file(&bytes.unwrap())).unwrap();
    for before in [0, 400] {
        let text = "b".repeat(before) + "ab";
        let pieces = encoder.tokenize(Role::Passage, &text).unwrap();
        assert_eq!(pieces[pieces.len() - 3..], [5, 6, 2], "{before}");
    }
}

#[test]
fn a_tab_and_a_line_break_divide_words_as_a_space_does() {
    // The published table puts a space in for each of the three. A unit holds its byte, the bit of a
    // node with an entry, and from bit 10 the way to that entry, which is unit 1 here.
    const UNITS: [u32; 256] = {
        let mut units = [0_u32; 256];
        let bytes = [9, 10, 13];
        let mut i = 0;
        while i < bytes.len() {
            let byte = bytes[i];
            units[byte] = byte as u32 | 256 | (byte as u32 ^ 1) << 10;
            i += 1;
        }
        units[1] = 1 << 31;
        units
    };
    let bytes = write_small_model(|parts| {
        parts.tokenizer.units = &UNITS;
        parts.tokenizer.pool = " \0";
    });
    let encoder = Encoder::open(file(&bytes.unwrap())).unwrap();
    // Recorded from version 0.22.2 of the `tokenizers` crate with these tables.
    for (text, pieces) in [
        ("a\tb\r\nab", &[8, 4, 6, 4, 7][..]),
        ("\n\nab\t\n a\rb", &[4, 7, 8, 4, 6]),
    ] {
        let read = encoder.tokenize(Role::Passage, text).unwrap();
        assert_eq!(read, [&[0, 4, 6, 9], pieces, &[2]].concat(), "{text:?}");
    }
}

#[test]
fn the_number_of_pieces_is_that_of_the_whole_text() {
    let encoder = small_encoder();
    let b = |count| "b".repeat(count);
    // The prefix has 4 pieces, and 3 when nothing follows it. A text after an added token starts
    // with a "\u{2581}" again.
    for (text, count) in [
        (String::new(), 3),
        (b(1), 5),
        (b(5000), 5004),
        (b(600) + "<pad>b", 607),
        ("<pad>".repeat(700), 703),
        // An unknown character is piece 510, and a known one follows it.
        (b(505) + "\u{4e00}b", 511),
    ] {
        assert_eq!(encoder.pieces(Role::Passage, &text).unwrap(), count);
        let read = encoder.tokenize(Role::Passage, &text).unwrap();
        assert_eq!(read.len(), count.min(MAX_PIECES) + 2);
    }
}

#[test]
fn a_damaged_file_is_refused_before_its_sizes_are_used() {
    let good = small_model();
    let set = |number: usize, value: u32| {
        let mut bytes = good.clone();
        bytes[8 + 4 * number..][..4].copy_from_slice(&value.to_le_bytes());
        bytes
    };
    let unfit = "the sizes in its header do not fit its length";
    assert_eq!(refused(&good[..79], 0), "it is shorter than its header");
    assert_eq!(refused(&good[..good.len() - 1], 0), unfit);
    assert_eq!(refused(&good, 1), unfit);
    for at in 0..8 {
        let mut bytes = good.clone();
        bytes[at] ^= 1;
        assert_eq!(refused(&bytes, 0), "it is not an encoder file of version 1");
    }
    // The last number is the lowest score. For the one before it, epsilon, these values are 0, a NaN,
    // almost 2 and almost 0.
    for number in 0..17 {
        for value in [0, u32::MAX, u32::MAX / 4, 1 << 20] {
            let id = (13..16).contains(&number);
            if !(id && value == 0) {
                refused(&set(number, value), 0);
            }
        }
    }
    // Files of the length that their headers ask for: a pool of 1 GiB, and 1025 added tokens.
    for (number, value, more) in [(6, 1 << 30, (1 << 30) - 2), (12, 1025, 4 * 1024)] {
        assert_eq!(
            refused(&set(number, value), more),
            "an encoder of its sizes needs too much memory"
        );
    }
    let layers = |layers| 2 * Shape { layers, ..SHAPE }.weights() as u64;
    assert_eq!(
        refused(&set(1, 25), layers(25) - layers(2)),
        "its shape is not supported"
    );
}

#[test]
fn a_damaged_table_is_refused() {
    // Two replacements of 600 bytes.
    let pool = ["x".repeat(600), "y".repeat(600), String::new()].join("\0");
    let pool: &'static str = pool.leak();
    let good = write_small_model(|parts| parts.tokenizer.pool = pool).unwrap();
    assert!(Encoder::open(file(&good)).is_ok());

    let size = |number: usize| -> usize {
        let bytes = good[8 + 4 * number..][..4].try_into().unwrap();
        u32::from_le_bytes(bytes) as usize
    };
    let texts = 80;
    let pool = texts + size(5);
    let units = pool + size(6) + size(7);
    let ranges = units + 4 * size(8);
    let child_start = ranges + 12 * size(9);
    let edge_child = child_start + 4 * (size(10) + 1);
    let terminal = edge_child + 4 * size(7);
    let end_mark = 8 + 4 * 14;
    let number = |value: u32| value.to_le_bytes().to_vec();
    let no_row = "a piece has no word row";
    for (at, new, what) in [
        (texts, vec![0xff], "a text is not UTF-8"),
        (texts, vec![0], "it has a text too many"),
        (
            texts + "small mean l2".len(),
            vec![b' '],
            "a text is missing",
        ),
        (pool + 600, vec![b' '], REPLACEMENT),
        (ranges, number(0x370), RANGES),
        (child_start, number(1), TRIE),
        (edge_child, number(0), TRIE),
        (terminal, number(PIECES.len() as u32), no_row),
        (end_mark, number(PIECES.len() as u32), no_row),
    ] {
        let mut bytes = good.clone();
        assert_ne!(bytes[at..][..new.len()], new);
        bytes[at..][..new.len()].copy_from_slice(&new);
        assert_eq!(refused(&bytes, 0), what, "{at}");
    }
}

#[test]
fn the_writer_refuses_a_table_that_the_reader_would_refuse() {
    let result = |edit: &dyn Fn(&mut Tokenizer<'_>)| {
        write_small_model(|parts| edit(&mut parts.tokenizer)).map_err(|error| error.to_string())
    };
    let refused = |edit: &dyn Fn(&mut Tokenizer<'_>)| result(edit).unwrap_err();

    let pool = |size: usize| -> &'static str { format!("x\0{}\0", "y".repeat(size)).leak() };
    assert!(result(&|tables| tables.pool = pool(1024)).is_ok());
    assert_eq!(refused(&|tables| tables.pool = pool(1025)), REPLACEMENT);

    let ranges = |ranges: &[[u32; 3]]| -> &'static [[u32; 3]] { ranges.to_vec().leak() };
    let whole = [[0x300, 0x36f, 17], [0x370, 0x10_ffff, 0]];
    assert!(result(&|tables| tables.classes = ranges(&whole)).is_ok());
    for wrong in [
        &[[0x36f, 0x300, 1]][..],
        &[[0x300, 0x36f, 1], [0x36f, 0x400, 1]],
        &[[0x370, 0x400, 1], [0x300, 0x36f, 1]],
        &[[0x300, 0x11_0000, 1]],
        &[[0x300, 0x36f, 18]],
    ] {
        let what = refused(&|tables| tables.classes = ranges(wrong));
        assert_eq!(what, RANGES, "{wrong:x?}");
    }

    let changed = |values: &[u32], at: usize, value: u32| -> &'static [u32] {
        let mut values = values.to_vec();
        values[at] = value;
        values.leak()
    };
    // Six edges leave the first node, and the second node is the piece ":".
    let starts = |at, value| {
        refused(&|tables| {
            assert_eq!(tables.child_start[..3], [0, 6, 6]);
            tables.child_start = changed(tables.child_start, at, value);
        })
    };
    let edges = PIECES.len() as u32;
    assert_eq!(starts(0, 1), TRIE);
    assert_eq!(starts(2, 5), TRIE);
    let last = |by: i64| {
        refused(&|tables| {
            let at = tables.child_start.len() - 1;
            let value = i64::from(tables.child_start[at]) + by;
            tables.child_start = changed(tables.child_start, at, value as u32);
        })
    };
    assert_eq!(last(1), TRIE);
    assert!(edges > 1);
    let child = |at: &dyn Fn(usize) -> usize, value: &dyn Fn(usize) -> usize| {
        refused(&|tables| {
            let at = at(tables.edge_child.len());
            let value = value(tables.terminal.len()) as u32;
            tables.edge_child = changed(tables.edge_child, at, value);
        })
    };
    assert_eq!(child(&|_| 0, &|_| 0), TRIE);
    assert_eq!(child(&|edges| edges - 1, &|_| 1), TRIE);
    assert_eq!(child(&|_| 0, &|nodes| nodes), TRIE);
    for bytes in [[1, 0], [0, 0]] {
        let what = refused(&|tables| {
            let mut edge_byte = tables.edge_byte.to_vec();
            let first = [edge_byte[0], edge_byte[1]];
            edge_byte[..2].copy_from_slice(&bytes.map(|i: usize| first[i]));
            tables.edge_byte = edge_byte.leak();
        });
        assert_eq!(what, TRIE, "{bytes:?}");
    }

    // A trie from the children of each node.
    let trie = |children: &[Vec<u32>]| {
        result(&|tables| {
            let mut starts = vec![0];
            let mut bytes = Vec::new();
            for children in children {
                bytes.extend((b'a'..).take(children.len()));
                starts.push(bytes.len() as u32);
            }
            tables.child_start = starts.leak();
            tables.edge_byte = bytes.leak();
            tables.edge_child = children.concat().leak();
            tables.terminal = vec![u32::MAX; children.len()].leak();
        })
    };
    // One piece of `depth` bytes.
    let chain = |depth: u32| -> Vec<Vec<u32>> {
        let nodes = (1..=depth).map(|child| vec![child]);
        nodes.chain([Vec::new()]).collect()
    };
    assert!(trie(&chain(255)).is_ok());
    assert_eq!(trie(&chain(256)).unwrap_err(), TRIE);
    // A second and shorter way to a node, over one that comes after the long way.
    for (depth, fits) in [(256, true), (257, false)] {
        let mut children = chain(depth);
        children[0].push(200);
        children[199] = vec![201];
        assert_eq!(trie(&children).is_ok(), fits, "{depth}");
    }
}

#[test]
fn the_writer_refuses_an_id_without_a_word_row() {
    let end = |id| write_small_model(|parts| parts.tokenizer.eos = id);
    assert!(end(PIECES.len() as u32 - 1).is_ok());
    assert!(end(PIECES.len() as u32).is_err());
}

#[test]
fn half_precision_holds_a_weight_or_the_writer_refuses_it() {
    for bits in 0..=u16::MAX {
        let (exponent, fraction) = (bits >> 10 & 31, f64::from(bits & 1023) / 1024.0);
        let size = match exponent {
            0 => fraction * 2_f64.powi(-14),
            31 => continue,
            _ => (1.0 + fraction) * 2_f64.powi(i32::from(exponent) - 15),
        };
        let value = if bits < 0x8000 { size } else { -size } as f32;
        let bytes = bits.to_le_bytes();
        assert_eq!(widen(bytes).to_bits(), value.to_bits(), "{bits:#x}");
        assert_eq!(narrow(value), Some(bytes), "{bits:#x}");
        // The next number of f32 is never a number of half precision.
        assert_eq!(narrow(f32::from_bits(value.to_bits() + 1)), None);
    }
    for x in [65536.0, 65520.0, f32::INFINITY, -f32::INFINITY, f32::NAN] {
        assert_eq!(narrow(x), None, "{x}");
    }
    let word = |x| write_small_model(|parts| parts.words = with_first(x, parts.words));
    assert!(word(65504.0).is_ok());
    assert!(word(1.0 / 3.0).is_err());
    let scale = |x| {
        write_small_model(|parts| {
            parts.embedding_norm[0] = with_first(x, parts.embedding_norm[0]);
        })
    };
    assert!(scale(65504.0).is_ok());
    assert!(scale(1.0 / 3.0).is_err());
}

#[test]
fn a_product_is_the_sum_of_its_terms() {
    let mut noise = Noise(1);
    let (inner, columns) = (37, 3 * PANEL);
    for count in 1..=14 {
        let (a_stride, out_stride) = (inner + 3, columns + 5);
        let a = noise.values(count * a_stride);
        let b = noise.values(inner * columns);
        let start = noise.values(columns);
        let mut out = vec![9.0; count * out_stride];
        let rows = Rows {
            data: &a,
            stride: a_stride,
        };
        product::<Fast>(rows, &b, inner, Some(&start), &mut out, out_stride, &mut []);
        for (r, out) in out.chunks(out_stride).enumerate() {
            for (c, x) in out[..columns].iter().enumerate() {
                let terms = (0..inner).map(|k| {
                    let b = b[c / PANEL * PANEL * inner + k * PANEL + c % PANEL];
                    f64::from(a[r * a_stride + k]) * f64::from(b)
                });
                let exact = f64::from(start[c]) + terms.sum::<f64>();
                assert!(
                    (f64::from(*x) - exact).abs() < 1e-5,
                    "{count} rows, {r}, {c}"
                );
            }
            assert!(out[columns..].iter().all(|x| *x == 9.0));
        }
    }
}

#[test]
fn the_score_max_keeps_each_lane_of_the_serial_scan() {
    fn check<L: Lanes>(scores: &[f32]) {
        let (blocks, tail) = scores.as_chunks::<4>();
        let mut last = [f32::NEG_INFINITY; 4];
        last[..tail.len()].copy_from_slice(tail);
        let mut expected = [0.0; 4];
        blocks
            .iter()
            .fold(L::load(&last), |m, x| m.max(L::load(x)))
            .store(&mut expected);
        let got = crate::kernels::score_max::<L>(blocks, &last);
        let bits = |x: f32| if x.is_nan() { u32::MAX } else { x.to_bits() };
        assert_eq!(got.map(bits), expected.map(bits));
    }

    for count in [3, 4, 15, 16, 17, 31, 32, 33, 511, 512] {
        let mut row = vec![-2.0; count];
        for peak in 0..count {
            row[peak] = -1.0;
            check::<Fast>(&row);
            row[peak] = -2.0;
        }
        for (i, x) in row.iter_mut().enumerate() {
            *x = if i % 8 < 4 { -0.0 } else { 0.0 };
        }
        check::<Fast>(&row);
        if count >= 32 {
            row[4] = f32::from_bits(0x7fc0_0001);
            row[16] = f32::from_bits(0x7fc0_0002);
            check::<Plain>(&row);
            check::<Fast>(&row);
        }
    }
}

#[test]
fn softmax_of_turned_rows_gives_the_same_bits() {
    let mut noise = Noise(3);
    for columns in [1, 2, 3, 4, 5, 7, 8, 16, 33, 100] {
        for rows in 1..=PANEL {
            let mut group = vec![0.0; columns * PANEL];
            let mut expected = Vec::new();
            let mut sums = [0.0; PANEL];
            for row in 0..rows {
                let mut scores: Vec<f32> = noise.values(columns).iter().map(|x| x * 40.0).collect();
                for (block, x) in group.chunks_exact_mut(PANEL).zip(&scores) {
                    block[row] = *x;
                }
                let sum = weigh::<Fast>(&mut scores, 0.5);
                expected.push((scores, sum));
            }
            weigh_turned::<Fast>(&mut group, rows, 0.5, &mut sums);
            for (row, (weights, sum)) in expected.iter().enumerate() {
                let got: Vec<f32> = group.iter().skip(row).step_by(PANEL).copied().collect();
                assert_eq!(bits(&got), bits(weights), "row {row} of {rows}, {columns}");
                assert_eq!(
                    sums[row].to_bits(),
                    sum.to_bits(),
                    "row {row} of {rows}, {columns}"
                );
            }
        }
    }
}

#[test]
fn softmax_and_gelu_are_close_to_their_definitions() {
    let mut noise = Noise(2);
    let mut observed = Vec::new();
    for count in [1, 3, 4, 12, 15, 16, 17, 26, 31, 32, 33, 100, 511, 512] {
        let scores: Vec<f32> = noise.values(count).iter().map(|x| x * 40.0).collect();
        let mut weights = scores.clone();
        let sum = weigh::<Fast>(&mut weights, 0.5);
        observed.extend(bits(&weights));
        observed.push(sum.to_bits());
        let sum = f64::from(sum);
        let max = scores.iter().copied().fold(f32::MIN, f32::max);
        let exact = scores.iter().map(|x| (f64::from(x - max) * 0.5).exp());
        let total: f64 = exact.clone().sum();
        for (x, exact) in weights.iter().zip(exact) {
            assert!((f64::from(*x) / sum - exact / total).abs() < 1e-6);
        }
    }
    let inputs: Vec<f32> = noise.values(4108).iter().map(|x| x * 12.0).collect();
    let mut outputs = inputs.clone();
    gelu::<Fast>(&mut outputs);
    observed.extend(bits(&outputs));
    assert_eq!(digest(observed), 0x52f1_90f6_3f07_8241);
    for (x, y) in inputs.iter().zip(outputs) {
        let x = f64::from(*x);
        let exact = x * normal_below(x);
        assert!(
            (f64::from(y) - exact).abs() < 1.6e-7 * x.abs().max(1.0),
            "{x}"
        );
    }
}

/// The chance that a standard normal value lies below `x`:
/// `1/2 + density(x) * (x + x^3 / 3 + x^5 / (3 * 5) + ...)`.
fn normal_below(x: f64) -> f64 {
    let (mut term, mut sum, mut odd) = (x, x, 1.0);
    while term.abs() > 1e-17 * sum.abs() {
        odd += 2.0;
        term *= x * x / odd;
        sum += term;
    }
    0.5 + sum * (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt()
}

#[test]
fn every_normal_power_of_two_has_the_expected_bits() {
    fn check<L: Lanes>() {
        for i in 0..254_u32 {
            let biased = [0, 1, 127, 253].map(|k| 1 + (i + k) % 254);
            let mut out = [0.0; 4];
            L::load(&biased.map(|b| b as f32 - 127.0))
                .power_of_two()
                .store(&mut out);
            assert_eq!(out.map(f32::to_bits), biased.map(|b| b << 23));
        }
    }
    check::<Plain>();
    #[cfg(target_arch = "aarch64")]
    check::<Fast>();
}

#[test]
fn both_kinds_of_lanes_give_the_same_bits() {
    let special = [
        0.0,
        -0.0,
        1.0,
        -1.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        3e38,
        1e-40,
    ];
    fn check<L: Lanes>(a: f32, b: f32) {
        let (min, max) = if a.is_nan() || b.is_nan() {
            (f32::NAN, f32::NAN)
        } else if a.total_cmp(&b).is_lt() {
            (a, b)
        } else {
            (b, a)
        };
        let (x, y) = (L::splat(a), L::splat(b));
        // The bits of a NaN are not part of the contract.
        let bits = |x: f32| if x.is_nan() { u32::MAX } else { x.to_bits() };
        for (value, expected) in [
            (x.add(y), a + b),
            (x.sub(y), a - b),
            (x.mul(y), a * b),
            (x.plus_product(y, y), b.mul_add(b, a)),
            (x.max(y), max),
            (x.min(y), min),
        ] {
            let mut out = [0.0; 4];
            value.store(&mut out);
            assert_eq!(out.map(bits), [bits(expected); 4], "{a} {b}");
        }
    }
    for a in special.into_iter().chain([f32::NAN]) {
        for b in special.into_iter().chain([f32::NAN]) {
            check::<Fast>(a, b);
            check::<Plain>(a, b);
        }
    }
    // Rounded twice, this sum is 0.
    fn product_minus_one<L: Lanes>() -> f32 {
        let (above, below) = (1.0 + f32::EPSILON, 1.0 - f32::EPSILON);
        let sum = L::splat(-1.0).plus_product(L::splat(above), L::splat(below));
        sum.sum()
    }
    let exact = -4.0 * f32::EPSILON * f32::EPSILON;
    assert_eq!(product_minus_one::<Fast>(), exact);
    assert_eq!(product_minus_one::<Plain>(), exact);
    let wide = Shape {
        feed_forward: 512,
        ..SHAPE
    };
    let cases = [1, 2, 6, 7, 8, 15, 16, 17, 61].map(|count| (count, SHAPE));
    // Above 192 pieces this shape makes the feed-forward slice set the workspace size.
    let split = Shape {
        width: 16,
        heads: 1,
        feed_forward: 320,
        layers: 1,
        ..SHAPE
    };
    for (count, shape) in cases.into_iter().chain([(17, wide), (193, split)]) {
        let mut noise = Noise(count as u32);
        let hidden = noise.values(count * shape.width);
        let weights = noise.values(shape.weights());
        for output in [Output::Unit, Output::Sum] {
            assert_eq!(
                bits(&forward(shape, &weights, hidden.clone(), output, &mut || false).unwrap()),
                bits(
                    &layers::<Plain>(shape, &weights, hidden.clone(), output, &mut || false)
                        .unwrap()
                ),
                "{count} pieces, feed-forward width {}",
                shape.feed_forward
            );
        }
    }
}

/// Every size of a product, and every value that rounding, zeros and overflow treat in a special way.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn the_matrix_unit_gives_the_bits_of_the_lanes() {
    use crate::lanes::{Layout, Neon, matrix};

    if !matrix::present() {
        eprintln!("skipped: this processor has no matrix unit");
        return;
    }
    assert!(matrix::free());
    let special = [
        -0.0,
        0.0,
        1e-40,
        -1e-45,
        3e38,
        -3e38,
        f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let bits = |x: &f32| if x.is_nan() { u32::MAX } else { x.to_bits() };
    let mut noise = Noise(11);
    for inner in [1, 2, 3, 4, 5, 15, 16, 17, 37, 64, 384] {
        for columns in [1, 2, 3, 5].map(|panels| panels * PANEL) {
            for count in (1..=35).chain([64, 65]) {
                let (stride, out_stride) = (inner + 3, columns + 5);
                let mut a = noise.values(count * stride);
                let mut b = noise.values(inner * columns);
                let start = noise.values(columns);
                // Thirds use all the bits, so that every sum is rounded.
                a.iter_mut().chain(&mut b).for_each(|x| *x /= 3.0);
                for (i, x) in special.into_iter().enumerate() {
                    if count % 3 == 0 {
                        let at = (i * 31 + count) % a.len();
                        a[at] = x;
                    }
                    if count % 5 == 0 {
                        let at = (i * 47 + count) % b.len();
                        b[at] = x;
                    }
                }
                // The last row of both ends with its last value.
                let a = &a[..a.len() - 3];
                let rows = Rows { data: a, stride };
                let size = count * out_stride - 5;
                for start in [None, Some(&start[..])] {
                    let (mut lanes, mut unit) = (vec![9.0; size], vec![9.0; size]);
                    let mut room = vec![f32::NAN; count.next_multiple_of(PANEL) * inner];
                    let to = &mut lanes;
                    product::<Neon<false>>(rows, &b, inner, start, to, out_stride, &mut []);
                    let to = &mut unit;
                    product::<Neon<true>>(rows, &b, inner, start, to, out_stride, &mut room);
                    assert!(
                        lanes.iter().map(bits).eq(unit.iter().map(bits)),
                        "{count} rows, {inner} terms, {columns} columns, start {}",
                        start.is_some()
                    );
                    let (mut panels, layout) = (vec![9.0; count * columns], Layout::Panels);
                    matrix::multiply(&room, &b, inner, start, &mut panels, layout, count);
                    for (i, row) in lanes.chunks(out_stride).enumerate() {
                        for (panel, row) in
                            panels.chunks(count * PANEL).zip(row.chunks_exact(PANEL))
                        {
                            let got = &panel[i * PANEL..][..PANEL];
                            assert!(
                                got.iter().map(bits).eq(row.iter().map(bits)),
                                "row {i} of {count}, {inner} terms, {columns} columns in panels"
                            );
                        }
                    }
                    for columns in columns - 5..=columns {
                        let group = columns * PANEL;
                        let mut turned = vec![9.0; count.div_ceil(PANEL) * group];
                        let layout = Layout::Turned;
                        matrix::multiply(&room, &b, inner, start, &mut turned, layout, columns);
                        for (i, row) in lanes.chunks(out_stride).enumerate() {
                            let from = i / PANEL * group + i % PANEL;
                            let got = turned[from..].iter().step_by(PANEL);
                            assert!(
                                got.zip(&row[..columns]).all(|(x, y)| bits(x) == bits(y)),
                                "row {i} of {count}, {inner} terms, {columns} columns turned"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn both_paths_of_a_processor_with_a_matrix_unit_agree() {
    use crate::lanes::{Neon, matrix};

    if !matrix::present() {
        eprintln!("skipped: this processor has no matrix unit");
        return;
    }
    assert!(matrix::free());
    // From 193 pieces on, the two paths divide a text into other blocks.
    let narrow = Shape {
        width: 48,
        heads: 3,
        feed_forward: 32,
        ..SHAPE
    };
    for shape in [SHAPE, narrow] {
        for count in [1, 9, 12, 16, 17, 26, 33, 100, 192, 193, 300, 512] {
            let mut noise = Noise(count as u32);
            let hidden = noise.values(count * shape.width);
            let weights = noise.values(shape.weights());
            let run = |hidden, unit: bool| {
                let (output, stop) = (Output::Unit, &mut || false);
                if unit {
                    layers::<Neon<true>>(shape, &weights, hidden, output, stop)
                } else {
                    layers::<Neon<false>>(shape, &weights, hidden, output, stop)
                }
            };
            let (unit, lanes) = (run(hidden.clone(), true), run(hidden, false));
            assert_eq!(
                bits(&unit.unwrap()),
                bits(&lanes.unwrap()),
                "{count} pieces"
            );
        }
    }
}

mod strict {
    use super::*;
    use crate::{Pin, RequestError, Sha256, StrictEncoder, WordStorage};
    use std::io::Seek;

    fn artifact() -> Vec<u8> {
        write_small_model(|parts| {
            parts.sources = concat!(
               "model.safetensors sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
               "tokenizer.json sha256=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
            );
        }).unwrap()
    }

    // An exact transcript oracle for this fixture. The consumer exercises real SHA-256.
    struct Transcript<'a>(&'a [u8]);

    impl Sha256 for Transcript<'_> {
        fn update(&mut self, bytes: &[u8]) {
            self.0 = self.0.strip_prefix(bytes).unwrap();
        }
        fn finish(self) -> [u8; 32] {
            assert!(self.0.is_empty());
            [0x5a; 32]
        }
    }

    fn pin(bytes: &[u8]) -> Pin<'static> {
        Pin {
            bytes: bytes.len() as u64,
            sha256: [0x5a; 32],
            label: "small mean l2",
            weights: [0xaa; 32],
            tokenizer: [0xbb; 32],
            dimension: SHAPE.width as u32,
            query_prefix: "a: ",
            passage_prefix: "b: ",
        }
    }

    fn open(bytes: &[u8]) -> StrictEncoder {
        StrictEncoder::open(
            file(bytes),
            pin(bytes),
            WordStorage::PrivateFile,
            Transcript(bytes),
        )
        .unwrap()
    }

    #[test]
    fn pin_checks_every_field() {
        let bytes = artifact();
        let p = pin(&bytes);
        for wrong in [
            Pin {
                bytes: p.bytes - 1,
                ..p
            },
            Pin {
                bytes: p.bytes + 1,
                ..p
            },
            Pin {
                sha256: [0; 32],
                ..p
            },
            Pin {
                weights: p.tokenizer,
                ..p
            },
            Pin {
                tokenizer: p.weights,
                ..p
            },
            Pin {
                label: "other",
                ..p
            },
            Pin {
                dimension: p.dimension + 1,
                ..p
            },
            Pin {
                query_prefix: p.passage_prefix,
                ..p
            },
            Pin {
                passage_prefix: p.query_prefix,
                ..p
            },
        ] {
            let attempt = StrictEncoder::open(
                file(&bytes),
                wrong,
                WordStorage::PrivateFile,
                Transcript(&bytes),
            );
            assert!(attempt.is_err(), "accepted {wrong:?}");
        }
    }

    fn reference(mean: &[f32]) -> Vec<u32> {
        let length = mean
            .iter()
            .fold(0.0_f64, |acc, &x| acc + f64::from(x) * f64::from(x))
            .sqrt();
        mean.iter()
            .map(|&x| ((f64::from(x) / length) as f32).to_bits())
            .collect::<Vec<_>>()
    }

    #[test]
    fn same_rows_until_the_last_normalization() {
        let bytes = artifact();
        let checked = open(&bytes);
        let old = Encoder::open(file(&bytes)).unwrap();
        let role = Role::Query;
        let text = "ab  é<pad>x";
        let ids = checked.tokenize(role, text).unwrap();
        assert_eq!(ids, [0, 8, 9, 4, 7, 4, 10, 1, 4, 3, 2]);
        assert_eq!(ids, old.tokenize(role, text).unwrap());
        assert_eq!(
            checked.count(role, text).unwrap(),
            old.pieces(role, text).unwrap() + 2
        );
        let old_vector = old.encode(role, text).unwrap();
        assert_eq!(digest(bits(&old_vector)), 0xf8e9_f858_1020_6bc1);
        let sum = layers::<Plain>(
            SHAPE,
            &old.weights,
            old.embed(&ids).unwrap(),
            Output::Sum,
            &mut || false,
        )
        .unwrap();
        assert_eq!(
            bits(&crate::kernels::pool::<Plain>(
                &sum,
                SHAPE.width,
                Output::Unit
            )),
            bits(&old_vector)
        );
        let mean = sum.iter().map(|x| x / ids.len() as f32).collect::<Vec<_>>();
        let batch = checked.embed(role, &[text], || false).unwrap();
        assert_eq!(batch.identity, checked.identity());
        assert_ne!(batch.identity.model, old.space());
        assert!(batch.identity.model.contains("l2-ordered-f64-v1"));
        assert_eq!(batch.identity.sha256, pin(&bytes).sha256);
        assert_eq!(batch.identity.dimension, SHAPE.width as u32);
        assert_eq!(batch.role, role);
        assert_eq!(batch.rows[0].tokens, ids.len());
        let raw = checked.means(role, &[text], || false).unwrap();
        assert_eq!(bits(&raw.rows[0].values), bits(&mean));
        assert_eq!(bits(&batch.rows[0].vector), reference(&mean));
        assert_ne!(bits(&batch.rows[0].vector), reference(&old_vector));
    }

    #[test]
    fn snapshot_survives_changes_and_repeats_in_order() {
        fn shared<T: Send + Sync>() {}
        shared::<StrictEncoder>();
        let bytes = artifact();
        let model = open(&bytes);
        let mut writer = file(&bytes);
        let snapshot = StrictEncoder::open(
            writer.try_clone().unwrap(),
            pin(&bytes),
            WordStorage::Snapshot,
            Transcript(&bytes),
        )
        .unwrap();
        assert_eq!(writer.stream_position().unwrap(), bytes.len() as u64);
        writer.set_len(0).unwrap();
        let texts = ["a", "b", "a"];
        let run = |m: &StrictEncoder, role| {
            let batch = m.embed(role, &texts, || false).unwrap();
            assert_eq!(batch.identity, model.identity());
            assert_eq!(batch.rows.len(), texts.len());
            let raw = m.means(role, &texts, || false).unwrap();
            assert_eq!(raw.identity, batch.identity);
            assert_eq!(raw.role, role);
            assert_eq!(raw.rows.len(), texts.len());
            for ((row, text), mean) in batch.rows.iter().zip(texts).zip(raw.rows) {
                assert_eq!(row.tokens, m.count(role, text).unwrap());
                assert_eq!(mean.tokens, row.tokens);
                assert_eq!(reference(&mean.values), bits(&row.vector));
            }
            batch
                .rows
                .iter()
                .map(|row| (row.tokens, bits(&row.vector)))
                .collect::<Vec<_>>()
        };
        let query = run(&model, Role::Query);
        let passage = run(&model, Role::Passage);
        assert_ne!(query, passage);
        assert_eq!(query[0], query[2]);
        assert_ne!(query[0], query[1]);
        std::thread::scope(|s| {
            let other = s.spawn(|| run(&snapshot, Role::Query));
            assert_eq!(run(&snapshot, Role::Passage), passage);
            assert_eq!(other.join().unwrap(), query);
        });
    }

    #[test]
    fn rejects_the_whole_batch_before_any_row_read() {
        let bytes = artifact();
        let writer = file(&bytes);
        let model = StrictEncoder::open(
            writer.try_clone().unwrap(),
            pin(&bytes),
            WordStorage::PrivateFile,
            Transcript(&bytes),
        )
        .unwrap();
        let at_limit = "b".repeat(506);
        let over = format!("{at_limit}é");
        let role = Role::Passage;
        assert_eq!(model.count(role, &at_limit).unwrap(), 512);
        assert_eq!(model.count(role, &over).unwrap(), 513);
        assert!(matches!(
            model.tokenize(role, &over),
            Err(RequestError::TooLong {
                index: 0,
                actual: 513,
                limit: 512
            })
        ));
        let long = "b".repeat(4096);
        assert_eq!(model.count(role, &long).unwrap(), 4102);
        let all = small_encoder().split(role, &long, usize::MAX).unwrap();
        assert_eq!((all.count, all.ids.len()), (4102, 512));
        assert!(matches!(
            model.embed(role, &["b", &long], || false),
            Err(RequestError::TooLong {
                index: 1,
                actual: 4102,
                limit: 512
            })
        ));
        // Force a read failure if the first item is evaluated before validating the last.
        writer.set_len(0).unwrap();
        for raw in [false, true] {
            let embed = |texts: &[&str]| {
                if raw {
                    model.means(role, texts, || false).map(drop)
                } else {
                    model.embed(role, texts, || false).map(drop)
                }
            };
            assert!(matches!(embed(&[]), Err(RequestError::EmptyBatch)));
            for blank in ["", " \t\n"] {
                assert!(matches!(
                    embed(&["b", blank]),
                    Err(RequestError::Empty { index: 1 })
                ));
            }
            assert!(matches!(
                embed(&["b", &over]),
                Err(RequestError::TooLong {
                    index: 1,
                    actual: 513,
                    limit: 512
                })
            ));
            assert!(matches!(
                embed(&["b"]),
                Err(RequestError::Model(Error::Io(_)))
            ));
        }
    }

    #[test]
    fn stop_does_not_read_the_next_layer() {
        let one = Shape { layers: 1, ..SHAPE };
        let weights = vec![0.0; one.weights()];
        // The second layer is deliberately absent. Even its first read would panic.
        let hidden = vec![0.0; SHAPE.width];
        assert!(forward(one, &weights, hidden.clone(), Output::Sum, &mut || true).is_some());
        assert!(forward(SHAPE, &weights, hidden, Output::Sum, &mut || true).is_none());
    }

    #[test]
    fn stop_discards_even_a_fully_computed_batch() {
        let model = open(&artifact());
        let texts = ["a", "b"];
        let total = texts.len() * (1 + SHAPE.layers) + 1;
        for at in 1..=total {
            for raw in [false, true] {
                let mut n = 0;
                let stop = || {
                    n += 1;
                    n == at
                };
                let request = if raw {
                    model.means(Role::Query, &texts, stop).map(drop)
                } else {
                    model.embed(Role::Query, &texts, stop).map(drop)
                };
                assert!(matches!(request, Err(RequestError::Stopped)));
                assert_eq!(n, at);
            }
        }
        let mut polls = 0;
        let result = model
            .embed(Role::Query, &texts, || {
                polls += 1;
                false
            })
            .unwrap();
        assert_eq!(polls, total);
        assert_eq!(result.rows.len(), texts.len());
        for (&text, row) in texts.iter().zip(&result.rows) {
            let solo = model.embed(Role::Query, &[text], || false).unwrap();
            assert_eq!(bits(&row.vector), bits(&solo.rows[0].vector));
        }
    }
}
