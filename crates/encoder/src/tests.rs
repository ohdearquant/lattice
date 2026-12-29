use crate::file::widen;
use crate::forward::{Shape, layers};
use crate::kernels::{PANEL, Rows, gelu, product, weigh};
use crate::lanes::{Lanes, Plain, forward};
use crate::write::{Dense, Layer, Parts, narrow, write};
use crate::{Encoder, Error, Role, Tokenizer};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;

#[cfg(target_arch = "aarch64")]
type Fast = crate::lanes::Neon;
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
    write_small_model(0.25, 2).unwrap()
}

/// The bytes of a small model with random weights, with `first` as the first value of its word table
/// and `eos` as the mark at the end.
fn write_small_model(first: f32, eos: u32) -> std::io::Result<Vec<u8>> {
    let mut noise = Noise(7);
    let (width, wide) = (SHAPE.width, SHAPE.feed_forward);
    let mut take = |count| -> &'static [f32] { noise.values(count).leak() };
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

    let mut bytes = Vec::new();
    let norm = noise.values(2 * width);
    let mut words = noise.values(PIECES.len() * width);
    words[0] = first;
    let parts = Parts {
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
            eos,
            unk: 3,
        },
    };
    write(&parts, &mut bytes)?;
    Ok(bytes)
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

#[test]
fn the_crate_has_no_dependency() {
    let manifest = include_str!("../Cargo.toml");
    let mut sections = manifest.lines().filter(|line| line.starts_with('['));
    assert!(sections.all(|line| !line.contains("dependencies")));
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
            0x5555_575d_28a6_0d94,
            0xcac2_e67d_bf62_a9d0,
            0x143b_45f3_94c1_0420
        ],
        "{digests:#x?}"
    );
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
}

#[test]
fn a_damaged_file_is_refused_before_its_sizes_are_used() {
    let good = small_model();
    // `more` bytes at the end are a hole, which takes no space on the disk.
    let refused_with = |bytes: &[u8], more: u64| {
        let file = file(bytes);
        file.set_len(bytes.len() as u64 + more).unwrap();
        match Encoder::open(file) {
            Err(Error::File(what)) => what,
            Err(error) => panic!("{error}"),
            Ok(_) => panic!("opened"),
        }
    };
    let refused = |bytes: &[u8]| refused_with(bytes, 0);
    let set = |number: usize, value: u32| {
        let mut bytes = good.clone();
        bytes[8 + 4 * number..][..4].copy_from_slice(&value.to_le_bytes());
        bytes
    };
    let unfit = "the sizes in its header do not fit its length";
    assert_eq!(refused(&good[..79]), "it is shorter than its header");
    assert_eq!(refused(&good[..good.len() - 1]), unfit);
    assert_eq!(refused_with(&good, 1), unfit);
    for at in 0..8 {
        let mut bytes = good.clone();
        bytes[at] ^= 1;
        assert_eq!(refused(&bytes), "it is not an encoder file of version 1");
    }
    // The last number is the lowest score. For the one before it, epsilon, these values are 0, a NaN,
    // almost 2 and almost 0.
    for number in 0..17 {
        for value in [0, u32::MAX, u32::MAX / 4, 1 << 20] {
            let id = (13..16).contains(&number);
            if !(id && value == 0) {
                refused(&set(number, value));
            }
        }
    }
    // Files of the length that their headers ask for: a pool of 1 GiB, and 1025 added tokens.
    for (number, value, more) in [(6, 1 << 30, (1 << 30) - 2), (12, 1025, 4 * 1024)] {
        assert_eq!(
            refused_with(&set(number, value), more),
            "an encoder of its sizes needs too much memory"
        );
    }
}

#[test]
fn the_writer_refuses_an_id_without_a_word_row() {
    assert!(write_small_model(0.0, PIECES.len() as u32 - 1).is_ok());
    assert!(write_small_model(0.0, PIECES.len() as u32).is_err());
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
    assert!(write_small_model(65504.0, 2).is_ok());
    assert!(write_small_model(1.0 / 3.0, 2).is_err());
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
        product::<Fast>(rows, &b, inner, Some(&start), &mut out, out_stride);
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
fn softmax_and_gelu_are_close_to_their_definitions() {
    let mut noise = Noise(2);
    for count in [1, 3, 4, 17] {
        let scores: Vec<f32> = noise.values(count).iter().map(|x| x * 40.0).collect();
        let mut weights = scores.clone();
        let sum = f64::from(weigh::<Fast>(&mut weights, 0.5));
        let max = scores.iter().copied().fold(f32::MIN, f32::max);
        let exact = scores.iter().map(|x| (f64::from(x - max) * 0.5).exp());
        let total: f64 = exact.clone().sum();
        for (x, exact) in weights.iter().zip(exact) {
            assert!((f64::from(*x) / sum - exact / total).abs() < 1e-6);
        }
    }
    let inputs: Vec<f32> = noise.values(4096).iter().map(|x| x * 12.0).collect();
    let mut outputs = inputs.clone();
    gelu::<Fast>(&mut outputs);
    for (x, y) in inputs.iter().zip(outputs) {
        let x = f64::from(*x);
        let inside = (x + 0.044_715 * x.powi(3)) * std::f64::consts::FRAC_2_PI.sqrt();
        let exact = 0.5 * x * (1.0 + inside.tanh());
        assert!(
            (f64::from(y) - exact).abs() < 2e-6 * x.abs().max(1.0),
            "{x}"
        );
    }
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
    fn results<L: Lanes>(a: f32, b: f32) -> Vec<u32> {
        let (a, b) = (L::splat(a), L::splat(b));
        let results = [
            a.add(b),
            a.sub(b),
            a.mul(b),
            a.div(b),
            a.plus_product(b, b),
            a.max(b),
            a.min(b),
        ];
        let lanes = results.map(|x| {
            let mut out = [0.0; 4];
            x.store(&mut out);
            out
        });
        // The bits of a NaN are not part of the contract.
        let bits = |x: f32| if x.is_nan() { u32::MAX } else { x.to_bits() };
        lanes.as_flattened().iter().copied().map(bits).collect()
    }
    for a in special.into_iter().chain([f32::NAN]) {
        for b in special.into_iter().chain([f32::NAN]) {
            assert_eq!(results::<Fast>(a, b), results::<Plain>(a, b), "{a} {b}");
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
    for count in [1, 2, 6, 7, 8, 15, 16, 17, 61] {
        let mut noise = Noise(count as u32);
        let hidden = noise.values(count * SHAPE.width);
        let weights = noise.values(SHAPE.weights());
        assert_eq!(
            bits(&forward(SHAPE, &weights, hidden.clone())),
            bits(&layers::<Plain>(SHAPE, &weights, hidden)),
            "{count} pieces"
        );
    }
}
