//! Each kernel against a 64-bit reference on the CPU.

use super::*;
use crate::measurement::gpu_test_lock;
use crate::msl;
use crate::testing::{Gpu, Random, bits, floats, largest_difference, wide};

const SENTINEL: f32 = 12345.0;
pub(super) const FORMATS: [HistoryFormat; 2] = [HistoryFormat::F16, HistoryFormat::F32];

fn kernels(gpu: &Gpu, format: HistoryFormat) -> ChosenAttention {
    ChosenAttention::new(&gpu.device, &gpu.library, format, InferenceError::Inference).unwrap()
}

/// The 16-bit float equal to `value`, which has at most 11 significant bits and is not tiny.
pub(super) fn half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    if value == 0.0 || !value.is_finite() {
        let nan = if value.is_nan() { 0x200 } else { 0 };
        return if value == 0.0 { 0 } else { sign | 0x7C00 | nan };
    }
    let exponent = (bits >> 23 & 0xFF) as i32 - 127 + 15;
    assert!((1..31).contains(&exponent) && bits & 0x1FFF == 0, "{value}");
    sign | (exponent as u16) << 10 | (bits >> 13 & 0x3FF) as u16
}

fn half_value(bits: u16) -> f32 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let fraction = f32::from(bits & 0x3FF) / 1024.0;
    match bits >> 10 & 0x1F {
        0 => sign * fraction * 2f32.powi(-14),
        31 => f32::NAN,
        exponent => sign * (1.0 + fraction) * 2f32.powi(i32::from(exponent) - 15),
    }
}

fn history(gpu: &Gpu, format: HistoryFormat, values: &[f32]) -> Buffer {
    match format {
        HistoryFormat::F32 => gpu.buffer(values),
        HistoryFormat::F16 => {
            gpu.buffer(&values.iter().copied().map(half_bits).collect::<Vec<_>>())
        }
    }
}

fn from_history(buffer: &Buffer, format: HistoryFormat) -> Vec<f32> {
    match format {
        HistoryFormat::F32 => floats(buffer),
        HistoryFormat::F16 => floats(buffer)
            .into_iter()
            .flat_map(|pair| [pair.to_bits() as u16, (pair.to_bits() >> 16) as u16])
            .map(half_value)
            .collect(),
    }
}

fn rotation(random: &mut Random, pairs: usize) -> Vec<[f32; 2]> {
    let angles = random.grid(pairs, 1.0 / 16.0);
    angles.into_iter().map(|a| [a.cos(), a.sin()]).collect()
}

#[test]
fn heads_are_normalized_and_rotated_as_in_the_reference() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CHOSEN_ATTENTION) else {
        return;
    };
    let random = &mut Random(11);
    for (heads, width, gap, rows, pairs) in [
        (3, 128, 128, 1, 16),
        (2, 20, 0, 1, 10),
        (1, 128, 0, 4, 64),
        (5, 64, 4, 3, 0),
    ] {
        let context = format!("{heads} heads of {width}, {rows} rows, {pairs} pairs");
        let stride = width + gap;
        let layout = HeadLayout {
            rows,
            row_stride: heads * stride,
            ..HeadLayout::row(heads, stride)
        };
        let x = random.grid(3 + rows * heads * stride, 1.0 / 32.0);
        let weight = random.grid(width, 1.0 / 256.0);
        let turns = rotation(random, pairs);
        let epsilon = 0.25;
        let mut expected = Vec::new();
        for head in 0..heads {
            let mean: Vec<f64> = (0..width)
                .map(|i| {
                    let row = |row| f64::from(x[3 + row * heads * stride + head * stride + i]);
                    (0..rows).map(row).sum::<f64>() / rows as f64
                })
                .collect();
            let square = mean.iter().map(|v| v * v).sum::<f64>() / width as f64;
            let normal: Vec<f64> = mean
                .iter()
                .zip(&weight)
                .map(|(v, w)| v / (square + epsilon).sqrt() * (1.0 + f64::from(*w)))
                .collect();
            let mut turned = normal.clone();
            for (i, turn) in turns.iter().enumerate() {
                let [cos, sin] = turn.map(f64::from);
                let (a, b) = (normal[i], normal[i + pairs]);
                (turned[i], turned[i + pairs]) = (a * cos - b * sin, b * cos + a * sin);
            }
            expected.extend(turned);
        }
        let input = gpu.buffer(&x);
        let input = At {
            buffer: &input,
            offset: 12,
        };
        let norm = HeadNorm::new(&gpu.buffer(&weight), width, epsilon as f32).unwrap();
        for format in FORMATS {
            let kernels = kernels(&gpu, format);
            // Two heads before and one after stay as they were.
            let blank = vec![2.0; (heads + 3) * width];
            let (plain, stored) = (gpu.buffer(&blank), history(&gpu, format, &blank));
            let at = |buffer, bytes: usize| At {
                buffer,
                offset: (2 * width * bytes) as u64,
            };
            gpu.run(|enc| {
                kernels
                    .encode_heads(enc, &norm, input, layout, &turns, at(&plain, 4))
                    .unwrap();
                let output = at(&stored, format.bytes());
                kernels
                    .encode_heads_to_history(enc, &norm, input, layout, &turns, output)
                    .unwrap();
            });
            let limit = match format {
                HistoryFormat::F16 => 2e-3,
                HistoryFormat::F32 => 1e-5,
            };
            let outputs = [
                (floats(&plain), 1e-5),
                (from_history(&stored, format), limit),
            ];
            for (output, limit) in outputs {
                let (before, rest) = output.split_at(2 * width);
                let (output, after) = rest.split_at(heads * width);
                let difference = largest_difference(output, &expected);
                assert!(difference <= limit, "{context}, {format:?}: {difference}");
                assert!(before.iter().chain(after).all(|&value| value == 2.0));
            }
        }
    }
}

#[test]
fn values_are_stored_at_their_position() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CHOSEN_ATTENTION) else {
        return;
    };
    let values = Random(12).grid(300, 1.0 / 32.0);
    for format in FORMATS {
        let input = gpu.buffer(&[&values[..], &[7.0]].concat());
        let output = history(&gpu, format, &[2.0; 304]);
        let at = At {
            buffer: &output,
            offset: 2 * format.bytes() as u64,
        };
        gpu.run(|enc| {
            kernels(&gpu, format)
                .encode_store(enc, (&input).into(), 300, at)
                .unwrap();
        });
        let expected = [&[2.0; 2], &values[..], &[2.0; 2]].concat();
        assert_eq!(from_history(&output, format), expected, "{format:?}");
    }
}

#[test]
fn a_score_adds_the_positive_products_of_the_query_heads() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CHOSEN_ATTENTION) else {
        return;
    };
    let random = &mut Random(13);
    for (heads, width, keys) in [(4, 128, 700), (1, 4, 1), (3, 12, 256)] {
        let queries = random.grid(heads * width, 1.0 / 32.0);
        let index = random.grid(keys * width, 1.0 / 32.0);
        let expected: Vec<f64> = index
            .chunks_exact(width)
            .map(|key| {
                let product = |query: &[f32]| -> f64 {
                    let pairs = wide(query).into_iter().zip(wide(key));
                    pairs.map(|(q, k)| q * k).sum()
                };
                let products = queries.chunks_exact(width).map(product);
                products.map(|product| product.max(0.0)).sum::<f64>() * 0.125
            })
            .collect();
        assert!(keys == 1 || expected.iter().any(|&score| score > 1.0));
        for format in FORMATS {
            let index = IndexKeys {
                keys: &history(&gpu, format, &index),
                count: keys,
                width,
            };
            let scores = gpu.buffer(&vec![SENTINEL; keys + 1]);
            gpu.run(|enc| {
                kernels(&gpu, format)
                    .encode_scores(enc, &gpu.buffer(&queries), heads, index, 0.125, &scores)
                    .unwrap();
            });
            // Products of these values are exact in 32 bits.
            let scores = floats(&scores);
            assert_eq!(wide(&scores[..keys]), expected, "{keys} keys, {format:?}");
            assert_eq!(scores[keys], SENTINEL);
        }
    }
    let queries = gpu.buffer(&[1.0f32, 0.0, 0.0, 0.0]);
    let index = IndexKeys {
        keys: &gpu.buffer(&[f32::NAN, 1.0, 1.0, 1.0]),
        count: 1,
        width: 4,
    };
    let scores = gpu.buffer(&[SENTINEL]);
    gpu.run(|enc| {
        kernels(&gpu, HistoryFormat::F32)
            .encode_scores(enc, &queries, 1, index, 1.0, &scores)
            .unwrap();
    });
    assert_eq!(floats(&scores), [0.0]);
}

/// The positions of the best `keep` groups by a stable sort, then the unfinished group.
fn reference_choice(scores: &[f32], positions: usize, keep: usize, group: usize) -> Vec<usize> {
    let mut groups: Vec<usize> = (0..positions / group).collect();
    groups.sort_by(|&a, &b| {
        let (a, b) = (scores[a], scores[b]);
        let order = b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal);
        a.is_nan().cmp(&b.is_nan()).then(order)
    });
    groups.truncate(keep);
    groups.sort_unstable();
    groups
        .iter()
        .flat_map(|at| at * group..(at + 1) * group)
        .chain(positions - positions % group..positions)
        .collect()
}

#[test]
fn task_sizes_and_thread_limits_match_the_shader() {
    for (name, value) in [
        ("CHOSEN_BLOCK", TASK_ENTRIES as u64),
        ("CHOSEN_HEADS", TASK_HEADS as u64),
        ("CHOOSE_THREADS", GROUP_THREADS),
        ("CHOOSE_SIMDGROUPS", GROUP_THREADS / SIMD_LANES),
    ] {
        let declaration = format!("constant constexpr uint {name} = {value}u;");
        assert!(
            msl::CHOSEN_ATTENTION
                .lines()
                .any(|line| line.trim() == declaration),
            "{declaration}"
        );
    }
}

fn check_positions(list: &PositionList, expected: &[usize], context: &str) {
    assert_eq!(list.read(), expected, "{context}");
    // read() filters sentinels, so it cannot catch a hole before the final position.
    let mut slots: Vec<u32> = expected.iter().map(|&n| n as u32).collect();
    slots.resize(list.length, NO_POSITION);
    assert_eq!(bits(&floats(&list.buffer)), slots, "{context}");
}

#[test]
fn the_best_groups_and_the_unfinished_one_are_listed_in_order() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CHOSEN_ATTENTION) else {
        return;
    };
    let kernels = kernels(&gpu, HistoryFormat::F16);
    let random = &mut Random(14);
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let special = [
        nan, -inf, inf, 0.0, -0.0, 1e-40, -1e-40, 3.0, 3.0, -2.0, 1.5, inf,
    ];
    for (keep, group) in [(512, 4), (512, 1), (3, 5), (1, 1)] {
        let list = PositionList::new(&gpu.device, keep, group).unwrap();
        for groups in [0, 1, 2, 12, 255, 511, 512, 513, 2_500, 25_001] {
            let scores: [Vec<f32>; 6] = [
                (0..groups).map(|_| random.next() as f32).collect(),
                random.grid(groups, 0.25),
                (0..groups).map(|_| (random.next() % 3) as f32).collect(),
                (0..groups)
                    .map(|n| if n % 3 == 0 { -0.0 } else { 0.0 })
                    .collect(),
                (0..groups).map(|n| special[n % 12]).collect(),
                (0..groups)
                    .map(|n| if n % 7 == 5 { 2.0 } else { nan })
                    .collect(),
            ];
            for (kind, scores) in scores.iter().enumerate() {
                let positions = groups * group + random.next() as usize % group;
                let buffer = gpu.buffer(&[&scores[..], &[inf]].concat());
                gpu.run(|enc| {
                    kernels
                        .encode_choice(enc, &buffer, positions, &list)
                        .unwrap();
                });
                let expected = reference_choice(scores, positions, keep, group);
                let context = format!("kind {kind}: {keep} of {groups} groups of {group}");
                check_positions(&list, &expected, &context);
            }
        }
        // A shorter sequence may reuse a list whose last slot was live.
        let scores = gpu.buffer(&vec![f32::NAN; keep]);
        for positions in [list.length, keep * group, group - 1, 0] {
            gpu.run(|enc| {
                kernels
                    .encode_choice(enc, &scores, positions, &list)
                    .unwrap()
            });
            check_positions(&list, &(0..positions).collect::<Vec<_>>(), "reuse");
        }
    }
}

struct Case {
    sizes: AttentionSizes,
    keep: usize,
    group: usize,
    positions: usize,
}

const CASES: [Case; 5] = [
    Case {
        sizes: AttentionSizes {
            heads: 16,
            key_heads: 2,
            width: 256,
            scale: 0.0625,
        },
        keep: 512,
        group: 4,
        positions: 5_003,
    },
    Case {
        sizes: AttentionSizes {
            heads: 6,
            key_heads: 2,
            width: 20,
            scale: 0.25,
        },
        keep: 3,
        group: 4,
        positions: 40,
    },
    Case {
        sizes: AttentionSizes {
            heads: 2,
            key_heads: 2,
            width: 64,
            scale: 0.125,
        },
        keep: 5,
        group: 2,
        positions: 1,
    },
    // Scores of more than 89, whose exponential does not fit 32 bits.
    Case {
        sizes: AttentionSizes {
            heads: 2,
            key_heads: 1,
            width: 64,
            scale: 32.0,
        },
        keep: 5,
        group: 2,
        positions: 31,
    },
    // More heads on a key head than one task takes, a head that gives a second group of four values
    // to one lane only, and a list of more than one block.
    Case {
        sizes: AttentionSizes {
            heads: 20,
            key_heads: 2,
            width: 132,
            scale: 0.125,
        },
        keep: 9,
        group: 4,
        positions: 60,
    },
];

/// Queries and an output that follow four other values, and room for the parts.
struct Vectors {
    queries: Buffer,
    parts: Buffer,
    output: Buffer,
}

impl Vectors {
    fn new(gpu: &Gpu, queries: &[f32], parts: usize) -> Self {
        Self {
            queries: gpu.buffer(&[&[f32::NAN; 4], queries].concat()),
            parts: gpu.buffer(&[vec![f32::NAN; parts], vec![SENTINEL; 4]].concat()),
            output: gpu.buffer(&vec![SENTINEL; queries.len() + 8]),
        }
    }

    fn buffers(&self) -> AttentionBuffers<'_> {
        let at = |buffer| At { buffer, offset: 16 };
        AttentionBuffers {
            queries: at(&self.queries),
            parts: &self.parts,
            output: at(&self.output),
        }
    }

    /// The output, once nothing around it or behind the parts has changed.
    fn output(&self) -> Vec<f32> {
        let (parts, mut output) = (floats(&self.parts), floats(&self.output));
        assert_eq!(parts[parts.len() - 4..], [SENTINEL; 4]);
        assert_eq!(output.split_off(output.len() - 4), [SENTINEL; 4]);
        let values = output.split_off(4);
        assert_eq!(output, [SENTINEL; 4]);
        values
    }
}

#[test]
fn attention_reads_the_listed_positions_and_no_others() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CHOSEN_ATTENTION) else {
        return;
    };
    let random = &mut Random(15);
    for case in &CASES {
        let AttentionSizes {
            heads,
            key_heads,
            width,
            scale,
        } = case.sizes;
        let positions = case.positions;
        let row = key_heads * width;
        let queries = random.grid(heads * width, 1.0 / 128.0);
        let keys = random.grid(positions * row, 1.0 / 64.0);
        let values = random.grid(positions * row, 1.0 / 64.0);
        let scores = random.grid(positions / case.group + 1, 1.0);
        let list = PositionList::new(&gpu.device, case.keep, case.group).unwrap();
        let visible = reference_choice(&scores, positions, case.keep, case.group);

        let reference = |visible: &[usize]| {
            let mut outputs = Vec::new();
            for (head, query) in queries.chunks_exact(width).enumerate() {
                let query = wide(query);
                let of = |history: &[f32], position: usize| {
                    let start = position * row + head / (heads / key_heads) * width;
                    wide(&history[start..start + width])
                };
                let score = |&position: &usize| -> f64 {
                    let key = of(&keys, position);
                    let products = query.iter().zip(&key).map(|(q, k)| q * k);
                    products.sum::<f64>() * f64::from(scale)
                };
                let weights: Vec<f64> = visible.iter().map(|at| score(at).exp()).collect();
                let total: f64 = weights.iter().sum();
                let mut output = vec![0.0; width];
                for (&position, weight) in visible.iter().zip(weights) {
                    for (output, value) in output.iter_mut().zip(of(&values, position)) {
                        *output += value * weight / total;
                    }
                }
                outputs.extend(output);
            }
            outputs
        };
        let expected = reference(&visible);
        // The history may hold fewer positions than the list was made for.
        let fewer = positions.div_ceil(2);
        let within: Vec<usize> = visible.iter().copied().filter(|&at| at < fewer).collect();
        let expected_within = reference(&within);

        for format in FORMATS {
            let kernels = kernels(&gpu, format);
            let run = |keys: &[f32], values: &[f32], positions: usize| {
                let history = History {
                    keys: &history(&gpu, format, keys),
                    values: &history(&gpu, format, values),
                    positions,
                };
                let parts = case.sizes.part_values(case.keep, case.group).unwrap();
                let vectors = Vectors::new(&gpu, &queries, parts);
                gpu.run(|enc| {
                    kernels
                        .encode_choice(enc, &gpu.buffer(&scores), case.positions, &list)
                        .unwrap();
                    kernels
                        .encode_attention(enc, case.sizes, history, &list, vectors.buffers())
                        .unwrap();
                });
                assert_eq!(list.read(), visible);
                vectors.output()
            };
            let output = run(&keys, &values, positions);
            let difference = largest_difference(&output, &expected);
            assert!(
                difference <= 1e-5,
                "{positions} positions, {format:?}: {difference}"
            );

            // Values that are not read may be anything.
            let without = |history: &[f32], read: &[usize]| {
                let mut history = history.to_vec();
                for position in (0..positions).filter(|position| !read.contains(position)) {
                    history[position * row..][..row].fill(f32::NAN);
                }
                history
            };
            let (some_keys, some_values) = (without(&keys, &visible), without(&values, &visible));
            let again = run(&some_keys, &some_values, positions);
            assert_eq!(bits(&again), bits(&output), "{format:?}");
            let (some_keys, some_values) = (without(&keys, &within), without(&values, &within));
            let output = run(&some_keys, &some_values, fewer);
            let difference = largest_difference(&output, &expected_within);
            assert!(
                difference <= 1e-5,
                "{fewer} positions, {format:?}: {difference}"
            );
        }
    }
}

#[test]
fn a_head_without_a_finite_score_is_zero() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CHOSEN_ATTENTION) else {
        return;
    };
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let sizes = AttentionSizes {
        heads: 6,
        key_heads: 6,
        width: 4,
        scale: 0.5,
    };
    // The score of each head at the first and the last position, which hold the values 2 and 4.
    let scores = [
        [0.0, nan, inf, -inf, -inf, 0.0],
        [0.0, 0.0, 0.0, -inf, 0.0, 0.0],
    ];
    let queries = [[1.0f32, 0.0, 0.0, 0.0]; 6].concat();
    // One task reads both positions, two tasks read one each, or many tasks lie between those two.
    let cases = [1, 40, 1_100].map(|end| FORMATS.map(|format| (end, format)));
    for (end, format) in cases.into_iter().flatten() {
        let between = vec![[-inf; 6]; end - 1];
        let rows = [&scores[..1], &between, &scores[1..]].concat();
        let keys = rows
            .iter()
            .flatten()
            .flat_map(|&score| [score, 0.0, 0.0, 0.0]);
        let keys: Vec<f32> = keys.collect();
        let mut values = vec![0.0f32; 24 * (end + 1)];
        values[..24].fill(2.0);
        values[24 * end..].fill(4.0);
        let order: Vec<f32> = (0..=end).map(|position| position as f32).collect();
        let kernels = kernels(&gpu, format);
        let list = |keep| PositionList::new(&gpu.device, keep, 1).unwrap();
        let (both, last, unwritten) = (list(end + 1), list(1), list(end + 1));
        let (keys, values) = (history(&gpu, format, &keys), history(&gpu, format, &values));
        gpu.run(|enc| {
            for list in [&both, &last] {
                kernels
                    .encode_choice(enc, &gpu.buffer(&order), end + 1, list)
                    .unwrap();
            }
        });
        assert_eq!((both.read(), last.read()), ((0..=end).collect(), vec![end]));
        for (name, list, positions, expected) in [
            ("both", &both, end + 1, [3.0, 0.0, 0.0, 0.0, 4.0, 3.0]),
            (
                "the first of both",
                &both,
                1,
                [2.0, 0.0, 0.0, 0.0, 0.0, 2.0],
            ),
            ("the last", &last, end + 1, [4.0, 4.0, 4.0, 0.0, 4.0, 4.0]),
            ("none of one", &last, end, [0.0; 6]),
            ("none of both", &both, 0, [0.0; 6]),
            ("an unwritten list", &unwritten, end + 1, [0.0; 6]),
        ] {
            let past = History {
                keys: &keys,
                values: &values,
                positions,
            };
            let parts = sizes.part_values(end + 1, 1).unwrap();
            let vectors = Vectors::new(&gpu, &queries, parts);
            gpu.run(|enc| {
                kernels
                    .encode_attention(enc, sizes, past, list, vectors.buffers())
                    .unwrap();
            });
            let expected = expected.map(|value| [value; 4]).concat();
            assert_eq!(vectors.output(), expected, "{name} of {end}, {format:?}");
        }
    }
}

#[test]
fn sizes_that_do_not_fit_are_refused() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CHOSEN_ATTENTION) else {
        return;
    };
    let device = &gpu.device;
    for (keep, group) in [(0, 4), (4, 0), (0, 0), (514, 4), (usize::MAX, 2)] {
        assert!(PositionList::new(device, keep, group).is_err(), "{keep}");
    }
    assert_eq!(PositionList::new(device, 512, 4).unwrap().length, 2051);
    let list = PositionList::new(device, 2, 4).unwrap();
    let kernels = kernels(&gpu, HistoryFormat::F16);
    let words = |count: usize| gpu.buffer(&vec![0.0f32; count]);
    let (w8, w16, w32, w260) = (words(8), words(16), words(32), words(260));
    let (o8, o16, o32, o260) = (words(8), words(16), words(32), words(260));
    assert!(HeadNorm::new(&w8, 9, 1e-6).is_err());
    assert!(HeadNorm::new(&w8, 0, 1e-6).is_err());
    assert!(HeadNorm::new(&w8, 1 << 62, 1e-6).is_err());
    let too_long = |width| {
        let error = HeadNorm::new(&w8, width, 1e-6).unwrap_err().to_string();
        error.contains("more than 4294967264")
    };
    assert_eq!([4_294_967_264, 4_294_967_265].map(too_long), [false, true]);
    let most = u32::MAX as usize;
    assert_eq!(HeadLayout::row(2, most - 8).values(8), Some(most));
    assert_eq!(HeadLayout::row(2, most - 7).values(8), None);
    let norm = HeadNorm::new(&w8, 8, 1e-6).unwrap();
    let long = PositionList::new(device, 1, 1028).unwrap();
    let many = words((1 << 31) / 1028);
    let turn = [[1.0, 0.0]; 5];
    let at = |buffer, offset| At { buffer, offset };
    let row = HeadLayout::row;
    let rows = |rows, row_stride| HeadLayout {
        rows,
        row_stride,
        ..row(1, 8)
    };
    let index = |keys, count, width| IndexKeys { keys, count, width };
    let sizes = |heads, key_heads, width| AttentionSizes {
        heads,
        key_heads,
        width,
        scale: 1.0,
    };
    let past = |keys, values, positions| History {
        keys,
        values,
        positions,
    };
    let room = |sizes: AttentionSizes, keep| sizes.part_values(keep, 4).ok();
    assert_eq!(room(sizes(16, 2, 256), 512), Some(2 * 65 * 8 * 258));
    assert_eq!(room(sizes(18, 2, 4), 8), Some(2 * 2 * 2 * 8 * 6));
    assert_eq!(room(sizes(4, 2, 4), 514), None);
    assert_eq!(room(sizes(4, 2, 6), 2), None);
    assert_eq!(room(sizes(4, 0, 4), 2), None);
    assert_eq!(room(sizes(1 << 27, 1 << 27, 4), 2), None);
    assert_eq!(room(sizes(usize::MAX, usize::MAX, 4), 512), None);
    let least = room(sizes(4, 2, 4), 2).unwrap();
    let (parts, short) = (words(least), words(least - 1));
    let (large, other) = (words(8 * 262), words(8 * 262));
    // `new` gives every list a buffer of its own. This one has the buffer of another vector.
    let shared = PositionList {
        buffer: large.clone(),
        keep: 2,
        group: 4,
        length: 11,
    };
    let mut results = Vec::new();
    gpu.run(|enc| {
        let mut check = |name, expected: bool, result: Result<(), InferenceError>| {
            results.push((name, expected, result.is_ok()));
        };
        let heads = |input, layout, turn: &[[f32; 2]], output| {
            kernels.encode_heads(enc, &norm, input, layout, turn, output)
        };
        let (a, b) = (at(&w16, 0), at(&w32, 0));
        check("heads", true, heads(a, row(2, 8), &turn[..4], b));
        check("pairs", false, heads(a, row(2, 8), &turn, b));
        check("input", false, heads(a, row(2, 9), &turn[..4], b));
        check("offset", false, heads(at(&w16, 4), row(2, 8), &[], b));
        check("aligned", false, heads(at(&w32, 2), row(1, 8), &[], b));
        check("output", false, heads(b, row(2, 8), &[], at(&w16, 4)));
        check("rows", true, heads(b, rows(4, 8), &[], a));
        check("many rows", false, heads(b, rows(5, 8), &[], a));
        check("no rows", false, heads(b, rows(0, 8), &[], a));
        check("no heads", false, heads(b, row(0, 8), &[], a));
        check("apart", true, heads(b, row(2, 8), &[], at(&w32, 64)));
        check("overlap", false, heads(b, row(1, 8), &[], at(&w32, 28)));
        check("on the norm", false, heads(b, row(1, 8), &[], at(&w8, 0)));
        let store = |values, output| kernels.encode_store(enc, a, values, output);
        check("store", true, store(16, at(&w8, 0)));
        check("store input", false, store(17, b));
        check("store output", false, store(16, at(&w8, 4)));
        check("store overlap", false, store(8, at(&w16, 28)));
        check("store apart", true, store(8, at(&w16, 32)));
        let scores = |queries, heads, index, output| {
            kernels.encode_scores(enc, queries, heads, index, 1.0, output)
        };
        check("scores", true, scores(&w8, 2, index(&w16, 8, 4), &o8));
        check("no keys", true, scores(&w8, 2, index(&w16, 0, 4), &o8));
        check("queries", false, scores(&w8, 3, index(&w16, 8, 4), &o8));
        check("keys", false, scores(&w8, 2, index(&w16, 9, 4), &o16));
        check("score room", false, scores(&w8, 2, index(&w32, 9, 4), &o8));
        check("width", false, scores(&w8, 2, index(&w16, 1, 2), &o8));
        check("on queries", false, scores(&w8, 2, index(&w16, 8, 4), &w8));
        check("on keys", false, scores(&w8, 2, index(&w16, 8, 4), &w16));
        let choose = |positions| kernels.encode_choice(enc, &w8, positions, &list);
        check("choice", true, choose(35));
        check("few scores", false, choose(36));
        check("all positions", false, choose(usize::MAX));
        let choose = |positions| kernels.encode_choice(enc, &many, positions, &long);
        check("most positions", true, choose((1 << 31) - 1));
        check("more positions", false, choose(1 << 31));
        let attend_at = |sizes, queries, history, parts, output| {
            let buffers = AttentionBuffers {
                queries,
                parts,
                output,
            };
            kernels.encode_attention(enc, sizes, history, &list, buffers)
        };
        let attend = |sizes, queries, history, output| {
            attend_at(sizes, at(queries, 0), history, &parts, at(output, 0))
        };
        // 32 words hold 64 history values: 8 positions of 2 heads of 4 values.
        let (ok, whole) = (sizes(4, 2, 4), past(&w32, &o32, 8));
        check("attention", true, attend(ok, &w16, whole, &o16));
        for (name, keys, values, output) in [
            ("on queries", &w32, &w32, &w16),
            ("on keys", &o32, &w32, &o32),
            ("on values", &w32, &o32, &o32),
        ] {
            check(name, false, attend(ok, &w16, past(keys, values, 8), output));
        }
        check(
            "positions",
            false,
            attend(ok, &w16, past(&w32, &w32, 9), &o16),
        );
        check(
            "short keys",
            false,
            attend(ok, &w16, past(&w8, &w32, 8), &o16),
        );
        check(
            "short values",
            false,
            attend(ok, &w16, past(&w32, &w8, 8), &o16),
        );
        check("short queries", false, attend(ok, &w8, whole, &o16));
        check("short output", false, attend(ok, &w16, whole, &w8));
        let from = |queries, output| attend_at(ok, queries, whole, &parts, output);
        check("attention offsets", true, from(at(&w32, 16), at(&o260, 16)));
        check("query offset", false, from(at(&w32, 8), at(&o260, 16)));
        check("output offset", false, from(at(&w32, 16), at(&o260, 8)));
        check(
            "queries past the end",
            false,
            from(at(&w16, 16), at(&o260, 16)),
        );
        check(
            "output past the end",
            false,
            from(at(&w32, 16), at(&o16, 16)),
        );
        let through = |queries, keys, values, parts, output| {
            attend_at(
                ok,
                at(queries, 0),
                past(keys, values, 8),
                parts,
                at(output, 0),
            )
        };
        let (l, o) = (&large, &other);
        check("parts", true, through(l, l, l, o, &o16));
        check("parts and output", true, through(&w16, &w32, &w32, l, o));
        check("short parts", false, through(l, l, l, &short, &o16));
        check("parts on queries", false, through(l, &w32, &w32, l, &o16));
        check("parts on keys", false, through(&w16, l, &w32, l, &o16));
        check("parts on values", false, through(&w16, &w32, l, l, &o16));
        check("parts on output", false, through(&w16, &w32, &w32, l, l));
        let choose = |scores| kernels.encode_choice(enc, scores, 35, &shared);
        check("choice apart from scores", true, choose(o));
        check("choice on scores", false, choose(l));
        let listed = |parts, output| {
            let buffers = AttentionBuffers {
                queries: at(&w16, 0),
                parts,
                output: at(output, 0),
            };
            kernels.encode_attention(enc, ok, whole, &shared, buffers)
        };
        check("list apart", true, listed(o, &o16));
        check("parts on list", false, listed(l, &o16));
        check("output on list", false, listed(o, l));
        for wrong in [
            sizes(4, 3, 4),
            sizes(4, 0, 4),
            sizes(0, 1, 4),
            sizes(1, 1, 0),
            sizes(1, 1, 6),
            sizes(1, 1, 260),
        ] {
            check(
                "sizes",
                false,
                attend_at(
                    wrong,
                    at(&w260, 0),
                    past(&w32, &w32, 0),
                    &large,
                    at(&o260, 0),
                ),
            );
        }
    });
    for (name, expected, result) in results {
        assert_eq!(result, expected, "{name}");
    }
}
