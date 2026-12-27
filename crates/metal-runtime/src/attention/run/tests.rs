//! The run kernels against a 64-bit reference on the CPU.

use super::*;
use crate::attention::tests::{FORMATS, half_bits};
use crate::measurement::gpu_test_lock;
use crate::msl;
use crate::testing::{Gpu, Random, bits, floats, largest_difference};

const SENTINEL: f32 = 12345.0;

fn sizes(heads: usize, key_heads: usize, width: usize, scale: f32) -> AttentionSizes {
    AttentionSizes {
        heads,
        key_heads,
        width,
        scale,
    }
}

/// A run and what its query needs. Keys and values are `[length, key_heads, width]`.
#[derive(Clone)]
struct Setup {
    sizes: AttentionSizes,
    length: usize,
    queries: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    bias: Option<(usize, Vec<f32>)>,
    sink: Option<Vec<f32>>,
}

impl Setup {
    /// Values that fit in 16 bits. A bias that belongs to no position of the run is NaN.
    fn random(
        random: &mut Random,
        sizes: AttentionSizes,
        extent: Option<usize>,
        sink: bool,
        length: usize,
    ) -> Self {
        let stored = length * sizes.key_heads * sizes.width;
        let bias = extent.map(|extent| {
            let mut bias = random.grid(sizes.heads * extent, 1.0 / 64.0);
            for (i, value) in bias.iter_mut().enumerate() {
                if i % extent >= length {
                    *value = f32::NAN;
                }
            }
            (extent, bias)
        });
        Self {
            sizes,
            length,
            queries: random.grid(sizes.heads * sizes.width, 1.0 / 64.0),
            keys: random.grid(stored, 1.0 / 64.0),
            values: random.grid(stored, 1.0 / 32.0),
            bias,
            sink: sink.then(|| random.grid(sizes.heads, 1.0 / 32.0)),
        }
    }

    fn expected(&self) -> Vec<f64> {
        let AttentionSizes {
            heads,
            key_heads,
            width,
            scale,
        } = self.sizes;
        let mut output = Vec::new();
        for head in 0..heads {
            let key_head = head / (heads / key_heads);
            let at = |n: usize| (n * key_heads + key_head) * width;
            let query = &self.queries[head * width..][..width];
            let scores: Vec<f64> = (0..self.length)
                .map(|n| {
                    let key = &self.keys[at(n)..][..width];
                    let products = query.iter().zip(key);
                    let score: f64 = products.map(|(q, k)| f64::from(*q) * f64::from(*k)).sum();
                    let distance = self.length - 1 - n;
                    let bias = match &self.bias {
                        Some((extent, bias)) if distance < *extent => {
                            bias[head * extent + distance]
                        }
                        _ => 0.0,
                    };
                    score * f64::from(scale) + f64::from(bias)
                })
                .collect();
            let sink = self.sink.as_ref();
            let sink = sink.map_or(f64::NEG_INFINITY, |sink| f64::from(sink[head]));
            let best = scores.iter().copied().fold(sink, f64::max);
            let weights = scores.iter().map(|score| (score - best).exp());
            let total = weights.clone().sum::<f64>() + (sink - best).exp();
            let mut sum = vec![0.0; width];
            if total > 0.0 {
                for (n, weight) in weights.enumerate() {
                    for (sum, value) in sum.iter_mut().zip(&self.values[at(n)..][..width]) {
                        *sum += weight / total * f64::from(*value);
                    }
                }
            }
            output.extend(sum);
        }
        output
    }

    fn kernels(&self, gpu: &Gpu, format: HistoryFormat) -> RunAttention {
        let options = RunOptions {
            format,
            bias: self.bias.is_some(),
            sink: self.sink.is_some(),
        };
        let (device, library) = (&gpu.device, &gpu.library);
        RunAttention::new(
            device,
            library,
            self.sizes,
            options,
            InferenceError::Inference,
        )
        .unwrap()
    }

    /// The bytes of keys and values.
    fn stored(&self, format: HistoryFormat) -> [Vec<u8>; 2] {
        [&self.keys, &self.values].map(|values| match format {
            HistoryFormat::F32 => bytemuck::cast_slice(values).to_vec(),
            HistoryFormat::F16 => {
                let halves: Vec<u16> = values.iter().copied().map(half_bits).collect();
                bytemuck::cast_slice(&halves).to_vec()
            }
        })
    }

    /// The output if the run starts in place `start` of a ring whose other places are NaN.
    fn run(
        &self,
        gpu: &Gpu,
        kernels: &RunAttention,
        stored: &[Vec<u8>; 2],
        (start, capacity): (usize, usize),
    ) -> Vec<f32> {
        let [keys, values] = stored.each_ref().map(|stored| {
            let row = stored.len() / self.length;
            let mut places = vec![0xFF_u8; 16 + capacity * row];
            for (n, from) in stored.chunks_exact(row).enumerate() {
                places[16 + (start + n) % capacity * row..][..row].copy_from_slice(from);
            }
            gpu.buffer(&places)
        });
        let nan = [f32::NAN; 4];
        let queries = gpu.buffer(&[&nan, &self.queries[..], &nan].concat());
        let bias = self.bias.as_ref().map(|(extent, bias)| {
            let values = gpu.buffer(&[&nan[..1], &bias[..], &nan].concat());
            (*extent, values)
        });
        let sink = self.sink.as_ref();
        let sink = sink.map(|sink| gpu.buffer(&[&nan[..1], &sink[..], &nan].concat()));
        let room = kernels.part_values(self.length).unwrap();
        let parts = gpu.buffer(&vec![SENTINEL; room + 8]);
        let output = gpu.buffer(&vec![SENTINEL; self.queries.len() + 8]);
        let at = |buffer, offset| At { buffer, offset };
        let ring = Ring {
            keys: at(&keys, 16),
            values: at(&values, 16),
            capacity,
        };
        let query = RunQuery {
            queries: at(&queries, 16),
            bias: bias.as_ref().map(|(extent, values)| DistanceBias {
                values: at(values, 4),
                extent: *extent,
            }),
            sink: sink.as_ref().map(|sink| at(sink, 4)),
            parts: at(&parts, 16),
            output: at(&output, 16),
        };
        let first = 3 * capacity + start;
        let mut answer = None;
        gpu.run(|enc| {
            answer = Some(kernels.encode(enc, ring, first..first + self.length, query));
        });
        answer.unwrap().unwrap();
        let inside = |buffer| {
            let all = floats(buffer);
            let (before, rest) = all.split_at(4);
            let (inside, after) = rest.split_at(rest.len() - 4);
            assert!(before.iter().chain(after).all(|value| *value == SENTINEL));
            inside.to_vec()
        };
        self.check_parts(kernels, &inside(&parts));
        inside(&output)
    }

    /// A task writes the sums of the heads it has and nothing where others would be.
    fn check_parts(&self, kernels: &RunAttention, parts: &[f32]) {
        let AttentionSizes {
            heads,
            key_heads,
            width,
            ..
        } = self.sizes;
        let (task_heads, (_, tasks)) = (kernels.task_heads, split(self.length));
        let part = task_heads * (width + 2);
        for (task, part) in parts.chunks_exact(part).enumerate() {
            let chunk = task / tasks % kernels.chunks();
            let used = (heads / key_heads - chunk * task_heads).min(task_heads);
            let there = task < key_heads * kernels.chunks() * tasks;
            for (head, sums) in part.chunks_exact(width).take(task_heads).enumerate() {
                let blank = sums.contains(&SENTINEL);
                assert_eq!(blank, !there || head >= used, "task {task} head {head}");
            }
        }
    }

    /// The output of a run that starts in the first place.
    fn output(&self, gpu: &Gpu, format: HistoryFormat) -> Vec<f32> {
        let kernels = self.kernels(gpu, format);
        self.run(gpu, &kernels, &self.stored(format), (0, self.length))
    }
}

fn largest(expected: &[f64]) -> f64 {
    expected
        .iter()
        .fold(0.0, |most, value| value.abs().max(most))
}

#[test]
fn a_run_gives_the_reference_and_the_same_bits_at_every_place_of_the_ring() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::RUN_ATTENTION) else {
        return;
    };
    let random = &mut Random(41);
    let root = 128f32.sqrt().recip();
    let long = [1, 31, 32, 33, 1_023, 1_024, 4_096, 4_097];
    for (sizes, extent, sink, longest) in [
        (sizes(24, 8, 128, root), Some(1_024), true, 4_097),
        (sizes(32, 2, 128, root), None, false, 4_097),
        (sizes(4, 2, 256, 1.0 / 16.0), None, true, 4_097),
        (sizes(3, 1, 4, 0.5), Some(5), true, 10_000),
        (sizes(20, 2, 20, 0.25), Some(40), false, 10_000),
        (sizes(9, 1, 132, 32.0), None, false, 10_000),
    ] {
        let more = (longest > 4_097).then_some(longest);
        for length in long.into_iter().chain(more) {
            let setup = Setup::random(random, sizes, extent, sink, length);
            let expected = setup.expected();
            let limit = 1e-4 * largest(&expected);
            let (span, _) = split(length);
            let capacity = length + 40;
            // From the first place, up to the last one, over the end inside a block, between two
            // blocks and between two tasks, and in a ring without a free place.
            let places = [
                (0, capacity),
                (40, capacity),
                (capacity - 5, capacity),
                (capacity - 32, capacity),
                (capacity - span, capacity),
                (7 % length, length),
            ];
            for format in FORMATS {
                let (kernels, stored) = (setup.kernels(&gpu, format), setup.stored(format));
                let first = setup.run(&gpu, &kernels, &stored, places[0]);
                let context = format!("{sizes:?} {format:?} {length} positions");
                let difference = largest_difference(&first, &expected);
                assert!(difference <= limit, "{context}: {difference} {limit}");
                for place in &places[1..] {
                    let other = setup.run(&gpu, &kernels, &stored, *place);
                    assert!(bits(&other) == bits(&first), "{context} at {place:?}");
                }
            }
        }
    }
}

#[test]
fn options_without_effect_change_no_bit() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::RUN_ATTENTION) else {
        return;
    };
    let random = &mut Random(42);
    for (sizes, length) in [
        (sizes(24, 8, 128, 0.0625), 33),
        (sizes(24, 8, 128, 0.0625), 4_097),
        (sizes(5, 1, 132, 0.0625), 100),
    ] {
        let plain = Setup::random(random, sizes, None, false, length);
        let zeros = (length + 3, vec![0.0; sizes.heads * (length + 3)]);
        let never = vec![f32::NEG_INFINITY; sizes.heads];
        for format in FORMATS {
            let expected = bits(&plain.output(&gpu, format));
            for (bias, sink) in [
                (Some(&zeros), None),
                (None, Some(&never)),
                (Some(&zeros), Some(&never)),
            ] {
                let context = format!("{} {}", bias.is_some(), sink.is_some());
                let with = Setup {
                    bias: bias.cloned(),
                    sink: sink.cloned(),
                    ..plain.clone()
                };
                assert!(bits(&with.output(&gpu, format)) == expected, "{context}");
            }
        }
    }
}

#[test]
fn a_sink_far_from_the_scores_takes_all_or_nothing() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::RUN_ATTENTION) else {
        return;
    };
    let sizes = sizes(24, 8, 128, 0.0625);
    let plain = Setup::random(&mut Random(43), sizes, None, false, 300);
    let with = |score: f32| Setup {
        sink: Some(vec![score; sizes.heads]),
        ..plain.clone()
    };
    for format in FORMATS {
        let all = with(1e4).output(&gpu, format);
        assert!(all.iter().all(|value| *value == 0.0));
        let plain = plain.output(&gpu, format);
        let expected: Vec<f64> = plain.iter().copied().map(f64::from).collect();
        let nothing = with(-60.0).output(&gpu, format);
        assert!(largest_difference(&nothing, &expected) <= 1e-6);
    }
}

#[test]
fn a_head_with_a_broken_score_is_zero_and_the_others_keep_their_bits() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::RUN_ATTENTION) else {
        return;
    };
    let random = &mut Random(44);
    for length in [40, 10_000] {
        let mut setup = Setup::random(random, sizes(20, 2, 20, 0.25), None, false, length);
        let (span, _) = split(length);
        let zeros = vec![0.0; 20 * length];
        setup.bias = Some((length, zeros.clone()));
        let plain = setup.output(&gpu, HistoryFormat::F32);
        for broken in [0, length / 2, length - 1] {
            let mut bias = zeros.clone();
            bias[length + broken] = f32::NAN;
            bias[6 * length + broken] = f32::INFINITY;
            bias[13 * length..14 * length].fill(f32::NEG_INFINITY);
            // One position, the whole first task and the latest block count for nothing.
            bias[17 * length + broken] = f32::NEG_INFINITY;
            bias[18 * length + length - span..19 * length].fill(f32::NEG_INFINITY);
            bias[19 * length..][..32].fill(f32::NEG_INFINITY);
            setup.bias = Some((length, bias));
            let expected = setup.expected();
            for format in FORMATS {
                let output = setup.output(&gpu, format);
                let difference = largest_difference(&output, &expected);
                assert!(difference <= 1e-4 * largest(&expected), "{difference}");
                for (head, values) in output.chunks(20).enumerate() {
                    let same = bits(values) == bits(&plain[head * 20..][..20]);
                    match head {
                        1 | 6 | 13 => assert!(values.iter().all(|value| *value == 0.0), "{head}"),
                        17..=19 => assert!(!same, "{head}"),
                        _ => assert!(same, "{head}"),
                    }
                }
            }
        }
    }
}

#[test]
fn a_run_that_does_not_fit_is_refused() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::RUN_ATTENTION) else {
        return;
    };
    let new = |sizes, on| {
        let options = RunOptions {
            format: HistoryFormat::F32,
            bias: on,
            sink: on,
        };
        let (device, library) = (&gpu.device, &gpu.library);
        RunAttention::new(device, library, sizes, options, InferenceError::Inference)
    };
    for (heads, key_heads, width) in [
        (4, 3, 8),
        (4, 0, 8),
        (0, 1, 8),
        (4, 2, 6),
        (4, 2, 0),
        (4, 2, 260),
    ] {
        assert!(new(sizes(heads, key_heads, width, 1.0), true).is_err());
    }
    // Three, four, five and nine query heads on a key head. More than four go in tasks of eight.
    for (heads, values) in [
        (24, 8 * 4 * 10),
        (32, 8 * 4 * 10),
        (40, 8 * 8 * 10),
        (72, 8 * 16 * 10),
    ] {
        let kernels = new(sizes(heads, 8, 8, 1.0), true).unwrap();
        for (longest, tasks) in [(1, 1), (33, 2), (4_096, 128), (100_000, 128)] {
            assert_eq!(kernels.part_values(longest).unwrap(), tasks * values);
        }
    }
    let many = new(sizes(1 << 20, 1 << 20, 256, 1.0), true).unwrap();
    assert!(many.part_values(4_096).is_err());

    // 40 positions in a ring of 64 places.
    let kernels = new(sizes(4, 2, 8, 0.5), true).unwrap();
    let plain = new(sizes(4, 2, 8, 0.5), false).unwrap();
    let room = kernels.part_values(40).unwrap();
    let counts = [1_024, 1_024, 32, 20, 4, room, 32];
    let full = counts.map(|values| gpu.buffer(&vec![0_u8; 16 + 4 * values]));
    let less = counts.map(|values| gpu.buffer(&vec![0_u8; 15 + 4 * values]));
    let shared = gpu.buffer(&[0_u8; 16 + 4 * 1_024]);
    let at = |buffer| At { buffer, offset: 16 };
    let off = |buffer, offset| At { buffer, offset };
    let bias = |values, extent| Some(DistanceBias { values, extent });
    let ring = Ring {
        keys: at(&full[0]),
        values: at(&full[1]),
        capacity: 64,
    };
    let query = RunQuery {
        queries: at(&full[2]),
        bias: bias(at(&full[3]), 5),
        sink: Some(at(&full[4])),
        parts: at(&full[5]),
        output: at(&full[6]),
    };
    let places = |capacity| Ring { capacity, ..ring };
    let keys = |keys| Ring { keys, ..ring };
    let values = |values| Ring { values, ..ring };
    let queries = |queries| RunQuery { queries, ..query };
    let biased = |bias| RunQuery { bias, ..query };
    let sink = |sink| RunQuery { sink, ..query };
    let parts = |parts| RunQuery { parts, ..query };
    let output = |output| RunQuery { output, ..query };
    let same = at(&shared);
    let (to_parts, to_output) = (parts(same), output(same));
    let mut cases = vec![
        ("0 positions", ring, 3..3, query),
        ("65 positions", ring, 0..65, query),
        ("ring of 0 places", places(0), 0..40, query),
        ("ring of 2147483648 places", places(1 << 31), 0..40, query),
        ("options", ring, 0..40, biased(None)),
        ("options", ring, 0..40, sink(None)),
        ("extent", ring, 0..40, biased(bias(at(&full[3]), 0))),
        ("extent", ring, 0..40, biased(bias(at(&full[3]), 1 << 31))),
        ("keys: 8 is", keys(off(&full[0], 8)), 0..40, query),
        ("values: 8 is", values(off(&full[1], 8)), 0..40, query),
        ("queries: 8 is", ring, 0..40, queries(off(&full[2], 8))),
        ("parts: 8 is", ring, 0..40, parts(off(&full[5], 8))),
        ("output: 8 is", ring, 0..40, output(off(&full[6], 8))),
        ("bias", ring, 0..40, biased(bias(off(&full[3], 14), 5))),
        ("sinks", ring, 0..40, sink(Some(off(&full[4], 14)))),
        ("keys: 4096 bytes", keys(at(&less[0])), 0..40, query),
        ("values: 4096 bytes", values(at(&less[1])), 0..40, query),
        ("queries: 128 bytes", ring, 0..40, queries(at(&less[2]))),
        ("bias: 80 bytes", ring, 0..40, biased(bias(at(&less[3]), 5))),
        ("sinks: 16 bytes", ring, 0..40, sink(Some(at(&less[4])))),
        ("parts: 640 bytes", ring, 0..40, parts(at(&less[5]))),
        ("output: 128 bytes", ring, 0..40, output(at(&less[6]))),
        (
            "parts and output",
            ring,
            0..40,
            RunQuery {
                parts: same,
                ..to_output
            },
        ),
    ];
    for (name, query) in [
        ("parts and input", to_parts),
        ("output and input", to_output),
    ] {
        cases.extend([
            (name, keys(same), 0..40, query),
            (name, values(same), 0..40, query),
            (
                name,
                ring,
                0..40,
                RunQuery {
                    queries: same,
                    ..query
                },
            ),
            (
                name,
                ring,
                0..40,
                RunQuery {
                    bias: bias(same, 5),
                    ..query
                },
            ),
            (
                name,
                ring,
                0..40,
                RunQuery {
                    sink: Some(same),
                    ..query
                },
            ),
        ]);
    }
    let names: Vec<_> = cases.iter().map(|case| case.0).collect();
    let mut answers = Vec::new();
    let mut unasked = None;
    gpu.run(|enc| {
        unasked = Some(plain.encode(enc, ring, 0..40, query));
        for (_, ring, positions, query) in cases {
            answers.push(kernels.encode(enc, ring, positions, query));
        }
    });
    let refused = |answer: &Result<(), InferenceError>, text: &str| matches!(answer, Err(InferenceError::InvalidInput(message)) if message.contains(text));
    assert!(refused(&unasked.unwrap(), "options"));
    for (name, answer) in names.iter().zip(&answers) {
        assert!(refused(answer, name), "{name}: {answer:?}");
    }
    for buffer in [&full[5], &full[6], &shared] {
        assert!(floats(buffer).iter().all(|value| *value == 0.0));
    }
    let mut answer = None;
    gpu.run(|enc| answer = Some(kernels.encode(enc, ring, 0..40, query)));
    answer.unwrap().unwrap();
    assert!(floats(&full[5]).iter().any(|value| *value != 0.0));
}

#[test]
fn task_sizes_match_the_shader() {
    for line in [
        format!("constant constexpr uint RUN_BLOCK = {BLOCK}u;"),
        format!("constant constexpr uint RUN_MOST_HEADS = {MOST_HEADS}u;"),
    ] {
        assert!(msl::RUN_ATTENTION.contains(&line), "{line}");
    }
    // Up to 128 tasks of one block, then as many blocks for each task as it takes.
    assert_eq!(split(1), (32, 1));
    assert_eq!(split(4_096), (32, 128));
    assert_eq!(split(4_097), (64, 65));
    assert_eq!(split(10_000), (96, 105));
}
