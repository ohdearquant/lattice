//! Experts without a gate against a 64-bit reference on the CPU.

use super::super::tests::{Packed, packed, product, ranked, router};
use super::*;
use crate::dense::DenseFormat;
use crate::measurement::gpu_test_lock;
use crate::testing::{self, Random, bits, floats, largest_difference, wide};
use crate::{concat_msl, msl};
use lattice_inference_core::routing_sigmoid;

const SHADERS: &str = concat_msl!(
    msl::GEMV_DENSE,
    msl::GEMV_Q4,
    msl::EXPERTS,
    msl::BIASED_ROUTE,
    msl::SQUARED_EXPERTS,
);
const SENTINEL: f32 = 12345.0;
const SCALE: f32 = 2.5;

struct Gpu {
    base: testing::Gpu,
    kernels: SquaredExpertKernels,
}

impl std::ops::Deref for Gpu {
    type Target = testing::Gpu;

    fn deref(&self) -> &testing::Gpu {
        &self.base
    }
}

impl Gpu {
    fn new() -> Option<Self> {
        let base = testing::Gpu::new(SHADERS)?;
        let kernels =
            SquaredExpertKernels::new(&base.device, &base.library, InferenceError::Inference)
                .unwrap();
        Some(Self { base, kernels })
    }

    /// Run one step, which replaces the outputs or adds to `x`. The output has one value more than
    /// the hidden size. The scratch values come last.
    fn step(
        &self,
        layer: &ExpertLayer<SquaredExperts>,
        x: &[f32],
        mode: ExpertOutput,
    ) -> (Vec<f32>, ExpertRoute, Vec<f32>) {
        let chosen = layer.params.chosen as usize;
        let route = ExpertRoute::new(&self.device, chosen).unwrap();
        let inner = self.buffer(&vec![SENTINEL; chosen * layer.bank.bank.width as usize]);
        let mut start = vec![SENTINEL; x.len() + 1];
        if mode == ExpertOutput::Add {
            start[..x.len()].copy_from_slice(x);
        }
        let output = self.buffer(&start);
        let vectors = ExpertVectors {
            input: &self.buffer(x),
            inner: &inner,
            output: &output,
        };
        self.run(|enc| {
            self.kernels
                .encode_layer(enc, layer, &route, vectors, mode)
                .unwrap();
        });
        (floats(&output), route, floats(&inner))
    }
}

/// Random experts and their reference.
pub(in crate::experts) struct Source {
    sides: [usize; 2],
    up: Vec<Packed>,
    down: Vec<Packed>,
}

impl Source {
    pub(in crate::experts) fn new(
        random: &mut Random,
        [hidden, width]: [usize; 2],
        experts: usize,
    ) -> Self {
        let mut matrices = |rows, columns| {
            (0..experts)
                .map(|_| packed(random, rows, columns))
                .collect()
        };
        Self {
            sides: [hidden, width],
            up: matrices(width, hidden),
            down: matrices(hidden, width),
        }
    }

    /// A bank that holds `experts` in the order given, with `padding` bytes after each up matrix
    /// and twice as many after each down matrix.
    pub(in crate::experts) fn bank(
        &self,
        gpu: &testing::Gpu,
        experts: &[usize],
        padding: usize,
    ) -> SquaredBank {
        let matrices = |header: usize, padding: usize, all: &[Packed]| {
            let mut file = vec![0xFF; header];
            for &expert in experts {
                file.extend(&all[expert].blocks);
                file.resize(file.len() + padding, 0xFF);
            }
            SlotMatrices {
                buffer: gpu.buffer(&file),
                offset: header as u64,
                stride: (all[0].blocks.len() + padding) as u64,
            }
        };
        let up = matrices(36, padding, &self.up);
        let down = matrices(12, 2 * padding, &self.down);
        SquaredBank::new(self.sides, experts.len(), up, down).unwrap()
    }

    pub(in crate::experts) fn all(&self, gpu: &testing::Gpu) -> SquaredBank {
        self.bank(gpu, &Vec::from_iter(0..self.up.len()), 0)
    }

    pub(in crate::experts) fn add(&self, sum: &mut [f64], expert: usize, weight: f64, x: &[f64]) {
        let inner: Vec<f64> = product(&self.up[expert].values, x)
            .iter()
            .map(|value| value.max(0.0).powi(2))
            .collect();
        for (sum, value) in sum
            .iter_mut()
            .zip(product(&self.down[expert].values, &inner))
        {
            *sum += weight * value;
        }
    }
}

#[test]
fn a_step_adds_the_experts_with_the_best_biased_scores() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    let random = &mut Random(11);
    let mut moved = 0;
    for (hidden, width, experts, chosen) in [
        (64, 32, 5, 3),
        (96, 160, 6, 1),
        (96, 160, 6, 6),
        (2688, 192, 8, 6),
        (96, 1856, 7, 6),
    ] {
        let context = format!("{chosen} of {experts} experts, {hidden} by {width}");
        let source = Source::new(random, [hidden, width], experts);
        let weights = random.grid(experts * hidden, 1.0 / 2048.0);
        let bias = random.grid(experts, 1.0 / 256.0);
        let router = router(&gpu, &weights, experts, DenseFormat::F32);
        let bank = source.all(&gpu);
        let layer = ExpertLayer::squared(&gpu.device, bank, router, chosen, &bias, SCALE).unwrap();
        let x = random.grid(hidden, 1.0 / 32.0);
        let scores: Vec<f32> = product(&weights, &wide(&x))
            .iter()
            .map(|score| *score as f32)
            .collect();
        let ids = ranked(&scores, &bias, chosen);
        moved += usize::from(ids != ranked(&scores, &vec![0.0; experts], chosen));
        let shares: Vec<f64> = ids
            .iter()
            .map(|&id| f64::from(routing_sigmoid(scores[id])))
            .collect();
        let total: f64 = shares.iter().sum();

        for (mode, mut expected) in [
            (ExpertOutput::Replace, vec![0.0; hidden]),
            (ExpertOutput::Add, wide(&x)),
        ] {
            let (output, route, _) = gpu.step(&layer, &x, mode);
            assert_eq!(route.missing(), 0);
            for ((expert, &id), share) in route.read().iter().zip(&ids).zip(&shares) {
                let weight = share / total * f64::from(SCALE);
                assert_eq!((expert.id, expert.slot), (id, Some(id)), "{context}");
                let difference = (f64::from(expert.weight) - weight).abs();
                assert!(difference <= 1e-6, "{context}: {expert:?} against {weight}");
                source.add(&mut expected, id, weight, &wide(&x));
            }
            let difference = largest_difference(&output[..hidden], &expected);
            let largest = expected.iter().fold(0.0, |a: f64, b| a.max(b.abs()));
            assert!(
                largest > 0.01,
                "{context}: outputs of {largest} test little"
            );
            assert!(
                difference <= 1e-5 * largest,
                "{context}: {difference} of {largest}"
            );
            assert_eq!(output[hidden], SENTINEL, "{context}");
        }
    }
    assert!(moved > 0, "no bias changed a choice");
}

#[test]
fn a_nan_in_the_input_reaches_every_output() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    let random = &mut Random(12);
    let bank = Source::new(random, [64, 32], 3).all(&gpu);
    let weights = random.grid(3 * 64, 1.0 / 2048.0);
    let router = router(&gpu, &weights, 3, DenseFormat::F32);
    let layer = ExpertLayer::squared(&gpu.device, bank, router, 2, &[0.0; 3], SCALE).unwrap();
    let mut x = [1.0f32; 64];
    x[40] = f32::NAN;
    let (output, ..) = gpu.step(&layer, &x, ExpertOutput::Replace);
    assert!(output[..64].iter().all(|value| value.is_nan()));
    assert_eq!(output[64], SENTINEL);
}

#[test]
fn squares_keep_nans_and_leave_the_values_after_them() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    // More than one threadgroup, the last one not full.
    let mut values = Random(15).grid(304, 1.0 / 16.0);
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    values[..6].copy_from_slice(&[nan, -nan, inf, -inf, -0.0, 0.0]);
    values[300..].fill(-3.0);
    let buffer = gpu.buffer(&values);
    gpu.run(|enc| {
        let square = |count| gpu.kernels.encode_square(enc, &buffer, count);
        assert!(square(305).is_err());
        square(300).unwrap();
    });
    for (i, (&seen, &v)) in floats(&buffer).iter().zip(&values).enumerate() {
        let expected = match v {
            v if i >= 300 => v,
            v if v < 0.0 => 0.0,
            v => v * v,
        };
        let same = seen == expected || (seen.is_nan() && expected.is_nan());
        assert!(same, "{v} became {seen}, not {expected}");
    }
}

#[test]
fn moving_experts_changes_no_bit_and_a_missing_one_is_reported() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    let random = &mut Random(13);
    let (hidden, width, experts, chosen) = (128, 96, 7, 3);
    let source = Source::new(random, [hidden, width], experts);
    let weights = random.grid(experts * hidden, 1.0 / 2048.0);
    let bias = random.grid(experts, 1.0 / 256.0);
    let router = router(&gpu, &weights, experts, DenseFormat::F32);
    let x = random.grid(hidden, 1.0 / 32.0);
    let layer_of = |bank| {
        ExpertLayer::squared(&gpu.device, bank, router.clone(), chosen, &bias, SCALE).unwrap()
    };
    let mode = ExpertOutput::Replace;
    let (expected, route, _) = gpu.step(&layer_of(source.all(&gpu)), &x, mode);
    let ids: Vec<usize> = route.read().iter().map(|expert| expert.id).collect();

    // Only the chosen experts are in memory, worst first, in slots that are not their ids.
    let held: Vec<usize> = ids.iter().rev().copied().collect();
    let mut small = layer_of(source.bank(&gpu, &held, 20));
    for id in 0..experts {
        let slot = held.iter().position(|&held| held == id);
        small.set_slot(id, slot).unwrap();
    }
    let (moved, route, _) = gpu.step(&small, &x, mode);
    assert_eq!(bits(&moved), bits(&expected));
    assert_eq!(route.missing(), 0);
    let slots: Vec<_> = route.read().iter().map(|expert| expert.slot).collect();
    assert_eq!(slots, [Some(2), Some(1), Some(0)]);

    small.set_slot(ids[1], None).unwrap();
    let (output, route, inner) = gpu.step(&small, &x, mode);
    assert_eq!(route.missing(), 1);
    // Nothing is read for the second expert, whose weights would lie outside the buffer.
    assert_eq!(inner[width..2 * width], [SENTINEL; 96]);
    assert!(output[..hidden].iter().all(|value| value.is_nan()));
    assert_eq!(output[hidden], SENTINEL);
}

#[test]
fn sizes_and_vectors_that_do_not_fit_are_refused() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    let bank = Source::new(&mut Random(14), [32, 32], 2).all(&gpu);
    let changes: [fn(&mut SlotMatrices); 5] = [
        |matrices| matrices.offset += 4,
        |matrices| matrices.offset -= 2,
        |matrices| matrices.stride -= 2,
        |matrices| matrices.stride -= 4,
        |matrices| matrices.stride = u64::MAX - 3,
    ];
    let rebuild = |slots, up: &SlotMatrices, down: &SlotMatrices| {
        SquaredBank::new([32, 32], slots, up.clone(), down.clone())
    };
    assert!(rebuild(2, &bank.up, &bank.down).is_ok());
    assert!(rebuild(0, &bank.up, &bank.down).is_err());
    assert!(rebuild(3, &bank.up, &bank.down).is_err());
    for change in changes {
        let (mut up, mut down) = (bank.up.clone(), bank.down.clone());
        change(&mut up);
        change(&mut down);
        assert!(rebuild(2, &up, &bank.down).is_err());
        assert!(rebuild(2, &bank.up, &down).is_err());
    }

    let scoring = gpu.buffer(&vec![0.0f32; (MAX_EXPERTS + 1) * 32]);
    let layer = |sides: [usize; 2], chosen, biases, scale| {
        let router = DenseMatrix::new(&scoring, 0, sides, DenseFormat::F32).unwrap();
        let bias = vec![0.0; biases];
        ExpertLayer::squared(&gpu.device, bank.clone(), router, chosen, &bias, scale)
    };
    for (experts, chosen) in [(4, 0), (4, 5), (1, 1), (MAX_EXPERTS + 1, 1)] {
        assert!(
            layer([experts, 32], chosen, experts, SCALE).is_err(),
            "{chosen} of {experts}"
        );
    }
    for columns in [31, 33] {
        assert!(
            layer([4, columns], 2, 4, SCALE).is_err(),
            "{columns} columns"
        );
    }
    for biases in [3, 5] {
        assert!(layer([4, 32], 2, biases, SCALE).is_err(), "{biases} biases");
    }
    for scale in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::from_bits(1)] {
        assert!(layer([4, 32], 2, 4, scale).is_err(), "scale {scale}");
    }
    let many = layer([65, 32], 1, 65, SCALE).unwrap();
    let layer = layer([4, 32], 2, 4, SCALE).unwrap();

    let [one, two] = [1, 2].map(|chosen| ExpertRoute::new(&gpu.device, chosen).unwrap());
    let zeros = |count: usize| gpu.buffer(&vec![0.0f32; count]);
    let (long, short, half) = (zeros(64), zeros(31), zeros(32));
    let (inner, output) = (zeros(64), zeros(32));
    // Whether a step takes the vectors.
    let cases = [
        (&two, [&long, &inner, &output], true),
        (&two, [&output, &inner, &output], true),
        (&one, [&long, &inner, &output], false),
        (&two, [&long, &half, &output], false),
        (&two, [&short, &inner, &output], false),
        (&two, [&long, &short, &output], false),
        (&two, [&long, &inner, &short], false),
        (&two, [&inner, &inner, &output], false),
        (&two, [&long, &inner, &inner], false),
        (&two, [&long, &scoring, &output], false),
        (&two, [&long, &inner, &scoring], false),
        (&two, [&long, &bank.up.buffer, &output], false),
        (&two, [&long, &inner, &bank.up.buffer], false),
        (&two, [&long, &bank.down.buffer, &output], false),
        (&two, [&long, &inner, &bank.down.buffer], false),
    ];
    let mut results = Vec::new();
    let mut scored = Vec::new();
    gpu.run(|enc| {
        let mode = ExpertOutput::Add;
        for (route, [input, inner, output], _) in cases {
            let vectors = ExpertVectors {
                input,
                inner,
                output,
            };
            let step = gpu.kernels.encode_layer(enc, &layer, route, vectors, mode);
            results.push(step.is_ok());
        }
        // One expert takes 32 values of scratch space, the 65 scores take one each.
        for inner in [&zeros(64), &zeros(65)] {
            let vectors = ExpertVectors {
                input: &long,
                inner,
                output: &output,
            };
            let step = gpu.kernels.encode_layer(enc, &many, &one, vectors, mode);
            scored.push(step.is_ok());
        }
    });
    assert_eq!(results, cases.map(|(_, _, expected)| expected));
    assert_eq!(scored, [false, true]);

    // Check both ends of the scores beyond the chosen product. Never submit
    // these commands, even if a missing check would accept an overlap.
    let queue = crate::command_queue(&gpu.device).unwrap();
    let scratch = zeros(512);
    for up in [true, false] {
        for offset in [128, 256, 260] {
            let mut shifted = bank.clone();
            let weight = if up {
                &mut shifted.up
            } else {
                &mut shifted.down
            };
            weight.buffer = scratch.clone();
            weight.offset = offset;
            let moved = rebuild(2, &shifted.up, &shifted.down).unwrap();
            let shifted = ExpertLayer::squared(
                &gpu.device,
                moved,
                many.router.clone(),
                1,
                &[0.0; 65],
                SCALE,
            )
            .unwrap();
            let vectors = ExpertVectors {
                input: &long,
                inner: &scratch,
                output: &output,
            };
            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            let step =
                gpu.kernels
                    .encode_layer(enc, &shifted, &one, vectors, ExpertOutput::Replace);
            enc.end_encoding();
            if offset == 260 {
                step.unwrap();
            } else {
                assert!(
                    matches!(step, Err(InferenceError::InvalidInput(ref msg))
                    if msg.contains("expert weights and a written vector overlap")),
                    "SCORE_SPAN up={up} offset={offset}"
                );
            }
        }
    }
}
