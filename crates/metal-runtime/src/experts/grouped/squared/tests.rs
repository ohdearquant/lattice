//! Grouped experts without a gate against single steps and a 64-bit reference.

use super::super::super::squared::tests::Source;
use super::super::super::tests::{product, ranked, router};
use super::*;
use crate::half::HalfGemmQ4;
use crate::measurement::gpu_test_lock;
use crate::testing::{Gpu, Random, bits, floats, largest_difference, wide};
use crate::{concat_msl, msl};
use lattice_inference_core::routing_sigmoid;

const SHADERS: &str = concat_msl!(
    msl::GEMV_Q4,
    msl::GEMV_DENSE,
    msl::EXPERTS,
    msl::BIASED_ROUTE,
    msl::SQUARED_EXPERTS,
    msl::GEMM,
    msl::GROUPED_EXPERTS
);
const SENTINEL: f32 = 12345.0;
const SCALE: f32 = 2.5;

type Squared = ExpertLayer<SquaredExperts>;

/// The kernels, and whether their products run on the matrix units.
struct Kernels {
    grouped: GroupedSquaredExperts,
    rounds: bool,
}

impl Kernels {
    fn all(gpu: &Gpu) -> Vec<Self> {
        let error = InferenceError::Inference;
        let new = || GroupedSquaredExperts::new(&gpu.device, &gpu.library, error).unwrap();
        let half = HalfGemmQ4::new(&gpu.device, error).unwrap();
        if half.is_none() {
            eprintln!("[METAL_TEST_SKIP] context=metal-runtime reason=requires_apple10");
        }
        let mut all = vec![Self {
            grouped: new(),
            rounds: false,
        }];
        all.extend(half.map(|half| Self {
            grouped: new().with_half(&gpu.device, &half, error).unwrap(),
            rounds: true,
        }));
        all
    }

    fn bank(&self, mut bank: SquaredBank) -> SquaredBank {
        // SAFETY: no command uses the weights yet.
        assert!(!self.rounds || unsafe { bank.round_weights() }.unwrap());
        bank
    }

    fn batch(&self, gpu: &Gpu, layer: &Squared, capacity: usize) -> ExpertBatch {
        let mut batch = ExpertBatch::squared(&gpu.device, layer, capacity).unwrap();
        if self.rounds {
            let bank = &layer.bank.bank;
            let widest = bank.hidden.max(bank.width) as usize;
            batch.round_inputs(&gpu.device, widest, 2).unwrap();
            // What an earlier step left behind.
            let room = &batch.rounded.as_ref().unwrap().room;
            for buffer in [&room.values, &room.scales] {
                let count = buffer.length() as usize / 4;
                // SAFETY: the buffer is shared memory and no command uses it yet.
                unsafe { crate::context::write_at(buffer, 0, &vec![f32::NAN; count]) };
            }
        }
        batch
    }

    /// Run the rows of `x`, on top of `prior` if there is one.
    fn run(
        &self,
        gpu: &Gpu,
        layer: &Squared,
        batch: &mut ExpertBatch,
        x: &[f32],
        prior: Option<&[f32]>,
    ) -> Vec<f32> {
        let count = x.len() / layer.bank.bank.hidden as usize;
        let scratch = Shape::new(layer, count).unwrap().inner();
        let inner = gpu.buffer(&vec![SENTINEL; scratch + 1]);
        let mut before = prior.map_or_else(|| vec![SENTINEL; x.len()], <[f32]>::to_vec);
        before.push(SENTINEL);
        let vectors = ExpertVectors {
            input: &gpu.buffer(x),
            inner: &inner,
            output: &gpu.buffer(&before),
        };
        let mode = match prior {
            Some(_) => ExpertOutput::Add,
            None => ExpertOutput::Replace,
        };
        gpu.run(|enc| {
            self.grouped
                .encode(enc, layer, batch, vectors, mode, count)
                .unwrap();
        });
        assert_eq!(floats(&inner)[scratch], SENTINEL, "scratch bound");
        let mut output = floats(vectors.output);
        assert_eq!(output.pop(), Some(SENTINEL), "output bound");
        output
    }

    fn close(&self, out: &[f32], expected: &[f64], label: &str) {
        let peak = expected.iter().fold(0.0f64, |v, w| v.max(w.abs()));
        assert!(peak > 0.01, "{label}: outputs of {peak} test little");
        let limit = if self.rounds { 2e-3 } else { 1e-5 };
        let error = largest_difference(out, expected);
        assert!(
            error <= limit * peak,
            "{label}: {error} of {peak}, rounded: {}",
            self.rounds
        );
    }
}

fn gpu() -> Option<Gpu> {
    Gpu::new_apple7(SHADERS)
}

/// One row at a time with the kernels for single steps.
fn single(gpu: &Gpu, layer: &Squared, x: &[f32]) -> (Vec<f32>, Vec<Vec<ChosenExpert>>) {
    let kernels =
        SquaredExpertKernels::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap();
    let (bank, chosen) = (&layer.bank.bank, layer.params.chosen as usize);
    let scratch = (chosen * bank.width as usize).max(layer.params.experts as usize);
    let rows = x.chunks_exact(bank.hidden as usize).map(|x| {
        let route = ExpertRoute::new(&gpu.device, chosen).unwrap();
        let vectors = ExpertVectors {
            input: &gpu.buffer(x),
            inner: &gpu.buffer(&vec![0.0f32; scratch]),
            output: &gpu.buffer(&vec![0.0f32; x.len()]),
        };
        gpu.run(|enc| {
            kernels
                .encode_layer(enc, layer, &route, vectors, ExpertOutput::Replace)
                .unwrap();
        });
        (floats(vectors.output), route.read())
    });
    let (outputs, routes): (Vec<_>, Vec<_>) = rows.unzip();
    (outputs.concat(), routes)
}

#[test]
fn every_tier_matches_the_reference_and_the_single_steps() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let random = &mut Random(31);
    let (m, n, k, h, w) = (140, 24, 6, 288, 96);
    let source = Source::new(random, [h, w], n);
    let weights = random.grid(n * h, 1.0 / 2048.0);
    // Some experts run for almost every row and some for hardly any.
    let bias: Vec<f32> = (0..n).map(|id| (id * id) as f32 / 512.0).collect();
    let x = random.grid(m * h, 1.0 / 32.0);
    let prior = random.grid(m * h, 1.0 / 16.0);
    let mut uses = vec![0; n];
    let mut routes = Vec::new();
    let mut expected = Vec::new();
    for row in x.chunks_exact(h) {
        // These sums are exact in 32 bits.
        let scores = product(&weights, &wide(row));
        let scores: Vec<f32> = scores.iter().map(|&score| score as f32).collect();
        let ids = ranked(&scores, &bias, k);
        let shares: Vec<_> = ids
            .iter()
            .map(|&id| f64::from(routing_sigmoid(scores[id])))
            .collect();
        let total: f64 = shares.iter().sum();
        let mut sum = vec![0.0; h];
        for (&id, share) in ids.iter().zip(&shares) {
            uses[id] += 1;
            source.add(&mut sum, id, share / total * f64::from(SCALE), &wide(row));
        }
        routes.push(ids);
        expected.extend(sum);
    }
    for tier in [1..=2, 3..=16, 17..=32, 33..=64, 65..=128, 129..=140] {
        let filled = uses.iter().any(|count| tier.contains(count));
        assert!(filled, "no expert runs for {tier:?} rows: {uses:?}");
    }
    let rare = (0..n).filter(|&id| uses[id] > 0).min_by_key(|&id| uses[id]);
    let rare = rare.unwrap();

    for kernels in &Kernels::all(&gpu) {
        let mut first = None;
        for (reverse, padding) in [(false, 0), (true, 20)] {
            let mut order: Vec<_> = (0..n).collect();
            if reverse {
                order.reverse();
            }
            let bank = kernels.bank(source.bank(&gpu, &order, padding));
            let router = router(&gpu, &weights, n, DenseFormat::Bf16);
            let mut layer =
                ExpertLayer::squared(&gpu.device, bank, router, k, &bias, SCALE).unwrap();
            for (slot, &id) in order.iter().enumerate() {
                layer.set_slot(id, Some(slot)).unwrap();
            }
            let mut batch = kernels.batch(&gpu, &layer, m);
            let (alone, read) = single(&gpu, &layer, &x);
            for count in [2, 3, 9, 33, m] {
                let rows = &x[..count * h];
                let output = kernels.run(&gpu, &layer, &mut batch, rows, None);
                batch.check_rows(count).unwrap();
                for (i, route) in read[..count].iter().enumerate() {
                    assert_eq!(&batch.read(i).unwrap(), route, "row {i} of {count}");
                    let ids: Vec<_> = route.iter().map(|choice| choice.id).collect();
                    assert_eq!(ids, routes[i], "row {i} of {count}");
                }
                let of_each = output.chunks_exact(h).zip(expected.chunks_exact(h));
                for (i, (row, expected)) in of_each.enumerate() {
                    kernels.close(row, expected, &format!("row {i} of {count}"));
                }
                // No expert has more than two rows here, so nothing but the grouping differs.
                if count == 2 && !kernels.rounds {
                    assert_eq!(bits(&output), bits(&alone[..2 * h]));
                }

                let sum = kernels.run(&gpu, &layer, &mut batch, rows, Some(&prior[..count * h]));
                let total = expected.iter().zip(&prior);
                let total: Vec<_> = total.map(|(a, b)| a + f64::from(*b)).collect();
                for (row, expected) in sum.chunks_exact(h).zip(total.chunks_exact(h)) {
                    kernels.close(row, expected, "added to earlier values");
                }
            }
            let output = kernels.run(&gpu, &layer, &mut batch, &x, None);
            let first = first.get_or_insert_with(|| bits(&output));
            assert_eq!(&bits(&output), first, "moved experts");

            // Only the rows that choose a missing expert lose their output.
            layer.set_slot(rare, None).unwrap();
            let without = kernels.run(&gpu, &layer, &mut batch, &x, None);
            assert!(batch.check_rows(m).is_err());
            for (i, (row, whole)) in without
                .chunks_exact(h)
                .zip(output.chunks_exact(h))
                .enumerate()
            {
                if routes[i].contains(&rare) {
                    assert!(row.iter().all(|value| value.is_nan()), "row {i}");
                } else {
                    assert_eq!(bits(row), bits(whole), "row {i}");
                }
            }
        }
    }
}

#[test]
fn published_sides_visit_every_weight_at_every_tile_size() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let (h, w) = (2688, 1856);
    let random = &mut Random(32);
    let source = Source::new(random, [h, w], 1);
    let x = random.grid(h, 1.0 / 128.0);
    let mut expected = vec![0.0; h];
    source.add(&mut expected, 0, f64::from(SCALE), &wide(&x));
    for kernels in &Kernels::all(&gpu) {
        let bank = kernels.bank(source.all(&gpu));
        let router = router(&gpu, &vec![0.0; h], 1, DenseFormat::Bf16);
        let layer = ExpertLayer::squared(&gpu.device, bank, router, 1, &[0.0], SCALE).unwrap();
        let mut batch = kernels.batch(&gpu, &layer, 65);
        for count in [2, 9, 33, 65] {
            let output = kernels.run(&gpu, &layer, &mut batch, &x.repeat(count), None);
            for row in output.chunks_exact(h) {
                kernels.close(row, &expected, &format!("{count} rows"));
            }
        }
    }
}

#[test]
fn a_nan_stays_one_at_every_tile_size() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let (h, w) = (64, 32);
    let random = &mut Random(33);
    let source = Source::new(random, [h, w], 2);
    let x = random.grid(33 * h, 1.0 / 32.0);
    for kernels in &Kernels::all(&gpu) {
        let bank = kernels.bank(source.all(&gpu));
        let up = bank.up.clone();
        // Equal scores choose the first expert.
        let router = router(&gpu, &vec![0.0; 2 * h], 2, DenseFormat::Bf16);
        let layer = ExpertLayer::squared(&gpu.device, bank, router, 1, &[0.0; 2], SCALE).unwrap();
        let mut batch = kernels.batch(&gpu, &layer, 33);
        for spoilt in [false, true] {
            if spoilt {
                // The scale of a block in row 5, which has two blocks of 20 bytes.
                let word = (up.offset as usize + 5 * 40) / 4;
                // SAFETY: the buffer is shared memory and no command is running.
                unsafe { crate::context::write_at(&up.buffer, word, &[f32::from_bits(0x7e00)]) };
            }
            for count in [2, 9, 33] {
                let output = kernels.run(&gpu, &layer, &mut batch, &x[..count * h], None);
                let nans = output.iter().filter(|value| value.is_nan()).count();
                assert_eq!(nans, if spoilt { count * h } else { 0 }, "{count} rows");
            }
        }
    }
}

#[test]
fn vectors_and_batches_that_do_not_fit_are_refused() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let source = Source::new(&mut Random(34), [32, 32], 4);
    let bank = source.all(&gpu);
    let scoring = gpu.buffer(&[0u16; 32 * 8]);
    let layer = |format, experts, chosen| {
        let router = DenseMatrix::new(&scoring, 0, [experts, 32], format).unwrap();
        let bias = vec![0.0; experts];
        ExpertLayer::squared(&gpu.device, bank.clone(), router, chosen, &bias, SCALE).unwrap()
    };
    let bf16 = DenseFormat::Bf16;
    let batch = |layer: &Squared, rows| ExpertBatch::squared(&gpu.device, layer, rows);
    assert!(batch(&layer(DenseFormat::F32, 4, 2), 3).is_err());
    let (layer, other) = (layer(bf16, 4, 2), layer(bf16, 5, 2));
    for rows in [0, 1, 1025] {
        assert!(batch(&layer, rows).is_err(), "{rows} rows");
    }
    let mut batch = batch(&layer, 3).unwrap();

    let zeros = |count: usize| gpu.buffer(&vec![0.0f32; count]);
    let (input, inner, output) = (zeros(64), zeros(128), zeros(64));
    let v = ExpertVectors {
        input: &input,
        inner: &inner,
        output: &output,
    };
    let (short, narrow) = (zeros(63), zeros(127));
    let input = |input| ExpertVectors { input, ..v };
    let inner = |inner| ExpertVectors { inner, ..v };
    let output = |output| ExpertVectors { output, ..v };
    let cases = [
        ("exact sizes", v, true),
        ("in place", output(v.input), true),
        ("short input", input(&short), false),
        ("short output", output(&short), false),
        ("short scratch", inner(&narrow), false),
        ("scratch is the input", input(v.inner), false),
        ("scratch is the output", output(v.inner), false),
        ("scratch over the router", inner(&scoring), false),
        ("output over the router", output(&scoring), false),
        (
            "scratch over the up matrices",
            inner(&bank.up.buffer),
            false,
        ),
        (
            "output over the up matrices",
            output(&bank.up.buffer),
            false,
        ),
        (
            "scratch over the down matrices",
            inner(&bank.down.buffer),
            false,
        ),
        (
            "output over the down matrices",
            output(&bank.down.buffer),
            false,
        ),
    ];
    let kernels = &Kernels::all(&gpu)[0].grouped;
    let mut seen = Vec::new();
    gpu.run(|enc| {
        let mut run = |layer, vectors, count| {
            let mode = ExpertOutput::Replace;
            let result = kernels.encode(enc, layer, &mut batch, vectors, mode, count);
            // A refused step leaves no routes to read.
            (result.is_ok(), batch.active == 0)
        };
        for (name, vectors, expected) in cases {
            seen.push((name, run(&layer, vectors, 2), expected));
        }
        seen.push(("another layer", run(&other, v, 2), false));
        seen.push(("too many rows", run(&layer, v, 4), false));
    });
    for (name, seen, taken) in seen {
        assert_eq!(seen, (taken, !taken), "{name}");
    }
}

#[test]
fn products_round_only_weights_that_have_a_half_value() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let kernels = Kernels::all(&gpu);
    let [_, half] = &kernels[..] else { return };
    let (h, w, n) = (128, 32, 3);
    let source = Source::new(&mut Random(35), [h, w], n);
    let bytes = q4_matrix_bytes(w, h).unwrap();
    for which in 0..2 {
        for slot in 0..n as u64 {
            for first in [0, bytes - 20] {
                let mut bank = source.bank(&gpu, &[0, 1, 2], 20);
                let matrices = [&bank.up, &bank.down][which];
                let at = matrices.offset + slot * matrices.stride + first;
                // A block starts with its scale and its offset, two half values.
                let block = [f32::from_bits(0x6c00)];
                // SAFETY: the buffer is shared memory and no command uses it.
                let fits = unsafe {
                    crate::context::write_at(&matrices.buffer, at as usize / 4, &block);
                    bank.round_weights()
                };
                assert!(!fits.unwrap(), "matrix {which} of slot {slot} at {first}");
                assert!(!bank.rounds, "matrix {which} of slot {slot} at {first}");
            }
        }
    }

    let zeros = || gpu.buffer(&vec![0.0f32; 9 * h]);
    let vectors = ExpertVectors {
        input: &zeros(),
        inner: &zeros(),
        output: &zeros(),
    };
    for checked in [true, false] {
        let bank = source.all(&gpu);
        let bank = if checked { half.bank(bank) } else { bank };
        let router = router(&gpu, &vec![0.0; n * h], n, DenseFormat::Bf16);
        let layer = ExpertLayer::squared(&gpu.device, bank, router, 2, &[0.0; 3], SCALE).unwrap();
        let batch = half.batch(&gpu, &layer, 9);
        let step = half
            .grouped
            .0
            .step(&layer, &batch, vectors, ExpertOutput::Replace, 9)
            .unwrap();
        assert_eq!(step.half.is_some(), checked);
    }
}
