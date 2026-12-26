//! The 4-bit products and the expert step against a 64-bit reference on the CPU.

use super::*;
use crate::measurement::gpu_test_lock;
use crate::q4::{GemvQ4, Q4Matrix};
use crate::{compile_library, concat_msl, msl};
use metal::{CommandQueue, MTLCommandBufferStatus};

const SHADERS: &str = concat_msl!(msl::GEMV_Q4, msl::EXPERTS);
const SENTINEL: f32 = 12345.0;

struct Gpu {
    device: Device,
    queue: CommandQueue,
    gemv: GemvQ4,
    experts: ExpertKernels,
}

impl Gpu {
    fn new() -> Option<Self> {
        let Some(device) = Device::system_default() else {
            assert!(
                std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
                "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device"
            );
            eprintln!("[METAL_TEST_SKIP] context=experts reason=no_device");
            return None;
        };
        let library = compile_library(&device, SHADERS, InferenceError::Inference).unwrap();
        Some(Self {
            queue: device.new_command_queue(),
            gemv: GemvQ4::new(&device, &library, InferenceError::Inference).unwrap(),
            experts: ExpertKernels::new(&device, &library, InferenceError::Inference).unwrap(),
            device,
        })
    }

    fn buffer<T: bytemuck::NoUninit>(&self, values: &[T]) -> Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(values);
        upload_bytes(&self.device, bytes.len(), "test", [Ok(bytes)]).unwrap()
    }

    fn run(&self, encode: impl FnOnce(&ComputeCommandEncoderRef)) {
        let command = self.queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        encode(encoder);
        encoder.end_encoding();
        command.commit();
        command.wait_until_completed();
        assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
    }
}

fn floats(buffer: &Buffer) -> Vec<f32> {
    let count = buffer.length() as usize / 4;
    // SAFETY: the test buffers hold initialized 32-bit values and no command is running.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>(), count) }.to_vec()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    /// `count` multiples of `step` in `[-128 * step, 128 * step)`.
    fn grid(&mut self, count: usize, step: f32) -> Vec<f32> {
        (0..count)
            .map(|_| ((self.next() >> 56) as f32 - 128.0) * step)
            .collect()
    }
}

/// A 4-bit matrix and the values it stands for.
struct Packed {
    blocks: Vec<u8>,
    values: Vec<f32>,
}

/// Blocks with scales of both signs from 2^-9 to 2^-7, offsets of -8 or -6 scales and every nibble.
fn packed(random: &mut Random, rows: usize, columns: usize) -> Packed {
    let mut packed = Packed {
        blocks: Vec::new(),
        values: Vec::new(),
    };
    for _ in 0..rows * columns / 32 {
        let draw = random.next();
        let sign = (draw & 1) as u16;
        let exponent = 6 + (draw >> 1) as u16 % 3;
        let six = (draw >> 8) as u16 & 1;
        let scale_bits = (sign << 15) | (exponent << 10);
        let offset_bits = ((sign ^ 1) << 15) | ((exponent + 3 - six) << 10) | (six * 0x200);
        packed.blocks.extend(scale_bits.to_le_bytes());
        packed.blocks.extend(offset_bits.to_le_bytes());
        let scale = f32::from(1 - 2 * sign as i16) * 2f32.powi(i32::from(exponent) - 15);
        let offset = if six == 1 { -6.0 } else { -8.0 };
        for byte in [random.next(), random.next()]
            .into_iter()
            .flat_map(u64::to_le_bytes)
        {
            packed.blocks.push(byte);
            for nibble in [byte & 0xF, byte >> 4] {
                packed.values.push((f32::from(nibble) + offset) * scale);
            }
        }
    }
    packed
}

/// Zeros except for the first value of the listed rows, which is a power of two.
fn first_values(rows: usize, columns: usize, listed: &[(usize, f32)]) -> Packed {
    let blocks = columns / 32;
    let mut packed = Packed {
        blocks: [0, 0x3C]
            .into_iter()
            .chain([0; 18])
            .collect::<Vec<u8>>()
            .repeat(rows * blocks),
        values: vec![0.0; rows * columns],
    };
    for &(row, value) in listed {
        let bits = value.to_bits();
        let half = ((bits >> 16) & 0x8000) | ((((bits >> 23) & 0xFF) - 112) << 10);
        let block = &mut packed.blocks[20 * row * blocks..][..5];
        block[..2].copy_from_slice(&(half as u16).to_le_bytes());
        block[4] = 1;
        packed.values[row * columns] = value;
    }
    packed
}

fn product(matrix: &[f32], x: &[f64]) -> Vec<f64> {
    matrix
        .chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(w, x)| f64::from(*w) * x).sum())
        .collect()
}

fn wide(values: &[f32]) -> Vec<f64> {
    values.iter().copied().map(f64::from).collect()
}

fn largest_difference(values: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(values.len(), expected.len());
    values
        .iter()
        .zip(expected)
        .map(|(value, expected)| (f64::from(*value) - expected).abs())
        .fold(0.0, |largest, difference| {
            assert!(!difference.is_nan());
            largest.max(difference)
        })
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn a_4_bit_product_matches_the_expanded_matrix() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    let random = &mut Random(1);
    for (rows, columns) in [(1, 32), (3, 96), (7, 1056), (64, 2048)] {
        let matrix = packed(random, rows, columns);
        let x = random.grid(columns, 1.0 / 128.0);
        let mut file = vec![0xFF; 36];
        file.extend(&matrix.blocks);
        let weights = Q4Matrix::new(&gpu.buffer(&file), 36, rows, columns).unwrap();
        let input = gpu.buffer(&x);
        let output = gpu.buffer(&vec![SENTINEL; rows + 1]);
        gpu.run(|enc| gpu.gemv.encode(enc, &weights, &input, &output).unwrap());
        let output = floats(&output);
        let expected = product(&matrix.values, &wide(&x));
        let largest = expected.iter().fold(0.0, |a: f64, b| a.max(b.abs()));
        let difference = largest_difference(&output[..rows], &expected);
        assert!(
            difference <= 1e-5 * largest,
            "{rows} by {columns}: {difference} of {largest}"
        );
        assert_eq!(output[rows], SENTINEL);
    }
}

#[test]
fn a_weight_of_zero_adds_nothing_to_a_product() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    // Scale 1 and offset -8, so the code 8 stands for zero. Only weight 8 is not zero: it is one.
    let mut block = vec![0x00u8, 0x3C, 0x00, 0xC8];
    block.extend([0x88; 16]);
    block[8] = 0x89;
    let weights = Q4Matrix::new(&gpu.buffer(&block), 0, 1, 32).unwrap();
    // Their sum, 2^-24, is lost if they are added in this order in 32 bits.
    let mut x = [0.0f32; 32];
    x[..3].copy_from_slice(&[1.0, 2f32.powi(-24), -1.0]);
    x[8] = 2f32.powi(-8);
    let (input, output) = (gpu.buffer(&x), gpu.buffer(&[SENTINEL]));
    gpu.run(|enc| gpu.gemv.encode(enc, &weights, &input, &output).unwrap());
    assert_eq!(floats(&output), [x[8]]);
}

/// The order of the scores and the weights of the best ones, by the rules of the kernel.
fn reference_route(scores: &[f32], chosen: usize) -> (Vec<usize>, Vec<f64>) {
    let mut ids: Vec<usize> = (0..scores.len()).collect();
    ids.sort_by(|&a, &b| {
        let (a, b) = (scores[a], scores[b]);
        let order = b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal);
        a.is_nan().cmp(&b.is_nan()).then(order)
    });
    ids.truncate(chosen);
    let best = f64::from(scores[ids[0]]);
    let weights: Vec<f64> = ids
        .iter()
        .map(|&id| match f64::from(scores[id]) {
            score if best.is_nan() || score == best => 1.0,
            score if score.is_nan() || best.is_infinite() => 0.0,
            score => (score - best).exp(),
        })
        .collect();
    let total: f64 = weights.iter().sum();
    (ids, weights.iter().map(|weight| weight / total).collect())
}

fn assert_route(route: &ExpertRoute, scores: &[f32], context: &str) {
    let route = route.read();
    let (ids, weights) = reference_route(scores, route.len());
    let chosen: Vec<usize> = route.iter().map(|expert| expert.id).collect();
    assert_eq!(chosen, ids, "{context}");
    for (expert, weight) in route.iter().zip(weights) {
        let difference = (f64::from(expert.weight) - weight).abs();
        assert!(difference <= 1e-6, "{context}: {expert:?} against {weight}");
    }
}

/// A layer with random experts and its reference.
struct Layer {
    hidden: usize,
    width: usize,
    gate_up: Vec<Packed>,
    down: Vec<Packed>,
}

impl Layer {
    fn new(random: &mut Random, [hidden, width]: [usize; 2], experts: usize) -> Self {
        Self {
            hidden,
            width,
            gate_up: (0..experts)
                .map(|_| packed(random, 2 * width, hidden))
                .collect(),
            down: (0..experts)
                .map(|_| packed(random, hidden, width))
                .collect(),
        }
    }

    /// A bank that holds `experts` in the order given. Gates and ups lie in one buffer, or in two
    /// with other distances between the slots.
    fn bank(&self, gpu: &Gpu, experts: &[usize], split: bool) -> ExpertBank {
        let matrices = |header: usize, padding: usize, part: &dyn Fn(usize) -> Vec<u8>| {
            let mut file = vec![0xFF; header];
            let mut stride = 0;
            for &expert in experts {
                let blocks = part(expert);
                file.extend(&blocks);
                file.resize(file.len() + padding, 0xFF);
                stride = (blocks.len() + padding) as u64;
            }
            SlotMatrices {
                buffer: gpu.buffer(&file),
                offset: header as u64,
                stride,
            }
        };
        let half = |expert: usize| self.gate_up[expert].blocks.len() / 2;
        let (gate, up) = if split {
            (
                matrices(4, 20, &|e| self.gate_up[e].blocks[..half(e)].to_vec()),
                matrices(36, 100, &|e| self.gate_up[e].blocks[half(e)..].to_vec()),
            )
        } else {
            let gate = matrices(44, 0, &|e| self.gate_up[e].blocks.clone());
            let offset = gate.offset + gate.stride / 2;
            (gate.clone(), SlotMatrices { offset, ..gate })
        };
        let down = matrices(12, 0, &|e| self.down[e].blocks.clone());
        ExpertBank::new([self.hidden, self.width], experts.len(), gate, up, down).unwrap()
    }

    fn expert(&self, expert: usize, x: &[f64]) -> Vec<f64> {
        let both = product(&self.gate_up[expert].values, x);
        let (gate, up) = both.split_at(self.width);
        let inner: Vec<f64> = gate
            .iter()
            .zip(up)
            .map(|(gate, up)| gate * sigmoid(*gate) * up)
            .collect();
        product(&self.down[expert].values, &inner)
    }

    fn weighted(&self, experts: &[(usize, f64)], x: &[f64]) -> Vec<f64> {
        let mut sum = vec![0.0; self.hidden];
        for &(expert, weight) in experts {
            for (sum, value) in sum.iter_mut().zip(self.expert(expert, x)) {
                *sum += weight * value;
            }
        }
        sum
    }
}

/// Run one step and return its output, one value longer than the hidden size, and its route.
fn step(gpu: &Gpu, layer: &ExpertLayer, x: &Buffer) -> (Vec<f32>, ExpertRoute) {
    let chosen = layer.params.chosen as usize;
    let route = ExpertRoute::new(&gpu.device, chosen).unwrap();
    let inner = gpu.buffer(&vec![0.0f32; chosen * layer.bank.width as usize]);
    let output = gpu.buffer(&vec![SENTINEL; layer.bank.hidden as usize + 1]);
    let vectors = ExpertVectors {
        input: x,
        inner: &inner,
        output: &output,
    };
    gpu.run(|enc| {
        gpu.experts
            .encode_layer(enc, layer, &route, vectors, ExpertOutput::Replace)
            .unwrap();
    });
    (floats(&output), route)
}

#[test]
fn ten_thousand_rows_choose_the_same_experts_as_the_reference() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    const ROWS: usize = 10_000;
    const BATCH: usize = 250;
    let random = &mut Random(2);
    let (hidden, experts, chosen) = (64, 256, 8);
    let bank = Layer::new(random, [hidden, 32], 1).bank(&gpu, &[0], false);
    // The scores are exact in 32 bits, so that rounding cannot change an order.
    let weights = random.grid(experts * hidden, 1.0 / 512.0);
    let layer =
        ExpertLayer::new(&gpu.device, bank, &gpu.buffer(&weights), experts, chosen).unwrap();
    let mut ties = 0;
    for batch in 0..ROWS / BATCH {
        let rows: Vec<_> = (0..BATCH)
            .map(|_| {
                let x = random.grid(hidden, 1.0 / 32.0);
                let route = ExpertRoute::new(&gpu.device, chosen).unwrap();
                (gpu.buffer(&x), route, x)
            })
            .collect();
        gpu.run(|enc| {
            for (input, route, _) in &rows {
                gpu.experts.dispatch_route(enc, &layer, input, route);
            }
        });
        for (row, (_, route, x)) in rows.iter().enumerate() {
            let scores: Vec<f32> = product(&weights, &wide(x))
                .into_iter()
                .map(|score| {
                    assert_eq!(f64::from(score as f32), score);
                    score as f32
                })
                .collect();
            assert_route(route, &scores, &format!("batch {batch}, row {row}"));
            let ids: Vec<usize> = route.read().iter().map(|expert| expert.id).collect();
            ties += usize::from(
                ids.windows(2)
                    .any(|pair| scores[pair[0]] == scores[pair[1]]),
            );
        }
    }
    assert!(ties > 0, "no row had equal scores among the chosen");
}

#[test]
fn ties_and_non_finite_scores_follow_the_written_rules() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let hidden = 32;
    let bank = Layer::new(&mut Random(3), [hidden, 32], 1).bank(&gpu, &[0], false);
    let mut x = vec![0.0f32; hidden];
    x[0] = 1.0;
    let x = gpu.buffer(&x);
    for scores in [
        [1.0, 3.0, 3.0, 0.0, 3.0, -1.0, 2.0],
        [0.0, -0.0, -1.0, 0.0, -0.0, -2.0, -3.0],
        [nan, 1.0, nan, 5.0, 2.0, nan, 4.0],
        [nan, 1.0, nan, nan, 2.0, nan, nan],
        [1.0, inf, 2.0, inf, 3.0, -inf, nan],
        [-inf, 0.5, -inf, -inf, nan, -inf, -inf],
        [-inf; 7],
        [nan; 7],
        [80.0, -80.0, 0.0, 88.0, 90.0, -1.0, 1.0],
        // Different scores whose softmax is equal in 32 bits, also as zero.
        [0.0, f32::EPSILON / 8.0, 1.0, 1.0, 1.0, -2.0, -2.0],
        [120.0, -2.0, -1.0, -3.0, -2.5, -4.0, -1.5],
    ] {
        let mut weights = vec![0.0f32; 7 * hidden];
        for (row, score) in weights.chunks_exact_mut(hidden).zip(scores) {
            row[0] = score;
        }
        let router = gpu.buffer(&weights);
        for chosen in [1, 4, 7] {
            let layer = ExpertLayer::new(&gpu.device, bank.clone(), &router, 7, chosen).unwrap();
            let route = ExpertRoute::new(&gpu.device, chosen).unwrap();
            gpu.run(|enc| gpu.experts.dispatch_route(enc, &layer, &x, &route));
            assert_route(&route, &scores, &format!("{chosen} of {scores:?}"));
        }
    }
}

#[test]
fn a_step_adds_the_weighted_outputs_of_the_chosen_experts() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    let random = &mut Random(4);
    for (hidden, width, experts, chosen) in [
        (64, 32, 5, 3),
        (96, 160, 6, 1),
        (96, 160, 6, 6),
        (2048, 512, 12, 8),
    ] {
        let context = format!("{chosen} of {experts} experts, {hidden} by {width}");
        let source = Layer::new(random, [hidden, width], experts);
        let bank = source.bank(&gpu, &Vec::from_iter(0..experts), false);
        let weights = random.grid(experts * hidden, 1.0 / 2048.0);
        let router = gpu.buffer(&weights);
        let layer = ExpertLayer::new(&gpu.device, bank, &router, experts, chosen).unwrap();
        let x = random.grid(hidden, 1.0 / 32.0);
        let input = gpu.buffer(&x);
        let (output, route) = step(&gpu, &layer, &input);

        let x = wide(&x);
        let scores: Vec<f32> = product(&weights, &x).iter().map(|s| *s as f32).collect();
        assert_route(&route, &scores, &context);
        assert_eq!(route.missing(), 0);
        let (ids, weights) = reference_route(&scores, chosen);
        let expected = source.weighted(&Vec::from_iter(ids.into_iter().zip(weights)), &x);
        let difference = largest_difference(&output[..hidden], &expected);
        let largest = expected.iter().fold(0.0, |a: f64, b| a.max(b.abs()));
        assert!(
            largest > 0.01,
            "{context}: outputs of {largest} test little"
        );
        assert!(difference <= 1e-4, "{context}: {difference} of {largest}");
        assert_eq!(output[hidden], SENTINEL, "{context}");
    }
}

#[test]
fn outputs_are_added_in_rank_order_from_the_former_output() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    // Eight experts of equal weight add 8192, 2^-11, -8192 and 2^-11 to the first output, then
    // zeros. The sum rounds to another value in another order.
    let small = 2f32.powi(-13);
    let (hidden, width) = (32, 512);
    let ups = [(0, 32.0), (width, 1.0)];
    let source = Layer {
        hidden,
        width,
        gate_up: (0..8)
            .map(|_| first_values(2 * width, hidden, &ups))
            .collect(),
        down: [2048.0, small, -2048.0, small]
            .map(|down| vec![(0, down)])
            .into_iter()
            .chain(vec![Vec::new(); 4])
            .map(|down| first_values(hidden, width, &down))
            .collect(),
    };
    let bank = source.bank(&gpu, &Vec::from_iter(0..8), false);
    let router = gpu.buffer(&vec![0.0f32; 8 * hidden]);
    let layer = ExpertLayer::new(&gpu.device, bank, &router, 8, 8).unwrap();
    let mut x = vec![0.0f32; hidden];
    x[0] = 1.0;
    let input = gpu.buffer(&x);
    let sum = 2f32.powi(-11);
    for (mode, before, expected) in [
        (ExpertOutput::Replace, SENTINEL, sum),
        (ExpertOutput::Add, -8192.0, -8192.0 + 2.0 * sum),
    ] {
        let route = ExpertRoute::new(&gpu.device, 8).unwrap();
        let output = gpu.buffer(&vec![before; hidden]);
        let vectors = ExpertVectors {
            input: &input,
            inner: &gpu.buffer(&vec![0.0f32; 8 * width]),
            output: &output,
        };
        gpu.run(|enc| {
            gpu.experts
                .encode_layer(enc, &layer, &route, vectors, mode)
                .unwrap();
        });
        assert!(route.read().iter().all(|expert| expert.weight == 0.125));
        assert_eq!(floats(&output)[0], expected, "{mode:?}");
    }
}

#[test]
fn a_gated_expert_adds_to_the_output() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    let random = &mut Random(5);
    let (hidden, width) = (96, 64);
    let layer = Layer::new(random, [hidden, width], 1);
    let gate = random.grid(hidden, 1.0 / 512.0);
    let x = random.grid(hidden, 1.0 / 32.0);
    let before = random.grid(hidden, 1.0 / 64.0);
    let expert = GatedExpert::new(layer.bank(&gpu, &[0], true), &gpu.buffer(&gate)).unwrap();
    let route = ExpertRoute::new(&gpu.device, 1).unwrap();
    let output = gpu.buffer(&before);
    let vectors = ExpertVectors {
        input: &gpu.buffer(&x),
        inner: &gpu.buffer(&vec![0.0f32; width]),
        output: &output,
    };
    gpu.run(|enc| {
        gpu.experts
            .encode_gated(enc, &expert, &route, vectors, ExpertOutput::Add)
            .unwrap();
    });
    let x = wide(&x);
    let weight = sigmoid(product(&gate, &x)[0]);
    let mut expected = layer.weighted(&[(0, weight)], &x);
    for (expected, before) in expected.iter_mut().zip(before) {
        *expected += f64::from(before);
    }
    let difference = largest_difference(&floats(&output), &expected);
    assert!(difference <= 1e-5, "{difference}");
    let chosen = route.read();
    assert_eq!((chosen[0].id, chosen[0].slot), (0, Some(0)));
    assert!((f64::from(chosen[0].weight) - weight).abs() <= 1e-6);
}

#[test]
fn moving_experts_changes_no_bit_and_a_missing_one_is_reported() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    let random = &mut Random(6);
    let (hidden, width, experts, chosen) = (128, 96, 7, 3);
    let source = Layer::new(random, [hidden, width], experts);
    let weights = gpu.buffer(&random.grid(experts * hidden, 1.0 / 2048.0));
    let x = gpu.buffer(&random.grid(hidden, 1.0 / 32.0));
    let layer_of = |bank| ExpertLayer::new(&gpu.device, bank, &weights, experts, chosen).unwrap();
    let whole = layer_of(source.bank(&gpu, &Vec::from_iter(0..experts), false));
    let (expected, route) = step(&gpu, &whole, &x);
    let ids: Vec<usize> = route.read().iter().map(|expert| expert.id).collect();

    // Only the chosen experts are in memory, worst first, in slots that are not their ids.
    let held: Vec<usize> = ids.iter().rev().copied().collect();
    let mut small = layer_of(source.bank(&gpu, &held, true));
    for id in 0..experts {
        let slot = held.iter().position(|&held| held == id);
        small.set_slot(id, slot).unwrap();
    }
    let (moved, route) = step(&gpu, &small, &x);
    assert_eq!(bits(&moved), bits(&expected));
    assert_eq!(route.missing(), 0);
    let slots: Vec<_> = route.read().iter().map(|expert| expert.slot).collect();
    assert_eq!(slots, [Some(2), Some(1), Some(0)]);

    small.set_slot(ids[1], None).unwrap();
    let (output, route) = step(&gpu, &small, &x);
    assert_eq!(route.missing(), 1);
    let now: Vec<_> = route.read().iter().map(|e| (e.id, e.slot)).collect();
    assert_eq!(now, [(ids[0], Some(2)), (ids[1], None), (ids[2], Some(0))]);
    assert!(output[..hidden].iter().all(|value| value.is_nan()));
    assert_eq!(output[hidden], SENTINEL);
}

#[test]
fn sizes_that_do_not_fit_are_refused() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    for (rows, columns) in [
        (0, 32),
        (4, 0),
        (4, 33),
        (usize::MAX, 64),
        (4, usize::MAX - 31),
    ] {
        assert!(
            q4_matrix_bytes(rows, columns).is_err(),
            "{rows} by {columns}"
        );
    }
    assert_eq!(q4_matrix_bytes(3, 64).unwrap(), 120);
    let bytes = gpu.buffer(&[0u8; 128]);
    assert!(Q4Matrix::new(&bytes, 4, 3, 64).is_ok());
    assert!(Q4Matrix::new(&bytes, 6, 3, 64).is_err());
    assert!(Q4Matrix::new(&bytes, 12, 3, 64).is_err());
    assert!(Q4Matrix::new(&bytes, u64::MAX - 3, 3, 64).is_err());

    let layer = Layer::new(&mut Random(7), [32, 32], 2);
    let bank = layer.bank(&gpu, &[0, 1], false);
    let rebuild = |slots, change: fn(&mut SlotMatrices)| {
        let mut down = bank.down.clone();
        change(&mut down);
        ExpertBank::new([32, 32], slots, bank.gate.clone(), bank.up.clone(), down)
    };
    assert!(rebuild(2, |_| ()).is_ok());
    assert!(rebuild(0, |_| ()).is_err());
    assert!(rebuild(3, |_| ()).is_err());
    assert!(rebuild(2, |down| down.offset += 4).is_err());
    assert!(rebuild(2, |down| down.offset -= 2).is_err());
    assert!(rebuild(2, |down| down.stride -= 2).is_err());
    assert!(rebuild(2, |down| down.stride -= 4).is_err());
    assert!(rebuild(2, |down| down.stride = u64::MAX - 3).is_err());
    assert!(rebuild(1, |down| down.stride = 0).is_ok());

    let router = gpu.buffer(&vec![0.0f32; 4 * 32]);
    let layer =
        |experts, chosen| ExpertLayer::new(&gpu.device, bank.clone(), &router, experts, chosen);
    for (experts, chosen) in [(4, 0), (4, 5), (5, 1), (1, 1), (MAX_EXPERTS + 1, 1)] {
        assert!(layer(experts, chosen).is_err(), "{chosen} of {experts}");
    }
    let mut layer = layer(4, 2).unwrap();
    assert!(layer.set_slot(4, None).is_err());
    assert!(layer.set_slot(0, Some(2)).is_err());
    layer.set_slot(3, Some(1)).unwrap();

    let (short, long) = (gpu.buffer(&[0.0f32; 31]), gpu.buffer(&[0.0f32; 64]));
    assert!(GatedExpert::new(bank.clone(), &short).is_err());
    let gated = GatedExpert::new(bank.clone(), &long).unwrap();
    assert!(ExpertRoute::new(&gpu.device, 0).is_err());
    assert!(ExpertRoute::new(&gpu.device, MAX_CHOSEN + 1).is_err());
    let pair = ExpertRoute::new(&gpu.device, 2).unwrap();
    let single = ExpertRoute::new(&gpu.device, 1).unwrap();
    let (inner, output) = (gpu.buffer(&[0.0f32; 64]), gpu.buffer(&[0.0f32; 64]));
    let refused = (false, false);
    let cases = [
        (&pair, [&long, &inner, &output], (true, false)),
        (&single, [&long, &inner, &output], (false, true)),
        (&single, [&output, &inner, &output], (false, true)),
        (&pair, [&short, &inner, &output], refused),
        (&single, [&short, &inner, &output], refused),
        (&pair, [&long, &short, &output], refused),
        (&pair, [&long, &inner, &short], refused),
        (&pair, [&inner, &inner, &output], refused),
        (&pair, [&long, &inner, &inner], refused),
    ];
    let mut results = Vec::new();
    let matrix = Q4Matrix::new(&bytes, 4, 3, 64).unwrap();
    let mut products = Vec::new();
    gpu.run(|enc| {
        for (input, output) in [(&long, &output), (&long, &long)] {
            products.push(gpu.gemv.encode(enc, &matrix, input, output).is_ok());
        }
        for (route, [input, inner, output], _) in cases {
            let vectors = ExpertVectors {
                input,
                inner,
                output,
            };
            let mode = ExpertOutput::Add;
            let chosen = gpu.experts.encode_layer(enc, &layer, route, vectors, mode);
            let always = gpu.experts.encode_gated(enc, &gated, route, vectors, mode);
            results.push((chosen.is_ok(), always.is_ok()));
        }
    });
    assert_eq!(products, [true, false]);
    assert_eq!(results, cases.map(|(_, _, expected)| expected));
}

#[test]
fn weights_are_not_written() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new() else { return };
    let words = |count: usize| gpu.buffer(&vec![0.0f32; count]);
    let input = words(64);
    // The three outputs of a product take 12 bytes.
    let shared = words(33);
    let matrices = [12, 8, 0].map(|offset| Q4Matrix::new(&shared, offset, 3, 64).unwrap());

    let mut bank = Layer::new(&mut Random(8), [32, 32], 2).bank(&gpu, &[0, 1], true);
    // The output of a step takes 128 bytes, the scratch space of one expert as many.
    let stride = bank.down.stride;
    bank.down = SlotMatrices {
        buffer: words(32 + 2 * stride as usize / 4),
        offset: 128,
        stride,
    };
    let factors = words(64);
    let layer = ExpertLayer::new(&gpu.device, bank.clone(), &factors, 2, 2).unwrap();
    let gated = GatedExpert::new(bank.clone(), &factors).unwrap();
    let [one, two] = [1, 2].map(|chosen| ExpertRoute::new(&gpu.device, chosen).unwrap());
    let (inner, output) = (words(64), words(32));
    let refused = (false, false);
    let cases = [
        ([&inner, &output], (true, true)),
        ([&factors, &output], refused),
        ([&inner, &factors], refused),
        ([&bank.gate.buffer, &output], refused),
        ([&inner, &bank.gate.buffer], refused),
        ([&bank.up.buffer, &output], refused),
        ([&inner, &bank.up.buffer], refused),
        ([&bank.down.buffer, &output], (false, true)),
        ([&inner, &bank.down.buffer], (true, true)),
    ];
    let mut products = Vec::new();
    let mut results = Vec::new();
    gpu.run(|enc| {
        for matrix in &matrices {
            products.push(gpu.gemv.encode(enc, matrix, &input, &shared).is_ok());
        }
        for ([inner, output], _) in cases {
            let vectors = ExpertVectors {
                input: &input,
                inner,
                output,
            };
            let mode = ExpertOutput::Replace;
            let chosen = gpu.experts.encode_layer(enc, &layer, &two, vectors, mode);
            let always = gpu.experts.encode_gated(enc, &gated, &one, vectors, mode);
            results.push((chosen.is_ok(), always.is_ok()));
        }
    });
    assert_eq!(products, [true, false, false]);
    assert_eq!(results, cases.map(|(_, expected)| expected));
}
