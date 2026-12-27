//! The GPU decoder against the CPU decoder, on weights both read from the same 4-bit blocks.

use std::sync::OnceLock;

use lattice_compute::attention::gdn::{
    gated_rms_norm, l2_normalize_vec, sigmoid, sigmoid_gated_rms_norm, softplus,
};
use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_metal_runtime::measurement::gpu_test_lock;
use lattice_metal_runtime::upload_bytes;
use lattice_weights::TensorSource;
use lattice_weights::q4_weights::q4_block_bytes;
use serde_json::json;

use super::context::clear;
use super::kernels::{LinearParams, Rows};
use super::*;
use crate::cpu::metal_decoder::{self, CONFIG, GeneratedTensors, Reference, reference_of};
use crate::{ModelPart, Qwen4Config, StoredElement, expected_tensors};

fn reference() -> &'static Reference {
    static REFERENCE: OnceLock<Reference> = OnceLock::new();
    REFERENCE.get_or_init(metal_decoder::reference)
}

fn device() -> Option<Device> {
    let device = Device::system_default();
    assert!(
        device.is_some() || std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
        "no Metal device"
    );
    device
}

/// Uploads the blocks and values of a reference.
struct Uploads<'a> {
    device: &'a Device,
    tensors: GeneratedTensors,
    reads: Vec<String>,
}

/// Bytes before the blocks of every packed tensor.
const OFFSET: usize = 44;

impl<'a> Uploads<'a> {
    fn new(device: &'a Device, from: &GeneratedTensors) -> Self {
        Self {
            device,
            tensors: GeneratedTensors {
                shapes: from.shapes.clone(),
                reads: Vec::new(),
                q4: from.q4.clone(),
            },
            reads: Vec::new(),
        }
    }

    fn upload(&self, bytes: &[u8]) -> Result<Buffer, InferenceError> {
        upload_bytes(self.device, bytes.len(), "weights", [Ok(bytes)])
            .map_err(InferenceError::Inference)
    }
}

impl MetalWeights for Uploads<'_> {
    fn q4(&mut self, name: &str, shape: &[usize]) -> Result<(Buffer, u64), InferenceError> {
        self.reads.push(name.to_string());
        let tensor = &self.tensors.q4[name];
        assert_eq!(tensor.shape, shape, "{name}");
        let mut bytes = vec![0xff; OFFSET];
        bytes.extend_from_slice(q4_block_bytes(&tensor.blocks));
        Ok((self.upload(&bytes)?, OFFSET as u64))
    }

    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<Buffer, InferenceError> {
        self.reads.push(name.to_string());
        let (bits, stored) = self.tensors.get_bf16_bits_owned(name)?.unwrap();
        assert_eq!(stored, shape, "{name}");
        self.upload(bytemuck::cast_slice(&bits))
    }

    fn f32(&mut self, name: &str, shape: &[usize]) -> Result<Buffer, InferenceError> {
        self.reads.push(name.to_string());
        assert!(!self.tensors.q4.contains_key(name), "{name}");
        let (values, stored) = self.tensors.get_f32_tensor_owned(name)?;
        assert_eq!(stored, shape, "{name}");
        self.upload(bytemuck::cast_slice(&values))
    }
}

fn load(device: &Device, reference: &Reference, format: HistoryFormat) -> Decoder {
    let config = &reference.config.text;
    let mut uploads = Uploads::new(device, &reference.weights);
    let rows = NgramRows::load(config, &mut uploads.tensors, CpuWeightStore::F32).unwrap();
    Decoder::load(device, config, &mut uploads, rows, format).unwrap()
}

fn greedy(logits: &[f32]) -> usize {
    (1..logits.len()).fold(0, |best, index| {
        if logits[index] > logits[best] {
            index
        } else {
            best
        }
    })
}

fn bits(step: &DecoderStep) -> Vec<u32> {
    step.logits.iter().map(|value| value.to_bits()).collect()
}

/// Every step makes the same choices, and no logit is further off than 1e-3.
fn agrees(device: &Device, reference: &Reference, format: HistoryFormat) {
    let mut decoder = load(device, reference, format);
    let mut sequence = decoder.sequence(reference.steps.len()).unwrap();
    let mut largest = 0.0f32;
    for (index, (input, expected)) in reference.steps.iter().enumerate() {
        let step = decoder.step(&mut sequence, *input).unwrap();
        assert_eq!(step.choices, expected.choices, "{format:?} step {index}");
        assert_eq!(step.logits.len(), expected.logits.len());
        for (value, expected) in step.logits.iter().zip(&expected.logits) {
            assert!(value.is_finite() && expected.is_finite());
            largest = largest.max((value - expected).abs());
        }
        assert_eq!(
            greedy(&step.logits),
            greedy(&expected.logits),
            "{format:?} step {index}"
        );
    }
    println!("{format:?}: largest difference of a logit {largest:e}");
    assert!(largest <= 1e-3, "{format:?}: {largest:e}");
}

#[test]
fn every_step_agrees_with_the_cpu() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    agrees(&device, reference(), HistoryFormat::F32);
    agrees(&device, reference(), HistoryFormat::F16);
}

/// Heads as wide as the published ones, the other output gate and positions that differ by axis.
#[test]
fn wide_heads_and_image_positions_agree_with_the_cpu() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let mut config: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
    for (key, value) in [
        ("linear_key_head_dim", json!(128)),
        ("linear_value_head_dim", json!(128)),
        ("head_dim", json!(256)),
        ("indexer_head_dim", json!(128)),
        ("partial_rotary_factor", json!(0.25)),
        ("hidden_size", json!(96)),
        ("moe_intermediate_size", json!(64)),
        ("output_gate_type", json!("silu")),
    ] {
        assert!(!config["text_config"][key].is_null(), "{key}");
        config["text_config"][key] = value;
    }
    let rope = &mut config["text_config"]["rope_parameters"];
    rope["partial_rotary_factor"] = json!(0.25);
    rope["mrope_section"] = json!([11, 11, 10]);
    let config = Qwen4Config::from_json(&config.to_string()).unwrap();
    assert_eq!(
        config.text.linear_attention.output_gate,
        crate::OutputGate::Silu
    );
    let reference = reference_of(config, |index| [index, index / 3, 2 * index]);
    agrees(&device, &reference, HistoryFormat::F32);
    agrees(&device, &reference, HistoryFormat::F16);
}

#[test]
fn sequences_do_not_disturb_each_other_and_start_over() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let steps = &reference().steps;
    let mut decoder = load(&device, reference(), HistoryFormat::F16);
    // The second sequence runs the tokens in the opposite order.
    let other = |index: usize| StepInput::text(steps[steps.len() - 1 - index].0.token, index);
    let mut first = decoder.sequence(steps.len()).unwrap();
    let mut second = decoder.sequence(steps.len()).unwrap();
    let [mut alone, mut together] = [(); 2].map(|()| [Vec::new(), Vec::new()]);
    for (input, _) in steps {
        alone[0].push(bits(&decoder.step(&mut first, *input).unwrap()));
    }
    for index in 0..steps.len() {
        let step = decoder.step(&mut second, other(index)).unwrap();
        alone[1].push(bits(&step));
    }
    assert_ne!(alone[0], alone[1]);
    first.reset();
    second.reset();
    assert_eq!((first.tokens(), second.tokens()), (0, 0));
    for (index, (input, _)) in steps.iter().enumerate() {
        together[0].push(bits(&decoder.step(&mut first, *input).unwrap()));
        let step = decoder.step(&mut second, other(index)).unwrap();
        together[1].push(bits(&step));
    }
    assert!(together == alone);
}

#[test]
fn a_refused_step_leaves_the_sequence_as_it_was() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let steps = &reference().steps;
    let mut decoder = load(&device, reference(), HistoryFormat::F32);
    let longest = reference().config.text.max_position_embeddings;
    for capacity in [0, longest + 1] {
        assert!(decoder.sequence(capacity).is_err());
    }
    let mut whole = decoder.sequence(16).unwrap();
    let expected: Vec<_> = steps[..16]
        .iter()
        .map(|(input, _)| bits(&decoder.step(&mut whole, *input).unwrap()))
        .collect();
    let refused = |result: Result<DecoderStep, InferenceError>, reason: &str| {
        let error = result.err().unwrap().to_string();
        assert!(error.contains(reason), "{error}");
    };
    let next = steps[16].0;
    refused(decoder.step(&mut whole, next), "16 of 16 tokens");
    assert_eq!(whole.tokens(), 16);

    let mut foreign = load(&device, reference(), HistoryFormat::F32);
    let mut sequence = decoder.sequence(16).unwrap();
    for (index, (input, _)) in steps[..16].iter().enumerate() {
        refused(foreign.step(&mut sequence, *input), "another decoder");
        refused(
            decoder.step(&mut sequence, StepInput::text(97, index)),
            "97",
        );
        // A step that cannot be encoded as a whole is not submitted.
        sequence.layers.swap(1, 2);
        refused(decoder.step(&mut sequence, *input), "other layers");
        sequence.layers.swap(1, 2);
        assert_eq!(sequence.tokens(), index);
        let step = decoder.step(&mut sequence, *input).unwrap();
        assert_eq!(bits(&step), expected[index], "step {index}");
    }

    sequence.reset();
    sequence.failed = true;
    refused(decoder.step(&mut sequence, steps[0].0), "was lost");
    sequence.reset();
    let step = decoder.step(&mut sequence, steps[0].0).unwrap();
    assert_eq!(bits(&step), expected[0]);
}

/// The steps after a prompt read everything a sequence keeps.
#[test]
fn a_prompt_leaves_what_its_steps_leave() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let inputs: Vec<_> = reference().steps.iter().map(|(input, _)| *input).collect();
    let same = |step: DecoderStep, expected: &DecoderStep, what: &str| {
        assert_eq!(step.choices, expected.choices, "{what}");
        assert_eq!(bits(&step), bits(expected), "{what}");
    };
    for format in [HistoryFormat::F32, HistoryFormat::F16] {
        let mut decoder = load(&device, reference(), format);
        let mut sequence = decoder.sequence(inputs.len()).unwrap();
        let expected: Vec<_> = inputs
            .iter()
            .map(|input| decoder.step(&mut sequence, *input).unwrap())
            .collect();
        for prompt in 1..=inputs.len() {
            let what = format!("{format:?}, a prompt of {prompt}");
            // A sequence that ran these tokens before could still hold what a prompt leaves out.
            let mut sequence = decoder.sequence(inputs.len()).unwrap();
            let step = decoder.prefill(&mut sequence, &inputs[..prompt]).unwrap();
            assert_eq!(sequence.tokens(), prompt);
            same(step, &expected[prompt - 1], &what);
            for index in prompt..inputs.len() {
                let step = decoder.step(&mut sequence, inputs[index]).unwrap();
                same(step, &expected[index], &format!("{what}, step {index}"));
            }
        }
        // A prompt in parts, as a conversation brings it.
        let mut sequence = decoder.sequence(inputs.len()).unwrap();
        for end in [5, 6, 18, inputs.len()] {
            let part = &inputs[sequence.tokens()..end];
            let step = decoder.prefill(&mut sequence, part).unwrap();
            same(
                step,
                &expected[end - 1],
                &format!("{format:?}, up to {end}"),
            );
        }
    }
}

#[test]
fn tokens_inside_a_prompt_skip_what_only_logits_need() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let steps = &reference().steps;
    let mut decoder = load(&device, reference(), HistoryFormat::F16);
    let mut sequence = decoder.sequence(steps.len()).unwrap();
    decoder.step(&mut sequence, steps[0].0).unwrap();
    let last = decoder.layers.len() - 1;
    // The values and choices that only the last token of a prompt may change.
    let kept = |decoder: &Decoder| {
        let layer = &decoder.layers[last];
        let Mixer::Sparse(attention) = &layer.mixer else {
            panic!("the last layer is sparse")
        };
        (
            read(&decoder.logits, decoder.config.vocab_size),
            attention.groups(usize::MAX),
            layer.moe.chosen(),
        )
    };
    let first = kept(&decoder);
    let mut others = 0;
    for (index, (input, expected)) in steps.iter().enumerate().skip(1) {
        decoder
            .run(&mut sequence, *input, Purpose::Context)
            .unwrap();
        assert!(kept(&decoder) == first, "token {index}");
        for (layer, choices) in decoder.layers[..last].iter().zip(&expected.choices) {
            assert_eq!(layer.moe.chosen(), choices.experts, "token {index}");
        }
        others += usize::from(expected.choices[last].experts != first.2);
    }
    assert!(others > 0, "every token chooses the same experts");
}

#[test]
fn a_refused_prompt_runs_none_of_its_tokens() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let inputs: Vec<_> = reference().steps.iter().map(|(input, _)| *input).collect();
    let mut decoder = load(&device, reference(), HistoryFormat::F32);
    let mut foreign = load(&device, reference(), HistoryFormat::F32);
    let mut whole = decoder.sequence(16).unwrap();
    let expected = bits(&decoder.prefill(&mut whole, &inputs[..16]).unwrap());

    let mut sequence = decoder.sequence(16).unwrap();
    decoder.prefill(&mut sequence, &inputs[..3]).unwrap();
    let mut outside = inputs[3..16].to_vec();
    outside.last_mut().unwrap().token = 97;
    let mut refused = |decoder: &mut Decoder, prompt: &[StepInput], reason: &str| {
        let error = decoder.prefill(&mut sequence, prompt).err().unwrap();
        assert!(error.to_string().contains(reason), "{error}");
        assert_eq!(sequence.tokens(), 3, "{reason}");
    };
    refused(&mut decoder, &[], "at least one token");
    refused(&mut decoder, &inputs[3..17], "3 of 16 tokens");
    refused(&mut decoder, &outside, "97");
    refused(&mut foreign, &inputs[3..16], "another decoder");
    let step = decoder.prefill(&mut sequence, &inputs[3..16]).unwrap();
    assert_eq!(bits(&step), expected);

    sequence.reset();
    sequence.failed = true;
    let lost = decoder.prefill(&mut sequence, &inputs[..2]).err().unwrap();
    assert!(lost.to_string().contains("was lost"), "{lost}");
}

#[test]
fn every_weight_of_the_decoder_is_read_once() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let config = &reference().config;
    let mut uploads = Uploads::new(&device, &reference().weights);
    let mut load_rows =
        || NgramRows::load(&config.text, &mut uploads.tensors, CpuWeightStore::F32).unwrap();
    let [rows, spare] = [(); 2].map(|()| load_rows());
    assert!(rows.is_some());
    let changes: [fn(&mut Qwen4TextConfig); 4] = [
        |config| config.eos_token_ids.rotate_left(1),
        |config| config.vocab_size -= 1,
        |config| config.ngram.as_mut().unwrap().seed += 1,
        |config| config.ngram.as_mut().unwrap().embed_dim *= 2,
    ];
    let others = changes.map(|change| {
        let mut other = config.text.clone();
        change(&mut other);
        assert_ne!(other, config.text);
        (other, load_rows())
    });
    let format = HistoryFormat::F16;
    let missing = Decoder::load(&device, &config.text, &mut uploads, None, format);
    assert!(missing.is_err() && uploads.reads.is_empty());
    let mut plain = config.text.clone();
    plain.ngram = None;
    let unused = Decoder::load(&device, &plain, &mut uploads, spare, format);
    assert!(unused.is_err() && uploads.reads.is_empty());
    for (index, (other, rows)) in others.into_iter().enumerate() {
        let mismatched = Decoder::load(&device, &other, &mut uploads, rows, format);
        assert!(mismatched.is_err() && uploads.reads.is_empty(), "{index}");
    }

    Decoder::load(&device, &config.text, &mut uploads, rows, format).unwrap();
    let mut expected: Vec<_> = expected_tensors(config)
        .into_iter()
        .filter(|spec| spec.part == ModelPart::Decoder && spec.element == StoredElement::Float)
        .map(|spec| spec.name)
        .collect();
    expected.sort_unstable();
    uploads.reads.sort_unstable();
    assert_eq!(uploads.reads, expected);
}

fn published() -> Qwen4TextConfig {
    let json = include_str!("../../tests/fixtures/qwen4_35b_a3b_config.json");
    Qwen4Config::from_json(json).unwrap().text
}

#[test]
fn the_expert_scratch_space_has_room_for_every_score() {
    let Some(device) = device() else { return };
    let mut config = published();
    let values = |config: &Qwen4TextConfig| moe::inner(&device, config).unwrap().length() / 4;
    assert_eq!(values(&config), 8 * 512);
    config.moe.num_experts = 5000;
    assert_eq!(values(&config), 5000);
}

#[test]
fn the_space_between_the_attention_steps_has_room_for_a_full_list() {
    let Some(device) = device() else { return };
    let vectors = SparseVectors::new(&device, &published()).unwrap();
    // 512 groups of 4 and an open one list up to 2,051 positions, which is 65 tasks for each of
    // the 2 key heads. A task has 8 heads of 256 values, a sum of weights and a largest score.
    assert_eq!(vectors.parts.length() / 4, 2 * 65 * 8 * 258);
}

#[test]
fn sizes_the_kernels_do_not_support_are_refused() {
    let config = published();
    check_sizes(&config).unwrap();
    let refused = |change: fn(&mut Qwen4TextConfig)| {
        let mut config = config.clone();
        change(&mut config);
        assert!(check_sizes(&config).is_err(), "{config:?}");
    };
    refused(|config| config.linear_attention.key_head_dim = 257);
    refused(|config| config.linear_attention.value_head_dim = 257);
    refused(|config| config.sparse_attention.head_dim = 260);
    refused(|config| config.sparse_attention.head_dim = 254);
    refused(|config| config.sparse_attention.index_head_dim = 126);
    refused(|config| config.rope.rotary_dim = 130);
}

/// Run `encode` on the GPU and wait for it.
fn on_gpu(device: &Device, encode: impl FnOnce(&Kernels, &ComputeCommandEncoderRef)) {
    let kernels = Kernels::new(device, HistoryFormat::F32).unwrap();
    let context = Context::new(device).unwrap();
    context
        .run(|enc| {
            encode(&kernels, enc);
            Ok(())
        })
        .unwrap();
}

fn buffer(device: &Device, values: &[f32]) -> Buffer {
    let buffer = floats(device, "test values", &[values.len()]).unwrap();
    write(&buffer, values);
    buffer
}

/// Numbers in [-2, 2) that repeat only after a long while.
fn spread(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 7919 + seed * 104_729) % 8191) as f32 / 2048.0 - 2.0)
        .collect()
}

fn close(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len());
    let largest = expected.iter().fold(1.0f32, |a, b| a.max(b.abs()));
    for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(b.is_finite(), "{what} {index}");
        assert!((a - b).abs() <= 1e-5 * largest, "{what} {index}: {a} {b}");
    }
}

/// The published head sizes, with inputs at the edges: rates that overflow, a softplus from its
/// tail to its straight part, and queries and keys that are zero, not finite or whose square is not.
#[test]
fn linear_attention_keeps_its_memory_finite() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    const WIDTH: usize = 128;
    const HEADS: usize = 32;
    const KEYS: usize = HEADS / 2 * WIDTH;
    const VALUES: usize = HEADS * WIDTH;
    const EPSILON: f32 = 1e-6;
    const BIASES: [f32; 8] = [-200.0, -17.0, -3.0, 0.0, 3.0, 19.0, 21.0, 200.0];
    let pick = |values: &[f32], step: usize| -> Vec<f32> {
        (0..HEADS)
            .map(|h| values[h / step % values.len()])
            .collect()
    };
    let dt_bias = pick(&BIASES, 1);
    let a_log = pick(&[-4.0, 100.0, -20.0, 0.5], 8);
    let gamma = spread(WIDTH, 9);

    for silu_gate in [0, 1] {
        let memory = floats(&device, "memory", &[VALUES, WIDTH]).unwrap();
        clear(&memory);
        let mut expected = vec![0.0f32; VALUES * WIDTH];
        for step in 0..5 {
            let mut qkv = spread(2 * KEYS + VALUES, step);
            if step == 2 {
                qkv[WIDTH + 5] = f32::INFINITY;
                qkv[KEYS + 3 * WIDTH + 127] = f32::NAN;
                qkv[KEYS + 4 * WIDTH] = 1e20;
                qkv[5 * WIDTH + 40] = -1e20;
            }
            if step == 3 {
                qkv[6 * WIDTH..7 * WIDTH].fill(0.0);
                qkv[KEYS + 7 * WIDTH..KEYS + 8 * WIDTH].fill(0.0);
            }
            let z = spread(VALUES, step + 10);
            let alpha: Vec<_> = spread(HEADS, step + 20).iter().map(|x| x / 4.0).collect();
            let beta = spread(HEADS, step + 30);
            let output = floats(&device, "output", &[VALUES]).unwrap();
            let inputs = [&qkv, &z, &alpha, &beta, &a_log, &dt_bias, &gamma]
                .map(|values| buffer(&device, values));
            let [a, b, c, d, e, f, g] = &inputs;
            let params = LinearParams {
                key_width: WIDTH as u32,
                value_width: WIDTH as u32,
                key_heads: HEADS as u32 / 2,
                value_heads: HEADS as u32,
                epsilon: EPSILON,
                silu_gate,
            };
            on_gpu(&device, |kernels, enc| {
                kernels.linear_attention(enc, [a, b, c, d, e, f, g, &memory, &output], &params);
            });

            let mut heads = vec![0.0f32; VALUES];
            for head in 0..HEADS {
                let vector = |start: usize| {
                    let start = start + head / 2 * WIDTH;
                    let mut vector = qkv[start..start + WIDTH].to_vec();
                    l2_normalize_vec(&mut vector);
                    vector
                };
                let (query, key) = (vector(0), vector(KEYS));
                let range = head * WIDTH..(head + 1) * WIDTH;
                let rate = a_log[head].exp().min(f32::MAX);
                let decay = (-rate * softplus(alpha[head] + dt_bias[head])).exp();
                let mut read = vec![0.0f32; WIDTH];
                for (j, read) in read.iter_mut().enumerate() {
                    let start = range.start * WIDTH + j * WIDTH;
                    let column = &mut expected[start..start + WIDTH];
                    column.iter_mut().for_each(|value| *value *= decay);
                    let dot = |column: &[f32], by: &[f32]| -> f32 {
                        column.iter().zip(by).map(|(a, b)| a * b).sum()
                    };
                    let value = qkv[2 * KEYS + range.start + j];
                    let change = (value - dot(column, &key)) * sigmoid(beta[head]);
                    for (value, key) in column.iter_mut().zip(&key) {
                        *value += key * change;
                    }
                    *read = dot(column, &query) / (WIDTH as f32).sqrt();
                }
                let (z, out) = (&z[range.clone()], &mut heads[range]);
                if silu_gate == 1 {
                    gated_rms_norm(&read, z, &gamma, out, EPSILON);
                } else {
                    sigmoid_gated_rms_norm(&read, z, &gamma, out, EPSILON);
                }
            }
            close(
                &read(&memory, VALUES * WIDTH),
                &expected,
                &format!("step {step} memory"),
            );
            close(
                &read(&output, VALUES),
                &heads,
                &format!("step {step} output"),
            );
        }
    }
}

#[test]
fn ngram_gates_follow_each_stream() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    const WIDTH: usize = 2048;
    let mut keys = spread(4 * WIDTH, 1);
    keys[WIDTH..2 * WIDTH].fill(0.0);
    keys[2 * WIDTH..3 * WIDTH].fill(1e-6);
    let queries = spread(4 * WIDTH, 2);
    let value = spread(WIDTH, 3);
    let gated = floats(&device, "gated", &[4, WIDTH]).unwrap();
    let inputs = [&keys, &queries, &value].map(|values| buffer(&device, values));
    on_gpu(&device, |kernels, enc| {
        let rows = Rows {
            width: WIDTH as u32,
            rows: 4,
        };
        kernels.ngram_gate(enc, inputs.each_ref(), &gated, rows);
    });
    let mut expected = Vec::new();
    let mut gates = Vec::new();
    for (keys, queries) in keys.chunks(WIDTH).zip(queries.chunks(WIDTH)) {
        let product: f64 = keys
            .iter()
            .zip(queries)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let x = product / (WIDTH as f64).sqrt();
        let root = if x == 0.0 {
            0.0
        } else {
            x.abs().max(1e-6).sqrt().copysign(x)
        };
        let gate = (1.0 + (-root).exp()).recip() as f32;
        gates.push(gate);
        expected.extend(value.iter().map(|value| value * gate));
    }
    assert_eq!(gates[1], 0.5);
    assert!((gates[2] - 0.5).abs() > 2e-4, "{gates:?}");
    close(&read(&gated, 4 * WIDTH), &expected, "gated");
}
