//! The GPU decoder against the CPU decoder, with random weights in the synthetic configuration.

use lattice_arch::inkling2_config::{AttentionSpan, Inkling2TextConfig, parse_config_json};
use lattice_inference_core::InferenceError;
use lattice_metal_runtime::attention::HistoryFormat;
use lattice_metal_runtime::context::{Context, floats, read, write_at};
use lattice_metal_runtime::measurement::gpu_test_lock;
use lattice_weights::f32_weights::SafetensorsFile;
use metal::{Buffer, ComputeCommandEncoderRef, Device};

use super::kernels::{BiasParams, ClipParams, Kernels, library};
use super::plan::Plan;
use super::{Decoder, MAX_STATES, Sequence};
use crate::loader_tests::{checkpoint_tensors, safetensors};
use crate::probe;
use crate::synthetic::{CONFIG, Rng, config, weights};
use crate::tests::PROMPT;
use crate::{ExpertBank, Inkling2Checkpoint, Inkling2Model, Inkling2Weights};

const GATE_SCALE: f32 = 0.3;

fn device() -> Option<Device> {
    let device = Device::system_default();
    assert!(
        device.is_some() || std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
        "this machine has no Metal device"
    );
    device
}

fn model(passes: usize, seed: u64) -> Inkling2Model {
    let config = config(passes);
    let weights = weights(&config, seed, GATE_SCALE);
    Inkling2Model::new(config, weights).expect("synthetic model")
}

fn greedy(logits: &[f32]) -> u32 {
    let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
    best.expect("a vocabulary") as u32
}

/// Run `prompt` and then `generated` greedy tokens through both decoders, and compare them after
/// every token.
fn compare(
    device: &Device,
    model: Inkling2Model,
    format: HistoryFormat,
    prompt: &[u32],
    generated: usize,
) {
    let mut cache = model.new_cache();
    let mut decoder = Decoder::load(device, model.clone(), format).expect("the model loads");
    let mut tokens = prompt.to_vec();
    let mut sequence = decoder
        .sequence(prompt.len() + generated)
        .expect("a sequence");
    probe::take_experts();
    let mut largest = 0.0f32;
    for index in 0..prompt.len() + generated {
        let step = decoder.step(&mut sequence, tokens[index]).expect("GPU");
        if format == HistoryFormat::F16 {
            let runs = sequence.runs.iter();
            probe::set_half_history(runs.flat_map(|run| run.half_history(index)));
        }
        let expected = model.forward(&[tokens[index]], &mut cache).expect("CPU");
        assert_eq!(probe::half_history_left(), 0);
        let mut experts = step.experts;
        for chosen in &mut experts {
            chosen.sort_unstable();
        }
        assert_eq!(experts, probe::take_experts(), "experts of token {index}");
        assert_eq!(step.logits.len(), expected.len());
        for (token, (a, b)) in step.logits.iter().zip(&expected).enumerate() {
            let difference = (a - b).abs();
            assert!(
                difference <= 1e-3,
                "token {index}, logit {token}: {a} is not {b}"
            );
            largest = largest.max(difference);
        }
        let next = greedy(&expected);
        assert_eq!(greedy(&step.logits), next, "greedy token {index}");
        if tokens.len() == index + 1 {
            tokens.push(next);
        }
    }
    println!("{format:?}: largest difference {largest:e}");
}

#[test]
fn a_kept_history_value_is_close_to_that_of_the_cpu() {
    // The value under test is the second of a row. The first one is the largest or close to it.
    let keep = |value: f32, kept: f32| {
        let result = std::panic::catch_unwind(|| {
            probe::set_half_history([vec![1.0, kept]]);
            let mut row = [1.0, value];
            probe::round_history(&mut row);
            row[1]
        });
        result.ok()
    };
    for sign in [1.0, -1.0] {
        // Between 1 and 2 the 16-bit values are this far apart.
        let step = sign * 2.0f32.powi(-10);
        let middle = sign + step / 2.0;
        for (kept, taken) in [
            (sign - step / 2.0, false),
            (sign, true),
            (sign + step, true),
            (sign + 2.0 * step, false),
        ] {
            assert_eq!(keep(middle, kept), taken.then_some(kept));
        }
        // Away from the middle only the nearest one.
        assert_eq!(keep(sign + step / 4.0, sign), Some(sign));
        assert_eq!(keep(sign + step / 4.0, sign + step), None);
        // Below 2^-13 they are 2^-24 apart, and 1e-5 is 167.8 of these steps.
        let step = sign * 2.0f32.powi(-24);
        for (steps, taken) in [
            (820.0, false),
            (840.0, true),
            (1160.0, true),
            (1180.0, false),
        ] {
            let kept = steps * step;
            assert_eq!(keep(1000.25 * step, kept), taken.then_some(kept));
        }
    }
}

#[test]
fn greedy_tokens_match_the_cpu_decoder() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let seeds = [
        0x1234_5678,
        0x0bad_cafe,
        0x7777_0001,
        0x2026_1227,
        0x0c0d_0e0f,
        0x5eed_0003,
    ];
    for seed in seeds {
        for passes in [1, 3] {
            for format in [HistoryFormat::F32, HistoryFormat::F16] {
                compare(&device, model(passes, seed), format, &PROMPT, 40);
            }
        }
    }
}

#[test]
fn every_number_of_passes_matches_the_cpu_decoder() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    for passes in [1, 2, 4] {
        let model = model(passes, 0x51);
        compare(&device, model, HistoryFormat::F32, &PROMPT, 4);
    }
}

/// All matrices of a checkpoint are stored in 16 bits.
#[test]
fn a_model_from_a_checkpoint_matches_the_cpu_decoder() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let file = SafetensorsFile::from_bytes(safetensors(&checkpoint_tensors(5))).expect("a file");
    let checkpoint = Inkling2Checkpoint::from_files(vec![file]).expect("a checkpoint");
    let config = config(3);
    let weights = Inkling2Weights::load(&checkpoint, &config).expect("weights");
    let model = Inkling2Model::new(config, weights).expect("a model");
    compare(&device, model, HistoryFormat::F16, &PROMPT, 4);
}

#[test]
fn a_sequence_shorter_than_the_window_matches_the_cpu_decoder() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    for length in 1..=3 {
        let model = model(3, 0x52);
        compare(&device, model, HistoryFormat::F16, &PROMPT[..length], 0);
    }
}

#[test]
fn sequences_in_turn_and_after_a_reset_give_the_bits_they_give_alone() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let mut decoder = Decoder::load(&device, model(3, 0x53), HistoryFormat::F16).expect("loads");
    let prompts = [&PROMPT[..], &[7, 7, 1, 20, 33, 2, 9], &[30, 4, 12, 6]];
    let alone = prompts.map(|prompt| {
        let mut sequence = decoder.sequence(prompt.len()).expect("a sequence");
        let mut step = |&token| decoder.step(&mut sequence, token).expect("a step");
        prompt.iter().map(&mut step).collect::<Vec<_>>()
    });
    let mut sequences = prompts.map(|prompt| decoder.sequence(prompt.len()).expect("a sequence"));
    for round in ["in turn", "after a reset"] {
        for index in 0..PROMPT.len() {
            for (which, prompt) in prompts.iter().enumerate() {
                let Some(&token) = prompt.get(index) else {
                    continue;
                };
                let sequence = &mut sequences[which];
                let step = decoder.step(sequence, token).expect("a step");
                assert!(step == alone[which][index], "{round}: {which}, {index}");
                assert_eq!(sequence.tokens(), index + 1);
            }
        }
        for sequence in &mut sequences {
            sequence.reset();
            assert_eq!(sequence.tokens(), 0);
        }
    }
}

fn message<T>(result: Result<T, InferenceError>) -> String {
    match result {
        Err(InferenceError::InvalidInput(message)) => message,
        Err(other) => panic!("another error: {other}"),
        Ok(_) => panic!("accepted"),
    }
}

#[test]
fn a_refused_step_leaves_the_sequence_as_it_was() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let load = || Decoder::load(&device, model(3, 0x54), HistoryFormat::F32).expect("loads");
    let (mut decoder, mut other) = (load(), load());
    for capacity in [0, 65] {
        assert_eq!(
            message(decoder.sequence(capacity)),
            format!("a sequence has room for 1 to 64 tokens, not {capacity}")
        );
    }
    assert!(decoder.sequence(64).is_ok());
    let mut sequence = decoder.sequence(3).expect("a sequence");
    let mut control = other.sequence(3).expect("a sequence");
    for (count, &token) in PROMPT[..3].iter().enumerate() {
        assert_eq!(
            message(decoder.step(&mut sequence, 37)),
            "token 37 is outside the vocabulary of 37 tokens"
        );
        assert_eq!(
            message(other.step(&mut sequence, token)),
            "the sequence belongs to another decoder"
        );
        assert_eq!(sequence.tokens(), count);
        let step = decoder.step(&mut sequence, token).expect("a step");
        assert!(step == other.step(&mut control, token).expect("a step"));
    }
    assert_eq!(
        message(decoder.step(&mut sequence, 1)),
        "the sequence is full with 3 tokens"
    );
    assert_eq!(sequence.tokens(), 3);
}

#[test]
fn a_failed_step_loses_the_sequence_until_it_is_reset() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let mut decoder = Decoder::load(&device, model(3, 0x56), HistoryFormat::F16).expect("loads");
    let mut sequence = decoder.sequence(2).expect("a sequence");
    let both = |decoder: &mut Decoder, sequence: &mut Sequence| {
        [PROMPT[0], PROMPT[1]].map(|token| decoder.step(sequence, token).expect("a step"))
    };
    let alone = both(&mut decoder, &mut sequence);
    sequence.reset();
    decoder.step(&mut sequence, PROMPT[0]).expect("a step");

    // A kernel refuses this buffer after others were encoded.
    let short = floats(&device, "test", &[1]).expect("a buffer");
    let mixed = std::mem::replace(&mut decoder.scratch.mixed, short);
    assert!(decoder.step(&mut sequence, PROMPT[1]).is_err());
    decoder.scratch.mixed = mixed;
    assert_eq!(
        message(decoder.step(&mut sequence, PROMPT[1])),
        "the sequence was lost when a step failed"
    );
    assert_eq!(sequence.tokens(), 1);
    sequence.reset();
    assert!(both(&mut decoder, &mut sequence) == alone);
}

#[test]
fn a_sliding_history_has_room_for_the_window_and_a_global_one_for_the_sequence() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    for format in [HistoryFormat::F32, HistoryFormat::F16] {
        let decoder = Decoder::load(&device, model(3, 0x57), format).expect("loads");
        for capacity in [1, 3, 4, 5, 64] {
            let sequence = decoder.sequence(capacity).expect("a sequence");
            let runs = &decoder.plan.applications;
            assert_eq!(sequence.runs.len(), runs.len());
            for (run, state) in runs.iter().zip(&sequence.runs) {
                // Two key heads of width 8 or 4.
                let values = match decoder.config.layer_spans[run.layer] {
                    AttentionSpan::Global => capacity * 2 * 8,
                    AttentionSpan::Sliding => capacity.min(4) * 2 * 4,
                };
                let bytes = (values * format.bytes()) as u64;
                assert_eq!(state.history_bytes(), [bytes; 2], "layer {}", run.layer);
            }
        }
    }
}

#[test]
fn models_that_the_kernels_cannot_run_are_refused() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let load = |config: Inkling2TextConfig, change: &dyn Fn(&mut Inkling2Weights)| {
        let mut weights = weights(&config, 0x55, GATE_SCALE);
        change(&mut weights);
        let model = Inkling2Model::new(config, weights).expect("the CPU decoder takes it");
        message(Decoder::load(&device, model, HistoryFormat::F16))
    };

    let (codes, mut scales, multipliers) = Rng(1).nvfp4_parts(4, 32, 32);
    scales[9] = 0x7f;
    let bank = ExpertBank::nvfp4(4, 32, 32, codes, scales, multipliers).expect("a bank");
    assert_eq!(
        load(config(3), &|weights| weights.layers[2].moe.down =
            bank.clone()),
        "layer 2 experts down: scale 9 is not a number"
    );
    for code in [0x7f, 0xff] {
        let mut codes = vec![0u8; 4 * 64 * 32];
        codes[77] = code;
        let bank = ExpertBank::mxfp8(4, 64, 32, codes, vec![127; 4 * 64]).expect("a bank");
        assert_eq!(
            load(config(3), &|weights| weights.layers[11].moe.gate_up =
                bank.clone()),
            "layer 11 experts gate and up: element 77 is not a number"
        );
    }
    let bank = Rng(2).mxfp8(4, 32, 32);
    assert_eq!(
        load(config(3), &|weights| weights.layers[0].moe.down =
            bank.clone()),
        "layer 0 experts: the projections have different formats"
    );

    let blocks = CONFIG.replace("PASSES", "3").replace(
        "\"n_layers_per_attn_res_block\": 2",
        "\"n_layers_per_attn_res_block\": 1",
    );
    let blocks = parse_config_json(&blocks).expect("a configuration").text;
    assert_eq!(
        load(blocks, &|_| ()),
        "mixtures of 13 states are not supported, the most is 8"
    );
}

/// The states that a run of a layer reads, each with a number of its own.
#[derive(Debug, PartialEq)]
struct Read {
    layer: usize,
    input: usize,
    blocks: Vec<usize>,
    sources: Vec<usize>,
}

/// The reads of the CPU decoder, and those of its output head. The embedded token is state 0, and
/// each run makes the next one.
fn cpu_reads(config: &Inkling2TextConfig) -> (Vec<Read>, Vec<usize>) {
    let looped = config.loop_config;
    let core = looped.core_start..looped.core_end;
    let mut reads = Vec::new();
    let mut run = |layer, x: &mut usize, blocks: &mut Vec<usize>, sources: &[usize]| {
        reads.push(Read {
            layer,
            input: *x,
            blocks: blocks.clone(),
            sources: sources.to_vec(),
        });
        if config.starts_attention_residual_block(layer) {
            blocks.push(*x);
        }
        *x = reads.len();
    };
    let (mut x, mut blocks) = (0, Vec::new());
    for layer in 0..core.start {
        run(layer, &mut x, &mut blocks, &[]);
    }
    let start = (x, blocks.clone());
    for layer in core.clone() {
        run(layer, &mut x, &mut blocks, &[]);
    }
    for _ in 1..looped.num_passes {
        let mut sources = blocks[start.1.len() + 1..].to_vec();
        sources.push(x);
        (x, blocks) = start.clone();
        for layer in core.clone() {
            run(layer, &mut x, &mut blocks, &sources);
        }
    }
    for layer in core.end..config.num_hidden_layers {
        run(layer, &mut x, &mut blocks, &[]);
    }
    blocks.push(x);
    (reads, blocks)
}

#[test]
fn the_plan_reads_the_states_that_the_cpu_decoder_reads() {
    let published = include_str!("../../tests/fixtures/inkling2_mini_config.json");
    let published = parse_config_json(published).expect("a configuration").text;
    let plan = Plan::new(&published);
    // The embedded token, the state before the loop, and two states of this and the previous pass.
    assert_eq!((plan.applications.len(), plan.rows), (48, 6));
    assert!(plan.widest_mixture() <= MAX_STATES);
    for config in [published, config(1), config(2), config(3), config(4)] {
        let plan = Plan::new(&config);
        let (expected, head) = cpu_reads(&config);
        let mut rows = vec![usize::MAX; plan.rows];
        rows[0] = 0;
        assert_eq!(plan.applications.len(), expected.len());
        for (run, (made, expected)) in plan.applications.iter().zip((1..).zip(expected)) {
            let read = Read {
                layer: run.layer,
                input: rows[run.input],
                blocks: run.blocks.iter().map(|&row| rows[row]).collect(),
                sources: run.sources.iter().map(|&row| rows[row]).collect(),
            };
            assert_eq!(read, expected);
            assert_eq!(run.opens, config.starts_attention_residual_block(run.layer));
            rows[run.output] = made;
        }
        let read: Vec<usize> = plan.head.iter().map(|&row| rows[row]).collect();
        assert_eq!(read, head);
    }
}

/// The kernels of this decoder on buffers of the test.
struct Bench {
    context: Context,
    kernels: Kernels,
}

impl Bench {
    fn new(device: &Device) -> Self {
        let library = library(device).expect("the shaders compile");
        Self {
            context: Context::new(device).expect("a queue"),
            kernels: Kernels::new(device, &library, HistoryFormat::F32).expect("pipelines"),
        }
    }

    fn buffer(&self, values: &[f32]) -> Buffer {
        let buffer = floats(&self.context.device, "test", &[values.len()]).expect("a buffer");
        // SAFETY: the buffer has room for the values and no command uses it yet.
        unsafe { write_at(&buffer, 0, values) };
        buffer
    }

    /// The first `count` values of `output` after a step.
    fn run(
        &self,
        output: &Buffer,
        count: usize,
        encode: impl FnOnce(&ComputeCommandEncoderRef, &Kernels),
    ) -> Vec<f32> {
        let step = self.context.run(|enc| {
            encode(enc, &self.kernels);
            Ok(())
        });
        step.expect("a step");
        // SAFETY: the callers give a buffer of at least `count` values, and the GPU is idle.
        unsafe { read(output, count) }
    }
}

/// Every value is within 1e-5 of the largest expected one, and NaN where NaN is expected.
fn assert_near(actual: &[f32], expected: &[f64], what: &str) {
    assert_eq!(actual.len(), expected.len());
    let largest = expected.iter().fold(0.0f64, |a, b| a.max(b.abs()));
    assert!(largest.is_finite());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(a) - b).abs() <= 1e-5 * largest || (a.is_nan() && b.is_nan()),
            "{what}, value {index}: {a} is not {b}"
        );
    }
}

#[test]
fn heads_are_clipped_to_their_length() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let bench = Bench::new(&device);
    let mut random = Rng(3);
    // The queries, relative states and keys of the published model, then small heads.
    let sizes: [(usize, usize, f32); 8] = [
        (24, 128, 22.627_417),
        (24, 16, 8.0),
        (8, 128, 22.627_417),
        (3, 1, 0.75),
        (3, 4, 0.75),
        (3, 31, 0.75),
        (3, 32, 0.75),
        (3, 40, 0.75),
    ];
    for (heads, width, threshold) in sizes {
        let mut values = random.values(heads * width, 9.0);
        for (index, head) in values.chunks_mut(width).enumerate() {
            // Long, short and zero.
            let factor = [1.0, 1e-3, 0.0][index % 3];
            head.iter_mut().for_each(|x| *x *= factor);
        }
        let weights = random.around_one(values.len());
        for scaled in [false, true] {
            let mut expected = Vec::new();
            for (head, weights) in values.chunks(width).zip(weights.chunks(width)) {
                let weight = |w: f32| if scaled { f64::from(w) } else { 1.0 };
                let weighted = head.iter().zip(weights);
                let head: Vec<f64> = weighted.map(|(&x, &w)| f64::from(x) * weight(w)).collect();
                let norm = head.iter().map(|x| x * x).sum::<f64>().sqrt();
                let factor = (f64::from(threshold) / (norm + 1e-6)).min(1.0) * 1.25;
                expected.extend(head.iter().map(|x| x * factor));
            }
            // One value behind the heads must stay.
            let buffer = bench.buffer(&[&values[..], &[5.0]].concat());
            let weights = bench.buffer(&weights);
            let params = ClipParams {
                width: width as u32,
                threshold,
                scale: 1.25,
            };
            let actual = bench.run(&buffer, values.len() + 1, |enc, kernels| {
                kernels.clip(enc, &buffer, scaled.then_some(&weights), heads, params);
            });
            let pairs = actual.chunks(width).zip(expected.chunks(width));
            for (head, (actual, expected)) in pairs.enumerate() {
                let what = format!("{heads} heads of {width}, head {head}");
                assert_near(actual, expected, &what);
            }
            assert_eq!(actual.last(), Some(&5.0));
        }
    }
}

#[test]
fn the_distance_bias_covers_the_nearest_positions() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let bench = Bench::new(&device);
    let mut random = Rng(4);
    // The published sizes and small ones.
    let sizes = [
        (24, 16, 1024, [1, 700, 1023, 1024]),
        (6, 5, 90, [1, 43, 89, 90]),
    ];
    for (heads, depth, extent, counts) in sizes {
        let relative = random.values(heads * depth, 1.0);
        let profiles = random.values(depth * extent, 0.5);
        let bias = |head: usize, distance: usize| -> f64 {
            let terms = (0..depth).map(|j| {
                f64::from(relative[head * depth + j]) * f64::from(profiles[j * extent + distance])
            });
            terms.sum()
        };
        let buffers = [&relative, &profiles].map(|values| bench.buffer(values));
        for distances in counts {
            let mut expected = Vec::new();
            for head in 0..heads {
                expected.extend((0..distances).map(|distance| bias(head, distance)));
            }
            let output = bench.buffer(&vec![-3.0; expected.len() + 1]);
            let params = BiasParams {
                heads: heads as u32,
                depth: depth as u32,
                extent: extent as u32,
                distances: distances as u32,
            };
            let actual = bench.run(&output, expected.len() + 1, |enc, kernels| {
                kernels.distance_bias(enc, [&buffers[0], &buffers[1], &output], params);
            });
            let what = format!("{distances} of {extent} distances");
            assert_near(&actual[..expected.len()], &expected, &what);
            assert_eq!(actual.last(), Some(&-3.0));
        }
    }
}

#[test]
fn gates_sums_and_the_logit_cap_are_accurate() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let bench = Bench::new(&device);
    let mut random = Rng(5);
    let with_mark = |values: &[f32]| bench.buffer(&[values, &[9.0]].concat());
    let check = |actual: Vec<f32>, expected: Vec<f64>, what: &str| {
        let (mark, actual) = actual.split_last().expect("values");
        assert_near(actual, &expected, &format!("{what} of {}", expected.len()));
        assert_eq!(*mark, 9.0, "{what}: the value behind the last one");
    };

    // More than one threadgroup, the last one not full. Then a hidden state and all query heads of
    // the published model.
    for count in [300, 2304, 3072] {
        let [state, message, mut forget, mut gain] =
            [4.0, 4.0, 3.0, 3.0].map(|scale| random.values(count, scale));
        let edges = [1e30, -1e30, f32::NAN, 0.0, 1e-20, 50.0];
        forget[..6].copy_from_slice(&edges);
        gain[6..12].copy_from_slice(&edges);
        let [a, b, c, d] = [&state, &message, &forget, &gain].map(|values| bench.buffer(values));
        let expect = |value: fn([f64; 4]) -> f64| -> Vec<f64> {
            let inputs = [&state, &message, &forget, &gain];
            let at = |index| value(inputs.map(|values| f64::from(values[index])));
            (0..count).map(at).collect()
        };

        let output = with_mark(&vec![0.0; count]);
        let actual = bench.run(&output, count + 1, |enc, kernels| {
            let states = [(&a).into(), (&b).into()];
            kernels.message_gate(enc, states, [&c, &d], (&output).into(), count as u32);
        });
        let expected = expect(|[s, m, f, g]| (1.0 - f.tanh()) * s + g.tanh() * m);
        check(actual, expected, "message gate");

        let output = with_mark(&state);
        let actual = bench.run(&output, count + 1, |enc, kernels| {
            kernels.output_gate(enc, &output, &c, count as u32);
        });
        let expected = expect(|[s, _, f, _]| s / (1.0 + (-f).exp()));
        check(actual, expected, "output gate");

        let output = with_mark(&state);
        let actual = bench.run(&output, count + 1, |enc, kernels| {
            kernels.add(enc, (&output).into(), (&b).into(), count as u32);
        });
        check(actual, expect(|[s, m, _, _]| s + m), "sum");
    }

    // The second size is the published vocabulary.
    for count in [300, 200_058] {
        let mut logits = random.values(count, 90.0);
        let (inf, nan) = (f32::INFINITY, f32::NAN);
        logits[..7].copy_from_slice(&[inf, -inf, 1e30, -1e30, nan, 0.0, 1e-20]);
        let output = with_mark(&logits);
        let actual = bench.run(&output, count + 1, |enc, kernels| {
            kernels.softcap(enc, &output, 30.0, count as u32);
        });
        assert_eq!(actual[..4], [30.0, -30.0, 30.0, -30.0]);
        let capped = logits.iter().map(|&x| (f64::from(x) / 30.0).tanh() * 30.0);
        check(actual, capped.collect(), "logit cap");
    }
}
