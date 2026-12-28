//! Continue at the failed token, including on a real short read of the fourth table head.

use lattice_metal_runtime::measurement::gpu_test_lock;
use lattice_weights::q4_weights::Q4Block;
use lattice_weights::{TensorSource, open_manifest_entry_once};
use serde_json::json;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::super::tests::{device, load, read, reference, same, shipped};
use super::*;
use crate::cpu::NgramFiles;
use crate::cpu::metal_decoder::{self, GeneratedTensors, Reference};
use crate::{ModelPart, expected_tensors};

fn table(root: &Path) -> (NgramRows, PathBuf, Vec<u8>, usize) {
    let model = &reference().config;
    let mut weights = GeneratedTensors::new(model);
    let mut files = HashMap::new();
    let mut marker = None;
    for spec in expected_tensors(model)
        .into_iter()
        .filter(|s| s.part == ModelPart::NgramTable)
    {
        let name = spec.name;
        let (bits, shape) = weights.get_bf16_bits_owned(&name).unwrap().unwrap();
        assert_eq!(shape, [16, 32]);
        let filename = format!("{}.safetensors", files.len());
        let path = root.join(&filename);
        let mut header = json!({});
        header[&name] = json!({"dtype":"BF16","shape":shape,"data_offsets":[0,bits.len()*2]});
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut image = (header.len() as u64).to_le_bytes().to_vec();
        image.extend(header);
        let start = image.len();
        image.extend(bits.into_iter().flat_map(u16::to_le_bytes));
        fs::write(&path, &image).unwrap();
        // With 7,40 immediately before token 3, the four row ids are 9,20,30,59.
        if name.ends_with(".shard_3.weight") {
            marker = Some((path, image, start + (59 % 16 + 1) * 32 * 2));
        }
        files.insert(name, filename);
    }
    assert_eq!(files.len(), 4);
    let from = NgramFiles {
        open: Box::new(|file| open_manifest_entry_once(root, file)),
        weight_map: &files,
    };
    let rows = NgramRows::from_files(&model.text, from).unwrap().unwrap();
    let (path, image, end) = marker.unwrap();
    (rows, path, image, end)
}

fn failures(j: usize) -> Vec<StepInput> {
    let mut tokens = vec![7; 4 + j - 1];
    tokens.extend([40, 3, 96, 0, 12]);
    tokens
        .into_iter()
        .enumerate()
        .map(|(i, token)| StepInput {
            token,
            position: [i, (3 * i + 1) % 251, (5 * i + 2) % 239],
        })
        .collect()
}

#[test]
fn a_failed_prompt_read_preserves_its_prefix_and_retries_the_same_id() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    for history in [HistoryFormat::F32, HistoryFormat::F16] {
        let dir = tempfile::tempdir().unwrap();
        let (rows, path, image, end) = table(dir.path());
        let mut bad = image.clone();
        bad[end - 2..end].copy_from_slice(&0x7fc1u16.to_le_bytes());
        let mut decoder = load(&device, reference(), history);
        decoder.rows = Some(rows);
        let mut clean = load(&device, reference(), history);
        for j in [
            0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 15, 16, 17, 31, 32, 33, 63, 64, 95, 96, 97, 98,
            1023, 1024, 1025,
        ] {
            let inputs = failures(j);
            let consumed = 4 + j;
            let mut baseline = clean.sequence(inputs.len()).unwrap();
            clean.prefill(&mut baseline, &inputs[..4]).unwrap();
            if j > 0 {
                clean.prefill(&mut baseline, &inputs[4..consumed]).unwrap();
            }
            let expected: Vec<_> = inputs[consumed..]
                .iter()
                .map(|&x| clean.step(&mut baseline, x).unwrap())
                .collect();
            for damaged in [&image[..end - 1], bad.as_slice()] {
                let mut sequence = decoder.sequence(inputs.len()).unwrap();
                decoder.prefill(&mut sequence, &inputs[..4]).unwrap();
                let previous = read(&decoder.logits, 97);
                // The file-backed reader retained the file, not a mapping of its payload.
                fs::write(&path, damaged).unwrap();
                let mut invalid = inputs[4..].to_vec();
                invalid.last_mut().unwrap().token = 97;
                let e = decoder.prefill(&mut sequence, &invalid).unwrap_err();
                assert!(e.to_string().contains("97"), "{e}");
                assert_eq!(sequence.tokens(), 4);
                for start in [4, consumed] {
                    let error = decoder
                        .prefill(&mut sequence, &inputs[start..])
                        .unwrap_err();
                    if damaged.len() != image.len() {
                        assert!(matches!(error, InferenceError::Io(_)), "{error}");
                    } else {
                        assert!(error.to_string().contains("shard_3.weight"), "{error}");
                        assert!(error.to_string().contains("element index 383 "), "{error}");
                    }
                    assert_eq!(sequence.tokens(), consumed, "j={j}");
                    assert!(!sequence.failed, "j={j}");
                    assert_eq!(sequence.before, VecDeque::from([40, 7]));
                    let first = (consumed - 1) / 4 * 4;
                    let turns: Vec<_> = decoder.config.rope.turns(inputs[first].position).collect();
                    assert_eq!(sequence.group_turns, turns, "j={j}");
                    assert_eq!(read(&decoder.logits, 97), previous);
                }
                fs::write(&path, &image).unwrap();
                for (&input, step) in inputs[consumed..].iter().zip(&expected) {
                    let got = decoder.step(&mut sequence, input).unwrap();
                    same(
                        &got,
                        step,
                        if j < 64 { 0.0 } else { 1e-4 },
                        &format!("j={j} {history:?} {input:?}"),
                    );
                }
                assert_eq!(sequence.tokens(), inputs.len());
                assert_eq!(sequence.before, VecDeque::from([12, 0]));
            }
        }
    }
}

#[test]
fn a_partial_submission_invalidates_the_sequence_until_reset() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let mut decoder = load(&device, reference(), HistoryFormat::F32);
    if decoder.kernels.products.is_none() {
        assert!(!device.supports_family(metal::MTLGPUFamily::Apple7));
        return;
    }
    let inputs = failures(9);
    let mut sequence = decoder.sequence(inputs.len()).unwrap();
    let expected = decoder.prefill(&mut sequence, &inputs).unwrap();
    sequence.reset();
    // The first encoder must reject a foreign n-gram state without submitting anything.
    sequence.layers.swap(0, 1);
    assert!(decoder.prefill(&mut sequence, &inputs).is_err());
    sequence.layers.swap(0, 1);
    assert!(!sequence.failed);
    assert_eq!(sequence.tokens(), 0);
    // The first sparse layer follows the linear layers on the same queue.
    let scores = std::mem::replace(
        &mut sequence.scores,
        floats(&device, "too short", &[1]).unwrap(),
    );
    let error = decoder.prefill(&mut sequence, &inputs).unwrap_err();
    assert!(error.to_string().contains("scores"), "{error}");
    sequence.scores = scores;
    assert_eq!(sequence.failed, COMMANDS > 1);
    assert_eq!(sequence.tokens(), 0);
    assert!(sequence.before.is_empty());
    if sequence.failed {
        assert!(decoder.step(&mut sequence, inputs[0]).is_err());
    }
    sequence.reset();
    same(
        &decoder.prefill(&mut sequence, &inputs).unwrap(),
        &expected,
        0.0,
        "after reset",
    );
}

#[test]
fn the_last_block_switches_to_grouped_experts_at_eight_rows() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    if !device.supports_family(metal::MTLGPUFamily::Apple7) {
        return;
    }
    let mut decoder = load(&device, reference(), HistoryFormat::F32);
    let inputs = failures(1024);
    let mut prior = decoder.sequence(inputs.len()).unwrap();
    let at_block = decoder.prefill(&mut prior, &inputs[..1024]).unwrap();
    let tail: Vec<_> = inputs[1024..]
        .iter()
        .map(|&x| decoder.step(&mut prior, x).unwrap())
        .collect();
    for end in [1031, 1032] {
        let mut seq = decoder.sequence(inputs.len()).unwrap();
        let step = decoder.prefill(&mut seq, &inputs[..end]).unwrap();
        same(&step, &tail[end - 1025], 1e-4, "last block");
        assert_eq!(seq.tokens(), end);
        assert_eq!(
            seq.before,
            VecDeque::from([inputs[end - 1].token, inputs[end - 2].token])
        );
        let stage = decoder.prompt.as_ref().unwrap();
        assert_eq!(stage.capacity, 1024);
        let (count, last) = if end == 1031 {
            (1024, &at_block)
        } else {
            (8, &step)
        };
        for (layer, record) in stage.records.iter().enumerate() {
            record.check(count).unwrap();
            assert_eq!(
                record.chosen(count - 1).unwrap(),
                last.choices[layer].experts
            );
        }
        if end < inputs.len() {
            same(
                &decoder.step(&mut seq, inputs[end]).unwrap(),
                &tail[7],
                1e-4,
                "step after tail",
            );
        }
    }
}

/// Prompts on GPUs with matrix units, whose products round their factors.
#[test]
fn rounded_products_stay_close_to_the_steps() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let steps = &reference().steps;
    let inputs: Vec<_> = (0..1034)
        .map(|i| StepInput::text(steps[i % steps.len()].0.token, i))
        .collect();
    for format in [HistoryFormat::F32, HistoryFormat::F16] {
        let mut rounded = shipped(&device, reference(), format);
        let products = rounded.kernels.products.as_ref();
        if products.is_none_or(|products| products.half.is_none()) {
            eprintln!("[METAL_TEST_SKIP] context=qwen4 reason=requires_apple10");
            return;
        }
        let mut exact = load(&device, reference(), format);
        // The first products of several vectors come at 24 tokens.
        for prompt in [23, 24, 32, 33, 40, 64, 65, 130, 1024, 1033] {
            let run = |decoder: &mut Decoder| {
                let mut sequence = decoder.sequence(prompt + 1).unwrap();
                let last = decoder.prefill(&mut sequence, &inputs[..prompt]).unwrap();
                [last, decoder.step(&mut sequence, inputs[prompt]).unwrap()]
            };
            let (steps, expected) = (run(&mut rounded), run(&mut exact));
            for (step, expected) in steps.iter().zip(&expected) {
                let what = format!("{format:?}, a prompt of {prompt}");
                let limit = if prompt < 24 { 0.0 } else { 2e-3 };
                same(step, expected, limit, &what);
                // Equal logits would mean that nothing was rounded.
                assert_eq!(step.logits == expected.logits, prompt < 24, "{what}");
            }
        }
    }
}

/// The reference with a block that half precision may not hold in each of the `large` tensors.
fn with_large_weights(large: fn(&str) -> bool) -> Reference {
    let mut reference = metal_decoder::reference();
    for (name, tensor) in &mut reference.weights.q4 {
        if large(name) {
            // Zeros in steps of 4,096: the weights stay small.
            tensor.blocks[0] = Q4Block {
                scale: 0x6c00,
                bias: 0,
                packed: [0; 16],
            };
        }
    }
    reference
}

/// The logits after one prompt of each length, from the decoder as shipped and from FP32 products.
fn last_steps(device: &Device, reference: &Reference, counts: &[usize]) -> [Vec<DecoderStep>; 2] {
    let longest = *counts.iter().max().unwrap();
    // Repeated passages would leave ties between the groups of the sparse attention.
    let inputs: Vec<_> = (0..longest as u32)
        .map(|i| StepInput::text((37 * i + i / 97) % 97, i as usize))
        .collect();
    [shipped, load].map(|load| {
        let mut decoder = load(device, reference, HistoryFormat::F32);
        let mut sequence = decoder.sequence(longest).unwrap();
        let step = |&count: &usize| {
            sequence.reset();
            decoder.prefill(&mut sequence, &inputs[..count]).unwrap()
        };
        counts.iter().map(step).collect()
    })
}

/// Matrices keep their FP32 products if a weight could lie beyond half precision.
#[test]
fn matrices_with_large_weights_are_not_rounded() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let reference = with_large_weights(|_| true);
    let [steps, expected] = last_steps(&device, &reference, &[40, ROUNDED_ROWS]);
    for (step, expected) in steps.iter().zip(&expected) {
        same(step, expected, 0.0, "large weights");
    }
}

#[test]
fn the_room_for_rounded_inputs_covers_every_expert_product() {
    let mut config = metal_decoder::reference().config.text;
    for place in 0..3 {
        let [hidden, routed, shared] = [0, 1, 2].map(|i| if i == place { 96 } else { 32 });
        config.hidden_size = hidden;
        config.moe.expert_width = routed;
        config.moe.shared_width = shared;
        assert_eq!(widest(&config), 96, "{hidden}, {routed}, {shared}");
    }
}

#[test]
fn only_long_prompts_round_the_factors_of_the_experts() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    // No other matrix can round.
    let reference = with_large_weights(|name| !name.contains("expert"));
    let decoder = shipped(&device, &reference, HistoryFormat::F32);
    if !decoder.kernels.round() {
        eprintln!("[METAL_TEST_SKIP] context=qwen4 reason=requires_apple10");
        return;
    }
    // The last prompt finds the room that the one before it left.
    let counts = [ROUNDED_ROWS - 1, ROUNDED_ROWS, ROUNDED_ROWS - 1];
    let [steps, expected] = last_steps(&device, &reference, &counts);
    for ((step, expected), count) in steps.iter().zip(&expected).zip(counts) {
        let exact = count < ROUNDED_ROWS;
        let what = format!("a prompt of {count}");
        same(step, expected, if exact { 0.0 } else { 2e-3 }, &what);
        assert_eq!(step.logits == expected.logits, exact, "{what}");
    }
}

#[test]
fn three_sequences_resume_independently_when_one_read_fails_and_another_starts_over() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    let short = failures(9);
    let tokens: Vec<_> = reference()
        .steps
        .iter()
        .cycle()
        // Keep the truncated row cold until A reaches it.
        .skip(2)
        .take(74)
        .enumerate()
        .map(|(i, (input, _))| StepInput::text(input.token, i))
        .collect();
    let replacement = failures(58);
    // B and C share nine inputs. While A is stopped, B and the replacement
    // for C grow the shared workspace to 64 and 65 rows respectively.
    let (a, b, c) = (0, 1, 2);
    let schedule = [
        (a, 4),
        (b, 9),
        (c, 9),
        (a, 13),
        (b, 73),
        (c, 0),
        (c, 65),
        (a, 14),
        (b, 74),
        (c, 66),
        (a, 17),
    ];
    for format in [HistoryFormat::F16, HistoryFormat::F32] {
        let run = |only: Option<usize>| {
            let dir = tempfile::tempdir().unwrap();
            let (rows, path, image, end) = table(dir.path());
            let mut decoder = load(&device, reference(), format);
            decoder.rows = Some(rows);
            let mut sequences = [short.len(), tokens.len(), replacement.len()]
                .map(|len| decoder.sequence(len).unwrap());
            let mut outputs = [(); 3].map(|()| Vec::new());
            let mut lengths = [0; 3];
            let mut prompts = [&short, &tokens, &tokens];
            for (lane, stop) in schedule {
                if only.is_some_and(|id| id != lane) {
                    continue;
                }
                let seq = &mut sequences[lane];
                let start = lengths[lane];
                if stop == 0 {
                    if only.is_some() {
                        *seq = decoder.sequence(replacement.len()).unwrap();
                    } else {
                        seq.reset();
                    }
                    assert!(seq.before.is_empty());
                    prompts[lane] = &replacement;
                } else if lane == a && stop == 13 {
                    fs::write(&path, &image[..end - 1]).unwrap();
                    let error = decoder.prefill(seq, &short[start..]).unwrap_err();
                    fs::write(&path, &image).unwrap();
                    assert!(matches!(error, InferenceError::Io(_)), "{error}");
                    assert_eq!(seq.before, VecDeque::from([40, 7]));
                } else {
                    let inputs = prompts[lane];
                    let step = if stop == start + 1 {
                        decoder.step(seq, inputs[start]).unwrap()
                    } else {
                        decoder.prefill(seq, &inputs[start..stop]).unwrap()
                    };
                    outputs[lane].push(step);
                }
                lengths[lane] = stop;
                for ((seq, length), inputs) in sequences.iter().zip(lengths).zip(prompts) {
                    assert_eq!(seq.tokens(), length);
                    assert!(!seq.failed);
                    if length > 0 {
                        let first = inputs[(length - 1) / 4 * 4].position;
                        let turns: Vec<_> = decoder.config.rope.turns(first).collect();
                        assert_eq!(seq.group_turns, turns, "after {lane} reached {stop}");
                    }
                }
            }
            outputs
        };
        let interleaved = run(None);
        same(&interleaved[b][0], &interleaved[c][0], 0.0, "shared prefix");
        for (lane, got) in interleaved.iter().enumerate() {
            let alone = run(Some(lane));
            assert_eq!(got.len(), 3);
            assert_eq!(alone[lane].len(), got.len());
            for (i, (step, expected)) in got.iter().zip(&alone[lane]).enumerate() {
                same(
                    step,
                    expected,
                    0.0,
                    &format!("{format:?} lane {lane} output {i}"),
                );
            }
        }
    }
}

#[test]
fn a_failed_replacement_keeps_the_previous_position() {
    use super::super::checkpoint::tests::matching;

    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    for format in [HistoryFormat::F16, HistoryFormat::F32] {
        let dir = tempfile::tempdir().unwrap();
        let (rows, path, image, end) = table(dir.path());
        let mut d = load(&device, reference(), format);
        d.rows = Some(rows);
        for j in [0, 1, 5, 8, 9, 1025] {
            let data = failures(j);
            let mut seq = d.sequence(data.len()).unwrap();
            let mut clean = d.sequence(data.len()).unwrap();
            let expected = d.prefill(&mut clean, &data[..4]).unwrap();
            d.prefill_and_save(&mut seq, &data[..4]).unwrap();
            assert!(d.prefill_and_save(&mut seq, &[]).is_err());
            assert!(d.prefill_and_save(&mut seq, &data).is_err());
            assert_eq!(seq.tokens(), 4);
            fs::write(&path, &image[..end - 1]).unwrap();
            let error = d.prefill_and_save(&mut seq, &data[4..]).unwrap_err();
            fs::write(&path, &image).unwrap();
            assert!(matches!(error, InferenceError::Io(_)), "{error}");
            assert_eq!(seq.tokens(), 4 + j);
            let raw = seq.restore().unwrap();
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(raw),
                bytemuck::cast_slice::<_, u32>(&expected.logits)
            );
            assert_eq!(seq.tokens(), 4);
            matching(&d, &seq, &clean);
            let replay = d.prefill(&mut seq, &data[4..]).unwrap();
            let fresh = d.prefill(&mut clean, &data[4..]).unwrap();
            same(&replay, &fresh, 0.0, "retry from the saved position");
            matching(&d, &seq, &clean);
        }
    }
}

#[test]
fn the_prompt_reuses_one_current_rotation_table() {
    let Some(device) = device() else { return };
    let _gpu = gpu_test_lock();
    if !device.supports_family(metal::MTLGPUFamily::Apple7) {
        assert!(
            std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
            "needs grouped prompts"
        );
        return;
    }
    let inputs = failures(72);
    for format in [HistoryFormat::F32, HistoryFormat::F16] {
        let mut decoder = load(&device, reference(), format);
        let mut seq = decoder.sequence(inputs.len()).unwrap();
        let mut start = 0;
        let mut saved = None;
        let mut capacity = 0;
        for count in [7, 9, 1, 8, 17, 16, 7] {
            let end = start + count;
            let rows = &inputs[start..end];
            decoder.prefill(&mut seq, rows).unwrap();
            assert_eq!(seq.tokens(), end);
            let rope = &decoder.config.rope;
            let group = decoder.config.sparse_attention.group_size;
            let first = (end - 1) / group * group;
            let expected: Vec<_> = rope.turns(inputs[first].position).collect();
            assert_eq!(seq.group_turns, expected, "open rotation");
            if count >= MIN_ROWS {
                let stage = decoder.prompt.as_ref().unwrap();
                if count <= capacity {
                    assert_eq!(saved, Some(stage.rotations.contents()), "table reuse");
                }
                capacity = capacity.max(count);
                assert_eq!(stage.capacity, capacity);
                saved = Some(stage.rotations.contents());
                let expected: Vec<_> = rows
                    .iter()
                    .flat_map(|r| rope.turns(r.position))
                    .flatten()
                    .map(f32::to_bits)
                    .collect();
                let actual: Vec<_> = read(&stage.rotations, expected.len())
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(actual, expected, "prompt rotation table");
            } else if saved.is_none() {
                assert!(decoder.prompt.is_none(), "no single step allocation");
            }
            println!("@@prompt {format:?} start={start} rows={count} capacity={capacity}");
            start = end;
        }
    }
}
