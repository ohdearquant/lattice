//! Check the whole decoder on the GPU against the CPU decoder. Both get the same weights: every
//! value of the packed matrices is also a BF16 number.

mod grouped;

use std::collections::BTreeSet;

use ::metal::{Buffer, Device, MTLResourceOptions};
use lattice_metal_runtime::measurement::gpu_test_lock;
use lattice_metal_runtime::upload_bytes;
use lattice_weights::converted::PAGE;
use lattice_weights::q4_weights::{dequantize_row_q4_0, q4_f32_to_f16};
use lattice_weights::u8_blocks::unpack;
use tempfile::{TempDir, tempdir};

use super::*;
use crate::ConvertedWeights;
use crate::convert::{quantize, tests::checkpoint};
use crate::metal::tests::{device, series};
use crate::metal::{self as gpu, HistoryFormat, Matrix, MetalWeights, SlotMatrices};

/// The rows of this token are NaN if the source is told to spoil them.
const SPOILED: u32 = 95;

fn config(pattern: &str) -> NemotronHConfig {
    NemotronHConfig::from_json(&small_config(pattern)).unwrap()
}

fn bf16_bits(value: f32) -> u16 {
    assert_eq!(value.to_bits() & 0xffff, 0);
    (value.to_bits() >> 16) as u16
}

/// The weights of one model for both decoders.
struct Weights<'a> {
    device: &'a Device,
    source: Source,
    /// Tensors the GPU decoder has not asked for.
    unread: BTreeSet<String>,
    /// Whether the matrices have 8 bits. The routed experts always have 4.
    packed: bool,
    /// The matrices with this in their name have 8 bits although the decoder takes only BF16.
    refused: Option<&'static str>,
    /// The matrix with this in its name has a value that is no number in the row of [`SPOILED`].
    spoiled: Option<&'static str>,
    /// The scale of the matrices with this in their name.
    scaled: Option<(&'static str, f32)>,
    /// The matrices with this in their name lie in memory that the CPU cannot read.
    private: Option<&'static str>,
}

impl<'a> Weights<'a> {
    fn new(device: &'a Device, config: &NemotronHConfig, packed: bool) -> Self {
        let source = Source::new(config);
        Self {
            device,
            unread: source.tensors.keys().cloned().collect(),
            source,
            packed,
            refused: None,
            spoiled: None,
            scaled: None,
            private: None,
        }
    }

    fn small(name: &str, len: usize) -> Vec<f32> {
        if name.ends_with("e_score_correction_bias") {
            let seed = name.len() as u32 + u32::from(name.as_bytes()[16]);
            return series(seed, len).into_iter().map(|v| v / 8.0).collect();
        }
        values(name, len)
    }

    fn routed(name: &str) -> bool {
        name.contains(".experts.")
    }

    /// The blocks of a matrix: 4 bits for the routed experts, 8 bits for all others. The first
    /// codes of a block are the lowest and the highest one, so a block that is packed again from
    /// its values has the same values.
    fn blocks(&self, name: &str) -> Vec<u8> {
        let len: usize = self.source.tensors[name].shape.iter().product();
        let seed = name
            .bytes()
            .fold(17u32, |s, b| s.wrapping_mul(16_777_619) ^ u32::from(b));
        let size = match self.scaled {
            Some((part, size)) if name.contains(part) => size,
            _ if name.contains("embeddings") => 1.0 / 8.0,
            _ => 1.0 / 32.0,
        };
        let codes = if Self::routed(name) { 16 } else { 32 };
        let bytes = series(seed, len / 32 * codes);
        let mut blocks = Vec::new();
        for (i, bytes) in bytes.chunks_exact(codes).enumerate() {
            let (scale, offset, ends) = if !Self::routed(name) {
                let scale = size / 16.0;
                (scale, -128.0 * scale, &[0, 255][..])
            } else {
                let scale = if i.is_multiple_of(2) { size } else { -size };
                // Offsets end where half precision does, at the largest size in use.
                let offset = (-7.5 * scale).clamp(-61_440.0, 61_440.0);
                (scale, offset, &[0xf0][..])
            };
            blocks.extend(q4_f32_to_f16(scale).to_le_bytes());
            blocks.extend(q4_f32_to_f16(offset).to_le_bytes());
            blocks.extend(ends);
            let rest = bytes[ends.len()..].iter();
            blocks.extend(rest.map(|v| (v * 128.0 + 128.0) as u8));
        }
        blocks
    }

    /// The values of a matrix, all of them BF16 numbers.
    fn bits(&self, name: &str) -> Vec<u16> {
        let blocks = self.blocks(name);
        let values = if Self::routed(name) {
            dequantize_row_q4_0(&blocks, blocks.len() / 20 * 32)
        } else {
            unpack(&blocks)
        };
        values.into_iter().map(bf16_bits).collect()
    }

    /// The bytes of a tensor in the published format.
    fn stored(&self, spec: &TensorSpec) -> Vec<u8> {
        let values = || Self::small(&spec.name, spec.shape.iter().product());
        let bits: Vec<_> = match (spec.element, spec.shape.len()) {
            (StoredElement::F32, _) => return bytemuck::cast_slice(&values()).to_vec(),
            (StoredElement::Bf16, 2) => self.bits(&spec.name),
            (StoredElement::Bf16, _) => values().into_iter().map(bf16_bits).collect(),
        };
        bytemuck::cast_slice(&bits).to_vec()
    }

    fn read(&mut self, name: &str, shape: &[usize]) {
        assert!(self.unread.remove(name), "{name}");
        assert_eq!(self.source.tensors[name].shape, shape, "{name}");
    }

    fn upload(&self, bytes: &[u8]) -> Buffer {
        upload_bytes(self.device, bytes.len(), "weights", [Ok(bytes)]).unwrap()
    }
}

impl TensorSource for Weights<'_> {
    fn has_tensor(&mut self, name: &str) -> Result<bool> {
        self.source.has_tensor(name)
    }

    fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>> {
        self.source.tensor_shape(name)
    }

    fn tensor_dtype(&mut self, name: &str) -> Result<Option<String>> {
        self.source.tensor_dtype(name)
    }

    fn get_f32_tensor_owned(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let shape = self.source.tensors[name].shape.clone();
        Ok((Self::small(name, shape.iter().product()), shape))
    }

    fn get_bf16_bits_owned(&mut self, name: &str) -> Result<Option<Bf16Bits>> {
        let shape = self.source.tensors[name].shape.clone();
        Ok(Some((self.bits(name), shape)))
    }
}

impl MetalWeights for Weights<'_> {
    fn matrix(&mut self, name: &str, shape: [usize; 2]) -> Result<Matrix> {
        self.read(name, &shape);
        if self.private.is_some_and(|part| name.contains(part)) {
            let bytes = 2 * (shape[0] * shape[1]) as u64;
            let mode = MTLResourceOptions::StorageModePrivate;
            return Ok(Matrix::Bf16(self.device.new_buffer(bytes, mode)));
        }
        let dense = name.ends_with("gate.weight") || name.contains("embeddings");
        let packed = if dense {
            self.refused.is_some_and(|part| name.contains(part))
        } else {
            self.packed
        };
        let spoiled = self.spoiled.is_some_and(|part| name.contains(part));
        let first = SPOILED as usize * shape[1];
        if !packed {
            let mut bits = self.bits(name);
            if spoiled {
                bits[first] = bf16_bits(f32::NAN);
            }
            return Ok(Matrix::Bf16(self.upload(bytemuck::cast_slice(&bits))));
        }
        let mut blocks = self.blocks(name);
        if spoiled {
            let scale = q4_f32_to_f16(f32::NAN).to_le_bytes();
            blocks[first / 32 * 36..][..2].copy_from_slice(&scale);
        }
        Ok(Matrix::U8(self.upload(&blocks)))
    }

    fn slots(&mut self, names: &[String], shape: [usize; 2]) -> Result<SlotMatrices> {
        // Bytes that are not weights come before the first matrix and after each.
        let mut bytes = vec![0xff; 64];
        let mut stride = 0;
        for name in names {
            self.read(name, &shape);
            let blocks = self.blocks(name);
            stride = blocks.len() + 12;
            bytes.extend(blocks);
            bytes.extend([0xff; 12]);
        }
        Ok(SlotMatrices {
            buffer: self.upload(&bytes),
            offset: 64,
            stride: stride as u64,
        })
    }

    fn values(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.read(name, shape);
        Ok(Self::small(name, shape.iter().product()))
    }
}

fn load(
    device: &Device,
    config: &NemotronHConfig,
    packed: bool,
    format: HistoryFormat,
) -> gpu::Decoder {
    let mut weights = Weights::new(device, config, packed);
    let decoder = gpu::Decoder::load(device, config, format, &mut weights).unwrap();
    assert!(weights.unread.is_empty(), "{:?}", weights.unread);
    decoder
}

/// Tokens in no simple order, none of them the one that can be spoiled.
fn prompt(seed: u32, count: usize) -> Vec<u32> {
    let ids = series(seed, count).into_iter();
    ids.map(|v| (v * 128.0 + 128.0) as u32 % SPOILED).collect()
}

fn best(logits: &[f32]) -> usize {
    let ids = logits.iter().enumerate();
    ids.max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

/// The logits of the CPU decoder after a token and the experts of each layer that has any.
type Reference = (Vec<f32>, Vec<Vec<u32>>);

fn reference(device: &Device, config: &NemotronHConfig, ids: &[u32]) -> Vec<Reference> {
    reference_of(Weights::new(device, config, false), config, ids)
}

fn reference_of(mut weights: Weights<'_>, config: &NemotronHConfig, ids: &[u32]) -> Vec<Reference> {
    let decoder = Decoder::load(config.clone(), &mut weights, usize::MAX).unwrap();
    let mut sequence = decoder.sequence(ids.len(), usize::MAX).unwrap();
    let step = |id: &u32| {
        let mut experts = Vec::new();
        let logits = sequence.run(std::slice::from_ref(id), |_, _, _, picks: &[Choice]| {
            if !picks.is_empty() {
                experts.push(picks.iter().map(|pick| pick.id).collect());
            }
        });
        (logits.unwrap().to_vec(), experts)
    };
    ids.iter().map(step).collect()
}

/// Run `ids` and compare the result after the last of them. Returns the largest difference.
fn check_run(
    decoder: &mut gpu::Decoder,
    sequence: &mut gpu::Sequence,
    ids: &[u32],
    (logits, experts): &Reference,
    limit: f32,
) -> f32 {
    let actual = decoder.prefill(sequence, ids).unwrap();
    let end = sequence.tokens();
    assert_eq!(actual.len(), logits.len());
    let differences = actual.iter().zip(logits).map(|(a, b)| (a - b).abs());
    let largest = differences.fold(0.0, f32::max);
    let run = ids.len();
    assert!(largest <= limit, "{run} tokens to {end}: {largest}");
    assert_eq!(best(actual), best(logits), "{run} tokens to {end}");
    let layers = decoder.experts().unwrap().into_iter();
    let chosen: Vec<Vec<_>> = layers
        .map(|layer| layer.iter().map(|expert| expert.id as u32).collect())
        .collect();
    assert_eq!(&chosen, experts, "{run} tokens to {end}");
    largest
}

fn compare(decoder: &mut gpu::Decoder, ids: &[u32], expected: &[Reference], limit: f32) -> f32 {
    let mut sequence = decoder.sequence(ids.len()).unwrap();
    let mut largest = 0.0f32;
    for (id, expected) in ids.iter().zip(expected) {
        let id = std::slice::from_ref(id);
        largest = largest.max(check_run(decoder, &mut sequence, id, expected, limit));
    }
    assert_eq!(sequence.tokens(), ids.len());
    largest
}

fn check(count: usize) {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let config = config("MEME*EM*");
    let ids = prompt(5, count);
    let expected = reference(&device, &config, &ids);
    let mut chosen = BTreeSet::new();
    let mut answers = BTreeSet::new();
    for (logits, experts) in &expected {
        assert!(logits.iter().any(|v| v.abs() > 0.5));
        answers.insert(best(logits));
        chosen.extend(experts.iter().flatten().copied());
    }
    assert!(answers.len() > 10 && chosen.len() == 12, "{answers:?}");
    for packed in [true, false] {
        let mut decoder = load(&device, &config, packed, HistoryFormat::F32);
        let largest = compare(&mut decoder, &ids, &expected, 1e-4);
        println!("tokens={count} packed={packed} largest={largest:e}");
    }
}

#[test]
fn every_token_matches_the_cpu() {
    check(300);
}

#[test]
#[ignore = "4,096 tokens on the CPU decoder"]
fn a_full_window_matches_the_cpu() {
    check(4096);
}

// Without experts, because rounded keys can change which expert is best.
#[test]
fn a_half_precision_history_matches_the_cpu() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let config = config("M**M*");
    let ids = prompt(6, 300);
    let expected = reference(&device, &config, &ids);
    let mut largest = [HistoryFormat::F32, HistoryFormat::F16].map(|format| {
        let mut decoder = load(&device, &config, true, format);
        compare(&mut decoder, &ids, &expected, 1e-2)
    });
    println!("largest={largest:?}");
    largest[0] *= 4.0;
    assert!(largest[0] < largest[1], "the history was not rounded");
}

#[test]
fn sequences_take_turns_and_a_reset_replays() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let config = config("MEME*EM*");
    let mut decoder = load(&device, &config, true, HistoryFormat::F16);
    let bits = |logits: &[f32]| -> Vec<u32> { logits.iter().map(|v| v.to_bits()).collect() };
    let prompts = [prompt(7, 40), prompt(8, 40)];
    let alone = prompts.each_ref().map(|ids| {
        let mut sequence = decoder.sequence(40).unwrap();
        let step = |&id| bits(decoder.step(&mut sequence, id).unwrap());
        ids.iter().map(step).collect::<Vec<_>>()
    });
    assert_ne!(alone[0], alone[1]);
    // Room does not change the result.
    let mut sequences = [40, 200].map(|capacity| decoder.sequence(capacity).unwrap());
    for _ in 0..2 {
        for position in 0..40 {
            for ((sequence, ids), alone) in sequences.iter_mut().zip(&prompts).zip(&alone) {
                let logits = decoder.step(sequence, ids[position]).unwrap();
                assert_eq!(bits(logits), alone[position], "token {position}");
            }
        }
        for sequence in &mut sequences {
            sequence.reset();
            assert_eq!(sequence.tokens(), 0);
        }
    }
}

#[test]
fn refused_and_failed_steps_leave_a_usable_sequence() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let config = config("ME*");
    let load = |spoiled| {
        let mut weights = Weights::new(&device, &config, true);
        weights.spoiled = spoiled;
        gpu::Decoder::load(&device, &config, HistoryFormat::F32, &mut weights).unwrap()
    };
    let (mut decoder, mut other) = (load(Some("embeddings")), load(None));
    assert!(decoder.sequence(0).is_err());
    assert!(decoder.sequence(4097).is_err());
    let ids = [3, 1, 4];
    let mut clean = other.sequence(3).unwrap();
    let expected = ids.map(|id| other.step(&mut clean, id).unwrap().to_vec());

    let mut sequence = decoder.sequence(3).unwrap();
    let refused = |result: Result<&[f32]>, why: &str| {
        let error = result.unwrap_err().to_string();
        assert!(error.contains(why), "{why}: {error}");
    };
    assert_eq!(decoder.step(&mut sequence, ids[0]).unwrap(), expected[0]);
    refused(other.step(&mut sequence, 1), "another decoder");
    let vocab = config.vocab_size() as u32;
    refused(decoder.step(&mut sequence, vocab), "vocabulary");
    refused(decoder.step(&mut sequence, u32::MAX), "vocabulary");
    assert_eq!(sequence.tokens(), 1);
    assert_eq!(decoder.step(&mut sequence, ids[1]).unwrap(), expected[1]);
    refused(decoder.step(&mut sequence, SPOILED), "non-finite");
    assert_eq!(sequence.tokens(), 2);
    refused(decoder.step(&mut sequence, ids[2]), "reset");
    sequence.reset();
    for (id, expected) in ids.into_iter().zip(&expected) {
        assert_eq!(decoder.step(&mut sequence, id).unwrap(), expected);
    }
    refused(decoder.step(&mut sequence, 0), "full");
    sequence.reset();
    assert_eq!(decoder.step(&mut sequence, ids[0]).unwrap(), expected[0]);
}

#[test]
fn models_the_kernels_cannot_run_are_refused() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let load = |config: &NemotronHConfig, weights: &mut Weights<'_>| {
        let decoder = gpu::Decoder::load(&device, config, HistoryFormat::F32, weights);
        decoder.err().map(|error| error.to_string())
    };
    let config = config("ME*");
    let mut weights = Weights::new(&device, &config, true);
    assert_eq!(load(&config, &mut weights), None);

    let mut grouped = config.clone();
    grouped.raw.n_group = 3;
    let mut weights = Weights::new(&device, &config, true);
    let error = load(&grouped, &mut weights).unwrap();
    assert!(error.contains("groups of experts"), "{error}");
    // Nothing is read for a model that cannot run.
    assert_eq!(weights.unread.len(), weights.source.tensors.len());

    for (part, why) in [("gate.weight", "a router"), ("embeddings", "an embedding")] {
        let mut weights = Weights::new(&device, &config, true);
        weights.refused = Some(part);
        let error = load(&config, &mut weights).unwrap();
        assert!(error.contains(&format!("{why} needs BF16")), "{error}");
    }

    let mut weights = Weights::new(&device, &config, true);
    weights.private = Some("embeddings");
    let error = load(&config, &mut weights).unwrap();
    assert!(error.contains("not in shared memory"), "{error}");
}

/// The same weights in the published format, and that checkpoint quantized.
fn converted(device: &Device, pattern: &str) -> [TempDir; 2] {
    let text = small_config(pattern);
    let weights = Weights::new(device, &config(pattern), false);
    let source = checkpoint(&text, |spec| weights.stored(spec));
    let target = tempdir().unwrap();
    quantize(source.path(), target.path()).unwrap();
    [source, target]
}

#[test]
fn a_converted_checkpoint_matches_the_cpu() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let pattern = "MEME*EM*";
    let ids = prompt(9, 100);
    let expected = reference(&device, &config(pattern), &ids);
    let [source, target] = converted(&device, pattern);
    let (config, mut weights) = ConvertedWeights::open(&device, target.path()).unwrap();
    let format = HistoryFormat::F32;
    let mut decoder = gpu::Decoder::load(&device, &config, format, &mut weights).unwrap();
    // The buffers hold the files.
    drop((weights, source, target));
    let largest = compare(&mut decoder, &ids, &expected, 1e-4);
    println!("largest={largest:e}");
}

#[test]
fn converted_weights_are_found_by_name_order_and_shape() {
    let Some(device) = device() else { return };
    let config = config("ME");
    let direct = Weights::new(&device, &config, false);
    let [_source, target] = converted(&device, "ME");
    let (_, mut weights) = ConvertedWeights::open(&device, target.path()).unwrap();
    let mixer = "backbone.layers.1.mixer";
    let names = |part: &str| -> Vec<String> {
        let name = |i| format!("{mixer}.experts.{i}.{part}_proj.weight");
        (0..12).map(name).collect()
    };
    // SAFETY: callers name bytes of a shared buffer that nothing writes to.
    let read = |buffer: &Buffer, start: usize, bytes: usize| unsafe {
        let first = buffer.contents().cast::<u8>().cast_const();
        std::slice::from_raw_parts(first.add(start), bytes).to_vec()
    };
    for (names, shape) in [(names("up"), [32, 64]), (names("down"), [64, 32])] {
        let slots = weights.slots(&names, shape).unwrap();
        let bytes = shape[0] * shape[1] / 32 * 20;
        assert_eq!((slots.offset, slots.stride), (44, bytes as u64));
        for (i, name) in names.iter().enumerate() {
            let blocks = read(&slots.buffer, 44 + i * bytes, bytes);
            let values = dequantize_row_q4_0(&blocks, shape[0] * shape[1]);
            let bits: Vec<_> = values.into_iter().map(bf16_bits).collect();
            assert!(bits == direct.bits(name), "{name}");
        }
    }
    let shared = format!("{mixer}.shared_experts.up_proj.weight");
    for (name, shape) in [(shared.as_str(), [160, 64]), ("lm_head.weight", [96, 64])] {
        let Matrix::U8(buffer) = weights.matrix(name, shape).unwrap() else {
            panic!("{name} is not packed");
        };
        let bytes = shape[0] * shape[1] / 32 * 36;
        assert_eq!(buffer.length() as usize, bytes.next_multiple_of(PAGE));
        assert!(read(&buffer, 0, bytes) == direct.blocks(name), "{name}");
    }
    let bias = format!("{mixer}.gate.e_score_correction_bias");
    let values = weights.values(&bias, &[12]).unwrap();
    assert_eq!(values, Weights::small(&bias, 12));
    let norm = "backbone.norm_f.weight";
    let values = weights.values(norm, &[64]).unwrap();
    assert_eq!(values, Weights::small(norm, 64));
    let router = format!("{mixer}.gate.weight");
    let matrix = weights.matrix(&router, [12, 64]).unwrap();
    assert!(matches!(matrix, Matrix::Bf16(_)));
    let matrix = weights.matrix("backbone.embeddings.weight", [96, 64]);
    assert!(matches!(matrix.unwrap(), Matrix::Bf16(_)));

    let mut swapped = names("up");
    swapped.swap(3, 4);
    let mixed = [&names("up")[..6], &names("down")[6..]].concat();
    for (names, shape, why) in [
        (&swapped[..], [32, 64], "in this order"),
        (&mixed, [32, 64], "in this order"),
        (&names("up")[..11], [32, 64], "in this order"),
        (&names("up")[..1], [32, 64], "in this order"),
        (std::slice::from_ref(&shared), [160, 64], "in this order"),
        (&[], [32, 64], "in this order"),
        (&names("up"), [64, 32], "expected Q4 [12, 64, 32]"),
    ] {
        let error = weights.slots(names, shape).err().unwrap().to_string();
        assert!(error.contains(why), "{why}: {error}");
    }
    for (name, shape, why) in [
        ("lm_head.weight", [64, 96], "expected U8 [64, 96]"),
        (&shared, [64, 160], "expected U8 [64, 160]"),
        (&router, [64, 12], "expected BF16 [64, 12]"),
        (&names("up")[0], [32, 64], "experts.0.up_proj"),
    ] {
        let error = weights.matrix(name, shape).err().unwrap().to_string();
        assert!(error.contains(why), "{why}: {error}");
    }
    for (name, len, why) in [
        (bias.as_str(), 13, "expected F32 [13]"),
        (norm, 65, "expected BF16 [65]"),
        ("backbone.norm.weight", 64, "backbone.norm.weight"),
    ] {
        let error = weights.values(name, &[len]).unwrap_err().to_string();
        assert!(error.contains(why), "{why}: {error}");
    }
}
