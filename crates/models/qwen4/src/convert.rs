//! Convert a local Qwen4 checkpoint without materialising its tensors or keeping shards mapped.

#[cfg(test)]
pub(crate) mod checked;
mod destination;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) mod metal_weights;

use std::collections::BTreeMap;
use std::fs::{File, Metadata};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use lattice_inference_core::InferenceError::{self, InvalidSafetensors};
use lattice_weights::bounded_config::read_config_json_bounded;
use lattice_weights::ingress::DecodedTensorValidator;
use lattice_weights::mmap_trust::verify_mmap_target_unchanged;
use lattice_weights::q4_weights::{
    Q4_BLOCK_WEIGHTS, Q4Digest, q4_block_bytes, quantize_bf16_to_q4, write_q4_header,
};
use lattice_weights::{
    __internal::safetensors_from_open_file, open_manifest_entry_once, parse_index,
    validate_bf16_chunk,
};
use serde::Serialize;

use crate::{
    ModelPart, Qwen4Config, StoredElement, TensorSpec, check_tensor_names, expected_tensors,
};
use destination::Destination;

const WINDOW: usize = 1 << 20;
const PAGE: usize = 16 << 10;
const _: () = assert!(WINDOW.is_multiple_of(2 * Q4_BLOCK_WEIGHTS));

/// Counts for a complete, verified output directory.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ConversionReport {
    /// Tensors emitted on this run.
    pub written: usize,
    /// Existing tensors verified against both the source and the recorded file digest.
    pub reused: usize,
}

#[derive(Serialize)]
struct Entry {
    name: String,
    file: String,
    shape: Vec<usize>,
    numel: usize,
    quantized: bool,
    dtype: &'static str,
    source_sha256: String,
    sha256: String,
}

fn json(value: &impl Serialize) -> Result<Vec<u8>, InferenceError> {
    serde_json::to_vec(value).map_err(|e| InferenceError::InvalidInput(e.to_string()))
}

impl Entry {
    fn new(spec: TensorSpec, bytes: usize) -> Self {
        // Routing decisions and the small gates keep the checkpoint's precision.
        const BF16_GATES: [&str; 5] = [
            ".mlp.gate.weight",
            ".linear_attn.in_proj_a.weight",
            ".linear_attn.in_proj_b.weight",
            ".block_inject_weight.weight",
            ".mlp.shared_expert_gate.weight",
        ];
        let quantized = spec.part == ModelPart::Decoder
            && spec.element == StoredElement::Float
            && !BF16_GATES
                .into_iter()
                .any(|suffix| spec.name.ends_with(suffix))
            && (spec.shape.len() == 2
                || spec.name.ends_with(".mlp.experts.gate_up_proj")
                || spec.name.ends_with(".mlp.experts.down_proj"))
            && spec
                .shape
                .last()
                .is_some_and(|width| width.is_multiple_of(Q4_BLOCK_WEIGHTS));
        let extension = if quantized { "q4" } else { "safetensors" };
        let (dtype, width) = match spec.element {
            StoredElement::Int64 => ("I64", 8),
            StoredElement::Float if quantized => ("Q4", 2),
            StoredElement::Float => ("BF16", 2),
        };
        Self {
            file: format!("{}.{extension}", spec.name.replace('.', "_")),
            name: spec.name,
            shape: spec.shape,
            numel: bytes / width,
            quantized,
            dtype,
            source_sha256: String::new(),
            sha256: String::new(),
        }
    }

    fn header(&self, bytes: usize) -> Result<Vec<u8>, InferenceError> {
        let mut header = Vec::new();
        if self.quantized {
            write_q4_header(&mut header, &self.shape, self.numel)?;
        } else {
            let data = json(&serde_json::json!({
                (self.name.as_str()): {"dtype": self.dtype, "shape": self.shape, "data_offsets": [0, bytes]}
            }))?;
            let len = (8 + data.len()).next_multiple_of(PAGE);
            header.extend_from_slice(&((len - 8) as u64).to_le_bytes());
            header.extend_from_slice(&data);
            header.resize(len, b' ');
        }
        Ok(header)
    }

    fn stream(
        &mut self,
        input: &mut File,
        mut file: Option<&mut File>,
        buffer: &mut [u8],
    ) -> Result<(), InferenceError> {
        let integer = self.dtype == "I64";
        let bytes = self.numel * if integer { 8 } else { 2 };
        let mut source = Q4Digest::default();
        let mut hash = Q4Digest::default();
        if let Some(out) = &mut file {
            let header = self.header(bytes)?;
            out.write_all(&header)?;
            hash.update(&header);
        }
        let validator = if integer {
            None
        } else {
            Some(DecodedTensorValidator::safetensors(
                "Qwen4",
                &self.name,
                &self.shape,
                "BF16",
                self.numel,
            )?)
        };
        let mut bits = Vec::new();
        for offset in (0..bytes).step_by(buffer.len()) {
            let size = (bytes - offset).min(buffer.len());
            let chunk = &mut buffer[..size];
            input.read_exact(chunk)?;
            source.update(chunk);
            if let Some(check) = &validator {
                validate_bf16_chunk(check, offset / 2, chunk)?;
            }
            let Some(out) = &mut file else { continue };
            let tensor;
            let packed: &[u8] = if self.quantized {
                bits.clear();
                bits.extend(
                    chunk
                        .chunks_exact(2)
                        .map(|pair| u16::from_le_bytes([pair[0], pair[1]])),
                );
                tensor = quantize_bf16_to_q4(&bits, &[bits.len()])?;
                q4_block_bytes(&tensor.blocks)
            } else {
                chunk
            };
            out.write_all(packed)?;
            hash.update(packed);
        }
        self.source_sha256 = source.finish();
        if file.is_some() {
            self.sha256 = hash.finish();
        }
        Ok(())
    }
}

/// What a checkpoint says about itself, read once.
struct Source<'a> {
    root: &'a Path,
    /// The text of `config.json`.
    config: String,
    /// The tensors of every file.
    shards: BTreeMap<String, Vec<TensorSpec>>,
}

impl<'a> Source<'a> {
    fn read(root: &'a Path) -> Result<Self, InferenceError> {
        let config = read_config_json_bounded(&root.join("config.json"), "Qwen4 config")?;
        let specs = expected_tensors(&Qwen4Config::from_json(&config)?);
        Ok(Self {
            root,
            config,
            shards: shards(root, specs)?,
        })
    }
}

fn shards(
    input: &Path,
    specs: Vec<TensorSpec>,
) -> Result<BTreeMap<String, Vec<TensorSpec>>, InferenceError> {
    let mut shards = BTreeMap::<String, Vec<TensorSpec>>::new();
    if let Err(e) = input
        .join("model.safetensors.index.json")
        .symlink_metadata()
    {
        if e.kind() != std::io::ErrorKind::NotFound {
            return Err(e.into());
        }
        shards.insert("model.safetensors".into(), specs);
    } else {
        let mut map = parse_index(input)?.weight_map;
        check_tensor_names(&specs, map.keys().map(String::as_str))?;
        for spec in specs {
            let shard = map
                .remove(&spec.name)
                .ok_or_else(|| InferenceError::MissingTensor(spec.name.clone()))?;
            shards.entry(shard).or_default().push(spec);
        }
    }
    Ok(shards)
}

/// Convert an immutable directory into per-tensor KHQ4 v2 and safetensors files.
/// Repeating the command resumes a partial conversion or verifies a complete one.
///
/// # Errors
///
/// Refuses unclaimed, missing, misplaced or mismatched tensors, non-finite values,
/// incompatible previous output and I/O failures. The final index is published last.
pub fn convert_q4(input: &Path, output: &Path) -> Result<ConversionReport, InferenceError> {
    let source = Source::read(input)?;
    process(&source, output, Destination::open, |_, _, _| Ok(())).map(|(report, _)| report)
}

/// `verified` gets the directory, the name and the metadata of every file that was read whole and
/// found correct. The metadata was taken from the handle it was read on, before the first byte.
fn process(
    source: &Source<'_>,
    output: &Path,
    open: impl FnOnce(&Path, &[u8]) -> Result<Destination, InferenceError>,
    mut verified: impl FnMut(&Path, &str, &Metadata) -> Result<(), InferenceError>,
) -> Result<(ConversionReport, Vec<Entry>), InferenceError> {
    let input = source.root;
    let mut entries = Vec::with_capacity(source.shards.values().map(Vec::len).sum());
    if output.try_exists()? && input.canonicalize()? == output.canonicalize()? {
        return Err(InferenceError::InvalidInput(
            "input and output directories must differ".into(),
        ));
    }
    let dest = open(output, source.config.as_bytes())?;
    let mut report = ConversionReport::default();
    let mut buffer = vec![0; WINDOW];
    for (shard, specs) in &source.shards {
        let (mut file, path) = open_manifest_entry_once(input, shard)?;
        let before = file.metadata()?;
        let header = safetensors_from_open_file(file.try_clone()?, &path)?;
        check_tensor_names(specs, header.tensor_names_iter())?;
        let mut ranges = Vec::with_capacity(specs.len());
        for spec in specs {
            let name = &spec.name;
            let dtype = match spec.element {
                StoredElement::Int64 => "I64",
                StoredElement::Float => "BF16",
            };
            if header.tensor_dtype(name) != Some(dtype)
                || header.tensor_shape(name) != Some(spec.shape.as_slice())
            {
                return Err(InvalidSafetensors(format!(
                    "{shard}: {name} expected {dtype} {:?}, got {:?} {:?}",
                    spec.shape,
                    header.tensor_dtype(name),
                    header.tensor_shape(name)
                )));
            }
            let range = header.tensor_file_range(name)?;
            ranges.push((range.start, Entry::new(spec.clone(), range.len())));
        }
        drop(header);
        ranges.sort_unstable_by_key(|(start, _)| *start);
        for (start, mut entry) in ranges {
            file.seek(SeekFrom::Start(start as u64))?;
            let existing = dest
                .tensor(&mut entry, &mut file, &mut buffer)
                .map_err(|e| InvalidSafetensors(format!("{}: {e}", entry.name)))?;
            if let Some(meta) = existing {
                verified(output, &entry.file, &meta)?;
                report.reused += 1;
            } else {
                report.written += 1;
            }
            entries.push(entry);
        }
        verify_mmap_target_unchanged(&file, &before, &path).map_err(InvalidSafetensors)?;
        verified(input, shard, &before)?;
    }
    entries.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    dest.finish(&entries)?;
    Ok((report, entries))
}

#[cfg(test)]
mod tests {
    use super::*;
    use lattice_weights::q4_weights::{Q4_BLOCK_BYTES, load_q4_from_open_file};
    use tempfile::tempfile;

    #[test]
    fn the_published_layout_keeps_all_128_tables_and_packs_the_80_routed_arrays() {
        let config =
            Qwen4Config::from_json(include_str!("../tests/fixtures/qwen4_35b_a3b_config.json"))
                .unwrap();
        let mut counts = [0; 5];
        let mut gates = [0; 5];
        let mut extra_bytes = 0_usize;
        let mut names = std::collections::BTreeSet::new();
        for spec in expected_tensors(&config) {
            let bytes = crate::stored_bytes(std::slice::from_ref(&spec)).unwrap() as usize;
            let part = spec.part;
            let entry = Entry::new(spec, bytes);
            assert!(names.insert(entry.file.to_ascii_lowercase()));
            if part == ModelPart::Decoder {
                let kind = entry.name.rsplit('.').nth(1);
                if let Some(i) = [
                    "gate",
                    "in_proj_a",
                    "in_proj_b",
                    "block_inject_weight",
                    "shared_expert_gate",
                ]
                .iter()
                .position(|&name| Some(name) == kind)
                {
                    assert_eq!(entry.dtype, "BF16", "{}", entry.name);
                    gates[i] += 1;
                    extra_bytes += bytes - entry.numel / Q4_BLOCK_WEIGHTS * Q4_BLOCK_BYTES;
                }
            }
            if entry.quantized {
                assert_eq!(part, ModelPart::Decoder);
                counts[0] += 1;
                if let [experts, rows, width] = entry.shape.as_slice() {
                    assert_eq!(*experts, 256);
                    assert_eq!(entry.header(bytes).unwrap().len(), 44);
                    let stride = rows * (width / Q4_BLOCK_WEIGHTS) * Q4_BLOCK_BYTES;
                    let expected = if entry.name.ends_with(".gate_up_proj") {
                        1_310_720
                    } else {
                        assert!(entry.name.ends_with(".down_proj"));
                        655_360
                    };
                    assert_eq!(stride, expected, "{}", entry.name);
                    assert!(stride.is_multiple_of(PAGE));
                    counts[1] += 1;
                } else {
                    assert_eq!(entry.header(bytes).unwrap().len(), 36);
                }
            } else if entry.dtype == "I64" {
                counts[2] += 1;
            } else {
                counts[3] += 1;
                counts[4] += usize::from(part == ModelPart::NgramTable);
            }
        }
        assert_eq!(counts, [506, 80, 3, 957, 128]);
        assert_eq!(gates, [40, 30, 30, 80, 40]);
        assert_eq!(extra_bytes, 37_959_680);
    }

    #[test]
    fn a_window_can_split_an_expert_and_a_row_without_changing_any_block() {
        let shape = vec![2, 1024, 544];
        let bits: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|i| {
                let x = ((i % 193) as f32 - 96.0) / 1024.0;
                (x.to_bits() >> 16) as u16
            })
            .collect();
        let raw: Vec<_> = bits.iter().copied().flat_map(u16::to_le_bytes).collect();
        let mut input = tempfile().unwrap();
        input.write_all(&raw).unwrap();
        input.rewind().unwrap();
        let mut output = tempfile().unwrap();
        let mut entry = Entry::new(
            TensorSpec {
                name: "model.language_model.layers.0.mlp.experts.gate_up_proj".into(),
                shape: shape.clone(),
                element: StoredElement::Float,
                part: ModelPart::Decoder,
            },
            raw.len(),
        );
        let mut buffer = vec![0; WINDOW];
        assert!(raw.len() / 2 > buffer.len());
        assert_ne!(WINDOW % (2 * shape[2]), 0);
        entry
            .stream(&mut input, Some(&mut output), &mut buffer)
            .unwrap();
        output.rewind().unwrap();
        let got = load_q4_from_open_file(output, Path::new("experts.q4"), Some(&shape)).unwrap();
        let expected = quantize_bf16_to_q4(&bits, &shape).unwrap();
        assert_eq!(got.blocks, expected.blocks);
        input.set_len((raw.len() - 1) as u64).unwrap();
        input.rewind().unwrap();
        assert!(entry.stream(&mut input, None, &mut buffer).is_err());
    }
}
