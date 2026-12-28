//! Convert a local checkpoint into one file per tensor, and read such a directory back.
//!
//! A model family describes its files with a `Layout`. The converter reads the source in windows,
//! so it never holds a whole tensor and keeps no shard mapped.

mod command;
mod destination;
mod reader;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, Metadata};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use lattice_inference_core::InferenceError::{self, InvalidInput, InvalidSafetensors};
use serde::Serialize;

use crate::f32_weights::{
    SafetensorsFile, open_manifest_entry_once, parse_index, validate_bf16_chunk,
};
use crate::ingress::DecodedTensorValidator;
use crate::mmap_trust::verify_mmap_target_unchanged;
use crate::q4_weights::{
    Q4_BLOCK_BYTES, Q4_BLOCK_WEIGHTS, Q4Digest, q4_block_bytes, quantize_bf16_to_q4,
    write_q4_header,
};
use crate::u8_blocks::{U8_BLOCK_BYTES, pack_bf16};
pub use command::command;
use destination::Destination;
pub use reader::Converted;

/// Bytes of the source read at a time.
pub const WINDOW: usize = 1 << 20;
/// The payload of a safetensors file starts here, so that a device can bind it in place.
pub const PAGE: usize = 16 << 10;
/// Weights of one row in a block of any [`Packing`].
const BLOCK_WEIGHTS: usize = Q4_BLOCK_WEIGHTS;
const _: () = assert!(BLOCK_WEIGHTS == crate::u8_blocks::U8_BLOCK_WEIGHTS);
const _: () = assert!(WINDOW.is_multiple_of(2 * BLOCK_WEIGHTS));
/// Names listed in one error message before the rest are only counted.
const MAX_LISTED_NAMES: usize = 8;

/// Element type of a tensor in the source checkpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Stored {
    /// 16-bit floats with the exponent range of `f32`.
    #[default]
    Bf16,
    /// 32-bit floats.
    F32,
    /// Signed 64-bit integers.
    I64,
}

impl Stored {
    fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::I64 => "I64",
        }
    }

    fn width(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
            Self::I64 => 8,
        }
    }
}

/// Blocks that hold the weights of a converted matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packing {
    /// 4-bit codes ([`crate::q4_weights`]) in a KHQ4 v2 file.
    Q4,
    /// 8-bit codes ([`crate::u8_blocks`]) in a safetensors file. Its tensor has the type U8, and its
    /// last axis counts bytes.
    U8,
}

impl Packing {
    fn label(self) -> &'static str {
        match self {
            Self::Q4 => "Q4",
            Self::U8 => "U8",
        }
    }

    /// Bytes of `weights` weights in whole blocks.
    fn bytes(self, weights: usize) -> usize {
        weights / BLOCK_WEIGHTS
            * match self {
                Self::Q4 => Q4_BLOCK_BYTES,
                Self::U8 => U8_BLOCK_BYTES,
            }
    }
}

/// One file of the converted directory.
#[derive(Debug, Clone)]
pub struct Output {
    /// Name of the tensor in the index. The file is named after it.
    pub name: String,
    /// Shape of the tensor in the file.
    pub shape: Vec<usize>,
    /// Element type in the source.
    pub stored: Stored,
    /// Write BF16 values as blocks. Otherwise the source bytes are kept.
    pub packed: Option<Packing>,
    /// Source tensors of one shape, stacked in this order along a new first axis. Without any, the
    /// source tensor has the name and the shape of the output.
    pub parts: Vec<String>,
}

impl Output {
    fn sources(&self) -> &[String] {
        if self.parts.is_empty() {
            std::slice::from_ref(&self.name)
        } else {
            &self.parts
        }
    }

    fn source_shape(&self) -> &[usize] {
        &self.shape[usize::from(!self.parts.is_empty())..]
    }
}

/// Everything the conversion of one checkpoint writes.
#[derive(Debug)]
pub struct Layout<'a> {
    /// Name of the model family, for messages.
    pub family: &'static str,
    /// Directory inside the output for receipts, the lock and unfinished files.
    pub records: &'static str,
    /// The text of the validated `config.json`. The output gets a copy.
    pub config: &'a str,
    /// Every file. Their sources must be all tensors of the checkpoint.
    pub outputs: Vec<Output>,
}

/// Counts for a complete, verified output directory.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ConversionReport {
    /// Tensors emitted on this run.
    pub written: usize,
    /// Existing tensors verified against both the source and the recorded file digest.
    pub reused: usize,
}

/// The index record of one file.
#[derive(Debug, Clone, Serialize)]
pub struct Entry {
    /// Name of the tensor.
    pub name: String,
    /// File inside the converted directory.
    pub file: String,
    /// Shape of the tensor.
    pub shape: Vec<usize>,
    numel: usize,
    /// Whether the file holds blocks.
    pub quantized: bool,
    /// The [`Packing`], or the element type of the source.
    pub dtype: &'static str,
    source_sha256: String,
    sha256: String,
    #[serde(skip)]
    stored: Stored,
    #[serde(skip)]
    packed: Option<Packing>,
}

fn json(value: &impl Serialize) -> Result<Vec<u8>, InferenceError> {
    serde_json::to_vec(value).map_err(|e| InvalidInput(e.to_string()))
}

/// The source tensors of one output, in order.
struct Input<'a> {
    family: &'static str,
    names: &'a [String],
    shape: &'a [usize],
    /// Shard and first byte of each.
    places: &'a [(usize, u64)],
    shards: &'a [Shard],
}

impl Entry {
    fn new(output: &Output) -> Result<Self, InferenceError> {
        let invalid = |why: &str| InvalidInput(format!("{}: {why}", output.name));
        let numel = output
            .shape
            .iter()
            .try_fold(1_usize, |n, &dim| n.checked_mul(dim))
            .filter(|n| n.checked_mul(output.stored.width()).is_some())
            .ok_or_else(|| invalid("too many elements"))?;
        if !output.parts.is_empty() && output.shape.first() != Some(&output.parts.len()) {
            return Err(invalid("the first axis must count the stacked tensors"));
        }
        // Then no block holds weights of two rows, two stacked tensors or two windows.
        let whole_blocks = output
            .source_shape()
            .last()
            .is_some_and(|width| width.is_multiple_of(BLOCK_WEIGHTS));
        if output.packed.is_some() && !(output.stored == Stored::Bf16 && whole_blocks) {
            return Err(invalid("only BF16 rows of whole blocks can be packed"));
        }
        let extension = match output.packed {
            Some(Packing::Q4) => "q4",
            Some(Packing::U8) | None => "safetensors",
        };
        Ok(Self {
            file: format!("{}.{extension}", output.name.replace('.', "_")),
            name: output.name.clone(),
            shape: output.shape.clone(),
            numel,
            quantized: output.packed.is_some(),
            dtype: output.packed.map_or(output.stored.label(), Packing::label),
            source_sha256: String::new(),
            sha256: String::new(),
            stored: output.stored,
            packed: output.packed,
        })
    }

    fn source_bytes(&self) -> usize {
        self.numel * self.stored.width()
    }

    /// Bytes of the file after its header.
    fn payload_bytes(&self) -> usize {
        self.packed
            .map_or(self.source_bytes(), |packing| packing.bytes(self.numel))
    }

    fn header(&self) -> Result<Vec<u8>, InferenceError> {
        let mut header = Vec::new();
        if self.packed == Some(Packing::Q4) {
            write_q4_header(&mut header, &self.shape, self.numel)?;
        } else {
            let mut shape = self.shape.clone();
            if let (Some(packing), Some(width)) = (self.packed, shape.last_mut()) {
                *width = packing.bytes(*width);
            }
            let data = json(&serde_json::json!({
                (self.name.as_str()): {
                    "dtype": self.dtype,
                    "shape": shape,
                    "data_offsets": [0, self.payload_bytes()],
                }
            }))?;
            let len = (8 + data.len()).next_multiple_of(PAGE);
            header.extend_from_slice(&((len - 8) as u64).to_le_bytes());
            header.extend_from_slice(&data);
            header.resize(len, b' ');
        }
        Ok(header)
    }

    /// Read and check the source tensors. With a `file`, write the converted form of them.
    fn stream(
        &mut self,
        input: &Input<'_>,
        mut file: Option<&mut File>,
        buffer: &mut [u8],
    ) -> Result<(), InferenceError> {
        let label = self.stored.label();
        let width = self.stored.width();
        let bytes = self.source_bytes() / input.names.len();
        let mut source = Q4Digest::default();
        let mut hash = Q4Digest::default();
        if let Some(out) = &mut file {
            let header = self.header()?;
            out.write_all(&header)?;
            hash.update(&header);
        }
        let (mut bits, mut blocks) = (Vec::new(), Vec::new());
        for (name, &(shard, start)) in input.names.iter().zip(input.places) {
            let mut shard = &input.shards[shard].handle;
            shard.seek(SeekFrom::Start(start))?;
            let check = DecodedTensorValidator::safetensors(
                input.family,
                name,
                input.shape,
                label,
                bytes / width,
            )?;
            for offset in (0..bytes).step_by(buffer.len()) {
                let size = (bytes - offset).min(buffer.len());
                let chunk = &mut buffer[..size];
                shard.read_exact(chunk)?;
                source.update(chunk);
                check_finite(&check, self.stored, offset / width, chunk)?;
                let Some(out) = &mut file else { continue };
                let tensor;
                let packed: &[u8] = match self.packed {
                    Some(Packing::Q4) => {
                        bits.clear();
                        bits.extend(
                            chunk
                                .chunks_exact(2)
                                .map(|pair| u16::from_le_bytes([pair[0], pair[1]])),
                        );
                        tensor = quantize_bf16_to_q4(&bits, &[bits.len()])?;
                        q4_block_bytes(&tensor.blocks)
                    }
                    Some(Packing::U8) => {
                        blocks.clear();
                        pack_bf16(chunk, &mut blocks)?;
                        &blocks
                    }
                    None => chunk,
                };
                out.write_all(packed)?;
                hash.update(packed);
            }
        }
        self.source_sha256 = source.finish();
        if file.is_some() {
            self.sha256 = hash.finish();
        }
        Ok(())
    }
}

/// `first` is the index of the first element of `bytes` in its tensor.
fn check_finite(
    check: &DecodedTensorValidator<'_>,
    stored: Stored,
    first: usize,
    bytes: &[u8],
) -> Result<(), InferenceError> {
    match stored {
        Stored::Bf16 => validate_bf16_chunk(check, first, bytes),
        Stored::F32 => {
            let found = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .enumerate()
                .find(|(_, value)| !value.is_finite());
            match found {
                Some((i, value)) => Err(check.reject_non_finite_at(first + i, f64::from(value))),
                None => Ok(()),
            }
        }
        Stored::I64 => Ok(()),
    }
}

/// Check that `names` holds every expected tensor exactly once and nothing else.
///
/// # Errors
///
/// Returns an error naming the missing, unknown and repeated tensors.
pub fn check_names<'a, 'b>(
    family: &str,
    expected: impl IntoIterator<Item = &'a str>,
    names: impl IntoIterator<Item = &'b str>,
) -> Result<(), InferenceError> {
    let expected: BTreeSet<&str> = expected.into_iter().collect();
    let mut found = BTreeSet::new();
    let mut repeated = BTreeSet::new();
    for name in names {
        if !found.insert(name) {
            repeated.insert(name);
        }
    }
    let problems: Vec<String> = [
        ("missing", expected.difference(&found).copied().collect()),
        ("unknown", found.difference(&expected).copied().collect()),
        ("repeated", repeated.into_iter().collect::<Vec<_>>()),
    ]
    .into_iter()
    .filter(|(_, names)| !names.is_empty())
    .map(|(problem, names)| {
        let listed = names[..names.len().min(MAX_LISTED_NAMES)].join(", ");
        format!("{} {problem}: {listed}", names.len())
    })
    .collect();
    if problems.is_empty() {
        return Ok(());
    }
    Err(InvalidSafetensors(format!(
        "{family} checkpoint tensors do not match its config; {}",
        problems.join("; ")
    )))
}

/// The tensors in each file of the checkpoint at `root`, which must hold exactly `names`.
///
/// # Errors
///
/// Refuses an unreadable shard index and one that lists other tensors.
pub fn source_files<'a>(
    family: &str,
    root: &Path,
    names: impl IntoIterator<Item = &'a str>,
) -> Result<BTreeMap<String, Vec<&'a str>>, InferenceError> {
    let names: Vec<&str> = names.into_iter().collect();
    let mut files = BTreeMap::<String, Vec<&str>>::new();
    if let Err(e) = root.join("model.safetensors.index.json").symlink_metadata() {
        if e.kind() != std::io::ErrorKind::NotFound {
            return Err(e.into());
        }
        files.insert("model.safetensors".into(), names);
        return Ok(files);
    }
    let mut map = parse_index(root)?.weight_map;
    check_names(
        family,
        names.iter().copied(),
        map.keys().map(String::as_str),
    )?;
    for name in names {
        let file = map
            .remove(name)
            .ok_or_else(|| InferenceError::MissingTensor(name.into()))?;
        files.entry(file).or_default().push(name);
    }
    Ok(files)
}

struct Shard {
    file: String,
    path: PathBuf,
    handle: File,
    /// Taken from the handle before the first read.
    before: Metadata,
}

struct Source {
    shards: Vec<Shard>,
    /// For each output, the shard and the first byte of each of its source tensors.
    places: Vec<Vec<(usize, u64)>>,
}

impl Source {
    /// Open every shard and compare all headers with the layout. Nothing is written before that.
    fn open(layout: &Layout<'_>, root: &Path) -> Result<Self, InferenceError> {
        let mut owners = BTreeMap::new();
        let mut places = Vec::with_capacity(layout.outputs.len());
        for (i, output) in layout.outputs.iter().enumerate() {
            let sources = output.sources();
            places.push(vec![(0, 0); sources.len()]);
            for (part, name) in sources.iter().enumerate() {
                if owners.insert(name.as_str(), (i, part)).is_some() {
                    return Err(InvalidInput(format!(
                        "{name} is the source of two {} outputs",
                        layout.family
                    )));
                }
            }
        }
        let mut shards = Vec::new();
        for (file, names) in source_files(layout.family, root, owners.keys().copied())? {
            let (handle, path) = open_manifest_entry_once(root, &file)?;
            let before = handle.metadata()?;
            let header = SafetensorsFile::from_open_file(handle.try_clone()?, &path)?;
            check_names(
                layout.family,
                names.iter().copied(),
                header.tensor_names_iter(),
            )?;
            for name in names {
                let (i, part) = owners[name];
                let output = &layout.outputs[i];
                let (dtype, shape) = (output.stored.label(), output.source_shape());
                if header.tensor_dtype(name) != Some(dtype)
                    || header.tensor_shape(name) != Some(shape)
                {
                    return Err(InvalidSafetensors(format!(
                        "{file}: {name} expected {dtype} {shape:?}, got {:?} {:?}",
                        header.tensor_dtype(name),
                        header.tensor_shape(name)
                    )));
                }
                places[i][part] = (shards.len(), header.tensor_file_range(name)?.start as u64);
            }
            shards.push(Shard {
                file,
                path,
                handle,
                before,
            });
        }
        Ok(Self { shards, places })
    }
}

/// Convert an immutable directory into per-tensor KHQ4 v2 and safetensors files.
/// Repeating the command resumes a partial conversion or verifies a complete one.
///
/// # Errors
///
/// Refuses unclaimed, missing, misplaced or mismatched tensors, non-finite values,
/// incompatible previous output and I/O failures. The final index is published last.
pub fn convert(
    layout: &Layout<'_>,
    input: &Path,
    output: &Path,
) -> Result<ConversionReport, InferenceError> {
    process(layout, input, output, Destination::open, |_, _, _| Ok(())).map(|(report, _)| report)
}

/// Check every byte of a complete conversion against its source. Nothing is written.
///
/// `verified` gets the directory, the name and the metadata of every file that was read whole and
/// found correct. The metadata was taken from the handle it was read on, before the first byte.
///
/// # Errors
///
/// Refuses an incomplete conversion, a difference and everything that [`convert`] refuses. An error
/// of `verified` is returned as it is.
pub fn verify(
    layout: &Layout<'_>,
    input: &Path,
    output: &Path,
    verified: impl FnMut(&Path, &str, &Metadata) -> Result<(), InferenceError>,
) -> Result<Vec<Entry>, InferenceError> {
    process(layout, input, output, Destination::published, verified).map(|(_, entries)| entries)
}

fn process(
    layout: &Layout<'_>,
    input: &Path,
    output: &Path,
    open: impl FnOnce(&Path, &Layout<'_>) -> Result<Destination, InferenceError>,
    mut verified: impl FnMut(&Path, &str, &Metadata) -> Result<(), InferenceError>,
) -> Result<(ConversionReport, Vec<Entry>), InferenceError> {
    if output.try_exists()? && input.canonicalize()? == output.canonicalize()? {
        return Err(InvalidInput(
            "input and output directories must differ".into(),
        ));
    }
    let mut entries = entries(&layout.outputs)?;
    let source = Source::open(layout, input)?;
    let dest = open(output, layout)?;
    let mut report = ConversionReport::default();
    let mut buffer = vec![0; WINDOW];
    // In the order of the source files, so that they are read from front to back.
    let mut order: Vec<_> = (0..entries.len()).collect();
    order.sort_unstable_by_key(|&i| source.places[i][0]);
    for i in order {
        let entry = &mut entries[i];
        let input = Input {
            family: layout.family,
            names: layout.outputs[i].sources(),
            shape: layout.outputs[i].source_shape(),
            places: &source.places[i],
            shards: &source.shards,
        };
        let existing = dest
            .tensor(entry, &input, &mut buffer)
            .map_err(|e| InvalidSafetensors(format!("{}: {e}", entry.name)))?;
        if let Some(meta) = existing {
            verified(output, &entry.file, &meta)?;
            report.reused += 1;
        } else {
            report.written += 1;
        }
    }
    for shard in &source.shards {
        verify_mmap_target_unchanged(&shard.handle, &shard.before, &shard.path)
            .map_err(InvalidSafetensors)?;
        verified(input, &shard.file, &shard.before)?;
    }
    entries.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    dest.finish(&entries)?;
    Ok((report, entries))
}

/// The records of all outputs without digests. No two files may differ only in case.
fn entries(outputs: &[Output]) -> Result<Vec<Entry>, InferenceError> {
    let mut files = BTreeSet::new();
    outputs
        .iter()
        .map(|output| {
            let entry = Entry::new(output)?;
            if !files.insert(entry.file.to_ascii_lowercase()) {
                return Err(InvalidInput(format!(
                    "two outputs are named {}",
                    entry.file
                )));
            }
            Ok(entry)
        })
        .collect()
}
