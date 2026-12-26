//! Read only the selected BF16 rows on the handles whose headers supplied the offsets.

use std::collections::BTreeMap;
use std::fs::File;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;

use lattice_inference_core::InferenceError::{self, InvalidSafetensors};
use lattice_weights::half_bits::bf16_bits_to_f32;
use lattice_weights::ingress::DecodedTensorValidator;
use lattice_weights::{
    __internal::safetensors_from_open_file, open_manifest_entry_once, validate_bf16_chunk,
};

use super::NgramFiles;

#[derive(Debug)]
struct Part {
    shard: usize,
    name: String,
    file: usize,
    start: usize,
}

#[derive(Debug)]
pub(super) struct FileRows {
    files: Vec<File>,
    parts: Vec<Part>,
    shape: [usize; 2],
    buffer: Vec<u8>,
}

impl FileRows {
    pub(super) fn open(
        inputs: NgramFiles<'_>,
        names: impl Iterator<Item = String>,
        shape: [usize; 2],
    ) -> Result<Self, InferenceError> {
        let bytes = shape[0]
            .checked_mul(shape[1])
            .and_then(|n| n.checked_mul(2))
            .filter(|&n| n > 0)
            .ok_or_else(|| InvalidSafetensors("invalid n-gram shard size".into()))?;
        let mut groups = BTreeMap::<&str, Vec<(usize, String)>>::new();
        for (shard, name) in names.enumerate() {
            let filename = inputs
                .weight_map
                .get(&name)
                .ok_or_else(|| InferenceError::MissingTensor(name.clone()))?;
            groups
                .entry(filename.as_str())
                .or_default()
                .push((shard, name));
        }
        let mut files = Vec::with_capacity(groups.len());
        let mut parts = Vec::new();
        for (filename, group) in groups {
            let (file, path) = open_manifest_entry_once(inputs.root, filename)?;
            let header = safetensors_from_open_file(file.try_clone()?, &path)?;
            for (shard, name) in group {
                let range = header.tensor_file_range(&name)?;
                if header.tensor_dtype(&name) != Some("BF16")
                    || header.tensor_shape(&name) != Some(shape.as_slice())
                    || range.len() != bytes
                {
                    return Err(InvalidSafetensors(format!(
                        "{filename}: expected {name} to be BF16 {shape:?}"
                    )));
                }
                parts.push(Part {
                    shard,
                    name,
                    file: files.len(),
                    start: range.start,
                });
            }
            files.push(file);
        }
        // The published table is split by row number. Shard filenames need not be in that order.
        parts.sort_unstable_by_key(|part| part.shard);
        Ok(Self {
            files,
            parts,
            shape,
            buffer: vec![0; shape[1] * 2],
        })
    }

    pub(super) fn read(
        &mut self,
        shard: usize,
        row: usize,
        out: &mut [f32],
    ) -> Result<(), InferenceError> {
        let [rows, width] = self.shape;
        if shard >= self.parts.len() || row >= rows || out.len() != width {
            return Err(InvalidSafetensors(format!(
                "n-gram row {row} outside shard {shard} of shape {:?}",
                self.shape
            )));
        }
        let part = &self.parts[shard];
        // The full span was checked against the shard shape at open.
        let first = row * width;
        let file = &mut self.files[part.file];
        let offset = (part.start + first * 2) as u64;
        #[cfg(unix)]
        file.read_exact_at(&mut self.buffer, offset)?;
        #[cfg(not(unix))]
        {
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut self.buffer)?;
        }
        let check = DecodedTensorValidator::safetensors(
            "Qwen4",
            &part.name,
            &self.shape,
            "BF16",
            rows * width,
        )?;
        validate_bf16_chunk(&check, first, &self.buffer)?;
        for (value, pair) in out.iter_mut().zip(self.buffer.chunks_exact(2)) {
            *value = bf16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
        }
        Ok(())
    }
}
