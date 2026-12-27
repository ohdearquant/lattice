//! Bind the verified bytes themselves so no file has to be reopened after validation.

use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use lattice_inference_core::InferenceError::{self, InvalidSafetensors};
use lattice_metal_runtime::dense::DenseFormat;
use lattice_metal_runtime::{upload_bytes, wrap_mapped};
use lattice_weights::bounded_read::read_bytes_bounded;
use lattice_weights::half_bits::bf16_bits_to_f32;
use lattice_weights::ingress::DecodedTensorValidator;
use lattice_weights::mmap_trust::{
    map_and_verify_trusted, open_trusted_mmap_file, verify_mmap_target_unchanged,
};
use lattice_weights::q4_weights::{Q4BlockCheck, Q4Digest, open_and_mmap_q4_file};
use lattice_weights::{open_manifest_entry_once, validate_bf16_chunk};
use metal::{Buffer, Device};
use serde::Deserialize;

use super::destination::{INDEX, MAX_INDEX};
use super::{Entry, WINDOW, json};
use crate::cpu::{NgramFiles, NgramRows};
use crate::metal::MetalWeights;
use crate::{
    ModelPart, Qwen4Config, Qwen4TextConfig, StoredElement, expected_tensors, stored_bytes,
};

#[derive(Deserialize)]
struct Digests<'a> {
    source_sha256: &'a str,
    sha256: &'a str,
}

fn valid_digest(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn decoder_entries(
    root: &Path,
    config: &Qwen4Config,
) -> Result<(Vec<Entry>, Vec<Entry>), InferenceError> {
    let bytes = read_bytes_bounded(&root.join(INDEX), MAX_INDEX as u64)
        .map_err(|e| InvalidSafetensors(format!("{INDEX}: {e:?}")))?;
    let hashes: Vec<Digests<'_>> =
        serde_json::from_slice(&bytes).map_err(|e| InvalidSafetensors(format!("{INDEX}: {e}")))?;
    let mut specs = expected_tensors(config);
    if specs.len() != hashes.len() {
        return Err(InvalidSafetensors(format!("{INDEX}: wrong tensor count")));
    }
    // Only the two digests come from disk. Rebuild paths, formats, shapes and order just as
    // the converter does, including the entries outside the decoder.
    specs.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    let mut entries = Vec::with_capacity(specs.len());
    let mut keep = Vec::with_capacity(specs.len());
    for (spec, hashes) in specs.into_iter().zip(hashes) {
        if !valid_digest(hashes.source_sha256) || !valid_digest(hashes.sha256) {
            return Err(InvalidSafetensors(format!(
                "{INDEX}: invalid digest for {}",
                spec.name
            )));
        }
        keep.push((spec.element == StoredElement::Float).then_some(spec.part));
        let size = stored_bytes(std::slice::from_ref(&spec))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| InvalidSafetensors(format!("{} is too large", spec.name)))?;
        let mut entry = Entry::new(spec, size);
        entry.source_sha256 = hashes.source_sha256.into();
        entry.sha256 = hashes.sha256.into();
        entries.push(entry);
    }
    if json(&entries)? != bytes {
        return Err(InvalidSafetensors(format!(
            "{INDEX} disagrees with the conversion layout"
        )));
    }
    let mut decoder = Vec::new();
    let mut table = Vec::new();
    for (entry, part) in entries.into_iter().zip(keep) {
        match part {
            Some(ModelPart::Decoder) => decoder.push(entry),
            Some(ModelPart::NgramTable) => table.push(entry),
            _ => {}
        }
    }
    Ok((decoder, table))
}

fn bf16_header(entry: &Entry, len: u64) -> Result<Vec<u8>, InferenceError> {
    let bytes = entry.numel * 2;
    let header = entry.header(bytes)?;
    if (header.len() as u64).checked_add(bytes as u64) != Some(len) {
        return Err(InvalidSafetensors(format!(
            "{}: wrong file size",
            entry.name
        )));
    }
    Ok(header)
}

fn verify(entry: &Entry, mapped: &[u8]) -> Result<(), InferenceError> {
    let mut hash = Q4Digest::default();
    hash.update(mapped);
    verify_digest(entry, hash)
}

fn verify_digest(entry: &Entry, hash: Q4Digest) -> Result<(), InferenceError> {
    if hash.finish() != entry.sha256 {
        return Err(InvalidSafetensors(format!(
            "{}: file digest mismatch",
            entry.name
        )));
    }
    Ok(())
}

fn widened(data: &[u8]) -> impl Iterator<Item = [u8; 4]> {
    data.chunks_exact(2)
        .map(|pair| bf16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]])).to_ne_bytes())
}

/// Read-only decoder weights from a directory published by [`super::convert_q4`].
///
/// Keep the directory immutable until the last Metal buffer is released. Each buffer owns
/// its backing storage independently of this source. Keep table files immutable for the
/// lifetime of the returned [`NgramRows`] as well.
pub struct ConvertedWeights<'a> {
    device: &'a Device,
    root: &'a Path,
    entries: Vec<Entry>,
    config: Qwen4TextConfig,
    table: Vec<Entry>,
}

impl<'a> ConvertedWeights<'a> {
    /// Check the final index against the configuration. Check each decoder tensor's file
    /// digest on request. Table digests require [`Self::verify_ngram_digests`]. The original
    /// checkpoint is not required.
    ///
    /// # Errors
    ///
    /// Refuses an unreadable, incomplete or inconsistent conversion index or configuration.
    pub fn open(device: &'a Device, root: &'a Path) -> Result<(Qwen4Config, Self), InferenceError> {
        let config = Qwen4Config::from_dir(root)?;
        let (entries, table) = decoder_entries(root, &config)?;
        let weights = Self {
            device,
            root,
            entries,
            config: config.text.clone(),
            table,
        };
        Ok((config, weights))
    }

    /// Open the table from this index or return `None` if there is no table.
    ///
    /// Only the layout is checked on open. Each lookup reads and checks the selected BF16
    /// rows on the same handles. Call [`Self::verify_ngram_digests`] for a full content check.
    ///
    /// # Errors
    ///
    /// Refuses missing, unreadable or malformed table shards.
    pub fn ngram_rows(&self) -> Result<Option<NgramRows>, InferenceError> {
        let files = self
            .table
            .iter()
            .map(|e| (e.name.clone(), e.file.clone()))
            .collect();
        NgramRows::from_files(
            &self.config,
            NgramFiles {
                open: Box::new(|file| open_manifest_entry_once(self.root, file)),
                weight_map: &files,
            },
        )
    }

    /// Read every byte of the table once and compare its file digests with this index.
    /// On the 35B model this reads about 41 GB with one 1 MiB work buffer.
    ///
    /// # Errors
    ///
    /// Refuses a missing, unreadable or altered shard.
    pub fn verify_ngram_digests(&self) -> Result<(), InferenceError> {
        if self.table.is_empty() {
            return Ok(());
        }
        let mut buffer = vec![0; WINDOW];
        for entry in &self.table {
            let (mut file, path) = open_manifest_entry_once(self.root, &entry.file)?;
            let before = file.metadata()?;
            let header = bf16_header(entry, before.len())?;
            let mut hash = Q4Digest::default();
            let mut remaining = before.len();
            while remaining > 0 {
                let chunk = &mut buffer[..remaining.min(WINDOW as u64) as usize];
                file.read_exact(chunk)?;
                if remaining == before.len() && !chunk.starts_with(&header) {
                    return Err(InvalidSafetensors(format!(
                        "{}: wrong BF16 layout",
                        entry.name
                    )));
                }
                hash.update(chunk);
                remaining -= chunk.len() as u64;
            }
            verify_mmap_target_unchanged(&file, &before, &path).map_err(InvalidSafetensors)?;
            verify_digest(entry, hash)?;
        }
        Ok(())
    }

    fn entry(&self, name: &str, shape: &[usize], dtype: &str) -> Result<&Entry, InferenceError> {
        let index = self
            .entries
            .binary_search_by(|e| e.name.as_str().cmp(name))
            .map_err(|_| InferenceError::MissingTensor(name.into()))?;
        let entry = &self.entries[index];
        if entry.shape != shape || entry.dtype != dtype {
            return Err(InvalidSafetensors(format!(
                "{name}: expected {dtype} {shape:?}, found {} {:?}",
                entry.dtype, entry.shape
            )));
        }
        Ok(entry)
    }

    fn plain(
        &self,
        name: &str,
        shape: &[usize],
        format: DenseFormat,
    ) -> Result<Buffer, InferenceError> {
        let entry = self.entry(name, shape, "BF16")?;
        let file =
            open_trusted_mmap_file(&self.root.join(&entry.file)).map_err(InvalidSafetensors)?;
        let header = bf16_header(entry, file.len()?)?;
        let map = map_and_verify_trusted(&file).map_err(InvalidSafetensors)?;
        let data = map
            .strip_prefix(header.as_slice())
            .filter(|v| v.len() == entry.numel * 2)
            .ok_or_else(|| InvalidSafetensors(format!("{name}: wrong BF16 layout")))?;
        verify(entry, &map)?;
        let check = DecodedTensorValidator::safetensors("Qwen4", name, shape, "BF16", entry.numel)?;
        validate_bf16_chunk(&check, 0, data)?;
        match format {
            DenseFormat::Bf16 => wrap_mapped(self.device, Arc::new(map), header.len(), name),
            DenseFormat::F32 => {
                let size = entry
                    .numel
                    .checked_mul(4)
                    .ok_or_else(|| InvalidSafetensors(format!("{name}: f32 size overflow")))?;
                upload_bytes(self.device, size, name, widened(data).map(Ok))
            }
        }
        .map_err(InferenceError::Inference)
    }
}

impl MetalWeights for ConvertedWeights<'_> {
    fn q4(&mut self, name: &str, shape: &[usize]) -> Result<(Buffer, u64), InferenceError> {
        let entry = self.entry(name, shape, "Q4")?;
        let (header, map, checked) = open_and_mmap_q4_file(
            &self.root.join(&entry.file),
            Some(shape),
            Q4BlockCheck::Now { tensor_name: name },
        )
        .map_err(InvalidSafetensors)?;
        checked.ok_or_else(|| InvalidSafetensors(format!("{name}: unchecked Q4 blocks")))?;
        verify(entry, &map)?;
        let buffer =
            wrap_mapped(self.device, Arc::new(map), 0, name).map_err(InferenceError::Inference)?;
        Ok((buffer, header.payload_offset))
    }

    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<Buffer, InferenceError> {
        self.plain(name, shape, DenseFormat::Bf16)
    }

    fn f32(&mut self, name: &str, shape: &[usize]) -> Result<Buffer, InferenceError> {
        self.plain(name, shape, DenseFormat::F32)
    }
}

#[cfg(test)]
mod tests;
