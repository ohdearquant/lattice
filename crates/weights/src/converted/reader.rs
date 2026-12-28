//! Only the digests of the index are taken from disk. Everything else in it is derived again.

use std::io::Read;
use std::path::{Path, PathBuf};

use lattice_inference_core::InferenceError::{self, InvalidSafetensors};
use memmap2::Mmap;
use serde::Deserialize;

use super::destination::{INDEX, MAX_INDEX};
use super::{Entry, Output, Packing, Stored, WINDOW, check_finite, entries, json};
use crate::bounded_read::read_bytes_bounded;
use crate::f32_weights::open_manifest_entry_once;
use crate::ingress::DecodedTensorValidator;
use crate::mmap_trust::{
    map_and_verify_trusted, open_trusted_mmap_file, verify_mmap_target_unchanged,
};
use crate::q4_weights::{Q4BlockCheck, Q4Digest, open_and_mmap_q4_file};
use crate::u8_blocks::check_blocks;

#[derive(Deserialize)]
struct Digests<'a> {
    source_sha256: &'a str,
    sha256: &'a str,
}

fn valid_digest(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn invalid(entry: &Entry, why: &str) -> InferenceError {
    InvalidSafetensors(format!("{}: {why}", entry.name))
}

/// A directory published by [`super::convert`].
///
/// Keep the directory immutable while this or a mapping from it is in use.
#[derive(Debug)]
pub struct Converted {
    family: &'static str,
    root: PathBuf,
    entries: Vec<Entry>,
}

impl Converted {
    /// Check the final index against the `outputs` of the layout. No tensor file is read.
    ///
    /// # Errors
    ///
    /// Refuses an unreadable or incomplete index and one that another layout has written.
    pub fn open(
        family: &'static str,
        root: &Path,
        outputs: &[Output],
    ) -> Result<Self, InferenceError> {
        let bytes = read_bytes_bounded(&root.join(INDEX), MAX_INDEX as u64)
            .map_err(|e| InvalidSafetensors(format!("{INDEX}: {e:?}")))?;
        let digests: Vec<Digests<'_>> = serde_json::from_slice(&bytes)
            .map_err(|e| InvalidSafetensors(format!("{INDEX}: {e}")))?;
        let mut entries = entries(outputs)?;
        if entries.len() != digests.len() {
            return Err(InvalidSafetensors(format!("{INDEX}: wrong tensor count")));
        }
        entries.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        for (entry, digests) in entries.iter_mut().zip(digests) {
            if !valid_digest(digests.source_sha256) || !valid_digest(digests.sha256) {
                return Err(InvalidSafetensors(format!(
                    "{INDEX}: invalid digest for {}",
                    entry.name
                )));
            }
            entry.source_sha256 = digests.source_sha256.into();
            entry.sha256 = digests.sha256.into();
        }
        if json(&entries)? != bytes {
            return Err(InvalidSafetensors(format!(
                "{INDEX} disagrees with the conversion layout"
            )));
        }
        Ok(Self {
            family,
            root: root.to_owned(),
            entries,
        })
    }

    /// The records of all files, in the order of their names.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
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

    /// Map the file of a tensor that is not packed, and return where its values start. Its digest,
    /// its layout and every value are checked in the mapping.
    ///
    /// # Errors
    ///
    /// Refuses another name, shape or element type and a file that fails a check.
    pub fn plain(
        &self,
        name: &str,
        shape: &[usize],
        stored: Stored,
    ) -> Result<(Mmap, usize), InferenceError> {
        let label = stored.label();
        let entry = self.entry(name, shape, label)?;
        let (map, start) = self.map_safetensors(entry)?;
        let check =
            DecodedTensorValidator::safetensors(self.family, name, shape, label, entry.numel)?;
        check_finite(&check, stored, 0, &map[start..])?;
        Ok((map, start))
    }

    /// Map a safetensors file whose header and digest are right, and return where its payload starts.
    fn map_safetensors(&self, entry: &Entry) -> Result<(Mmap, usize), InferenceError> {
        let file =
            open_trusted_mmap_file(&self.root.join(&entry.file)).map_err(InvalidSafetensors)?;
        let header = safetensors_header(entry, file.len()?)?;
        let map = map_and_verify_trusted(&file).map_err(InvalidSafetensors)?;
        if map.len() != header.len() + entry.payload_bytes() || !map.starts_with(&header) {
            return Err(wrong_layout(entry));
        }
        check_digest(entry, &map)?;
        Ok((map, header.len()))
    }

    /// Map the file of a packed tensor, and return where its first block starts. Its digest, its
    /// header and every block are checked in the mapping.
    ///
    /// # Errors
    ///
    /// Refuses another name, shape or packing and a file that fails a check.
    pub fn packed(
        &self,
        name: &str,
        shape: &[usize],
        packing: Packing,
    ) -> Result<(Mmap, u64), InferenceError> {
        let entry = self.entry(name, shape, packing.label())?;
        if packing == Packing::U8 {
            let (map, start) = self.map_safetensors(entry)?;
            check_blocks(name, &map[start..])?;
            return Ok((map, start as u64));
        }
        let (header, map, checked) = open_and_mmap_q4_file(
            &self.root.join(&entry.file),
            Some(shape),
            Q4BlockCheck::Now { tensor_name: name },
        )
        .map_err(InvalidSafetensors)?;
        checked.ok_or_else(|| invalid(entry, "unchecked Q4 blocks"))?;
        check_digest(entry, &map)?;
        Ok((map, header.payload_offset))
    }

    /// Read the whole file of a tensor that is not packed, one window at a time, and compare its
    /// header and its digest with the index. Nothing is mapped.
    ///
    /// # Errors
    ///
    /// Refuses a packed tensor and a missing, unreadable or altered file.
    pub fn check_plain_file(
        &self,
        entry: &Entry,
        window: &mut Vec<u8>,
    ) -> Result<(), InferenceError> {
        if entry.quantized {
            return Err(invalid(entry, "is packed"));
        }
        window.resize(WINDOW, 0);
        let (mut file, path) = open_manifest_entry_once(&self.root, &entry.file)?;
        let before = file.metadata()?;
        let header = safetensors_header(entry, before.len())?;
        let mut hash = Q4Digest::default();
        let mut remaining = before.len();
        while remaining > 0 {
            let chunk = &mut window[..remaining.min(WINDOW as u64) as usize];
            file.read_exact(chunk)?;
            if remaining == before.len() && !chunk.starts_with(&header) {
                return Err(wrong_layout(entry));
            }
            hash.update(chunk);
            remaining -= chunk.len() as u64;
        }
        verify_mmap_target_unchanged(&file, &before, &path).map_err(InvalidSafetensors)?;
        compare_digest(entry, hash)
    }
}

/// The header of a file of `len` bytes, which starts with it and holds nothing but the values after.
fn safetensors_header(entry: &Entry, len: u64) -> Result<Vec<u8>, InferenceError> {
    let header = entry.header()?;
    if (header.len() as u64).checked_add(entry.payload_bytes() as u64) != Some(len) {
        return Err(invalid(entry, "wrong file size"));
    }
    Ok(header)
}

fn wrong_layout(entry: &Entry) -> InferenceError {
    invalid(entry, &format!("wrong {} layout", entry.dtype))
}

fn check_digest(entry: &Entry, file: &[u8]) -> Result<(), InferenceError> {
    let mut hash = Q4Digest::default();
    hash.update(file);
    compare_digest(entry, hash)
}

fn compare_digest(entry: &Entry, hash: Q4Digest) -> Result<(), InferenceError> {
    if hash.finish() != entry.sha256 {
        return Err(invalid(entry, "file digest mismatch"));
    }
    Ok(())
}
