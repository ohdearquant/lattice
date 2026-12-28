//! Bind the verified bytes themselves so no file has to be reopened after validation.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::dense::DenseFormat;
use lattice_metal_runtime::{upload_bytes, wrap_mapped};
use lattice_weights::converted::{Converted, Entry, Packing, Stored};
use lattice_weights::half_bits::bf16_bits_to_f32;
use lattice_weights::open_manifest_entry_once;
use metal::{Buffer, Device};

use super::{FAMILY, output};
use crate::cpu::{NgramFiles, NgramRows};
use crate::metal::MetalWeights;
use crate::{ModelPart, Qwen4Config, Qwen4TextConfig, StoredElement, expected_tensors};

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
    files: Converted,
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
        let specs = expected_tensors(&config);
        let rows: BTreeSet<String> = specs
            .iter()
            .filter(|spec| {
                spec.part == ModelPart::NgramTable && spec.element == StoredElement::Float
            })
            .map(|spec| spec.name.clone())
            .collect();
        let outputs: Vec<_> = specs.into_iter().map(output).collect();
        let files = Converted::open(FAMILY, root, &outputs)?;
        let table = files.entries().iter();
        let table = table.filter(|entry| rows.contains(&entry.name)).cloned();
        let weights = Self {
            device,
            root,
            table: table.collect(),
            files,
            config: config.text.clone(),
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
        let mut window = Vec::new();
        self.table
            .iter()
            .try_for_each(|entry| self.files.check_plain_file(entry, &mut window))
    }

    fn plain(
        &self,
        name: &str,
        shape: &[usize],
        format: DenseFormat,
    ) -> Result<Buffer, InferenceError> {
        let (map, start) = self.files.plain(name, shape, Stored::Bf16)?;
        match format {
            DenseFormat::Bf16 => wrap_mapped(self.device, Arc::new(map), start, name),
            DenseFormat::F32 => {
                let data = &map[start..];
                upload_bytes(self.device, 2 * data.len(), name, widened(data).map(Ok))
            }
        }
        .map_err(InferenceError::Inference)
    }
}

impl MetalWeights for ConvertedWeights<'_> {
    fn q4(&mut self, name: &str, shape: &[usize]) -> Result<(Buffer, u64), InferenceError> {
        let (map, start) = self.files.packed(name, shape, Packing::Q4)?;
        let buffer =
            wrap_mapped(self.device, Arc::new(map), 0, name).map_err(InferenceError::Inference)?;
        Ok((buffer, start))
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
