//! Bind the files of a converted checkpoint in place.

use std::path::Path;
use std::sync::Arc;

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::q4::q4_matrix_bytes;
use lattice_metal_runtime::wrap_mapped;
use lattice_weights::converted::{Converted, Output, Packing, Stored};
use lattice_weights::half_bits::bf16_bits_to_f32;
use metal::Device;

use super::{FAMILY, outputs};
use crate::NemotronHConfig;
use crate::metal::{Matrix, MetalWeights, SlotMatrices};

/// Read-only weights from a directory published by [`super::quantize`].
///
/// The digest and every value of a file are checked when the decoder asks for it. Keep the
/// directory immutable until the last Metal buffer is released. Each buffer owns its mapping, so
/// this source can be dropped after loading.
pub struct ConvertedWeights<'a> {
    device: &'a Device,
    files: Converted,
    /// The files that hold the routed experts.
    banks: Vec<Output>,
}

impl<'a> ConvertedWeights<'a> {
    /// Check the final index against the configuration. No tensor is read, and the original
    /// checkpoint is not required.
    ///
    /// # Errors
    ///
    /// Refuses an unreadable, incomplete or inconsistent conversion index or configuration.
    pub fn open(
        device: &'a Device,
        root: &Path,
    ) -> Result<(NemotronHConfig, Self), InferenceError> {
        let config = NemotronHConfig::from_dir(root)?;
        let mut banks = outputs(&config);
        let files = Converted::open(FAMILY, root, &banks)?;
        banks.retain(|output| !output.parts.is_empty());
        Ok((
            config,
            Self {
                device,
                files,
                banks,
            },
        ))
    }

    /// Whether the index has `name` in this type.
    fn holds(&self, name: &str, dtype: &str) -> bool {
        let mut entries = self.files.entries().iter();
        entries.any(|entry| entry.name == name && entry.dtype == dtype)
    }
}

impl MetalWeights for ConvertedWeights<'_> {
    fn matrix(&mut self, name: &str, shape: [usize; 2]) -> Result<Matrix, InferenceError> {
        let matrix = if self.holds(name, "U8") {
            let (map, start) = self.files.packed(name, &shape, Packing::U8)?;
            wrap_mapped(self.device, Arc::new(map), start as usize, name).map(Matrix::U8)
        } else {
            let (map, start) = self.files.plain(name, &shape, Stored::Bf16)?;
            wrap_mapped(self.device, Arc::new(map), start, name).map(Matrix::Bf16)
        };
        matrix.map_err(InferenceError::Inference)
    }

    fn slots(
        &mut self,
        names: &[String],
        [rows, columns]: [usize; 2],
    ) -> Result<SlotMatrices, InferenceError> {
        let bank = self.banks.iter().find(|bank| bank.parts == names);
        let name = &bank
            .ok_or_else(|| {
                InferenceError::InvalidInput(format!(
                    "{FAMILY}: no file holds these {} matrices in this order",
                    names.len()
                ))
            })?
            .name;
        let shape = [names.len(), rows, columns];
        let (map, offset) = self.files.packed(name, &shape, Packing::Q4)?;
        Ok(SlotMatrices {
            buffer: wrap_mapped(self.device, Arc::new(map), 0, name)
                .map_err(InferenceError::Inference)?,
            offset,
            stride: q4_matrix_bytes(rows, columns)?,
        })
    }

    fn values(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, InferenceError> {
        if self.holds(name, "F32") {
            let (map, start) = self.files.plain(name, shape, Stored::F32)?;
            let values = map[start..].chunks_exact(4);
            return Ok(values
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect());
        }
        let (map, start) = self.files.plain(name, shape, Stored::Bf16)?;
        let values = map[start..].chunks_exact(2);
        Ok(values
            .map(|b| bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect())
    }
}
