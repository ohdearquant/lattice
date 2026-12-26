//! Read one requested decoder matrix from an immutable, verified pair.
//! Table shards are available only through the row reader.

use std::collections::HashMap;
use std::path::Path;

use lattice_inference_core::InferenceError;
use lattice_weights::q4_weights::{dequantize_q4_to_f32, load_q4_from_open_file};
use lattice_weights::{
    __internal::safetensors_from_open_file, TensorSource, open_manifest_entry_once,
};

use super::{Destination, process, shards};
use crate::cpu::NgramFiles;
use crate::{ModelPart, Qwen4Config, Qwen4TextConfig, StoredElement, expected_tensors};

pub(crate) struct Pair<'a> {
    pub(crate) config: Qwen4TextConfig,
    pub(crate) bf16: Checkpoint<'a>,
    pub(crate) q4: Checkpoint<'a>,
}

pub(crate) struct Checkpoint<'a> {
    root: &'a Path,
    files: HashMap<String, String>,
    matrices: HashMap<String, (Vec<usize>, bool)>,
}

impl<'a> Pair<'a> {
    pub(crate) fn open(input: &'a Path, output: &'a Path) -> Result<Self, InferenceError> {
        // The converter derives and verifies the final index from the actual tensors,
        // including the per-tensor source and destination hashes.
        let (_, entries) = process(input, output, Destination::published)?;
        let config = Qwen4Config::from_dir(input)?;
        let empty = |root| Checkpoint {
            root,
            files: HashMap::new(),
            matrices: HashMap::new(),
        };
        let mut bf16 = empty(input);
        let mut q4 = empty(output);
        for (file, specs) in shards(input, expected_tensors(&config))? {
            for spec in specs {
                if spec.part == ModelPart::Decoder && spec.element == StoredElement::Float {
                    bf16.matrices.insert(spec.name.clone(), (spec.shape, false));
                }
                bf16.files.insert(spec.name, file.clone());
            }
        }
        for entry in entries {
            if bf16.matrices.contains_key(&entry.name) {
                q4.matrices
                    .insert(entry.name.clone(), (entry.shape, entry.quantized));
            }
            q4.files.insert(entry.name, entry.file);
        }
        Ok(Self {
            config: config.text,
            bf16,
            q4,
        })
    }
}

impl Checkpoint<'_> {
    pub(crate) fn rows(&self) -> NgramFiles<'_> {
        NgramFiles {
            root: self.root,
            weight_map: &self.files,
        }
    }
}

impl TensorSource for &Checkpoint<'_> {
    fn has_tensor(&mut self, name: &str) -> Result<bool, InferenceError> {
        Ok(self.matrices.contains_key(name))
    }

    fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>, InferenceError> {
        Ok(self.matrices.get(name).map(|(shape, _)| shape.clone()))
    }

    fn get_f32_tensor_owned(
        &mut self,
        name: &str,
    ) -> Result<(Vec<f32>, Vec<usize>), InferenceError> {
        let missing = || InferenceError::MissingTensor(name.to_owned());
        let (shape, packed) = self.matrices.get(name).ok_or_else(missing)?;
        let filename = self.files.get(name).ok_or_else(missing)?;
        let (file, path) = open_manifest_entry_once(self.root, filename)?;
        if *packed {
            let tensor = load_q4_from_open_file(file, &path, Some(shape))
                .map_err(|e| InferenceError::InvalidInput(format!("{name}: {e}")))?;
            Ok((dequantize_q4_to_f32(&tensor), tensor.shape))
        } else {
            let mut source = safetensors_from_open_file(file, &path)?;
            if source.tensor_dtype(name) != Some("BF16") {
                return Err(InferenceError::InvalidSafetensors(format!(
                    "expected BF16 for {name}"
                )));
            }
            source.get_f32_tensor_owned(name)
        }
    }
}
