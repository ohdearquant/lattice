//! Read one requested decoder matrix from an immutable, verified pair.
//! Table shards are available only through the row reader.

use std::collections::HashMap;
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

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
    stamps: HashMap<PathBuf, Stamp>,
}

/// What changes when a file is written to or replaced.
#[derive(PartialEq)]
struct Stamp {
    length: u64,
    modified: SystemTime,
    #[cfg(unix)]
    node: [u64; 2],
    #[cfg(unix)]
    changed: [i64; 2],
}

impl Stamp {
    fn of(path: &Path) -> Result<Self, InferenceError> {
        let meta = fs::metadata(path)?;
        Ok(Self {
            length: meta.len(),
            modified: meta.modified()?,
            #[cfg(unix)]
            node: [meta.dev(), meta.ino()],
            #[cfg(unix)]
            changed: [meta.ctime(), meta.ctime_nsec()],
        })
    }

    fn of_files(
        paths: impl IntoIterator<Item = PathBuf>,
    ) -> Result<HashMap<PathBuf, Self>, InferenceError> {
        let stamp = |path: PathBuf| Ok((path.clone(), Self::of(&path)?));
        paths.into_iter().map(stamp).collect()
    }
}

impl<'a> Pair<'a> {
    pub(crate) fn open(input: &'a Path, output: &'a Path) -> Result<Self, InferenceError> {
        let read_index = || {
            let config = Qwen4Config::from_dir(input)?;
            let shards = shards(input, expected_tensors(&config))?;
            Ok::<_, InferenceError>((config, shards))
        };
        // Taken before anything is verified, so that a later change always shows. The index of the
        // source may name files in subdirectories. The converter writes all of its files into one.
        let sources = read_index()?.1.into_keys().map(|file| input.join(file));
        let bf16_stamps = Stamp::of_files(sources)?;
        let converted = fs::read_dir(output)?.collect::<Result<Vec<_>, _>>()?;
        let q4_stamps = Stamp::of_files(converted.into_iter().map(|entry| entry.path()))?;
        // The converter derives and verifies the final index from the actual tensors,
        // including the per-tensor source and destination hashes.
        let (_, entries) = process(input, output, Destination::published)?;
        let (config, shards) = read_index()?;
        let empty = |root, stamps| Checkpoint {
            root,
            files: HashMap::new(),
            matrices: HashMap::new(),
            stamps,
        };
        let mut bf16 = empty(input, bf16_stamps);
        let mut q4 = empty(output, q4_stamps);
        for (file, specs) in shards {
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

    /// Tensors are read again after the files were verified. Refuses if one of the files
    /// was written to or replaced since then.
    pub(crate) fn check_unchanged(&self) -> Result<(), InferenceError> {
        for file in self.files.values() {
            let path = self.root.join(file);
            if self.stamps.get(&path) != Some(&Stamp::of(&path)?) {
                return Err(InferenceError::InvalidInput(format!(
                    "{} changed after it was verified",
                    path.display()
                )));
            }
        }
        Ok(())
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
