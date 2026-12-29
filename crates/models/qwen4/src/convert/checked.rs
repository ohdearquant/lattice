//! Read one requested decoder matrix from an immutable, verified pair.
//! Table shards are available only through the row reader.

use std::collections::HashMap;
use std::fs::{self, Metadata};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::time::SystemTime;

use lattice_inference_core::InferenceError;
use lattice_weights::converted;
use lattice_weights::q4_weights::{dequantize_q4_to_f32, load_q4_from_open_file};
use lattice_weights::{
    __internal::safetensors_from_open_file, TensorSource, open_manifest_entry_once,
};

use super::{FAMILY, layout, read_config};
use crate::cpu::{NgramFiles, Opened};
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
    /// Of every file, taken from the handle on which it was verified.
    stamps: HashMap<String, Stamp>,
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
    fn of(meta: &Metadata) -> Result<Self, InferenceError> {
        Ok(Self {
            length: meta.len(),
            modified: meta.modified()?,
            #[cfg(unix)]
            node: [meta.dev(), meta.ino()],
            #[cfg(unix)]
            changed: [meta.ctime(), meta.ctime_nsec()],
        })
    }
}

impl<'a> Pair<'a> {
    pub(crate) fn open(input: &'a Path, output: &'a Path) -> Result<Self, InferenceError> {
        let text = read_config(input)?;
        let config = Qwen4Config::from_json(&text)?;
        let mut stamps = [HashMap::new(), HashMap::new()];
        // The converter derives and verifies the final index from the actual tensors,
        // including the per-tensor source and destination hashes. It refuses equal directories.
        let entries = converted::verify(&layout(&text)?, input, output, |root, file, meta| {
            stamps[usize::from(root != input)].insert(file.to_owned(), Stamp::of(meta)?);
            Ok(())
        })?;
        let [mut bf16, mut q4] = [input, output].map(|root| Checkpoint {
            root,
            files: HashMap::new(),
            matrices: HashMap::new(),
            stamps: HashMap::new(),
        });
        [bf16.stamps, q4.stamps] = stamps;
        let specs = expected_tensors(&config);
        let names = specs.iter().map(|spec| spec.name.as_str());
        for (file, names) in converted::source_files(FAMILY, input, names)? {
            let owned = |name: &str| (name.to_owned(), file.clone());
            bf16.files.extend(names.into_iter().map(owned));
        }
        for spec in specs {
            if spec.part == ModelPart::Decoder && spec.element == StoredElement::Float {
                bf16.matrices.insert(spec.name, (spec.shape, false));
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
    /// The files are read again after they were verified. Refuses one that was written to or
    /// replaced since then.
    fn check(&self, file: &str, meta: &Metadata) -> Result<(), InferenceError> {
        if self.stamps.get(file) == Some(&Stamp::of(meta)?) {
            return Ok(());
        }
        Err(InferenceError::InvalidInput(format!(
            "{} changed after it was verified",
            self.root.join(file).display()
        )))
    }

    /// The check is made on the handle, so a file that is only replaced for a while is refused too.
    fn open(&self, file: &str) -> Opened {
        let opened = open_manifest_entry_once(self.root, file)?;
        self.check(file, &opened.0.metadata()?)?;
        Ok(opened)
    }

    pub(crate) fn rows(&self) -> NgramFiles<'_> {
        NgramFiles {
            open: Box::new(|file| self.open(file)),
            weight_map: &self.files,
        }
    }

    /// Refuses if a file was written to while it was read.
    pub(crate) fn check_unchanged(&self) -> Result<(), InferenceError> {
        self.stamps
            .keys()
            .try_for_each(|file| self.check(file, &fs::metadata(self.root.join(file))?))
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
        let (file, path) = self.open(self.files.get(name).ok_or_else(missing)?)?;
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
