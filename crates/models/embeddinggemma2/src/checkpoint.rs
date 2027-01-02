//! The open checkpoint file and the BF16 tensors of its text tower.

use crate::config::EmbeddingGemma2Config;
use lattice_inference_core::InferenceError;
use lattice_weights::__internal::{safetensors_bf16_payload, safetensors_from_open_file};
use lattice_weights::f32_weights::{SafetensorsFile, TensorSource};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Key prefixes under which the text tower's tensors may sit, tried in order.
const TENSOR_PREFIXES: [&str; 4] = ["language_model.", "model.language_model.", "model.", ""];

/// An open checkpoint, with the size and the modification time it had before it was first parsed.
pub(crate) struct Checkpoint {
    file: File,
    path: PathBuf,
    size: u64,
    modified: SystemTime,
}

impl Checkpoint {
    pub(crate) fn open(path: &Path) -> Result<Self, InferenceError> {
        let file = lattice_weights::mmap_trust::open_regular_file_no_hang(path)
            .map_err(InferenceError::InvalidSafetensors)?;
        let metadata = file.metadata()?;
        Ok(Self {
            size: metadata.len(),
            modified: metadata.modified()?,
            path: path.to_path_buf(),
            file,
        })
    }

    /// Another handle of the open file.
    pub(crate) fn file(&self) -> Result<File, InferenceError> {
        Ok(self.file.try_clone()?)
    }

    pub(crate) fn parse(&self) -> Result<SafetensorsFile, InferenceError> {
        self.unchanged()?;
        safetensors_from_open_file(self.file()?, &self.path)
    }

    #[cfg(unix)]
    pub(crate) fn read_at(&self, at: u64, bytes: &mut [u8]) -> Result<(), InferenceError> {
        use std::os::unix::fs::FileExt;
        Ok(self.file.read_exact_at(bytes, at)?)
    }

    /// Refuses a file that was written to after it was opened here. A file that was replaced or
    /// removed is no such file: the open one is still the old one.
    pub(crate) fn unchanged(&self) -> Result<(), InferenceError> {
        let metadata = self.file.metadata()?;
        if metadata.len() == self.size && metadata.modified()? == self.modified {
            return Ok(());
        }
        Err(InferenceError::InvalidSafetensors(format!(
            "{}: the file was changed after the model was loaded from it; load the model again",
            self.path.display()
        )))
    }
}

/// Refuses a tensor whose declared dtype is not BF16 or whose declared shape is not `expected`.
pub(crate) fn check_declared<T: TensorSource + ?Sized>(
    source: &mut T,
    name: &str,
    expected: &[usize],
) -> Result<(), InferenceError> {
    if let Some(dtype) = source.tensor_dtype(name)?
        && dtype != "BF16"
    {
        return Err(InferenceError::Inference(format!(
            "embeddinggemma2 loading: tensor {name} has dtype {dtype:?}, expected \"BF16\""
        )));
    }
    if let Some(declared) = source.tensor_shape(name)?
        && declared != expected
    {
        return Err(InferenceError::ShapeMismatch {
            name: name.to_string(),
            expected: expected.to_vec(),
            actual: declared,
        });
    }
    Ok(())
}

/// Fills `out` with the values of a BF16 tensor of the shape `expected`, from the value `from` on.
pub(crate) fn load_bf16_tensor(
    source: &mut SafetensorsFile,
    name: &str,
    expected: &[usize],
    from: usize,
    out: &mut [u16],
) -> Result<(), InferenceError> {
    check_declared(source, name, expected)?;
    let (pairs, []) = safetensors_bf16_payload(source, name)?.as_chunks::<2>() else {
        return Err(wrong_length(name, expected));
    };
    if pairs.len() != expected.iter().product::<usize>() {
        return Err(wrong_length(name, expected));
    }
    let pairs = pairs
        .get(from..)
        .and_then(|rest| rest.get(..out.len()))
        .ok_or_else(|| wrong_length(name, expected))?;
    for (value, pair) in out.iter_mut().zip(pairs) {
        *value = u16::from_le_bytes(*pair);
    }
    Ok(())
}

fn wrong_length(name: &str, expected: &[usize]) -> InferenceError {
    InferenceError::InvalidSafetensors(format!(
        "BF16 tensor {name} has another length than its shape {expected:?}"
    ))
}

/// The tensor-name prefix under which `embed_tokens.weight` has the text tower's shape.
pub(crate) fn detect_prefix<T: TensorSource + ?Sized>(
    source: &mut T,
    cfg: &EmbeddingGemma2Config,
) -> Result<&'static str, InferenceError> {
    let expected = [cfg.vocab_size, cfg.hidden_size];
    for prefix in TENSOR_PREFIXES {
        let name = format!("{prefix}embed_tokens.weight");
        if source.tensor_shape(&name)?.as_deref() == Some(&expected[..]) {
            return Ok(prefix);
        }
    }
    Err(InferenceError::MissingTensor(format!(
        "embed_tokens.weight {expected:?} under any of the prefixes {TENSOR_PREFIXES:?}"
    )))
}
