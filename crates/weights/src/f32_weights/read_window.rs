//! Owned weights can discard the source mapping before touching the tensor data.
use super::{Bf16Bits, DType, SafetensorsFile, TensorMeta, TensorSource, validate_bf16_chunk};
use crate::ingress::DecodedTensorValidator;
use crate::mmap_trust::{open_regular_file_no_hang, verify_mmap_target_unchanged};
use lattice_inference_core::InferenceError::{self, InvalidSafetensors, Io};
use std::collections::HashMap;
use std::fs::{File, Metadata};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const WINDOW: usize = 1 << 20;

impl SafetensorsFile {
    /// Open an immutable checkpoint for owned CPU weights.
    ///
    /// An all-BF16 file is read in bounded chunks from its validated descriptor.
    /// Other files keep the original mapping and conversion paths.
    #[doc(hidden)]
    pub fn open_owned(path: &Path) -> Result<Box<dyn TensorSource>, InferenceError> {
        Self::open_owned_with_bf16_status(path).map(|(source, _)| source)
    }

    /// Also report whether the same validated header contains at least one tensor
    /// and every tensor is BF16. This lets a loader choose storage without reopening.
    #[doc(hidden)]
    pub fn open_owned_with_bf16_status(
        path: &Path,
    ) -> Result<(Box<dyn TensorSource>, bool), InferenceError> {
        let file = open_regular_file_no_hang(path).map_err(InvalidSafetensors)?;
        let prior = file.metadata().map_err(Io)?;
        let parsed = Self::parse_open_file(&file, path)?;
        if !parsed.tensors.values().all(|m| m.dtype == DType::BF16) {
            return Ok((Box::new(parsed), false));
        }
        let Self {
            data,
            data_offset,
            tensors,
            source,
        } = parsed;
        drop(data);
        verify_mmap_target_unchanged(&file, &prior, path).map_err(InvalidSafetensors)?;
        let buffer = vec![0; prior.len().min(WINDOW as u64) as usize];
        let uniform_bf16 = !tensors.is_empty();
        let window = Window {
            file,
            prior,
            path: path.to_owned(),
            source,
            data_offset,
            tensors,
            buffer,
        };
        Ok((Box::new(window), uniform_bf16))
    }
}

struct Window {
    file: File,
    prior: Metadata,
    path: PathBuf,
    source: String,
    data_offset: usize,
    tensors: HashMap<String, TensorMeta>,
    buffer: Vec<u8>,
}

impl Window {
    fn decode<T>(
        &mut self,
        name: &str,
        convert: impl Fn(u16) -> T,
    ) -> Result<(Vec<T>, Vec<usize>), InferenceError> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| InferenceError::MissingTensor(name.to_owned()))?;
        let invalid =
            || InvalidSafetensors(format!("{}: invalid BF16 extent for {name}", self.source));
        let start = self
            .data_offset
            .checked_add(meta.start)
            .ok_or_else(invalid)?;
        let end = self.data_offset.checked_add(meta.end).ok_or_else(invalid)?;
        let mut remaining = end
            .checked_sub(start)
            .filter(|n| n.is_multiple_of(2))
            .ok_or_else(invalid)?;
        if end as u64 > self.prior.len() {
            return Err(invalid());
        }
        let validator = DecodedTensorValidator::safetensors(
            &self.source,
            name,
            &meta.shape,
            "BF16",
            remaining / 2,
        )?;
        let mut values = Vec::new();
        values.try_reserve_exact(remaining / 2).map_err(|e| {
            InvalidSafetensors(format!(
                "{}: cannot reserve storage for {name}: {e}",
                self.source
            ))
        })?;
        self.file.seek(SeekFrom::Start(start as u64)).map_err(Io)?;
        while remaining > 0 {
            let n = remaining.min(self.buffer.len());
            let block = &mut self.buffer[..n];
            self.file.read_exact(block).map_err(Io)?;
            validate_bf16_chunk(&validator, values.len(), block)?;
            let (pairs, tail) = block.as_chunks::<2>();
            if !tail.is_empty() {
                return Err(invalid());
            }
            values.extend(pairs.iter().copied().map(u16::from_le_bytes).map(&convert));
            remaining -= n;
        }
        // The output length counts actual writes without inhibiting BF16 bulk copies.
        validator.finish_count(values.len())?;
        verify_mmap_target_unchanged(&self.file, &self.prior, &self.path)
            .map_err(InvalidSafetensors)?;
        Ok((values, meta.shape.clone()))
    }
}

impl TensorSource for Window {
    fn has_tensor(&mut self, name: &str) -> Result<bool, InferenceError> {
        Ok(self.tensors.contains_key(name))
    }
    fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>, InferenceError> {
        Ok(self.tensors.get(name).map(|meta| meta.shape.clone()))
    }
    fn tensor_dtype(&mut self, name: &str) -> Result<Option<String>, InferenceError> {
        Ok(self
            .tensors
            .get(name)
            .map(|meta| meta.dtype.name().to_owned()))
    }
    fn get_f32_tensor_owned(
        &mut self,
        name: &str,
    ) -> Result<(Vec<f32>, Vec<usize>), InferenceError> {
        self.decode(name, crate::half_bits::bf16_bits_to_f32)
    }
    fn get_bf16_bits_owned(&mut self, name: &str) -> Result<Option<Bf16Bits>, InferenceError> {
        self.decode(name, std::convert::identity).map(Some)
    }
}
