//! Scoped experiment for the synchronous, owned single-file CPU loader.
use super::{Bf16Bits, DType, SafetensorsFile, TensorMeta, TensorSource, validate_bf16_chunk};
use crate::ingress::DecodedTensorValidator;
use crate::mmap_trust::{open_regular_file_no_hang, verify_mmap_target_unchanged};
use lattice_inference_core::InferenceError::{self, InvalidSafetensors, Io};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fs::{File, Metadata};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::rc::Rc;

const WINDOW: usize = 1 << 20;

/// Completed work in a single measurement scope.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reads {
    /// Single-file loads that retained the original mapping.
    pub mapped: usize,
    /// Single-file loads that kept the open file and discarded the mapping.
    pub windowed: usize,
    /// Complete read requests for weight data.
    pub requests: u64,
    /// Bytes of weight data returned through those requests.
    pub bytes: u64,
    /// Tensors read as BF16 bits through the window.
    pub bits: usize,
    /// Tensors read as F32 through the window.
    pub widened: usize,
}

#[derive(Clone)]
struct Trial {
    windowed: bool,
    reads: Rc<Cell<Reads>>,
}

thread_local! {
    static TRIAL: RefCell<Option<Trial>> = const { RefCell::new(None) };
}

/// Measure a synchronous load on this thread without a process-wide switch.
pub fn measure<R>(windowed: bool, load: impl FnOnce() -> R) -> (R, Reads) {
    struct Restore(Option<Trial>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TRIAL.set(self.0.take());
        }
    }
    let reads = Rc::new(Cell::new(Reads::default()));
    let _restore = Restore(TRIAL.replace(Some(Trial {
        windowed,
        reads: Rc::clone(&reads),
    })));
    (load(), reads.get())
}

impl SafetensorsFile {
    /// Open one owned tensor source, retaining ordinary mapping outside a measured load.
    #[doc(hidden)]
    pub fn open_owned_for_measurement(
        path: &Path,
    ) -> Result<Box<dyn TensorSource>, InferenceError> {
        let Some(trial) = TRIAL.with_borrow(Clone::clone) else {
            return Ok(Box::new(Self::open(path)?));
        };
        let mut reads = trial.reads.get();
        if !trial.windowed {
            let parsed = Self::open(path)?;
            reads.mapped += 1;
            trial.reads.set(reads);
            return Ok(Box::new(parsed));
        }
        let file = open_regular_file_no_hang(path).map_err(InvalidSafetensors)?;
        let prior = file.metadata().map_err(Io)?;
        let parsed = Self::parse_open_file(&file, path)?;
        if !parsed.tensors.values().all(|m| m.dtype == DType::BF16) {
            reads.mapped += 1;
            trial.reads.set(reads);
            return Ok(Box::new(parsed));
        }
        let Self {
            data,
            data_offset,
            tensors,
            source,
        } = parsed;
        drop(data);
        verify_mmap_target_unchanged(&file, &prior, path).map_err(InvalidSafetensors)?;
        reads.windowed += 1;
        trial.reads.set(reads);
        Ok(Box::new(Window {
            file,
            prior,
            path: path.to_owned(),
            source,
            data_offset,
            tensors,
            buffer: vec![0; WINDOW],
            reads: trial.reads,
        }))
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
    reads: Rc<Cell<Reads>>,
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
        let mut validator = DecodedTensorValidator::safetensors(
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
        let mut reads = self.reads.get();
        while remaining > 0 {
            let n = remaining.min(self.buffer.len());
            let block = &mut self.buffer[..n];
            self.file.read_exact(block).map_err(Io)?;
            validate_bf16_chunk(&validator, values.len(), block)?;
            values.extend(block.chunks_exact(2).map(|p| {
                validator.observe_finite();
                convert(u16::from_le_bytes([p[0], p[1]]))
            }));
            remaining -= n;
            reads.requests += 1;
            reads.bytes += n as u64;
        }
        validator.finish()?;
        verify_mmap_target_unchanged(&self.file, &self.prior, &self.path)
            .map_err(InvalidSafetensors)?;
        self.reads.set(reads);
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
        let tensor = self.decode(name, crate::half_bits::bf16_bits_to_f32)?;
        let mut reads = self.reads.get();
        reads.widened += 1;
        self.reads.set(reads);
        Ok(tensor)
    }
    fn get_bf16_bits_owned(&mut self, name: &str) -> Result<Option<Bf16Bits>, InferenceError> {
        let tensor = self.decode(name, std::convert::identity)?;
        let mut reads = self.reads.get();
        reads.bits += 1;
        self.reads.set(reads);
        Ok(Some(tensor))
    }
}
