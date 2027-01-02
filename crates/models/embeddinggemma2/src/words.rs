//! The token embedding table, read from the checkpoint row by row.
//!
//! A text uses a few rows of a table that is larger than all text layers together, so the rows
//! stay in the open checkpoint file wherever a file can be read at a position.

use crate::checkpoint::{Checkpoint, check_declared, detect_prefix};
use crate::config::EmbeddingGemma2Config;
use lattice_inference_core::InferenceError;
use lattice_weights::__internal::safetensors_bf16_payload;
use lattice_weights::f32_weights::SafetensorsFile;
use lattice_weights::half_bits::bf16_bits_to_f32;
use std::sync::Arc;

/// Row-major BF16 values, `hidden` in a row.
pub(crate) struct WordTable {
    hidden: usize,
    #[cfg(unix)]
    checkpoint: Arc<Checkpoint>,
    #[cfg(unix)]
    at: u64,
    #[cfg(not(unix))]
    bytes: Vec<u8>,
}

impl WordTable {
    /// The table of `parsed`, left in `checkpoint`, the file `parsed` was read from. Every value
    /// is read once here, and a non-finite one is refused.
    pub(crate) fn new(
        parsed: &mut SafetensorsFile,
        checkpoint: &Arc<Checkpoint>,
        cfg: &EmbeddingGemma2Config,
    ) -> Result<Self, InferenceError> {
        let name = format!("{}embed_tokens.weight", detect_prefix(parsed, cfg)?);
        check_declared(parsed, &name, &[cfg.vocab_size, cfg.hidden_size])?;
        let bytes = safetensors_bf16_payload(parsed, &name)?;
        debug_assert_eq!(bytes.len(), 2 * cfg.vocab_size * cfg.hidden_size);
        let table = Self {
            hidden: cfg.hidden_size,
            #[cfg(unix)]
            at: parsed.tensor_file_range(&name)?.start as u64,
            #[cfg(unix)]
            checkpoint: Arc::clone(checkpoint),
            #[cfg(not(unix))]
            bytes: bytes.to_vec(),
        };
        checkpoint.unchanged()?;
        Ok(table)
    }

    /// Writes the rows `ids` times `scale` to `out`, one after the other. Every id has to be in the
    /// table.
    pub(crate) fn gather(
        &self,
        ids: &[u32],
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), InferenceError> {
        debug_assert_eq!(out.len(), ids.len() * self.hidden);
        let mut bytes = vec![0; 2 * self.hidden];
        for (row, &id) in out.chunks_exact_mut(self.hidden).zip(ids) {
            self.read(id, &mut bytes)?;
            for (value, pair) in row.iter_mut().zip(bytes.as_chunks().0) {
                *value = bf16_bits_to_f32(u16::from_le_bytes(*pair)) * scale;
            }
        }
        #[cfg(unix)]
        self.checkpoint.unchanged()?;
        Ok(())
    }

    #[cfg(unix)]
    fn read(&self, id: u32, row: &mut [u8]) -> Result<(), InferenceError> {
        let at = self.at + u64::from(id) * row.len() as u64;
        self.checkpoint.read_at(at, row)
    }

    #[cfg(not(unix))]
    fn read(&self, id: u32, row: &mut [u8]) -> Result<(), InferenceError> {
        row.copy_from_slice(&self.bytes[id as usize * row.len()..][..row.len()]);
        Ok(())
    }
}
