//! Qwen4 mixture-of-experts checkpoints (`qwen4_moe`): configuration and tensor layout.
//!
//! [`Qwen4Config`] is the parsed and validated `config.json`. [`expected_tensors`] lists every
//! tensor a checkpoint with that configuration stores, and [`check_tensor_names`] compares the
//! list with the names found in a checkpoint. [`NgramTable`] holds the row layout and the hash
//! multipliers of the n-gram table, which a checkpoint also stores as integer tensors.
//!
//! [`cpu::Decoder`] runs the text decoder on the CPU, as the reference for faster
//! implementations. The vision tower and the multi-token-prediction layers do not run yet.

mod config;
pub mod cpu;
mod ngram;
mod tensors;

pub use config::{
    LinearAttentionConfig, MixerKind, MoeConfig, NgramConfig, OutputGate, PredictionConfig,
    Qwen4Config, Qwen4TextConfig, Qwen4VisionConfig, ResidualConfig, RopeConfig,
    SparseAttentionConfig,
};
pub use ngram::NgramTable;
pub use tensors::{
    ModelPart, StoredElement, TensorSpec, check_tensor_names, expected_tensors, stored_bytes,
};
