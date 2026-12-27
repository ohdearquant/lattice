//! Qwen4 mixture-of-experts checkpoints (`qwen4_moe`).
//!
//! [`Qwen4Config`] is the parsed and validated `config.json`. [`expected_tensors`] lists every
//! tensor a checkpoint with that configuration stores, and [`check_tensor_names`] compares the
//! list with the names found in a checkpoint. [`NgramTable`] holds the row layout and the hash
//! multipliers of the n-gram table, which a checkpoint also stores as integer tensors.
//!
//! [`chat::render`] writes a conversation in the format the models were trained on, and
//! [`chat::encode`] gives its token ids with the [`tokenizer()`] of the checkpoint.
//!
//! [`cpu::Decoder`] runs the text decoder on the CPU, as the reference for faster
//! implementations. On macOS the `metal-gpu` feature adds `metal::Decoder`, which runs it on the
//! GPU. The vision tower and the multi-token-prediction layers do not run yet.

pub mod chat;
mod config;
pub mod convert;
pub mod cpu;
mod json;
mod lora;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub mod metal;
mod ngram;
mod tensors;
mod tokenizer;

pub use config::{
    LinearAttentionConfig, MixerKind, MoeConfig, NgramConfig, OutputGate, PredictionConfig,
    Qwen4Config, Qwen4TextConfig, Qwen4VisionConfig, ResidualConfig, RopeConfig,
    SparseAttentionConfig,
};
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub use convert::metal_weights::ConvertedWeights;
pub use ngram::NgramTable;
pub use tensors::{
    ModelPart, StoredElement, TensorSpec, check_tensor_names, expected_tensors, stored_bytes,
};
pub use tokenizer::tokenizer;
