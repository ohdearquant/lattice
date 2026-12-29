//! Configuration, tensor layout and CPU reference for Nemotron Labs Cascade 3.
//!
//! [`NemotronHConfig`] parses the checkpoint metadata. [`expected_tensors`] lists the
//! names, shapes and element types before any weight data is read. [`convert::quantize`] writes a
//! checkpoint in 4 and 8 bits. With the `metal-gpu` feature the `metal` module runs the decoder on the
//! GPU of a Mac, and `ConvertedWeights` gives it such a checkpoint. [`chat::render`] writes a
//! conversation in the format the model was trained on.

pub mod chat;
mod config;
pub mod convert;
pub mod cpu;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub mod metal;
mod tensors;

pub use config::{LayerKind, NemotronHConfig};
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub use convert::metal_weights::ConvertedWeights;
pub use tensors::{StoredElement, TensorSpec, check_tensor_names, expected_tensors, stored_bytes};
