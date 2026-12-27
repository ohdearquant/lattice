//! Configuration, checkpoint layout and CPU text decoding for Muse-Glimmer 1.5 30B.
//!
//! [`MuseGlimmerConfig`] reads the layer schedules and geometry. [`expected_tensors`] covers
//! the language model, vision tower and projector of the conditional generation checkpoint.

mod config;
pub mod cpu;
mod tensors;

pub use config::{Attention, MuseGlimmerConfig};
pub use tensors::{ModelPart, TensorSpec, check_tensor_names, expected_tensors, stored_bytes};
