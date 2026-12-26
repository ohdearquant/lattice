//! Configuration and on-disk tensor layout of Nemotron Labs Cascade 3.
//!
//! [`NemotronHConfig`] parses the checkpoint metadata. [`expected_tensors`] lists the
//! names, shapes and element types before any weight data is read.

mod config;
mod tensors;

pub use config::{LayerKind, NemotronHConfig};
pub use tensors::{StoredElement, TensorSpec, check_tensor_names, expected_tensors, stored_bytes};
