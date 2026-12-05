//! Rotation correction for LoRA adapters on QuaRot-converted models (ADR-045).
//!
//! When a LoRA adapter trained on an unrotated model is applied to a
//! QuaRot-converted base, both A and B matrices may need rotation correction
//! depending on the base projection's absorption side:
//!
//! **Input-side projections** (q/k/v_proj, gate/up_proj, in_proj_*):
//! The converter folded the feeding norm's `diag(1 + γ)` into the base weight and
//! absorbed the rotation, `W ← W · diag(1 + γ) · R^T`, so the input activation is
//! `R · n` with `n` the normalized activation carrying no `(1 + γ)` scale.
//! Fix: `A_cr = A · diag(1 + γ) · R^T`. Then `B · A_cr · (R·n) = B · A · diag(1 + γ) · n` ✓
//! (ADR-045 Amendment 1). `γ` is the norm's pre-fusion weight, from
//! [`crate::quarot::prefusion::PrefusionNorms`].
//!
//! **Output-side projections** (o_proj, down_proj, out_proj):
//! The base weight absorbed `W ← R · W`, so its output is in the rotated basis.
//! The LoRA delta must also be in the rotated basis.
//! Fix: `B_rot = R · B`. Then `B_rot · A · x = R · (B · A · x)` ✓
//!
//! Both corrections are exact (R is orthogonal) and absorbed at load time — zero
//! runtime cost.

use crate::error::InferenceError;
use crate::quarot::hadamard::RandomizedHadamard;
use crate::quarot::plan::{AbsorptionSide, RotationPlan};
use crate::quarot::prefusion::{PrefusionNormKind, PrefusionNorms, scale_a_columns};
use crate::quarot::rotation::{absorb_input_rotation, absorb_output_rotation};

/// Counter-rotate a single LoRA A matrix for an input-side QuaRot projection.
///
/// Computes `A_cr = A · R^T` in-place, where A is row-major `(rank × d_in)`.
/// Applies R to each row — mathematically identical to input-side absorption.
///
/// # Errors
///
/// Returns an error if `a.len() != rank * d_in` or `rotation.dim() != d_in`.
pub fn counter_rotate_a(
    a: &mut [f32],
    rank: usize,
    d_in: usize,
    rotation: &RandomizedHadamard,
) -> Result<(), InferenceError> {
    absorb_input_rotation(a, rank, d_in, rotation)
}

/// Rotate a single LoRA B matrix for an output-side QuaRot projection.
///
/// Computes `B_rot = R · B` in-place, where B is row-major `(d_out × rank)`.
/// Applies R to each column — mathematically identical to output-side absorption.
///
/// After this, the LoRA delta `B_rot · A · x = R · (B · A · x)` is in the
/// rotated residual basis, matching the base projection's rotated output.
///
/// # Errors
///
/// Returns an error if `b.len() != d_out * rank` or `rotation.dim() != d_out`.
pub fn rotate_b_output_side(
    b: &mut [f32],
    d_out: usize,
    rank: usize,
    rotation: &RandomizedHadamard,
) -> Result<(), InferenceError> {
    absorb_output_rotation(b, d_out, rank, rotation)
}

/// Returns `true` if a LoRA module's A matrix needs counter-rotation (input-side).
pub fn needs_counter_rotation(plan: &RotationPlan, module: &str) -> bool {
    matches!(
        plan.absorption_for_module(module),
        Some(AbsorptionSide::InputSide)
    )
}

/// Returns `true` if a LoRA module's B matrix needs output-side rotation.
pub fn needs_b_rotation(plan: &RotationPlan, module: &str) -> bool {
    matches!(
        plan.absorption_for_module(module),
        Some(AbsorptionSide::OutputSide)
    )
}

/// What rotation was applied to a LoRA layer's matrices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoraRotationApplied {
    /// A was scaled by its norm's pre-fusion `(1 + γ)` and counter-rotated:
    /// `A ← A · diag(1 + γ) · R^T` (input-side projection)
    CounterRotatedA,
    /// B was rotated: `B ← R · B` (output-side projection)
    RotatedB,
}

/// Summary of a rotation pass over an adapter's matrices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RotationReport {
    /// (layer_idx, module, what_was_applied) for each processed layer.
    pub entries: Vec<(usize, String, LoraRotationApplied)>,
}

impl RotationReport {
    /// Number of layers where A was counter-rotated (input-side).
    pub fn num_a_rotated(&self) -> usize {
        self.entries
            .iter()
            .filter(|(_, _, r)| *r == LoraRotationApplied::CounterRotatedA)
            .count()
    }

    /// Number of layers where B was rotated (output-side).
    pub fn num_b_rotated(&self) -> usize {
        self.entries
            .iter()
            .filter(|(_, _, r)| *r == LoraRotationApplied::RotatedB)
            .count()
    }
}

/// A single LoRA layer's mutable references for rotation correction.
pub struct LoraLayerMut<'a> {
    /// Transformer layer index (0-based).
    pub layer_idx: usize,
    /// Projection module name (e.g., `"q_proj"`, `"o_proj"`).
    pub module: &'a str,
    /// A matrix, row-major `(rank × d_in)`. Modified for input-side modules.
    pub a: &'a mut [f32],
    /// B matrix, row-major `(d_out × rank)`. Modified for output-side modules.
    pub b: &'a mut [f32],
    /// LoRA rank (inner dimension).
    pub rank: usize,
    /// Input dimension of the base projection.
    pub d_in: usize,
    /// Output dimension of the base projection.
    pub d_out: usize,
}

/// Apply rotation corrections to the LoRA layers of an adapter whose modules are all
/// output-side, for a QuaRot-converted base.
///
/// For each layer:
/// - **Input-side** module: **ERROR**
///   [`InferenceError::QuarotPrefusionNormsMissing`]. Its correction needs the
///   feeding norm's pre-fusion weight; use
///   [`rotate_adapter_for_quarot_with_prefusion_norms`].
/// - **Output-side** module: `B ← R · B` (rotate B into residual basis)
/// - **Not in plan**: **ERROR** — refuses unknown targets to prevent silent
///   basis-composition failures on QuaRot bases
///
/// # Arguments
///
/// * `layers` — mutable references to each LoRA layer's A and B matrices
/// * `seed` — QuaRot seed (from the `.q4` artifact metadata)
/// * `hidden_dim` — hidden dimension (must be power of two; determines R's size)
/// * `plan` — rotation plan identifying absorption side per module
///
/// # Errors
///
/// Returns an error if:
/// - `hidden_dim` is not a valid Hadamard dimension
/// - Any module is input-side (no matrix is modified in that case)
/// - Any matrix has inconsistent dimensions with the rotation
/// - Any module is not in the plan (fail-closed: unknown targets are rejected)
pub fn rotate_adapter_for_quarot(
    layers: Vec<LoraLayerMut<'_>>,
    seed: u64,
    hidden_dim: usize,
    plan: &RotationPlan,
) -> Result<RotationReport, InferenceError> {
    rotate_adapter(layers, seed, hidden_dim, plan, None)
}

/// Apply rotation corrections to all LoRA layers for a QuaRot-converted base, using
/// the base's pre-fusion norm weights for input-side modules (ADR-045 Amendment 1).
///
/// For each layer:
/// - **Input-side** module: `A ← A · diag(1 + γ) · R^T`, with `γ` the pre-fusion
///   weight of the norm that feeds the module on that layer
/// - **Output-side** module: `B ← R · B` (rotate B into residual basis)
/// - **Not in plan**: **ERROR**, as in [`rotate_adapter_for_quarot`]
///
/// # Errors
///
/// The errors of [`rotate_adapter_for_quarot`] except the input-side refusal, and:
/// - `prefusion_norms.hidden_dim()` differs from `hidden_dim`
/// - An input-side module is fed by no per-layer norm, or its layer is past the last
///   layer `prefusion_norms` covers
///
/// Every input-side module's norm is resolved before any matrix is modified.
pub fn rotate_adapter_for_quarot_with_prefusion_norms(
    layers: Vec<LoraLayerMut<'_>>,
    seed: u64,
    hidden_dim: usize,
    plan: &RotationPlan,
    prefusion_norms: &PrefusionNorms,
) -> Result<RotationReport, InferenceError> {
    rotate_adapter(layers, seed, hidden_dim, plan, Some(prefusion_norms))
}

fn rotate_adapter(
    layers: Vec<LoraLayerMut<'_>>,
    seed: u64,
    hidden_dim: usize,
    plan: &RotationPlan,
    prefusion_norms: Option<&PrefusionNorms>,
) -> Result<RotationReport, InferenceError> {
    let rotation = RandomizedHadamard::new(seed, hidden_dim)?;
    if let Some(norms) = prefusion_norms
        && norms.hidden_dim() != hidden_dim
    {
        return Err(InferenceError::Inference(format!(
            "rotate_adapter_for_quarot: pre-fusion norms have hidden_dim {} but \
             hidden_dim={hidden_dim}",
            norms.hidden_dim()
        )));
    }

    let mut gammas: Vec<Option<&[f32]>> = Vec::with_capacity(layers.len());
    for layer in &layers {
        let gamma = match plan.absorption_for_module(layer.module) {
            Some(AbsorptionSide::InputSide) => {
                let Some(norms) = prefusion_norms else {
                    return Err(InferenceError::QuarotPrefusionNormsMissing {
                        layer: layer.layer_idx,
                        module: layer.module.to_string(),
                    });
                };
                let kind = PrefusionNormKind::for_module(layer.module).ok_or_else(|| {
                    InferenceError::Inference(format!(
                        "rotate_adapter_for_quarot: layer {} input-side module '{}' is fed \
                         by no per-layer norm, so its pre-fusion correction is unknown",
                        layer.layer_idx, layer.module
                    ))
                })?;
                let gamma = norms.weight(layer.layer_idx, kind).ok_or_else(|| {
                    InferenceError::Inference(format!(
                        "rotate_adapter_for_quarot: layer {} module '{}' is past the {} \
                         layers the pre-fusion norms cover",
                        layer.layer_idx,
                        layer.module,
                        norms.num_layers()
                    ))
                })?;
                Some(gamma)
            }
            _ => None,
        };
        gammas.push(gamma);
    }

    let mut report = RotationReport {
        entries: Vec::with_capacity(layers.len()),
    };

    for (layer, gamma) in layers.into_iter().zip(gammas) {
        match plan.absorption_for_module(layer.module) {
            Some(AbsorptionSide::InputSide) => {
                if layer.d_in != hidden_dim {
                    return Err(InferenceError::Inference(format!(
                        "rotate_adapter_for_quarot: layer {} module '{}' has d_in={} \
                         but hidden_dim={hidden_dim}",
                        layer.layer_idx, layer.module, layer.d_in
                    )));
                }
                let gamma = gamma.ok_or_else(|| {
                    InferenceError::Inference(format!(
                        "rotate_adapter_for_quarot: layer {} module '{}' has no resolved \
                         pre-fusion norm",
                        layer.layer_idx, layer.module
                    ))
                })?;
                scale_a_columns(layer.a, layer.rank, layer.d_in, gamma)?;
                counter_rotate_a(layer.a, layer.rank, layer.d_in, &rotation)?;
                report.entries.push((
                    layer.layer_idx,
                    layer.module.to_string(),
                    LoraRotationApplied::CounterRotatedA,
                ));
            }
            Some(AbsorptionSide::OutputSide) => {
                if layer.d_out != hidden_dim {
                    return Err(InferenceError::Inference(format!(
                        "rotate_adapter_for_quarot: layer {} module '{}' has d_out={} \
                         but hidden_dim={hidden_dim}",
                        layer.layer_idx, layer.module, layer.d_out
                    )));
                }
                rotate_b_output_side(layer.b, layer.d_out, layer.rank, &rotation)?;
                report.entries.push((
                    layer.layer_idx,
                    layer.module.to_string(),
                    LoraRotationApplied::RotatedB,
                ));
            }
            None => {
                return Err(InferenceError::Inference(format!(
                    "rotate_adapter_for_quarot: layer {} targets module '{}' which is \
                     not in the rotation plan. On a QuaRot base, unknown adapter targets \
                     risk silent basis-composition failures. Check module name spelling \
                     or update the plan.",
                    layer.layer_idx, layer.module
                )));
            }
        }
    }

    Ok(report)
}

#[cfg(test)]
mod tests;
