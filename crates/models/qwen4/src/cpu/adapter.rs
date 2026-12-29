//! Bind immutable factors at weight load time, before any sequence state exists.

use std::sync::Arc;

use lattice_lora::{
    LoraLayer, LoraTargetGeometry, apply_lora, check_buffer_lengths, effective_scale,
    validate_alpha_finite,
};

use super::*;

/// LoRA factors for one text configuration. Loading through the adapter binds
/// the factors to the new decoder or layer for its entire lifetime, including
/// after a reset. Decoders share the factors and keep independent histories.
pub struct LoraAdapter<'a> {
    config: &'a Qwen4TextConfig,
    weights: HashMap<String, Update>,
}

#[derive(Debug, Clone, Default)]
pub(super) struct Update(Option<Arc<(LoraLayer, f32)>>);

impl Update {
    pub(super) fn apply(&self, input: &[f32], output: &mut [f32]) {
        if let Some(update) = &self.0 {
            let (factors, scale) = update.as_ref();
            apply_lora(factors, *scale, input, output);
        }
    }
}

impl<'a> LoraAdapter<'a> {
    /// Take the layers and alpha from an adapter decoded with
    /// [`Qwen4TextConfig::lora_layout`], after applying any PEFT sidecar.
    /// Keys pair a zero-based layer with a complete module path such as
    /// `mlp.shared_expert.gate_proj`. The update is `(alpha / rank) B A`.
    ///
    /// # Errors
    ///
    /// Rejects an empty set, unknown paths, inconsistent or zero ranks, incorrect
    /// dimensions or buffer lengths, and non-finite coefficients or alpha.
    pub fn new(
        config: &'a Qwen4TextConfig,
        layers: HashMap<(usize, String), LoraLayer>,
        alpha: f32,
    ) -> Result<Self, InferenceError> {
        let Some(rank) = layers.values().next().map(|l| l.rank) else {
            return Err(invalid("empty Qwen4 LoRA adapter".into()));
        };
        validate_alpha_finite(rank, alpha).map_err(invalid)?;
        let scale = effective_scale(rank, alpha);
        let mut weights = HashMap::new();
        for ((i, module), layer) in layers {
            let shape = config.projection_shape(i, &module).map_err(invalid)?;
            let path = format!("{DECODER}.layers.{i}.{module}.weight");
            if layer.rank == 0 || layer.rank != rank {
                return Err(invalid(format!(
                    "{path} needs the same positive LoRA rank as all other projections"
                )));
            }
            if layer.d_in != shape.d_in || layer.d_out != shape.d_out {
                return Err(invalid(format!("wrong LoRA dimensions for {path}")));
            }
            check_buffer_lengths(
                &path,
                i,
                layer.rank,
                layer.d_in,
                layer.d_out,
                layer.a.len(),
                layer.b.len(),
            )
            .map_err(invalid)?;
            if !layer.a.iter().chain(&layer.b).all(|x| x.is_finite()) {
                return Err(invalid(format!("non-finite LoRA factors for {path}")));
            }
            // An inactive update must not change even the sign bit of zero.
            if scale != 0.0
                && layer.a.iter().any(|&v| v != 0.0)
                && layer.b.iter().any(|&v| v != 0.0)
            {
                weights.insert(path, Update(Some(Arc::new((layer, scale)))));
            }
        }
        Ok(Self { config, weights })
    }

    pub(super) fn update(&self, name: &str) -> Update {
        self.weights.get(name).cloned().unwrap_or_default()
    }

    /// Load a fresh decoder with these factors. Base weights keep their storage format.
    ///
    /// # Errors
    ///
    /// Returns the same loading errors as [`Decoder::load`].
    pub fn load_decoder(
        &self,
        source: &mut dyn TensorSource,
        store: CpuWeightStore,
    ) -> Result<Decoder, InferenceError> {
        Decoder::load_with(self.config, source, store, Some(self))
    }

    /// Load just one adapted layer for layer-at-a-time scoring.
    ///
    /// # Errors
    ///
    /// Returns the same loading errors as [`DecoderLayer::load`].
    pub fn load_layer(
        &self,
        index: usize,
        source: &mut dyn TensorSource,
        store: CpuWeightStore,
    ) -> Result<DecoderLayer, InferenceError> {
        DecoderLayer::load_with(self.config, index, source, store, None, Some(self))
    }
}

#[cfg(test)]
mod tests;
