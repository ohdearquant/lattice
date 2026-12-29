//! Load only the text weights, retaining their BF16 representation.

use std::collections::BTreeMap;

use lattice_inference_core::InferenceError;
use lattice_weights::TensorSource;

use super::{Decoder, Layer, Norm, Result, SelfAttention, error, widen};
use crate::{
    ModelPart, MuseGlimmerConfig, TensorSpec, config::Text, expected_tensors, stored_bytes,
};

fn text_tensors(cfg: &MuseGlimmerConfig) -> Vec<TensorSpec> {
    let mut specs = expected_tensors(cfg);
    specs.retain(|s| s.part == ModelPart::Text);
    specs
}

fn weight_bytes(specs: &[TensorSpec]) -> Result<usize> {
    stored_bytes(specs)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| error("weight size overflow"))
}

impl MuseGlimmerConfig {
    /// Text parameter payload in bytes, including norm weights. Excludes file mappings,
    /// metadata, temporary storage in the source and allocator overhead.
    ///
    /// # Errors
    ///
    /// Returns an error if the size does not fit in a host index.
    pub fn cpu_weight_bytes(&self) -> Result<usize> {
        weight_bytes(&text_tensors(self))
    }
}

fn invalid(name: &str, reason: &str) -> InferenceError {
    InferenceError::InvalidSafetensors(format!("Muse-Glimmer {name}: {reason}"))
}

struct Loader<'a> {
    source: &'a mut dyn TensorSource,
    remaining: BTreeMap<&'a str, &'a [usize]>,
}

impl Loader<'_> {
    fn read(&mut self, name: &str) -> Result<Vec<u16>> {
        let expected = self
            .remaining
            .remove(name)
            .ok_or_else(|| invalid(name, "unexpected read"))?;
        let (bits, shape) = self
            .source
            .get_bf16_bits_owned(name)?
            .ok_or_else(|| invalid(name, "BF16 bits unavailable"))?;
        // The complete byte count was checked before any payload was requested.
        if shape != expected || bits.len() != expected.iter().product::<usize>() {
            return Err(invalid(
                name,
                "payload shape or length differs from inventory",
            ));
        }
        if bits.iter().any(|&b| !widen(b).is_finite()) {
            return Err(invalid(name, "non-finite parameter"));
        }
        Ok(bits)
    }

    fn norm(&mut self, name: &str, offset: f32, eps: f32) -> Result<Norm> {
        Ok(Norm {
            weight: self.read(name)?,
            offset,
            eps,
        })
    }

    fn layer(&mut self, i: usize, t: &Text) -> Result<Layer> {
        let p = format!("model.language_model.layers.{i}");
        let pre = t.rms_norm_eps as f32;
        let post = t.post_norm_eps as f32;
        Ok(Layer {
            input: self.norm(&format!("{p}.input_layernorm.weight"), 1., pre)?,
            attention: SelfAttention {
                q: self.read(&format!("{p}.self_attn.q_proj.weight"))?,
                k: self.read(&format!("{p}.self_attn.k_proj.weight"))?,
                v: self.read(&format!("{p}.self_attn.v_proj.weight"))?,
                gate: self.read(&format!("{p}.self_attn.gate_proj.weight"))?,
                out: self.read(&format!("{p}.self_attn.o_proj.weight"))?,
            },
            post_attention: self.norm(&format!("{p}.post_attention_layernorm.weight"), 1., post)?,
            pre_ff: self.norm(&format!("{p}.pre_feedforward_layernorm.weight"), 1., pre)?,
            gate: self.read(&format!("{p}.mlp.gate_proj.weight"))?,
            up: self.read(&format!("{p}.mlp.up_proj.weight"))?,
            down: self.read(&format!("{p}.mlp.down_proj.weight"))?,
            post_ff: self.norm(&format!("{p}.post_feedforward_layernorm.weight"), 1., post)?,
        })
    }
}

impl Decoder {
    /// Load the text arrays, checking all required headers before reading any payload.
    /// Use [`crate::check_tensor_names`] separately to check a whole checkpoint for
    /// extra names. [`TensorSource`] cannot enumerate tensors.
    ///
    /// # Errors
    ///
    /// Rejects invalid f32 settings, insufficient [payload budget](MuseGlimmerConfig::cpu_weight_bytes),
    /// missing headers, wrong types or shapes, missing raw BF16 data and non-finite weights.
    pub fn load(
        config: MuseGlimmerConfig,
        source: &mut dyn TensorSource,
        max_bytes: usize,
    ) -> Result<Self> {
        let t = &config.text;
        for &x in [
            t.rms_norm_eps,
            t.post_norm_eps,
            t.qk_scale_factor,
            t.output_multiplier,
            t.final_logit_softcapping,
        ]
        .iter()
        .chain(config.layer_rope_theta().iter().filter(|&&b| b > 0.))
        {
            if !(x as f32).is_finite() || x as f32 == 0. {
                return Err(error("setting out of f32 range"));
            }
        }
        let specs = text_tensors(&config);
        if weight_bytes(&specs)? > max_bytes {
            return Err(error("model exceeds CPU weight budget"));
        }
        let mut loader = Loader {
            source,
            remaining: BTreeMap::new(),
        };
        for s in &specs {
            if loader.source.tensor_shape(&s.name)?.as_deref() != Some(s.shape.as_slice())
                || loader.source.tensor_dtype(&s.name)?.as_deref() != Some(TensorSpec::DTYPE)
            {
                return Err(invalid(&s.name, "expected header shape or dtype missing"));
            }
            loader.remaining.insert(&s.name, &s.shape);
        }
        let model = Self {
            embedding: loader.read("model.language_model.embed_tokens.weight")?,
            layers: (0..config.text_layers().len())
                .map(|i| loader.layer(i, t))
                .collect::<Result<_>>()?,
            norm: loader.norm(
                "model.language_model.norm.weight",
                0.,
                t.rms_norm_eps as f32,
            )?,
            head: loader.read("lm_head.weight")?,
            config,
        };
        if let Some((name, _)) = loader.remaining.first_key_value() {
            return Err(invalid(name, "unconsumed tensor"));
        }
        Ok(model)
    }
}
