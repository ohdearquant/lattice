//! Check every required header before asking a source for any payload.

use std::collections::BTreeMap;

use lattice_compute::forward::cpu::weight_matrix::WeightMatrix;
use lattice_inference_core::InferenceError;
use lattice_weights::TensorSource;

use super::mamba::Mamba;
use super::moe::{Expert, Moe};
use super::{Attention, Decoder, Layer, Mixer, Result, error, product, sum};
use crate::{LayerKind, NemotronHConfig, StoredElement, TensorSpec, expected_tensors};

fn elements(shape: &[usize]) -> Result<usize> {
    shape.iter().copied().try_fold(1, product)
}

fn weight_bytes(specs: &[TensorSpec]) -> Result<usize> {
    specs.iter().try_fold(0, |total, t| {
        let bytes = if t.shape.len() == 2 { 2 } else { 4 };
        sum(total, product(elements(&t.shape)?, bytes)?)
    })
}

impl NemotronHConfig {
    /// CPU parameter payload in bytes. Matrices stay BF16 and all other arrays use f32.
    /// Excludes file mappings, metadata and allocator overhead.
    ///
    /// # Errors
    ///
    /// Returns an error if the size cannot be represented on this host.
    pub fn cpu_weight_bytes(&self) -> Result<usize> {
        weight_bytes(&expected_tensors(self))
    }
}

fn invalid(name: &str, reason: &str) -> InferenceError {
    InferenceError::InvalidSafetensors(format!("Nemotron-H {name}: {reason}"))
}

struct Loader<'a> {
    source: &'a mut dyn TensorSource,
    remaining: BTreeMap<&'a str, &'a [usize]>,
}

impl Loader<'_> {
    fn check<T>(&mut self, name: &str, data: Vec<T>, shape: &[usize]) -> Result<Vec<T>> {
        let expected = self
            .remaining
            .remove(name)
            .ok_or_else(|| invalid(name, "unexpected read"))?;
        if shape != expected || data.len() != elements(expected)? {
            return Err(invalid(
                name,
                "payload shape or length differs from inventory",
            ));
        }
        Ok(data)
    }

    fn matrix(&mut self, name: &str) -> Result<WeightMatrix> {
        let (bits, shape) = self
            .source
            .get_bf16_bits_owned(name)?
            .ok_or_else(|| invalid(name, "BF16 bits unavailable"))?;
        if bits.iter().any(|&b| b & 0x7f80 == 0x7f80) {
            return Err(invalid(name, "non-finite matrix"));
        }
        Ok(WeightMatrix::Bf16(self.check(name, bits, &shape)?))
    }

    fn values(&mut self, name: &str) -> Result<Vec<f32>> {
        let (data, shape) = self.source.get_f32_tensor_owned(name)?;
        if data.iter().any(|x| !x.is_finite()) {
            return Err(invalid(name, "non-finite value"));
        }
        self.check(name, data, &shape)
    }

    fn expert(&mut self, prefix: &str) -> Result<Expert> {
        Ok(Expert {
            up: self.matrix(&format!("{prefix}.up_proj.weight"))?,
            down: self.matrix(&format!("{prefix}.down_proj.weight"))?,
        })
    }

    fn layer(&mut self, i: usize, kind: LayerKind, experts: usize) -> Result<Layer> {
        let norm = self.values(&format!("backbone.layers.{i}.norm.weight"))?;
        let p = format!("backbone.layers.{i}.mixer");
        let mixer = match kind {
            LayerKind::Mamba => {
                let name = format!("{p}.A_log");
                let mut a = self.values(&name)?;
                for v in &mut a {
                    *v = -v.exp();
                    if !v.is_finite() {
                        return Err(invalid(&name, "decay coefficient overflows"));
                    }
                }
                Mixer::Mamba(Mamba {
                    input: self.matrix(&format!("{p}.in_proj.weight"))?,
                    kernel: self.values(&format!("{p}.conv1d.weight"))?,
                    bias: self.values(&format!("{p}.conv1d.bias"))?,
                    a,
                    skip: self.values(&format!("{p}.D"))?,
                    dt_bias: self.values(&format!("{p}.dt_bias"))?,
                    norm: self.values(&format!("{p}.norm.weight"))?,
                    output: self.matrix(&format!("{p}.out_proj.weight"))?,
                })
            }
            LayerKind::Attention => Mixer::Attention(Attention {
                q: self.matrix(&format!("{p}.q_proj.weight"))?,
                k: self.matrix(&format!("{p}.k_proj.weight"))?,
                v: self.matrix(&format!("{p}.v_proj.weight"))?,
                o: self.matrix(&format!("{p}.o_proj.weight"))?,
            }),
            LayerKind::Moe => Mixer::Moe(Moe {
                gate: self.matrix(&format!("{p}.gate.weight"))?,
                correction: self.values(&format!("{p}.gate.e_score_correction_bias"))?,
                shared: self.expert(&format!("{p}.shared_experts"))?,
                routed: (0..experts)
                    .map(|j| self.expert(&format!("{p}.experts.{j}")))
                    .collect::<Result<_>>()?,
            }),
        };
        Ok(Layer { norm, mixer })
    }
}

impl Decoder {
    /// Read all required tensors once, retaining raw BF16 matrices. See
    /// [`NemotronHConfig::cpu_weight_bytes`] for the scope of the byte limit.
    /// Use [`crate::check_tensor_names`] on the shard inventory to reject extra names,
    /// which a [`TensorSource`] cannot enumerate.
    ///
    /// # Errors
    ///
    /// Rejects an insufficient budget, missing or inconsistent shapes or types,
    /// sources unable to provide BF16 bits, invalid lengths and non-finite values.
    pub fn load(
        config: NemotronHConfig,
        source: &mut dyn TensorSource,
        max_bytes: usize,
    ) -> Result<Self> {
        let specs = expected_tensors(&config);
        if weight_bytes(&specs)? > max_bytes {
            return Err(error("model exceeds CPU weight budget"));
        }
        let mut loader = Loader {
            source,
            remaining: BTreeMap::new(),
        };
        for t in &specs {
            let dtype = match t.element {
                StoredElement::Bf16 => "BF16",
                StoredElement::F32 => "F32",
            };
            if loader.source.tensor_shape(&t.name)?.as_deref() != Some(t.shape.as_slice())
                || loader.source.tensor_dtype(&t.name)?.as_deref() != Some(dtype)
            {
                return Err(invalid(&t.name, "expected header shape or dtype missing"));
            }
            loader.remaining.insert(&t.name, &t.shape);
        }
        let model = Self {
            embedding: loader.matrix("backbone.embeddings.weight")?,
            head: loader.matrix("lm_head.weight")?,
            norm: loader.values("backbone.norm_f.weight")?,
            layers: config
                .layers()
                .iter()
                .enumerate()
                .map(|(i, &kind)| loader.layer(i, kind, config.raw.n_routed_experts))
                .collect::<Result<_>>()?,
            config,
        };
        if let Some((name, _)) = loader.remaining.first_key_value() {
            return Err(invalid(name, "unconsumed tensor"));
        }
        Ok(model)
    }
}
