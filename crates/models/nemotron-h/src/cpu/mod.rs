//! One-token CPU reference for Cascade 3 (ADR-125, step 2).
//!
//! A [`Decoder`] owns immutable weights. Each [`Sequence`] owns its history and
//! scratch for a caller-selected context length. Prompt and decode use the same loop.

mod load;
mod mamba;
mod moe;
#[cfg(test)]
pub(crate) mod tests;

use lattice_compute::attention::{decode::decode_attention, gqa::GqaConfig};
use lattice_compute::forward::cpu::{
    bf16_matmul::Bf16MatmulScratch, rms_norm, weight_matrix::WeightMatrix,
};
use lattice_inference_core::InferenceError;

use self::mamba::Mamba;
use self::moe::{Choice, Moe};
use crate::{LayerKind, NemotronHConfig, config::Raw};

type Result<T> = std::result::Result<T, InferenceError>;

fn error(message: &str) -> InferenceError {
    InferenceError::Inference(format!("Nemotron-H CPU: {message}"))
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| error("size overflow"))
}

fn sum(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| error("size overflow"))
}

fn zeroes<T: Default + Clone>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| error("sequence allocation failed"))?;
    v.resize(n, T::default());
    Ok(v)
}

fn project(w: &WeightMatrix, input: &[f32], out: &mut [f32]) {
    // A one-row product widens directly in the dot product and needs no tile.
    let n = out.len();
    w.matmul_bt(input, out, 1, input.len(), n, &mut Bf16MatmulScratch::new());
}

fn gqa(c: &Raw) -> GqaConfig {
    GqaConfig {
        num_heads: c.num_attention_heads,
        num_kv_heads: c.num_key_value_heads,
        head_dim: c.head_dim,
    }
}

struct Attention {
    q: WeightMatrix,
    k: WeightMatrix,
    v: WeightMatrix,
    o: WeightMatrix,
}

impl Attention {
    fn apply(
        &self,
        cfg: GqaConfig,
        pos: usize,
        kv: &mut [f32],
        input: &[f32],
        out: &mut [f32],
        work: &mut [f32],
    ) {
        // Nemotron-H uses no position embeddings (arXiv:2504.03624, p. 4).
        // The published rope_theta and partial_rotary_factor are read but unused.
        let (keys, values) = kv.split_at_mut(kv.len() / 2);
        let start = pos * cfg.kv_dim();
        let end = start + cfg.kv_dim();
        let (query, work) = work.split_at_mut(cfg.q_dim());
        let (context, scores) = work.split_at_mut(cfg.q_dim());
        project(&self.q, input, query);
        project(&self.k, input, &mut keys[start..end]);
        project(&self.v, input, &mut values[start..end]);
        decode_attention(
            query,
            &keys[..end],
            &values[..end],
            context,
            scores,
            pos + 1,
            cfg,
            pos + 1,
        );
        project(&self.o, context, out);
    }
}

enum Mixer {
    Mamba(Mamba),
    Attention(Attention),
    Moe(Moe),
}

struct Layer {
    norm: Vec<f32>,
    mixer: Mixer,
}

/// Immutable weights for one model, shared by borrowing it from each sequence.
pub struct Decoder {
    config: NemotronHConfig,
    embedding: WeightMatrix,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    head: WeightMatrix,
}

#[derive(Default)]
struct Layout {
    state: usize,
    conv: usize,
    kv: usize,
    work: usize,
    choices: usize,
    state_per_layer: usize,
    conv_per_layer: usize,
    kv_per_layer: usize,
}

impl Layout {
    fn new(cfg: &NemotronHConfig, capacity: usize) -> Result<Self> {
        if !(1..=cfg.max_position_embeddings()).contains(&capacity) {
            return Err(error("invalid context capacity"));
        }
        let c = &cfg.raw;
        let h = cfg.hidden_size();
        let mut l = Self::default();
        for kind in cfg.layers() {
            let work = match kind {
                LayerKind::Mamba => {
                    let width = cfg.mamba_width();
                    let channels = width + 2 * c.n_groups * c.ssm_state_size;
                    l.state_per_layer = product(width, c.ssm_state_size)?;
                    l.conv_per_layer = product(channels, c.conv_kernel - 1)?;
                    l.state = sum(l.state, l.state_per_layer)?;
                    l.conv = sum(l.conv, l.conv_per_layer)?;
                    width + channels + c.mamba_num_heads
                }
                LayerKind::Attention => {
                    let q = gqa(c);
                    l.kv_per_layer = product(2 * q.kv_dim(), capacity)?;
                    l.kv = sum(l.kv, l.kv_per_layer)?;
                    sum(2 * q.q_dim(), product(q.num_heads, capacity)?)?
                }
                LayerKind::Moe => {
                    l.choices = c.n_routed_experts + c.n_group;
                    c.n_routed_experts
                        + h
                        + c.moe_intermediate_size
                            .max(c.moe_shared_expert_intermediate_size)
                }
            };
            l.work = l.work.max(work);
        }
        l.work = sum(l.work, 3 * h)?;
        Ok(l)
    }

    fn bytes(&self, vocab: usize) -> Result<usize> {
        let floats = [self.state, self.conv, self.kv, self.work]
            .into_iter()
            .try_fold(vocab, sum)?;
        sum(
            product(floats, size_of::<f32>())?,
            product(self.choices, size_of::<Choice>())?,
        )
    }
}

impl NemotronHConfig {
    /// Bytes of sequence buffers for the requested capacity, including scratch and logits.
    ///
    /// # Errors
    ///
    /// Rejects an empty or excessive context and unrepresentable sizes.
    pub fn cpu_sequence_bytes(&self, capacity: usize) -> Result<usize> {
        Layout::new(self, capacity)?.bytes(self.vocab_size())
    }
}

impl Decoder {
    /// Configuration used to validate the checkpoint.
    pub fn config(&self) -> &NemotronHConfig {
        &self.config
    }

    /// Start an independent history with room for `capacity` input tokens.
    /// The byte limit covers the buffers counted by [`NemotronHConfig::cpu_sequence_bytes`].
    ///
    /// # Errors
    ///
    /// Rejects invalid sizes and insufficient budgets before allocating the buffers.
    /// Reports allocation failures.
    pub fn sequence(&self, capacity: usize, max_bytes: usize) -> Result<Sequence<'_>> {
        let layout = Layout::new(&self.config, capacity)?;
        if layout.bytes(self.config.vocab_size())? > max_bytes {
            return Err(error("sequence exceeds CPU buffer budget"));
        }
        Ok(Sequence {
            decoder: self,
            capacity,
            position: 0,
            state: zeroes(layout.state)?,
            conv: zeroes(layout.conv)?,
            kv: zeroes(layout.kv)?,
            choices: zeroes(layout.choices)?,
            work: zeroes(layout.work)?,
            logits: zeroes(self.config.vocab_size())?,
            layout,
        })
    }
}

/// One caller's f32 recurrence, depthwise convolution history and attention cache.
pub struct Sequence<'a> {
    decoder: &'a Decoder,
    capacity: usize,
    position: usize,
    layout: Layout,
    state: Vec<f32>,
    conv: Vec<f32>,
    kv: Vec<f32>,
    choices: Vec<Choice>,
    work: Vec<f32>,
    logits: Vec<f32>,
}

fn segment(data: &mut [f32], layer: usize, stride: usize) -> &mut [f32] {
    &mut data[layer * stride..(layer + 1) * stride]
}

impl Sequence<'_> {
    /// Number of tokens already consumed.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Clear all three histories and reuse the allocation.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.conv.fill(0.0);
        if self.layout.kv_per_layer != 0 {
            let used = self.position * gqa(&self.decoder.config.raw).kv_dim();
            for bank in self.kv.chunks_exact_mut(self.layout.kv_per_layer / 2) {
                bank[..used].fill(0.0);
            }
        }
        self.position = 0;
    }

    /// Consume one id and borrow the next-token logits.
    ///
    /// # Errors
    ///
    /// As for [`Self::prefill`].
    pub fn step(&mut self, token: u32) -> Result<&[f32]> {
        self.prefill(std::slice::from_ref(&token))
    }

    /// Consume a nonempty prompt or continuation. Only its final row needs the vocabulary projection.
    ///
    /// # Errors
    ///
    /// An invalid id, empty input or context overflow leaves the history unchanged.
    /// A non-finite layer output or logit clears the history.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.run(tokens, |_, _, _, _| {})
    }

    fn run(
        &mut self,
        tokens: &[u32],
        mut visit: impl FnMut(usize, usize, &[f32], &[Choice]),
    ) -> Result<&[f32]> {
        let d = self.decoder;
        let cfg = &d.config;
        let c = &cfg.raw;
        if tokens.is_empty() || tokens.len() > self.capacity - self.position {
            return Err(error("empty input or insufficient context"));
        }
        if tokens.iter().any(|&id| id as usize >= cfg.vocab_size()) {
            return Err(error("token outside vocabulary"));
        }
        let h = cfg.hidden_size();
        let (hidden, work) = self.work.split_at_mut(h);
        let (input, work) = work.split_at_mut(h);
        let (delta, work) = work.split_at_mut(h);
        for &id in tokens {
            let pos = self.position;
            self.position += 1;
            d.embedding.copy_row_into(id as usize, hidden);
            let (mut m, mut a) = (0, 0);
            for (i, layer) in d.layers.iter().enumerate() {
                input.copy_from_slice(hidden);
                rms_norm(input, &layer.norm, h, c.layer_norm_epsilon);
                let mut selected: &[Choice] = &[];
                match &layer.mixer {
                    Mixer::Attention(attn) => {
                        let kv = segment(&mut self.kv, a, self.layout.kv_per_layer);
                        attn.apply(gqa(c), pos, kv, input, delta, work);
                        a += 1;
                    }
                    Mixer::Mamba(mixer) => {
                        let state = segment(&mut self.state, m, self.layout.state_per_layer);
                        let history = segment(&mut self.conv, m, self.layout.conv_per_layer);
                        mixer.apply(c, input, delta, work, state, history);
                        m += 1;
                    }
                    Mixer::Moe(moe) => {
                        selected = moe.apply(c, input, delta, work, &mut self.choices);
                    }
                }
                for (v, &change) in hidden.iter_mut().zip(delta.iter()) {
                    *v += change;
                }
                if hidden.iter().any(|x| !x.is_finite()) {
                    self.reset();
                    return Err(error("non-finite layer output"));
                }
                visit(pos, i, hidden, selected);
            }
        }
        rms_norm(hidden, &d.norm, h, c.layer_norm_epsilon);
        project(&d.head, hidden, &mut self.logits);
        if self.logits.iter().any(|x| !x.is_finite()) {
            self.reset();
            return Err(error("non-finite logits"));
        }
        Ok(&self.logits)
    }
}
