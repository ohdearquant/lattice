//! Text-only CPU reference for ADR-126. All sequences borrow the same BF16 weights.
//! Attention, including the histories, and all normalizations use f32.

mod attention;
mod load;
#[cfg(test)]
mod tests;

use lattice_inference_core::InferenceError;
use lattice_weights::half_bits::bf16_bits_to_f32 as widen;

use self::attention::SelfAttention;
use crate::{Attention, MuseGlimmerConfig, config::Text};

type Result<T> = std::result::Result<T, InferenceError>;

fn error(reason: &str) -> InferenceError {
    InferenceError::Inference(format!("Muse-Glimmer CPU: {reason}"))
}

fn zeroes(len: usize) -> Result<Vec<f32>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| error("sequence allocation failed"))?;
    data.resize(len, 0.);
    Ok(data)
}

fn project(weight: &[u16], input: &[f32], output: &mut [f32]) -> Result<()> {
    for (dst, row) in output.iter_mut().zip(weight.chunks_exact(input.len())) {
        *dst = row.iter().zip(input).map(|(&w, &x)| widen(w) * x).sum();
        if !dst.is_finite() {
            return Err(error("non-finite projection"));
        }
    }
    Ok(())
}

fn normalize(x: &mut [f32], eps: f32) -> Result<()> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = (mean + eps).sqrt().recip();
    if !inv.is_finite() || inv == 0. {
        return Err(error("invalid RMS"));
    }
    for v in x {
        *v *= inv;
    }
    Ok(())
}

struct Norm {
    weight: Vec<u16>,
    offset: f32,
    eps: f32,
}

impl Norm {
    fn apply(&self, row: &mut [f32]) -> Result<()> {
        normalize(row, self.eps)?;
        for (v, &w) in row.iter_mut().zip(&self.weight) {
            *v *= self.offset + widen(w);
        }
        Ok(())
    }

    fn add(&self, row: &mut [f32], hidden: &mut [f32]) -> Result<()> {
        self.apply(row)?;
        for (x, change) in hidden.iter_mut().zip(row) {
            *x += *change;
            if !x.is_finite() {
                return Err(error("non-finite layer output"));
            }
        }
        Ok(())
    }
}

struct Layer {
    input: Norm,
    attention: SelfAttention,
    post_attention: Norm,
    pre_ff: Norm,
    gate: Vec<u16>,
    up: Vec<u16>,
    down: Vec<u16>,
    post_ff: Norm,
}

impl Layer {
    fn feed_forward(&self, hidden: &mut [f32], row: &mut [f32], work: &mut [f32]) -> Result<()> {
        row.copy_from_slice(hidden);
        self.pre_ff.apply(row)?;
        let width = self.up.len() / row.len();
        let (gate, up) = work[..2 * width].split_at_mut(width);
        project(&self.gate, row, gate)?;
        project(&self.up, row, up)?;
        for (g, u) in gate.iter_mut().zip(up) {
            *g = *g / (1. + (-*g).exp()) * *u;
        }
        project(&self.down, gate, row)?;
        self.post_ff.add(row, hidden)
    }
}

/// Immutable text weights for any number of independent sequences.
pub struct Decoder {
    config: MuseGlimmerConfig,
    embedding: Vec<u16>,
    layers: Vec<Layer>,
    norm: Norm,
    head: Vec<u16>,
}

fn sliding(kind: Attention) -> bool {
    kind == Attention::Sliding
}

fn positions(cfg: &MuseGlimmerConfig, kind: Attention, capacity: usize) -> usize {
    if sliding(kind) {
        capacity.min(cfg.sliding_window())
    } else {
        capacity
    }
}

fn bank_width(t: &Text) -> usize {
    t.num_key_value_heads * t.head_dim
}

struct Layout {
    kv: usize,
    work: usize,
    pairs: usize,
}

impl Layout {
    fn new(cfg: &MuseGlimmerConfig, capacity: usize) -> Result<Self> {
        if !(1..=cfg.max_position_embeddings()).contains(&capacity) {
            return Err(error("invalid context capacity"));
        }
        let t = &cfg.text;
        let mut kv = 0usize;
        let mut longest = 0;
        let mut pairs = 0;
        for &kind in cfg.text_layers() {
            let len = positions(cfg, kind, capacity);
            kv = len
                .checked_mul(2 * bank_width(t))
                .and_then(|n| kv.checked_add(n))
                .ok_or_else(|| error("history size overflow"))?;
            longest = longest.max(len);
            if sliding(kind) {
                pairs = t.head_dim / 2;
            }
        }
        // Config bounds every width and the context at 2^24 or less.
        let attention = 2 * t.head_dim * t.num_attention_heads + longest;
        let work = 3 * pairs + 2 * t.hidden_size + attention.max(2 * t.intermediate_size);
        Ok(Self { kv, work, pairs })
    }

    fn bytes(&self, vocab: usize) -> Result<usize> {
        self.kv
            .checked_add(self.work + vocab)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| error("sequence size overflow"))
    }
}

impl MuseGlimmerConfig {
    /// Total bytes of f32 history, scratch and logits for one CPU sequence.
    ///
    /// # Errors
    ///
    /// Rejects zero capacity, lengths above the model limit and size overflow.
    pub fn cpu_sequence_bytes(&self, capacity: usize) -> Result<usize> {
        Layout::new(self, capacity)?.bytes(self.text.vocab_size)
    }
}

impl Decoder {
    /// Validated geometry of the loaded weights.
    pub fn config(&self) -> &MuseGlimmerConfig {
        &self.config
    }

    /// Allocate independent buffers for at most `capacity` input tokens.
    /// The budget covers the payload counted by [`MuseGlimmerConfig::cpu_sequence_bytes`].
    ///
    /// # Errors
    ///
    /// Rejects an invalid context, insufficient budget or allocation failure.
    pub fn sequence(&self, capacity: usize, max_bytes: usize) -> Result<Sequence<'_>> {
        let cfg = &self.config;
        let layout = Layout::new(cfg, capacity)?;
        if layout.bytes(cfg.text.vocab_size)? > max_bytes {
            return Err(error("sequence exceeds CPU buffer budget"));
        }
        let mut work = zeroes(layout.work)?;
        if layout.pairs != 0 {
            let base = cfg
                .layer_rope_theta()
                .iter()
                .copied()
                .find(|&b| b > 0.)
                .ok_or_else(|| error("missing rotary base"))? as f32;
            for (j, inv) in work[..layout.pairs].iter_mut().enumerate() {
                *inv = base.powf(j as f32 / layout.pairs as f32).recip();
                if !(capacity as f32 * *inv).is_finite() || *inv == 0. {
                    return Err(error("invalid rotary frequency"));
                }
            }
        }
        Ok(Sequence {
            decoder: self,
            capacity,
            position: 0,
            pairs: layout.pairs,
            kv: zeroes(layout.kv)?,
            work,
            logits: zeroes(cfg.text.vocab_size)?,
        })
    }
}

/// A caller's text history and reusable work buffers.
pub struct Sequence<'a> {
    decoder: &'a Decoder,
    capacity: usize,
    position: usize,
    pairs: usize,
    kv: Vec<f32>,
    work: Vec<f32>,
    logits: Vec<f32>,
}

impl Sequence<'_> {
    /// Number of tokens consumed since construction or reset.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Forget all tokens without reallocating. Old slots are overwritten before reuse.
    /// This does not erase memory.
    pub fn reset(&mut self) {
        self.position = 0;
    }

    /// Lowest id with the maximum capped logit, or `None` before the first input.
    pub fn greedy_id(&self) -> Option<u32> {
        if self.position == 0 {
            return None;
        }
        let mut best = 0;
        for (i, &score) in self.logits.iter().enumerate().skip(1) {
            if score > self.logits[best] {
                best = i;
            }
        }
        Some(best as u32)
    }

    /// Consume one token and borrow the next-token logits.
    ///
    /// # Errors
    ///
    /// As for [`Self::prefill`].
    pub fn step(&mut self, token: u32) -> Result<&[f32]> {
        self.prefill(std::slice::from_ref(&token))
    }

    /// Consume a prompt or continuation. Only its final token needs a vocabulary projection.
    ///
    /// # Errors
    ///
    /// Empty input, invalid ids and context overflow leave the history unchanged.
    /// A numerical error resets the sequence.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.run(tokens, |_, _, _| {})
    }

    fn run(&mut self, tokens: &[u32], visit: impl FnMut(usize, usize, &[f32])) -> Result<&[f32]> {
        if tokens.is_empty() || tokens.len() > self.capacity - self.position {
            return Err(error("empty input or insufficient context"));
        }
        if tokens.iter().any(|&id| id as usize >= self.logits.len()) {
            return Err(error("token outside vocabulary"));
        }
        if let Err(e) = self.forward(tokens, visit) {
            self.reset();
            return Err(e);
        }
        Ok(&self.logits)
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        mut visit: impl FnMut(usize, usize, &[f32]),
    ) -> Result<()> {
        let d = self.decoder;
        let cfg = &d.config;
        let t = &cfg.text;
        let h = t.hidden_size;
        let (inv, work) = self.work.split_at_mut(self.pairs);
        let (angles, work) = work.split_at_mut(2 * self.pairs);
        let (hidden, work) = work.split_at_mut(h);
        let (row, work) = work.split_at_mut(h);
        for &id in tokens {
            let pos = self.position;
            for (&freq, pair) in inv.iter().zip(angles.chunks_exact_mut(2)) {
                let (s, c) = (pos as f32 * freq).sin_cos();
                pair.copy_from_slice(&[s, c]);
            }
            let start = id as usize * h;
            for (x, &w) in hidden.iter_mut().zip(&d.embedding[start..start + h]) {
                *x = widen(w);
            }
            normalize(hidden, t.rms_norm_eps as f32)?;
            let mut history = self.kv.as_mut_slice();
            for (i, (layer, &kind)) in d.layers.iter().zip(cfg.text_layers()).enumerate() {
                let slots = positions(cfg, kind, self.capacity);
                let (bank, rest) = history.split_at_mut(2 * bank_width(t) * slots);
                history = rest;
                row.copy_from_slice(hidden);
                layer.input.apply(row)?;
                let rope = if sliding(kind) { &angles[..] } else { &[] };
                layer.attention.apply(t, pos, row, bank, rope, work)?;
                layer.post_attention.add(row, hidden)?;
                layer.feed_forward(hidden, row, work)?;
                visit(pos, i, hidden);
            }
            self.position += 1;
        }
        d.norm.apply(hidden)?;
        project(&d.head, hidden, &mut self.logits)?;
        let cap = t.final_logit_softcapping as f32;
        for x in &mut self.logits {
            let scaled = *x * t.output_multiplier as f32;
            if !scaled.is_finite() {
                return Err(error("non-finite scaled logit"));
            }
            *x = cap * (scaled / cap).tanh();
        }
        Ok(())
    }
}
