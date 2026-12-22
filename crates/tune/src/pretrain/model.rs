//! The pre-training decoder, its loss and the gradient of every weight.
//!
//! A token table feeds full-attention blocks, then a final `1 + gamma` norm and a head
//! tied to the table. The tensors carry the Qwen3.5 checkpoint names, so the flat
//! plane maps one to one onto the named tensors of a checkpoint. A window's tokens
//! sit at positions 0 to n - 1. [`PretrainModel::loss_and_grad`] returns the loss
//! summed over the scored rows and the raw gradient plane, which
//! [`GradAccumulator`](super::grad::GradAccumulator) divides once per update. The
//! table's gradient is the head's, summed over the scored rows, then the lookup's,
//! added one position at a time in position order.

use std::ops::Range;

use lattice_backward::block::{
    BlockCache, BlockShape, BlockWeights, RopeTable, block_backward, block_forward,
};
use lattice_backward::seq::{SeqError, Tile, chunked_cross_entropy, chunked_row_nll};

use super::adamw::{DecayGroup, OptimError, ParamLayout};
use super::init::{InitError, NormParam, TensorInit, init_tensors, residual_std};

/// The token table, which is also the tied head.
pub const EMBED: &str = "model.embed_tokens.weight";
/// The final norm scale.
pub const FINAL_NORM: &str = "model.norm.weight";

/// The tensors of block `i`, named `model.layers.{i}.` followed by each entry, in the
/// order of [`BlockWeights`]' fields.
pub const BLOCK_TENSORS: [&str; 11] = [
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];

/// Why the model refused a call.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ModelError {
    /// A sequence pass refused its inputs.
    #[error(transparent)]
    Seq(#[from] SeqError),
    /// The parameter layout refused the plane or the tensors.
    #[error(transparent)]
    Optim(#[from] OptimError),
    /// The initialization refused its settings.
    #[error(transparent)]
    Init(#[from] InitError),
    /// A token outside the vocabulary.
    #[error("position {position} holds token {id}, outside a vocabulary of {vocab}")]
    Token {
        /// The position in the window.
        position: usize,
        /// The token.
        id: u32,
        /// The vocabulary size.
        vocab: usize,
    },
    /// A window that is empty or longer than the context.
    #[error("a window of {rows} tokens, the context holds 1 to {context}")]
    Window {
        /// The window length.
        rows: usize,
        /// The context length.
        context: usize,
    },
    /// A shape that cannot form a model.
    #[error("{0}")]
    Shape(&'static str),
}

/// The dimensions of the decoder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelShape {
    /// Tokens in the vocabulary.
    pub vocab: usize,
    /// Blocks, all full attention.
    pub layers: usize,
    /// The shape of every block.
    pub block: BlockShape,
    /// The longest window.
    pub context: usize,
    /// The rotary base.
    pub theta: f64,
}

impl ModelShape {
    /// The proposed first model: 8,192 tokens, ten blocks of width 256, four query and
    /// two key and value heads of width 64 with a quarter of each rotated, a SwiGLU
    /// width of 704 and a context of 1,024, 10,131,968 parameters in all.
    pub const ADR112: Self = Self {
        vocab: 8192,
        layers: 10,
        block: BlockShape {
            dim: 256,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 64,
            rope_dim: 16,
            ffn: 704,
            eps: 1e-6,
        },
        context: 1024,
        theta: 1e7,
    };

    /// Every tensor with its row-major shape and decay group: the matrices, the table
    /// included, take weight decay and the norm scales take none.
    pub fn tensors(&self) -> Result<Vec<(String, Vec<usize>, DecayGroup)>, ModelError> {
        let b = &self.block;
        let q_dim = b
            .q_heads
            .checked_mul(b.head_dim)
            .ok_or(SeqError::Overflow)?;
        let kv_dim = b
            .kv_heads
            .checked_mul(b.head_dim)
            .ok_or(SeqError::Overflow)?;
        let q_gate = q_dim.checked_mul(2).ok_or(SeqError::Overflow)?;
        let shapes: [(Vec<usize>, DecayGroup); BLOCK_TENSORS.len()] = [
            (vec![b.dim], DecayGroup::NoDecay),
            (vec![q_gate, b.dim], DecayGroup::Decay),
            (vec![kv_dim, b.dim], DecayGroup::Decay),
            (vec![kv_dim, b.dim], DecayGroup::Decay),
            (vec![b.dim, q_dim], DecayGroup::Decay),
            (vec![b.head_dim], DecayGroup::NoDecay),
            (vec![b.head_dim], DecayGroup::NoDecay),
            (vec![b.dim], DecayGroup::NoDecay),
            (vec![b.ffn, b.dim], DecayGroup::Decay),
            (vec![b.ffn, b.dim], DecayGroup::Decay),
            (vec![b.dim, b.ffn], DecayGroup::Decay),
        ];
        let mut out = Vec::with_capacity(2 + self.layers.saturating_mul(BLOCK_TENSORS.len()));
        out.push((EMBED.to_owned(), vec![self.vocab, b.dim], DecayGroup::Decay));
        out.push((FINAL_NORM.to_owned(), vec![b.dim], DecayGroup::NoDecay));
        for layer in 0..self.layers {
            for (suffix, (shape, decay)) in BLOCK_TENSORS.iter().zip(&shapes) {
                out.push((block_name(layer, suffix), shape.clone(), *decay));
            }
        }
        Ok(out)
    }
}

fn block_name(layer: usize, suffix: &str) -> String {
    format!("model.layers.{layer}.{suffix}")
}

/// The loss and raw gradient of one window.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowGrad {
    /// The negative log-likelihood summed over the scored rows.
    pub nll_sum: f32,
    /// The scored rows.
    pub valid: u64,
    /// The gradient plane, summed over the scored rows, in layout order.
    pub grad: Vec<f32>,
}

/// The decoder over a flat parameter plane laid out by name.
#[derive(Debug, Clone)]
pub struct PretrainModel {
    shape: ModelShape,
    layout: ParamLayout,
    rope: RopeTable,
    embed: Range<usize>,
    final_norm: Range<usize>,
    blocks: Vec<[Range<usize>; BLOCK_TENSORS.len()]>,
}

struct Forward<'p> {
    caches: Vec<BlockCache<'p>>,
    last: Vec<f32>,
    normed: Vec<f32>,
    inv: Vec<f32>,
}

impl PretrainModel {
    /// The model of `shape`, with its layout and rotary table.
    pub fn new(shape: ModelShape) -> Result<Self, ModelError> {
        if shape.vocab == 0 || shape.layers == 0 || shape.context == 0 {
            return Err(ModelError::Shape(
                "the vocabulary, the layer count and the context must be positive",
            ));
        }
        let layout = ParamLayout::new(shape.tensors()?)?;
        let rope = RopeTable::new(shape.block.rope_dim, shape.context, shape.theta)?;
        let find = |name: &str| -> Result<Range<usize>, ModelError> {
            layout
                .tensors()
                .iter()
                .find(|slot| slot.name == name)
                .map(|slot| slot.offset..slot.offset + slot.len)
                .ok_or(ModelError::Shape("a tensor is missing from the layout"))
        };
        let embed = find(EMBED)?;
        let final_norm = find(FINAL_NORM)?;
        let mut blocks = Vec::with_capacity(shape.layers);
        for layer in 0..shape.layers {
            let mut ranges: [Range<usize>; BLOCK_TENSORS.len()] = Default::default();
            for (range, suffix) in ranges.iter_mut().zip(BLOCK_TENSORS) {
                *range = find(&block_name(layer, suffix))?;
            }
            blocks.push(ranges);
        }
        Ok(Self {
            shape,
            layout,
            rope,
            embed,
            final_norm,
            blocks,
        })
    }

    /// The dimensions.
    pub fn shape(&self) -> &ModelShape {
        &self.shape
    }

    /// The parameter layout.
    pub fn layout(&self) -> &ParamLayout {
        &self.layout
    }

    /// The initial plane under run seed `seed`: normal samples with standard deviation
    /// `std` for the table and the projections, `std / sqrt(2 layers)` for the output
    /// and down projections, and the identity for every norm scale.
    pub fn init(&self, seed: u64, std: f64) -> Result<Vec<f32>, ModelError> {
        let layers = u32::try_from(self.shape.layers)
            .map_err(|_| ModelError::Shape("the layer count overflows u32"))?;
        let residual = residual_std(std, layers)?;
        let mut specs = Vec::with_capacity(self.layout.tensors().len());
        for slot in self.layout.tensors() {
            let init = if slot.decay == DecayGroup::NoDecay {
                TensorInit::Norm(NormParam::OnePlusGamma)
            } else if slot.name.ends_with("self_attn.o_proj.weight")
                || slot.name.ends_with("mlp.down_proj.weight")
            {
                TensorInit::Normal { std: residual }
            } else {
                TensorInit::Normal { std }
            };
            specs.push((slot.name.as_str(), slot.len, init));
        }
        let values = init_tensors(seed, &specs)?;
        let named: Vec<(&str, &[f32])> = values
            .iter()
            .map(|(name, plane)| (name.as_str(), plane.as_slice()))
            .collect();
        Ok(self.layout.flatten(&named)?)
    }

    fn block_weights<'p>(&self, params: &'p [f32], layer: usize) -> BlockWeights<'p> {
        let r = &self.blocks[layer];
        BlockWeights {
            attn_norm: &params[r[0].clone()],
            q_gate: &params[r[1].clone()],
            k: &params[r[2].clone()],
            v: &params[r[3].clone()],
            o: &params[r[4].clone()],
            q_norm: &params[r[5].clone()],
            k_norm: &params[r[6].clone()],
            ffn_norm: &params[r[7].clone()],
            gate: &params[r[8].clone()],
            up: &params[r[9].clone()],
            down: &params[r[10].clone()],
        }
    }

    fn forward<'p>(&self, params: &'p [f32], ids: &[u32]) -> Result<Forward<'p>, ModelError> {
        let expected = self.layout.scalars();
        if params.len() != expected {
            return Err(OptimError::PlaneLength {
                expected,
                found: params.len(),
            }
            .into());
        }
        let rows = ids.len();
        if rows == 0 || rows > self.shape.context {
            return Err(ModelError::Window {
                rows,
                context: self.shape.context,
            });
        }
        let dim = self.shape.block.dim;
        let table = &params[self.embed.clone()];
        let mut x = Vec::with_capacity(rows * dim);
        for (position, &id) in ids.iter().enumerate() {
            let row = id as usize;
            if row >= self.shape.vocab {
                return Err(ModelError::Token {
                    position,
                    id,
                    vocab: self.shape.vocab,
                });
            }
            x.extend_from_slice(&table[row * dim..(row + 1) * dim]);
        }
        let mut caches = Vec::with_capacity(self.shape.layers);
        for layer in 0..self.shape.layers {
            let (y, cache) = block_forward(
                &x,
                rows,
                &self.shape.block,
                &self.block_weights(params, layer),
                &self.rope,
            )?;
            caches.push(cache);
            x = y;
        }
        // The final norm uses the block's 1 + gamma convention and f32 product order.
        let gamma = &params[self.final_norm.clone()];
        let mut normed = Vec::with_capacity(x.len());
        let mut inv = Vec::with_capacity(rows);
        for row in x.chunks_exact(dim) {
            let sq = row.iter().fold(0.0, |sum, &v| sum + v * v);
            let scale = 1.0 / (sq / dim as f32 + self.shape.block.eps).sqrt();
            inv.push(scale);
            normed.extend(
                row.iter()
                    .zip(gamma)
                    .map(|(&v, &g)| v * ((1.0 + g) * scale)),
            );
        }
        Ok(Forward {
            caches,
            last: x,
            normed,
            inv,
        })
    }

    /// The final normed hidden states of the window `ids`, `[rows, dim]`; the logits
    /// are their products with the table's rows.
    pub fn final_hidden(&self, params: &[f32], ids: &[u32]) -> Result<Vec<f32>, ModelError> {
        Ok(self.forward(params, ids)?.normed)
    }

    /// The scored rows of this window and their losses from the tied head, without backpropagation.
    pub fn row_nll(
        &self,
        params: &[f32],
        ids: &[u32],
        targets: &[u32],
        mask: &[bool],
        tile: Tile,
    ) -> Result<Vec<(usize, f32)>, ModelError> {
        let hidden = self.final_hidden(params, ids)?;
        Ok(chunked_row_nll(
            &hidden,
            &params[self.embed.clone()],
            targets,
            mask,
            ids.len(),
            self.shape.block.dim,
            self.shape.vocab,
            tile,
        )?)
    }

    /// The loss of the window `ids` against `targets` on the rows `mask` scores, and
    /// the gradient of every weight, both summed over the scored rows. The head runs
    /// one `tile` of rows and vocabulary at a time.
    pub fn loss_and_grad(
        &self,
        params: &[f32],
        ids: &[u32],
        targets: &[u32],
        mask: &[bool],
        tile: Tile,
    ) -> Result<WindowGrad, ModelError> {
        let rows = ids.len();
        for (what, found) in [("targets", targets.len()), ("mask", mask.len())] {
            if found != rows {
                return Err(SeqError::Length {
                    what,
                    expected: rows,
                    found,
                }
                .into());
            }
        }
        let forward = self.forward(params, ids)?;
        let dim = self.shape.block.dim;
        let head = chunked_cross_entropy(
            &forward.normed,
            &params[self.embed.clone()],
            targets,
            mask,
            rows,
            dim,
            self.shape.vocab,
            tile,
        )?;
        let mut grad = vec![0.0f32; self.layout.scalars()];
        let gamma = &params[self.final_norm.clone()];
        let d_final = &mut grad[self.final_norm.clone()];
        let mut dx = head.d_h;
        for ((x, dy), &scale) in forward
            .last
            .chunks_exact(dim)
            .zip(dx.chunks_exact_mut(dim))
            .zip(&forward.inv)
        {
            let mut dot = 0.0;
            for j in 0..dim {
                dot += dy[j] * (1.0 + gamma[j]) * x[j];
            }
            let coeff = scale * scale * dot / dim as f32;
            for j in 0..dim {
                // Reuse the head gradient and keep the block's addition to positive zero.
                let g = std::mem::take(&mut dy[j]);
                d_final[j] += g * x[j] * scale;
                dy[j] += scale * ((1.0 + gamma[j]) * g - x[j] * coeff);
            }
        }
        for layer in (0..self.shape.layers).rev() {
            let (d_in, g) =
                block_backward(&dx, &forward.caches[layer], &self.shape.block, &self.rope)?;
            let parts: [_; BLOCK_TENSORS.len()] = [
                &g.attn_norm,
                &g.q_gate,
                &g.k,
                &g.v,
                &g.o,
                &g.q_norm,
                &g.k_norm,
                &g.ffn_norm,
                &g.gate,
                &g.up,
                &g.down,
            ];
            for (range, part) in self.blocks[layer].iter().zip(parts) {
                grad[range.clone()].copy_from_slice(part);
            }
            dx = d_in;
        }
        let table = &mut grad[self.embed.clone()];
        table.copy_from_slice(&head.d_w);
        for (position, &id) in ids.iter().enumerate() {
            let row = id as usize * dim;
            for (total, &value) in table[row..row + dim]
                .iter_mut()
                .zip(&dx[position * dim..(position + 1) * dim])
            {
                *total += value;
            }
        }
        Ok(WindowGrad {
            nll_sum: head.nll_sum,
            valid: head.valid,
            grad,
        })
    }
}

#[cfg(test)]
pub(super) mod tests;
