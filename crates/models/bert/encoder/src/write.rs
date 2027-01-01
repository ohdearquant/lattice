//! Writing a model file.

use crate::file::{Header, MAGIC, POSITIONS, ids_fit, resident, shape, widen};
use crate::tokenizer::Tokenizer;
use lattice_encoder::kernels::PANEL;
use std::io::{BufWriter, Error, ErrorKind, Result, Write};

/// What a model file holds. Matrices have one row for each output.
pub struct Parts<'a> {
    /// The name of the vector space. Files whose vectors cannot be compared need different names.
    pub space: &'a str,
    /// The files that this one is made from.
    pub sources: &'a str,
    /// What stands before a question.
    pub query_prefix: &'a str,
    /// What stands before a text to be found.
    pub passage_prefix: &'a str,
    /// Values in one vector.
    pub width: usize,
    /// Heads of the attention.
    pub heads: usize,
    /// Values between the two feed-forward matrices.
    pub feed_forward: usize,
    /// What the normalizations add to the variance.
    pub eps: f32,
    /// One row for each piece.
    pub words: &'a [f32],
    /// One row for each of the 512 positions, with the row of token type 0 added.
    pub positions: &'a [f32],
    /// Scale and shift of the normalization before the first layer.
    pub embedding_norm: [&'a [f32]; 2],
    /// The layers, first to last.
    pub layers: Vec<Layer<'a>>,
    /// The tables of the tokenizer.
    pub tokenizer: Tokenizer<'a>,
}

/// One layer.
pub struct Layer<'a> {
    /// Queries of all heads.
    pub query: Dense<'a>,
    /// Keys of all heads.
    pub key: Dense<'a>,
    /// Values of all heads.
    pub value: Dense<'a>,
    /// The matrix after the attention.
    pub output: Dense<'a>,
    /// Scale and shift of the normalization after the attention.
    pub attention_norm: [&'a [f32]; 2],
    /// The first feed-forward matrix.
    pub up: Dense<'a>,
    /// The second feed-forward matrix.
    pub down: Dense<'a>,
    /// Scale and shift of the normalization after the feed-forward matrices.
    pub output_norm: [&'a [f32]; 2],
}

/// A matrix and what is added to its product.
pub struct Dense<'a> {
    /// Outputs times inputs, row by row.
    pub weight: &'a [f32],
    /// One value for each output.
    pub bias: &'a [f32],
}

/// The weights in the order in which the forward pass reads them.
struct Weights {
    values: Vec<f32>,
    fit: bool,
}

impl Weights {
    fn norm(&mut self, norm: [&[f32]; 2], width: usize) {
        self.fit &= norm.iter().all(|values| values.len() == width);
        self.values.extend(norm.into_iter().flatten());
    }

    fn dense(&mut self, matrices: &[&Dense<'_>], inputs: usize, outputs: usize) {
        for matrix in matrices {
            self.fit &= matrix.weight.len() == inputs * outputs && matrix.bias.len() == outputs;
            for panel in matrix.weight.chunks(PANEL * inputs) {
                for input in 0..inputs {
                    self.values.extend(panel.iter().skip(input).step_by(inputs));
                }
            }
        }
        self.values
            .extend(matrices.iter().flat_map(|matrix| matrix.bias));
    }
}

fn numbers(out: &mut impl Write, values: &[u32]) -> Result<()> {
    values
        .iter()
        .try_for_each(|x| out.write_all(&x.to_le_bytes()))
}

fn floats(out: &mut impl Write, values: &[f32]) -> Result<()> {
    values
        .iter()
        .try_for_each(|x| out.write_all(&x.to_le_bytes()))
}

/// `x` in half precision, if that holds it without a change.
pub(crate) fn narrow(x: f32) -> Option<[u8; 2]> {
    let size = x.abs() * f32::from_bits((127 - 112) << 23);
    let half = (size.to_bits() >> 13) as u16;
    let bytes = (half | (x.to_bits() >> 16) as u16 & 0x8000).to_le_bytes();
    (half < 0x7c00 && widen(bytes).to_bits() == x.to_bits()).then_some(bytes)
}

fn halves(out: &mut impl Write, values: &[f32]) -> Result<()> {
    let inexact = || Error::new(ErrorKind::InvalidInput, "half precision changes a weight");
    values
        .iter()
        .try_for_each(|x| out.write_all(&narrow(*x).ok_or_else(inexact)?))
}

/// Writes one model file. The same parts give the same bytes on every machine.
///
/// # Errors
/// When the parts do not fit together, a table of the tokenizer is not in order, half precision
/// cannot hold a value of a matrix, a normalization or the word table, or `out` fails. Parts that
/// are refused leave `out` untouched.
pub fn write(parts: &Parts<'_>, out: &mut impl Write) -> Result<()> {
    let refused = |what| Error::new(ErrorKind::InvalidInput, what);
    let count = |size| u32::try_from(size).map_err(|_| refused("a table is too long"));
    let tokenizer = &parts.tokenizer;
    let names = [
        parts.space,
        parts.sources,
        parts.query_prefix,
        parts.passage_prefix,
    ];
    let added = tokenizer.added.iter().map(|(text, _)| text.as_str());
    let texts: Vec<&str> = names.into_iter().chain(added).collect();
    let ids: Vec<u32> = tokenizer.added.iter().map(|(_, id)| *id).collect();
    let joined = texts.join("\0");
    let header: Header = [
        count(parts.width)?,
        count(parts.layers.len())?,
        count(parts.heads)?,
        count(parts.feed_forward)?,
        count(parts.words.len() / parts.width.max(1))?,
        count(joined.len())?,
        count(tokenizer.pool.len())?,
        count(tokenizer.edge_byte.len())?,
        count(tokenizer.units.len())?,
        count(tokenizer.classes.len())?,
        count(tokenizer.terminal.len())?,
        count(tokenizer.scores.len())?,
        count(ids.len())?,
        tokenizer.bos,
        tokenizer.eos,
        tokenizer.unk,
        parts.eps.to_bits(),
        tokenizer.min_score.to_bits(),
    ];
    let shape = shape(&header).ok_or_else(|| refused("the shape is not supported"))?;

    let (width, wide) = (shape.width, shape.feed_forward);
    let mut weights = Weights {
        values: Vec::with_capacity(shape.weights()),
        fit: true,
    };
    weights.norm(parts.embedding_norm, width);
    for layer in &parts.layers {
        weights.dense(&[&layer.query, &layer.key, &layer.value], width, width);
        weights.dense(&[&layer.output], width, width);
        weights.norm(layer.attention_norm, width);
        weights.dense(&[&layer.up], width, wide);
        weights.dense(&[&layer.down], wide, width);
        weights.norm(layer.output_norm, width);
    }
    if !weights.fit
        || !parts.words.len().is_multiple_of(width)
        || parts.positions.len() != POSITIONS * width
        || tokenizer.child_start.len() != tokenizer.terminal.len() + 1
        || tokenizer.edge_child.len() != tokenizer.edge_byte.len()
        || joined.split('\0').count() != texts.len()
        || resident(&header, shape).is_none()
        || !ids_fit(&header, &ids, tokenizer.terminal)
    {
        return Err(refused("the parts do not fit together"));
    }
    tokenizer.check().map_err(refused)?;
    for values in [&weights.values, parts.words] {
        halves(&mut std::io::sink(), values)?;
    }

    let mut out = BufWriter::new(out);
    out.write_all(&MAGIC)?;
    numbers(&mut out, &header)?;
    out.write_all(joined.as_bytes())?;
    out.write_all(tokenizer.pool.as_bytes())?;
    out.write_all(tokenizer.edge_byte)?;
    numbers(&mut out, tokenizer.units)?;
    numbers(&mut out, tokenizer.classes.as_flattened())?;
    numbers(&mut out, tokenizer.child_start)?;
    numbers(&mut out, tokenizer.edge_child)?;
    numbers(&mut out, tokenizer.terminal)?;
    floats(&mut out, tokenizer.scores)?;
    numbers(&mut out, &ids)?;
    floats(&mut out, parts.positions)?;
    halves(&mut out, &weights.values)?;
    halves(&mut out, parts.words)?;
    out.flush()
}
