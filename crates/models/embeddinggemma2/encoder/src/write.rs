//! Conversion of the pinned source pair. Only the converter needs these routines.
use crate::WORDS;
use crate::file::{MAGIC, manifest, sources};
use crate::layers::{F, GAINS, LAYERS, W};
use crate::tensors::{self, PER_LAYER};
use crate::tokenizer::{MERGES, RIGHT, SHIFT, Tables};
use lattice_encoder::kernels::PANEL;
use std::collections::HashMap;
use std::io::{BufWriter, Error, ErrorKind, Result, Write};

fn invalid(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, message)
}

fn tables(vocab: &HashMap<String, u32>, merges: &[[String; 2]]) -> Result<Tables> {
    if vocab.len() != WORDS || merges.len() != MERGES {
        return Err(invalid("wrong vocabulary or merge count"));
    }
    let mut used = vec![false; WORDS];
    let mut alphabet = Vec::new();
    for (s, &id) in vocab {
        if s.is_empty() || s.len() > crate::PIECE_BYTES || id as usize >= WORDS || used[id as usize]
        {
            return Err(invalid("invalid BPE vocabulary"));
        }
        used[id as usize] = true;
        let mut chars = s.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            alphabet.push((u64::from(c as u32) << SHIFT) | u64::from(id));
        }
    }
    alphabet.sort_unstable();
    let lookup = |s: &str| {
        vocab
            .get(s)
            .copied()
            .ok_or_else(|| invalid("missing BPE symbol"))
    };
    let bytes = (0..=255)
        .map(|i| lookup(&format!("<0x{i:02X}>")))
        .collect::<Result<Vec<_>>>()?;
    let mut by_left = Vec::with_capacity(MERGES);
    let mut key = String::new();
    for (rank, [left, right]) in merges.iter().enumerate() {
        key.clear();
        key.push_str(left);
        key.push_str(right);
        let pair = (u64::from(lookup(right)?) << RIGHT)
            | ((rank as u64) << SHIFT)
            | u64::from(lookup(&key)?);
        by_left.push((lookup(left)?, pair));
    }
    by_left.sort_unstable();
    let mut starts = vec![0; WORDS + 1];
    let mut pairs = Vec::with_capacity(MERGES);
    for (left, entry) in by_left {
        starts[left as usize + 1] += 1;
        pairs.push(entry);
    }
    let mut offset = 0;
    for start in &mut starts {
        offset += *start;
        *start = offset;
    }
    let tables = Tables {
        alphabet,
        bytes,
        starts,
        pairs,
    };
    tables.check().map_err(|_| invalid("invalid BPE tables"))?;
    Ok(tables)
}

/// One unmodified Safetensors tensor borrowed from the source.
pub struct Tensor<'a> {
    /// Exact dtype in the header.
    pub dtype: &'a str,
    /// Dimensions, in file order.
    pub shape: &'a [usize],
    /// Original little-endian payload, without a header.
    pub bytes: &'a [u8],
}

impl<'a> Tensor<'a> {
    fn check(self, shape: &[usize]) -> Result<&'a [u8]> {
        if self.dtype != "BF16"
            || self.shape != shape
            || self.bytes.len() != 2 * shape.iter().product::<usize>()
            || self
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .any(|&b| u16::from_le_bytes(b) & 0x7f80 == 0x7f80)
        {
            return Err(invalid(
                "expected a finite BF16 tensor of the published shape",
            ));
        }
        Ok(self.bytes)
    }
}

/// Write the fixed text model to a fresh destination. The caller verifies both source
/// digests against [`crate::pin`] before passing the vocabulary, ordered merges and tensor reader.
/// Tensor names include the language model prefix. Keep the sources unchanged until return.
///
/// # Errors
/// Refuses incomplete tables, invalid IDs, wrong shapes or dtypes and non-finite weights.
/// A write error can leave a partial destination. Publish only after successful completion.
pub fn write<'a>(
    out: impl Write,
    vocab: &HashMap<String, u32>,
    merges: &[[String; 2]],
    tensor: impl Fn(&str) -> Option<Tensor<'a>>,
) -> Result<()> {
    let tokenizer = tables(vocab, merges)?;
    let get = |name: &str, shape: &[usize]| {
        tensor(&format!("language_model.{name}"))
            .ok_or_else(|| invalid("missing BF16 tensor"))?
            .check(shape)
    };
    let words = get("embed_tokens.weight", &[WORDS, W])?;
    let per_layer = get(PER_LAYER, &[LAYERS * W, W])?;
    let mut gains = Vec::with_capacity(2 * GAINS);
    for (name, count) in tensors::gains() {
        gains.extend_from_slice(get(&name, &[count])?);
    }
    let mut matrices = Vec::with_capacity(LAYERS * 10 + 1);
    for matrix in tensors::matrices() {
        let bytes = if matrix.name == PER_LAYER {
            per_layer
        } else {
            get(&matrix.name, &[matrix.outer, matrix.inner])?
        };
        matrices.push((&bytes.as_chunks::<2>().0[matrix.values()], matrix.inner));
    }
    let mut out = BufWriter::new(out);
    out.write_all(&MAGIC)?;
    out.write_all(&(tokenizer.alphabet.len() as u32).to_le_bytes())?;
    out.write_all(manifest(&sources()).as_bytes())?;
    for x in tokenizer.alphabet {
        out.write_all(&x.to_le_bytes())?;
    }
    for x in tokenizer.bytes.into_iter().chain(tokenizer.starts) {
        out.write_all(&x.to_le_bytes())?;
    }
    for x in tokenizer.pairs {
        out.write_all(&x.to_le_bytes())?;
    }
    out.write_all(&gains)?;
    let mut panel = vec![[0; 2]; PANEL * F];
    for (src, k) in matrices {
        let panel = &mut panel[..k * PANEL];
        for group in src.chunks_exact(k * PANEL) {
            tensors::pack::<PANEL, _>(group, k, panel);
            out.write_all(panel.as_flattened())?;
        }
    }
    out.write_all(words)?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_non_bf16_bad_extents_and_nonfinite() {
        let a = [0x3f80u16, 0xbf80].map(u16::to_le_bytes);
        let good = || Tensor {
            dtype: "BF16",
            shape: &[2, 1],
            bytes: a.as_flattened(),
        };
        assert_eq!(good().check(&[2, 1]).unwrap(), a.as_flattened());
        assert!(good().check(&[1, 2]).is_err());
        for dtype in ["F16", "F32", "U16"] {
            assert!(Tensor { dtype, ..good() }.check(&[2, 1]).is_err());
        }
        assert!(
            Tensor {
                bytes: &[0; 3],
                ..good()
            }
            .check(&[2, 1])
            .is_err()
        );
        for bits in [0x7f80u16, 0xff80, 0x7fc1, 0xffff] {
            assert!(
                Tensor {
                    dtype: "BF16",
                    shape: &[1],
                    bytes: &bits.to_le_bytes()
                }
                .check(&[1])
                .is_err()
            );
        }
    }
}
