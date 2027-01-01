//! Conversion of the pinned source pair. Only the converter needs these routines.
use crate::WORDS;
use crate::file::{MAGIC, manifest, sources};
use crate::layers::{F, GAINS, LAYERS, MATRICES, W};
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

// A panel holds 16 output columns for one inner index at a time.
fn pack(src: &[u8], inner: usize, panel: &mut [u8], out: &mut impl Write) -> Result<()> {
    let n = inner * PANEL * 2;
    for group in src.chunks_exact(n) {
        for (i, row) in group.chunks_exact(2 * inner).enumerate() {
            for (item, column) in row
                .chunks_exact(2)
                .zip(panel[..n].chunks_exact_mut(2 * PANEL))
            {
                column[i * 2..][..2].copy_from_slice(item);
            }
        }
        out.write_all(&panel[..n])?;
    }
    Ok(())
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
    let ple = get("ple.per_layer_model_projection.weight", &[LAYERS * W, W])?;
    let mut gains = Vec::with_capacity(2 * GAINS);
    let mut matrices = Vec::with_capacity(LAYERS * 10 + 1);
    gains.extend_from_slice(get("ple.per_layer_projection_norm.weight", &[W])?);
    for l in 0..LAYERS {
        let dim = if l % 6 == 5 { 512 } else { 256 };
        let layer = |name: &str, shape: &[usize]| get(&format!("layers.{l}.{name}"), shape);
        for (name, count) in [
            ("input_layernorm.weight", W),
            ("self_attn.q_norm.weight", dim),
            ("self_attn.k_norm.weight", dim),
            ("post_attention_layernorm.weight", W),
            ("pre_feedforward_layernorm.weight", W),
            ("post_feedforward_layernorm.weight", W),
            ("ple_block.post_per_layer_input_norm.weight", W),
            ("layer_scalar", 1),
        ] {
            gains.extend_from_slice(layer(name, &[count])?);
        }
        for (name, k, n) in [
            ("self_attn.q_proj.weight", W, 4 * dim),
            ("self_attn.k_proj.weight", W, W),
            ("self_attn.v_proj.weight", W, W),
            ("self_attn.o_proj.weight", 4 * dim, W),
            ("mlp.gate_proj.weight", W, F),
            ("mlp.up_proj.weight", W, F),
            ("mlp.down_proj.weight", F, W),
        ] {
            matrices.push((layer(name, &[n, k])?, k));
        }
        let step = 2 * W * W;
        matrices.push((&ple[l * step..][..step], W));
        for name in [
            "ple_block.per_layer_input_gate.weight",
            "ple_block.per_layer_projection.weight",
        ] {
            matrices.push((layer(name, &[W, W])?, W));
        }
    }
    gains.extend_from_slice(get("norm.weight", &[W])?);
    matrices.push((get("embedding_projection.weight", &[768, W])?, W));
    if gains.len() != GAINS * 2
        || matrices.iter().map(|(v, _)| v.len()).sum::<usize>() != MATRICES * 2
    {
        return Err(invalid("wrong BF16 element counts"));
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
    let mut panel = vec![0; 2 * PANEL * F];
    for (src, k) in matrices {
        pack(src, k, &mut panel, &mut out)?;
    }
    out.write_all(words)?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keeps_all_bits_in_rectangular_panels() {
        let k = 13;
        let src = (0..k * PANEL * 3)
            .flat_map(|i| (i as u16).wrapping_mul(93).to_le_bytes())
            .collect::<Vec<_>>();
        let mut panel = vec![0; 2 * PANEL * k];
        let mut dst = Vec::new();
        pack(&src, k, &mut panel, &mut dst).unwrap();
        assert_eq!(src.len(), dst.len());
        for j in 0..3 * PANEL {
            for i in 0..k {
                let from = 2 * (j * k + i);
                let to = 2 * ((j / PANEL * k + i) * PANEL + j % PANEL);
                assert_eq!(&dst[to..to + 2], &src[from..from + 2]);
            }
        }
    }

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
