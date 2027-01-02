//! The text tensors of the published checkpoint, in the order the layers use them.
use crate::layers::{F, LAYERS, OUT, W};
use std::ops::Range;

/// One tensor holds this projection of every layer, one layer after the other.
pub(crate) const PER_LAYER: &str = "ple.per_layer_model_projection.weight";

/// The output rows `rows` of a tensor with `outer` rows of `inner` values.
pub(crate) struct Matrix {
    pub(crate) name: String,
    pub(crate) outer: usize,
    pub(crate) inner: usize,
    pub(crate) rows: Range<usize>,
}

impl Matrix {
    fn whole(name: String, inner: usize, outer: usize) -> Self {
        Self {
            name,
            outer,
            inner,
            rows: 0..outer,
        }
    }

    /// The values of [`Self::rows`] in the whole tensor.
    pub(crate) fn values(&self) -> Range<usize> {
        self.rows.start * self.inner..self.rows.end * self.inner
    }
}

fn head(layer: usize) -> usize {
    if layer % 6 == 5 { 512 } else { 256 }
}

/// Name and length of each norm weight and layer scale.
pub(crate) fn gains() -> Vec<(String, usize)> {
    let mut list = vec![("ple.per_layer_projection_norm.weight".to_owned(), W)];
    for layer in 0..LAYERS {
        let dim = head(layer);
        list.extend(
            [
                ("input_layernorm.weight", W),
                ("self_attn.q_norm.weight", dim),
                ("self_attn.k_norm.weight", dim),
                ("post_attention_layernorm.weight", W),
                ("pre_feedforward_layernorm.weight", W),
                ("post_feedforward_layernorm.weight", W),
                ("ple_block.post_per_layer_input_norm.weight", W),
                ("layer_scalar", 1),
            ]
            .map(|(name, count)| (format!("layers.{layer}.{name}"), count)),
        );
    }
    list.push(("norm.weight".to_owned(), W));
    list
}

/// Every projection.
pub(crate) fn matrices() -> Vec<Matrix> {
    let mut list = Vec::with_capacity(LAYERS * 10 + 1);
    for layer in 0..LAYERS {
        let queries = 4 * head(layer);
        let whole = |(name, inner, outer)| {
            Matrix::whole(format!("layers.{layer}.{name}.weight"), inner, outer)
        };
        list.extend(
            [
                ("self_attn.q_proj", W, queries),
                ("self_attn.k_proj", W, W),
                ("self_attn.v_proj", W, W),
                ("self_attn.o_proj", queries, W),
                ("mlp.gate_proj", W, F),
                ("mlp.up_proj", W, F),
                ("mlp.down_proj", F, W),
            ]
            .map(whole),
        );
        list.push(Matrix {
            rows: layer * W..(layer + 1) * W,
            ..Matrix::whole(PER_LAYER.to_owned(), W, LAYERS * W)
        });
        list.extend(
            [
                ("ple_block.per_layer_input_gate", W, W),
                ("ple_block.per_layer_projection", W, W),
            ]
            .map(whole),
        );
    }
    list.push(Matrix::whole(
        "embedding_projection.weight".to_owned(),
        W,
        OUT,
    ));
    list
}

/// Turns consecutive rows into panels, keeping all columns for each input together.
pub(crate) fn pack<const N: usize, T: Copy>(src: &[T], inner: usize, dst: &mut [T]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(src.len().is_multiple_of(inner * N));
    for (group, panel) in src
        .chunks_exact(inner * N)
        .zip(dst.chunks_exact_mut(inner * N))
    {
        for (i, row) in group.chunks_exact(inner).enumerate() {
            for (&item, column) in row.iter().zip(panel.chunks_exact_mut(N)) {
                column[i] = item;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{GAINS, MATRICES};
    use lattice_encoder::kernels::{BF16_COLS, PANEL};

    #[test]
    fn the_lists_cover_every_number_once() {
        assert_eq!(gains().iter().map(|(_, n)| n).sum::<usize>(), GAINS);
        let matrices = matrices();
        assert_eq!(
            matrices.iter().map(|m| m.values().len()).sum::<usize>(),
            MATRICES
        );
        assert!(
            matrices
                .iter()
                .all(|m| m.rows.len().is_multiple_of(BF16_COLS) && m.inner <= F)
        );
        let mut names = gains()
            .into_iter()
            .map(|(name, _)| (name, 0))
            .chain(matrices.into_iter().map(|m| (m.name, m.rows.start)))
            .collect::<Vec<_>>();
        let count = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), count);
    }

    #[test]
    fn keeps_all_values_in_rectangular_panels() {
        let k = 13;
        let src = (0..k * PANEL * 3)
            .map(|i| (i as u16).wrapping_mul(93))
            .collect::<Vec<_>>();
        let mut dst = vec![0; src.len()];
        pack::<PANEL, _>(&src, k, &mut dst);
        assert_eq!(src.len(), dst.len());
        for j in 0..3 * PANEL {
            for i in 0..k {
                let to = (j / PANEL * k + i) * PANEL + j % PANEL;
                assert_eq!(dst[to], src[j * k + i]);
            }
        }
    }
}
