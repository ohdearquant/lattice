//! The layers of the encoder, for one text.

use crate::kernels::{Output, PANEL, Rows, add_and_normalize, gelu, pool, product, weigh};
use crate::lanes::Lanes;

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub(crate) width: usize,
    pub(crate) layers: usize,
    pub(crate) heads: usize,
    pub(crate) feed_forward: usize,
    pub(crate) eps: f32,
}

impl Shape {
    /// Values that [`layers`] takes from the weights.
    pub(crate) fn weights(self) -> usize {
        let (width, wide) = (self.width, self.feed_forward);
        let attention = 4 * width * (width + 1);
        let feed_forward = 2 * width * wide + width + wide;
        2 * width + self.layers * (attention + feed_forward + 4 * width)
    }
}

struct Weights<'a>(&'a [f32]);

impl<'a> Weights<'a> {
    fn take(&mut self, count: usize) -> &'a [f32] {
        let (taken, rest) = self.0.split_at(count);
        self.0 = rest;
        taken
    }
}

/// From one embedded row for each piece to one pooled vector.
#[inline(always)]
pub(crate) fn layers<L: Lanes>(
    shape: Shape,
    weights: &[f32],
    mut hidden: Vec<f32>,
    output: Output,
    stop: &mut dyn FnMut() -> bool,
) -> Option<Vec<f32>> {
    let Shape { width, eps, .. } = shape;
    let count = hidden.len() / width;
    let head = width / shape.heads;
    let scale = 1.0 / (head as f32).sqrt();
    // Scores are computed for whole panels of keys; those after `count` are never read.
    let keys = count.next_multiple_of(PANEL);

    let mut weights = Weights(weights);
    let len = hidden.len();
    let attention = 3 * len + count * keys + keys * head + count;
    let expansion = count * shape.feed_forward;
    // Each projection can overwrite the previous stage once its last reader finishes.
    let mut scratch = vec![0.0; len + attention.max(expansion)];
    let (context, work) = scratch.split_at_mut(len);

    let normalize = |hidden: &mut [f32], change: &[f32], weights: &mut Weights<'_>| {
        let (scale, shift) = (weights.take(width), weights.take(width));
        add_and_normalize::<L>(hidden, change, scale, shift, eps);
    };
    normalize(&mut hidden, context, &mut weights);
    for layer in 0..shape.layers {
        if layer != 0 && stop() {
            return None;
        }
        let (mixed, rest) = work[..attention].split_at_mut(3 * len);
        let (scores, rest) = rest.split_at_mut(count * keys);
        let (packed, sums) = rest.split_at_mut(keys * head);
        // Each row of `mixed` holds the queries of all heads, then the keys, then the values.
        let (matrix, bias) = (weights.take(3 * width * width), weights.take(3 * width));
        let from = Rows {
            data: &hidden,
            stride: width,
        };
        product::<L>(from, matrix, width, Some(bias), mixed, 3 * width);
        for at in (0..width).step_by(head) {
            for (i, row) in mixed.chunks_exact(3 * width).enumerate() {
                let panel = &mut packed[i / PANEL * PANEL * head..][..PANEL * head];
                let key = &row[width + at..][..head];
                for (lanes, x) in panel.chunks_exact_mut(PANEL).zip(key) {
                    lanes[i % PANEL] = *x;
                }
            }
            let queries = Rows {
                data: &mixed[at..],
                stride: 3 * width,
            };
            product::<L>(queries, packed, head, None, scores, keys);
            for (row, sum) in scores.chunks_exact_mut(keys).zip(sums.iter_mut()) {
                *sum = weigh::<L>(&mut row[..count], scale);
            }
            for (i, row) in mixed.chunks_exact(3 * width).enumerate() {
                let value = &row[2 * width + at..][..head];
                for (panel, x) in packed
                    .chunks_exact_mut(PANEL * count)
                    .zip(value.chunks(PANEL))
                {
                    panel[i * PANEL..][..PANEL].copy_from_slice(x);
                }
            }
            let values = &packed[..count * head];
            let to = &mut context[at..];
            product::<L>(
                Rows {
                    data: scores,
                    stride: keys,
                },
                values,
                count,
                None,
                to,
                width,
            );
            for (row, sum) in context.chunks_exact_mut(width).zip(sums.iter()) {
                for x in &mut row[at..at + head] {
                    *x /= sum;
                }
            }
        }
        let (matrix, bias) = (weights.take(width * width), weights.take(width));
        let from = Rows {
            data: context,
            stride: width,
        };
        let change = &mut mixed[..len];
        product::<L>(from, matrix, width, Some(bias), change, width);
        normalize(&mut hidden, change, &mut weights);

        let wide = &mut work[..expansion];
        let size = width * shape.feed_forward;
        let (matrix, bias) = (weights.take(size), weights.take(shape.feed_forward));
        let from = Rows {
            data: &hidden,
            stride: width,
        };
        product::<L>(from, matrix, width, Some(bias), wide, shape.feed_forward);
        gelu::<L>(wide);
        let (matrix, bias) = (weights.take(size), weights.take(width));
        let from = Rows {
            data: wide,
            stride: shape.feed_forward,
        };
        product::<L>(from, matrix, shape.feed_forward, Some(bias), context, width);
        normalize(&mut hidden, context, &mut weights);
    }
    Some(pool::<L>(&hidden, width, output))
}
