//! The layers of the encoder, for one text.

use lattice_encoder::kernels::{
    Gate, PANEL, Rows, blocks, blocks_mut, gelu, product, weigh, weigh_turned,
};
use lattice_encoder::lanes::{Lanes, Layout, Pass, dispatch};

/// The exact GELU: `x` times the chance that a standard normal value lies below `x`. From 5.5 on
/// `a * above(a)` is at most 1.1e-7. The polynomial has the smallest error of that product.
pub(crate) const GELU: Gate = Gate {
    terms: [
        -2.9588153e-07,
        7.4795475e-06,
        -6.0257604e-05,
        3.4294928e-05,
        1.5043626e-03,
        -6.719559e-04,
        -3.1928077e-02,
        -9.145741e-02,
        9.17004e-01,
    ],
    end: 5.5,
};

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

fn rows(data: &[f32], stride: usize) -> Rows<'_> {
    Rows { data, stride }
}

// On x86-64 `project` and `normalize` must be inlined, see `dispatch`. Arm does not need it,
// and with both inlined a text took 4 to 7 percent longer on an Apple M5 Pro.

/// The `head` output columns of `matrix` from `at` on, for every row of `from`. A matrix unit reads
/// the rows from `turned`.
#[cfg_attr(not(target_arch = "aarch64"), inline(always))]
fn project<L: Lanes>(
    from: Rows<'_>,
    turned: &[f32],
    matrix: &[f32],
    bias: &[f32],
    at: usize,
    out: &mut [f32],
    head: usize,
) {
    let width = from.stride;
    let panels = &matrix[at * width..][..head * width];
    let bias = Some(&bias[at..]);
    if L::MATRIX {
        return L::multiply(turned, panels, width, bias, out, Layout::Rows, width);
    }
    product::<L>(from, panels, width, bias, out, width, &mut []);
}

/// Adds `change` to `hidden` and normalizes with the next two weights.
#[cfg_attr(not(target_arch = "aarch64"), inline(always))]
fn normalize<L: Lanes>(
    hidden: &mut [f32],
    change: &[f32],
    weights: &mut Weights<'_>,
    width: usize,
    eps: f32,
) {
    let (gain, shift) = (weights.take(width), weights.take(width));
    add_and_normalize::<L>(hidden, change, gain, shift, eps);
}

/// One run of [`layers`].
pub(crate) struct Layers<'a> {
    pub(crate) shape: Shape,
    pub(crate) weights: &'a [f32],
    pub(crate) hidden: Vec<f32>,
    pub(crate) output: Output,
    pub(crate) stop: &'a mut dyn FnMut() -> bool,
}

impl Pass for Layers<'_> {
    type Out = Option<Vec<f32>>;
    #[inline(always)]
    fn run<L: Lanes>(self) -> Self::Out {
        layers::<L>(
            self.shape,
            self.weights,
            self.hidden,
            self.output,
            self.stop,
        )
    }
}

/// The forward pass, compiled for this processor.
pub(crate) fn forward(
    shape: Shape,
    weights: &[f32],
    hidden: Vec<f32>,
    output: Output,
    stop: &mut dyn FnMut() -> bool,
) -> Option<Vec<f32>> {
    dispatch(Layers {
        shape,
        weights,
        hidden,
        output,
        stop,
    })
}

/// From one embedded row for each piece to one pooled vector.
///
/// `hidden` holds at least one row: every tokenized text has its start and end marks.
#[inline(always)]
fn layers<L: Lanes>(
    shape: Shape,
    weights: &[f32],
    mut hidden: Vec<f32>,
    output: Output,
    stop: &mut dyn FnMut() -> bool,
) -> Option<Vec<f32>> {
    let Shape { width, eps, .. } = shape;
    let count = hidden.len() / width;
    debug_assert_ne!(count, 0);
    let head = width / shape.heads;
    let scale = 1.0 / (head as f32).sqrt();
    // Scores are computed for whole panels of keys; those after `count` are never read.
    let keys = count.next_multiple_of(PANEL);

    let mut weights = Weights(weights);
    let len = hidden.len();
    // Revisit one head's keys and values more often than the larger projection weights.
    let [block, projection, feed] = if count <= 192 {
        [count; 3]
    } else {
        let step = if L::MATRIX { 2 * PANEL } else { 6 };
        [6, 3, 4].map(|passes| count.div_ceil(step * passes) * step)
    };
    let chunk = projection * width;
    // A matrix unit writes scores and sums for whole groups of [`PANEL`] rows.
    let queries = if L::MATRIX {
        block.next_multiple_of(PANEL)
    } else {
        block
    };
    let attention = count * head + queries * keys + keys * head + queries;
    let inner = shape.feed_forward;
    let mut work = vec![0.0; (len + attention.max(chunk)).max(feed * (width + inner))];
    let mut room = Vec::new();
    if L::MATRIX {
        let feed = feed.next_multiple_of(PANEL) * inner.max(width);
        room.resize((keys * width + queries * head).max(feed), 0.0);
    }
    let turned = if L::MATRIX { keys * width } else { 0 };

    normalize::<L>(&mut hidden, &work[..len], &mut weights, width, eps);
    for layer in 0..shape.layers {
        if layer != 0 && stop() {
            return None;
        }
        let (context, buffer) = work.split_at_mut(len);
        let (values, rest) = buffer.split_at_mut(count * head);
        let (scores, extra) = rest.split_at_mut(queries * keys);
        let (packed, sums) = extra.split_at_mut(keys * head);
        let (matrix, bias) = (weights.take(3 * width * width), weights.take(3 * width));
        // A head's output columns can hold K and V until packed, then Q until its scores are ready.
        let from = rows(&hidden, width);
        let (turned, spare) = room.split_at_mut(turned);
        L::turn(from, count, width, turned);
        for at in (0..width).step_by(head) {
            if L::MATRIX {
                let project = |first: usize, out: &mut [f32], layout, size| {
                    let columns = &matrix[first * width..][..head * width];
                    L::multiply(
                        turned,
                        columns,
                        width,
                        Some(&bias[first..]),
                        out,
                        layout,
                        size,
                    );
                };
                project(width + at, packed, Layout::Turned, head);
                project(2 * width + at, values, Layout::Panels, count);
            } else {
                project::<L>(
                    from,
                    turned,
                    matrix,
                    bias,
                    width + at,
                    &mut context[at..],
                    head,
                );
                for (i, key) in context.chunks_exact(width).enumerate() {
                    let panel = &mut packed[i / PANEL * PANEL * head..][..PANEL * head];
                    for (lanes, x) in panel.chunks_exact_mut(PANEL).zip(&key[at..]) {
                        lanes[i % PANEL] = *x;
                    }
                }
                project::<L>(
                    from,
                    turned,
                    matrix,
                    bias,
                    2 * width + at,
                    &mut context[at..],
                    head,
                );
                for (i, value) in context.chunks_exact(width).enumerate() {
                    for (panel, x) in values
                        .chunks_exact_mut(PANEL * count)
                        .zip(value[at..].chunks_exact(PANEL))
                    {
                        panel[i * PANEL..][..PANEL].copy_from_slice(x);
                    }
                }
            }
            project::<L>(from, turned, matrix, bias, at, &mut context[at..], head);
            for part in context.chunks_mut(block * width) {
                let queries = rows(&part[at..], width);
                let part_rows = part.len() / width;
                if L::MATRIX {
                    let scores = &mut scores[..part_rows.next_multiple_of(PANEL) * count];
                    L::turn(queries, part_rows, head, spare);
                    L::multiply(spare, packed, head, None, scores, Layout::Turned, count);
                    let groups = scores.chunks_exact_mut(count * PANEL);
                    for (i, (group, sums)) in groups.zip(sums.as_chunks_mut().0).enumerate() {
                        weigh_turned::<L>(group, part_rows - i * PANEL, scale, sums);
                    }
                    let to = &mut part[at..];
                    L::multiply(scores, values, count, None, to, Layout::Rows, width);
                } else {
                    let scores = &mut scores[..part_rows * keys];
                    product::<L>(queries, packed, head, None, scores, keys, spare);
                    for (row, sum) in scores.chunks_exact_mut(keys).zip(sums.iter_mut()) {
                        *sum = weigh::<L>(&mut row[..count], scale);
                    }
                    let factors = rows(scores, keys);
                    product::<L>(factors, values, count, None, &mut part[at..], width, spare);
                }
                for (row, sum) in part.chunks_exact_mut(width).zip(sums.iter()) {
                    for x in &mut row[at..at + head] {
                        *x /= sum;
                    }
                }
            }
        }
        let (matrix, bias) = (weights.take(width * width), weights.take(width));
        let norm = weights.take(2 * width);
        for (data, part) in hidden.chunks_mut(chunk).zip(context.chunks(chunk)) {
            let change = &mut buffer[..data.len()];
            product::<L>(
                rows(part, width),
                matrix,
                width,
                Some(bias),
                change,
                width,
                &mut room,
            );
            normalize::<L>(data, change, &mut Weights(norm), width, eps);
        }

        let size = width * inner;
        let (up, first) = (weights.take(size), weights.take(inner));
        let (down, last) = (weights.take(size), weights.take(width));
        let (scale, shift) = (weights.take(width), weights.take(width));
        for data in hidden.chunks_mut(feed * width) {
            let (out, wide) = work.split_at_mut(data.len());
            let wide = &mut wide[..data.len() / width * inner];
            product::<L>(
                rows(data, width),
                up,
                width,
                Some(first),
                wide,
                inner,
                &mut room,
            );
            gelu::<L>(wide, &GELU);
            product::<L>(
                rows(wide, inner),
                down,
                inner,
                Some(last),
                out,
                width,
                &mut room,
            );
            add_and_normalize::<L>(data, out, scale, shift, eps);
        }
    }
    Some(pool::<L>(&hidden, width, output))
}

#[inline(always)]
fn total<L: Lanes>([a, b, c, d]: [L; 4]) -> f32 {
    a.add(b).add(c.add(d)).sum()
}

/// Adds `change` to `rows` and normalizes each row: `(x - mean) / deviation * scale + shift`.
#[inline(always)]
fn add_and_normalize<L: Lanes>(
    rows: &mut [f32],
    change: &[f32],
    scale: &[f32],
    shift: &[f32],
    eps: f32,
) {
    let width = scale.len();
    let zero = [L::splat(0.0); 4];
    for (row, change) in rows.chunks_exact_mut(width).zip(change.chunks_exact(width)) {
        let row = blocks_mut(row);
        let mut sums = zero;
        for (x, change) in row.iter_mut().zip(blocks(change)) {
            for c in 0..4 {
                let sum = L::load(&x[c]).add(L::load(&change[c]));
                sum.store(&mut x[c]);
                sums[c] = sums[c].add(sum);
            }
        }
        // The rounded mean leaves a rest. The second pass measures it, and the third removes it.
        let mean = L::splat(total(sums) / width as f32);
        let (mut rests, mut squares) = (zero, zero);
        for x in row.iter() {
            for c in 0..4 {
                let d = L::load(&x[c]).sub(mean);
                rests[c] = rests[c].add(d);
                squares[c] = squares[c].plus_product(d, d);
            }
        }
        let rest = total(rests) / width as f32;
        let variance = (total(squares) / width as f32 - rest * rest).max(0.0);
        let (rest, inverse) = (L::splat(rest), L::splat(1.0 / (variance + eps).sqrt()));
        for ((x, scale), shift) in row.iter_mut().zip(blocks(scale)).zip(blocks(shift)) {
            for c in 0..4 {
                let x_c = L::load(&x[c]).sub(mean).sub(rest).mul(inverse);
                L::load(&shift[c])
                    .plus_product(x_c, L::load(&scale[c]))
                    .store(&mut x[c]);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Output {
    Unit,
    Sum,
}

/// Sum the rows in the same order for both output policies.
#[inline(always)]
pub(crate) fn pool<L: Lanes>(rows: &[f32], width: usize, output: Output) -> Vec<f32> {
    // The number of rows cancels against the length, so the sum stands for the mean.
    let mut sum = vec![0.0; width];
    for row in rows.chunks_exact(width) {
        for (sum, x) in sum.iter_mut().zip(row) {
            *sum += x;
        }
    }
    if matches!(output, Output::Sum) {
        return sum;
    }
    let mut squares = [L::splat(0.0); 4];
    for x in blocks(&sum) {
        for c in 0..4 {
            let x = L::load(&x[c]);
            squares[c] = squares[c].plus_product(x, x);
        }
    }
    let length = total(squares).sqrt();
    for x in &mut sum {
        *x /= length;
    }
    sum
}
