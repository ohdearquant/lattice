//! Grouped-query attention over two contiguous slices of each history.

use super::{Result, Text, bank_width, error, normalize, project};

pub(super) struct SelfAttention {
    pub(super) q: Vec<u16>,
    pub(super) k: Vec<u16>,
    pub(super) v: Vec<u16>,
    pub(super) gate: Vec<u16>,
    pub(super) out: Vec<u16>,
}

fn rotate(head: &mut [f32], angles: &[f32]) {
    let (lo, hi) = head.split_at_mut(head.len() / 2);
    for ((a, b), pair) in lo.iter_mut().zip(hi).zip(angles.chunks_exact(2)) {
        let (sin, cos) = (pair[0], pair[1]);
        (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
    }
}

struct Run {
    first: usize,
    len: usize,
    width: usize,
    dim: usize,
}

impl Run {
    fn heads<'a>(&self, bank: &'a [f32], head: usize) -> impl Iterator<Item = &'a [f32]> {
        let (left, right) = bank.split_at(self.first * self.width);
        let dim = self.dim;
        right
            .chunks_exact(self.width)
            .chain(left.chunks_exact(self.width))
            .take(self.len)
            .map(move |row| &row[head * dim..(head + 1) * dim])
    }

    fn attend(
        &self,
        q: &[f32],
        head: usize,
        keys: &[f32],
        values: &[f32],
        scores: &mut [f32],
        out: &mut [f32],
    ) -> Result<()> {
        let scale = (self.dim as f32).sqrt().recip();
        let mut max = f32::NEG_INFINITY;
        for (s, k) in scores.iter_mut().zip(self.heads(keys, head)) {
            *s = q.iter().zip(k).map(|(x, y)| x * y).sum::<f32>() * scale;
            max = max.max(*s);
        }
        let mut sum = 0.;
        for s in scores.iter_mut() {
            *s = (*s - max).exp();
            sum += *s;
        }
        if !sum.is_finite() || sum == 0. {
            return Err(error("invalid attention weights"));
        }
        out.fill(0.);
        for (&s, v) in scores.iter().zip(self.heads(values, head)) {
            let p = s / sum;
            for (dst, x) in out.iter_mut().zip(v) {
                *dst += p * x;
            }
        }
        Ok(())
    }
}

impl SelfAttention {
    pub(super) fn apply(
        &self,
        t: &Text,
        pos: usize,
        row: &mut [f32],
        bank: &mut [f32],
        angles: &[f32],
        work: &mut [f32],
    ) -> Result<()> {
        let dim = t.head_dim;
        let width = bank_width(t);
        let (keys, values) = bank.split_at_mut(bank.len() / 2);
        let slots = keys.len() / width;
        let start = (pos % slots) * width;
        let key = &mut keys[start..start + width];
        let (queries, work) = work.split_at_mut(t.num_attention_heads * dim);
        let (context, work) = work.split_at_mut(queries.len());
        project(&self.q, row, queries)?;
        project(&self.k, row, key)?;
        project(&self.v, row, &mut values[start..start + width])?;
        for k in key.chunks_exact_mut(dim) {
            normalize(k, t.rms_norm_eps as f32)?;
            rotate(k, angles);
        }

        let len = (pos + 1).min(slots);
        let run = Run {
            first: (pos + 1 - len) % slots,
            len,
            width,
            dim,
        };
        let group = t.num_attention_heads / t.num_key_value_heads;
        for (i, (q, out)) in queries
            .chunks_exact_mut(dim)
            .zip(context.chunks_exact_mut(dim))
            .enumerate()
        {
            normalize(q, t.rms_norm_eps as f32)?;
            for x in q.iter_mut() {
                *x *= t.qk_scale_factor as f32;
            }
            rotate(q, angles);
            run.attend(q, i / group, keys, values, &mut work[..len], out)?;
        }

        project(&self.gate, row, queries)?;
        for (x, &gate) in context.iter_mut().zip(queries.iter()) {
            *x *= 1. / (1. + (-gate).exp());
        }
        project(&self.out, context, row)
    }
}
