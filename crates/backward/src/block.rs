//! One Qwen3.5 full-attention block with a gradient for every weight.
//!
//! The block is pre-norm: `x1 = x + O(sigmoid(gate) * attention(norm(x)))`, then
//! `y = x1 + down(silu(gate(norm(x1))) * up(norm(x1)))`. Every norm scales by
//! `1 + gamma`. The Q projection is packed per head as `[Q_h | gate_h]`. Q and K take
//! a per-head norm whose scale vector the heads share, then rotary on the first
//! `rope_dim` dimensions of each head, pairing `i` with `rope_dim / 2 + i`. Attention
//! is causal and grouped: `q_heads / kv_heads` query heads read each key and value
//! head. [`block_backward`] returns the input gradient and a gradient for every
//! weight, with every sum in index order.

use crate::seq::{SeqError, check_len, linear_backward_seq, product};

/// The dimensions of one block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockShape {
    /// The residual width.
    pub dim: usize,
    /// Query heads.
    pub q_heads: usize,
    /// Key and value heads.
    pub kv_heads: usize,
    /// The width of one head.
    pub head_dim: usize,
    /// The rotated leading dimensions of each head.
    pub rope_dim: usize,
    /// The SwiGLU hidden width.
    pub ffn: usize,
    /// The norm epsilon.
    pub eps: f32,
}

/// The weights of one block, row-major, each projection `[out, in]`.
#[derive(Debug, Clone, Copy)]
pub struct BlockWeights<'a> {
    /// Attention pre-norm scale, `[dim]`.
    pub attn_norm: &'a [f32],
    /// Packed Q and gate projection, `[2 * q_heads * head_dim, dim]`.
    pub q_gate: &'a [f32],
    /// K projection, `[kv_heads * head_dim, dim]`.
    pub k: &'a [f32],
    /// V projection, `[kv_heads * head_dim, dim]`.
    pub v: &'a [f32],
    /// Output projection, `[dim, q_heads * head_dim]`.
    pub o: &'a [f32],
    /// Q norm scale shared by the heads, `[head_dim]`.
    pub q_norm: &'a [f32],
    /// K norm scale shared by the heads, `[head_dim]`.
    pub k_norm: &'a [f32],
    /// SwiGLU pre-norm scale, `[dim]`.
    pub ffn_norm: &'a [f32],
    /// SwiGLU gate projection, `[ffn, dim]`.
    pub gate: &'a [f32],
    /// SwiGLU up projection, `[ffn, dim]`.
    pub up: &'a [f32],
    /// SwiGLU down projection, `[dim, ffn]`.
    pub down: &'a [f32],
}

/// A gradient for every weight of one block, summed over the rows.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockGrads {
    /// Attention pre-norm scale.
    pub attn_norm: Vec<f32>,
    /// Packed Q and gate projection.
    pub q_gate: Vec<f32>,
    /// K projection.
    pub k: Vec<f32>,
    /// V projection.
    pub v: Vec<f32>,
    /// Output projection.
    pub o: Vec<f32>,
    /// Q norm scale.
    pub q_norm: Vec<f32>,
    /// K norm scale.
    pub k_norm: Vec<f32>,
    /// SwiGLU pre-norm scale.
    pub ffn_norm: Vec<f32>,
    /// SwiGLU gate projection.
    pub gate: Vec<f32>,
    /// SwiGLU up projection.
    pub up: Vec<f32>,
    /// SwiGLU down projection.
    pub down: Vec<f32>,
}

impl BlockShape {
    fn check(&self, w: &BlockWeights<'_>) -> Result<(), SeqError> {
        if self.dim == 0
            || self.q_heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.ffn == 0
        {
            return Err(SeqError::Shape("a block dimension is zero"));
        }
        if !self.q_heads.is_multiple_of(self.kv_heads) {
            return Err(SeqError::Shape(
                "the query heads are not a multiple of the key and value heads",
            ));
        }
        if !self.rope_dim.is_multiple_of(2) || self.rope_dim > self.head_dim {
            return Err(SeqError::Shape(
                "the rotary width is odd or wider than a head",
            ));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(SeqError::Shape("the norm epsilon is not positive"));
        }
        let q_dim = product(self.q_heads, self.head_dim)?;
        let kv_dim = product(self.kv_heads, self.head_dim)?;
        check_len("attn_norm", w.attn_norm.len(), self.dim)?;
        check_len(
            "q_gate",
            w.q_gate.len(),
            product(product(q_dim, 2)?, self.dim)?,
        )?;
        check_len("k", w.k.len(), product(kv_dim, self.dim)?)?;
        check_len("v", w.v.len(), product(kv_dim, self.dim)?)?;
        check_len("o", w.o.len(), product(self.dim, q_dim)?)?;
        check_len("q_norm", w.q_norm.len(), self.head_dim)?;
        check_len("k_norm", w.k_norm.len(), self.head_dim)?;
        check_len("ffn_norm", w.ffn_norm.len(), self.dim)?;
        check_len("gate", w.gate.len(), product(self.ffn, self.dim)?)?;
        check_len("up", w.up.len(), product(self.ffn, self.dim)?)?;
        check_len("down", w.down.len(), product(self.dim, self.ffn)?)?;
        Ok(())
    }
}

/// Rotary cosines and sines, `[positions, rope_dim / 2]`.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeTable {
    half: usize,
    positions: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTable {
    /// The table for `positions` positions from 0, with angle
    /// `position * theta^(-2i / rope_dim)` for pair `i`, computed in f64.
    pub fn new(rope_dim: usize, positions: usize, theta: f64) -> Result<Self, SeqError> {
        if !rope_dim.is_multiple_of(2) {
            return Err(SeqError::Shape("the rotary width is odd"));
        }
        if !(theta.is_finite() && theta > 0.0) {
            return Err(SeqError::Shape("the rotary base is not positive"));
        }
        let half = rope_dim / 2;
        let len = product(positions, half)?;
        let mut cos = Vec::with_capacity(len);
        let mut sin = Vec::with_capacity(len);
        for t in 0..positions {
            for i in 0..half {
                let angle = t as f64 * theta.powf(-((2 * i) as f64) / rope_dim as f64);
                if !angle.is_finite() {
                    return Err(SeqError::Shape("a rotary angle is not finite"));
                }
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        Ok(Self {
            half,
            positions,
            cos,
            sin,
        })
    }

    /// The cosines, `[positions, rope_dim / 2]`.
    pub fn cos(&self) -> &[f32] {
        &self.cos
    }

    /// The sines, `[positions, rope_dim / 2]`.
    pub fn sin(&self) -> &[f32] {
        &self.sin
    }

    /// The positions covered.
    pub fn positions(&self) -> usize {
        self.positions
    }
}

/// What [`block_backward`] needs from the forward pass.
#[derive(Debug, Clone)]
pub struct BlockCache {
    rows: usize,
    shape: BlockShape,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    x: Vec<f32>,
    inv1: Vec<f32>,
    n1: Vec<f32>,
    q_raw: Vec<f32>,
    k_raw: Vec<f32>,
    inv_q: Vec<f32>,
    inv_k: Vec<f32>,
    q_rot: Vec<f32>,
    k_rot: Vec<f32>,
    v: Vec<f32>,
    probs: Vec<f32>,
    ctx: Vec<f32>,
    gate_z: Vec<f32>,
    ctx_gated: Vec<f32>,
    x1: Vec<f32>,
    inv2: Vec<f32>,
    n2: Vec<f32>,
    g_pre: Vec<f32>,
    u: Vec<f32>,
    act: Vec<f32>,
}

impl BlockCache {
    /// The rows of the forward pass.
    pub fn rows(&self) -> usize {
        self.rows
    }
}

fn norm_scale(gamma: f32) -> f32 {
    1.0 + gamma
}

fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

fn norm_rows(
    x: &[f32],
    gamma: &[f32],
    rows: usize,
    width: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; x.len()];
    let mut inv = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &x[r * width..(r + 1) * width];
        let mut sq = 0.0f32;
        for &value in row {
            sq += value * value;
        }
        let i = if sq.is_finite() {
            1.0 / (sq / width as f32 + eps).sqrt()
        } else {
            overflowed_inverse_rms(row, sq, eps)
        };
        inv.push(i);
        for j in 0..width {
            out[r * width + j] = row[j] * (norm_scale(gamma[j]) * i);
        }
    }
    (out, inv)
}

/// The inverse RMS of a row whose sum of squares overflowed `f32`. The row is
/// divided by its largest magnitude before squaring, so a row of finite values
/// keeps its norm; a row holding an infinity keeps the plain result.
fn overflowed_inverse_rms(row: &[f32], sq: f32, eps: f32) -> f32 {
    let peak = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if !peak.is_finite() {
        return 1.0 / (sq / row.len() as f32 + eps).sqrt();
    }
    let mut unit_sq = 0.0f32;
    for &value in row {
        let unit = value / peak;
        unit_sq += unit * unit;
    }
    1.0 / (peak * (unit_sq / row.len() as f32 + eps / (peak * peak)).sqrt())
}

fn norm_backward(
    x: &[f32],
    gamma: &[f32],
    inv: &[f32],
    dy: &[f32],
    width: usize,
    dx: &mut [f32],
    dgamma: &mut [f32],
) {
    for (r, &i) in inv.iter().enumerate() {
        let xr = &x[r * width..(r + 1) * width];
        let dyr = &dy[r * width..(r + 1) * width];
        let mut dot = 0.0f32;
        for j in 0..width {
            dot += dyr[j] * norm_scale(gamma[j]) * xr[j];
        }
        let coeff = i * i * dot / width as f32;
        for j in 0..width {
            dgamma[j] += dyr[j] * xr[j] * i;
            dx[r * width + j] += i * (norm_scale(gamma[j]) * dyr[j] - xr[j] * coeff);
        }
    }
}

/// The `1 + gamma` RMS norm of `rows` rows of `x`, `[rows, width]`: the normed rows
/// and each row's inverse RMS, which [`rms_norm_backward`] takes back.
pub fn rms_norm_forward(
    x: &[f32],
    gamma: &[f32],
    rows: usize,
    width: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>), SeqError> {
    if width == 0 {
        return Err(SeqError::Shape("the norm width is zero"));
    }
    if !(eps.is_finite() && eps > 0.0) {
        return Err(SeqError::Shape("the norm epsilon is not positive"));
    }
    check_len("x", x.len(), product(rows, width)?)?;
    check_len("gamma", gamma.len(), width)?;
    Ok(norm_rows(x, gamma, rows, width, eps))
}

/// The input and scale gradients of [`rms_norm_forward`] for the output gradient
/// `dy`, one row per entry of `inv`. The scale gradient sums the rows in index order.
pub fn rms_norm_backward(
    x: &[f32],
    gamma: &[f32],
    inv: &[f32],
    dy: &[f32],
    width: usize,
) -> Result<(Vec<f32>, Vec<f32>), SeqError> {
    if width == 0 {
        return Err(SeqError::Shape("the norm width is zero"));
    }
    let len = product(inv.len(), width)?;
    check_len("x", x.len(), len)?;
    check_len("dy", dy.len(), len)?;
    check_len("gamma", gamma.len(), width)?;
    let mut dx = vec![0.0f32; len];
    let mut dgamma = vec![0.0f32; width];
    norm_backward(x, gamma, inv, dy, width, &mut dx, &mut dgamma);
    Ok((dx, dgamma))
}

fn rotate(buf: &mut [f32], rows: usize, heads: usize, head_dim: usize, rope: &RopeTable) {
    let half = rope.half;
    for t in 0..rows {
        let c = &rope.cos[t * half..(t + 1) * half];
        let s = &rope.sin[t * half..(t + 1) * half];
        for h in 0..heads {
            let base = (t * heads + h) * head_dim;
            for i in 0..half {
                let x0 = buf[base + i];
                let x1 = buf[base + half + i];
                buf[base + i] = x0 * c[i] - x1 * s[i];
                buf[base + half + i] = x0 * s[i] + x1 * c[i];
            }
        }
    }
}

fn rotate_back(buf: &mut [f32], rows: usize, heads: usize, head_dim: usize, rope: &RopeTable) {
    let half = rope.half;
    for t in 0..rows {
        let c = &rope.cos[t * half..(t + 1) * half];
        let s = &rope.sin[t * half..(t + 1) * half];
        for h in 0..heads {
            let base = (t * heads + h) * head_dim;
            for i in 0..half {
                let g0 = buf[base + i];
                let g1 = buf[base + half + i];
                buf[base + i] = g0 * c[i] + g1 * s[i];
                buf[base + half + i] = g1 * c[i] - g0 * s[i];
            }
        }
    }
}

fn project(x: &[f32], w: &[f32], rows: usize, d_in: usize, d_out: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * d_out];
    for r in 0..rows {
        let x_row = &x[r * d_in..(r + 1) * d_in];
        for o in 0..d_out {
            let w_row = &w[o * d_in..(o + 1) * d_in];
            let mut acc = 0.0f32;
            for k in 0..d_in {
                acc += x_row[k] * w_row[k];
            }
            out[r * d_out + o] = acc;
        }
    }
    out
}

fn triangle(rows: usize) -> Result<usize, SeqError> {
    let next = rows.checked_add(1).ok_or(SeqError::Overflow)?;
    Ok(product(rows, next)? / 2)
}

fn rope_rows(values: &[f32], rows: usize, half: usize) -> Result<&[f32], SeqError> {
    values
        .get(..product(rows, half)?)
        .ok_or(SeqError::Shape("the rotary table is shorter than the rows"))
}

fn check_rope(shape: &BlockShape, rope: &RopeTable, rows: usize) -> Result<(), SeqError> {
    if rope.half != shape.rope_dim / 2 {
        return Err(SeqError::Shape(
            "the rotary table width differs from the block",
        ));
    }
    if rope.positions < rows {
        return Err(SeqError::Shape("the rotary table is shorter than the rows"));
    }
    Ok(())
}

/// The block forward pass over `rows` positions of `x`, `[rows, dim]`.
pub fn block_forward(
    x: &[f32],
    rows: usize,
    shape: &BlockShape,
    w: &BlockWeights<'_>,
    rope: &RopeTable,
) -> Result<(Vec<f32>, BlockCache), SeqError> {
    shape.check(w)?;
    check_len("x", x.len(), product(rows, shape.dim)?)?;
    check_rope(shape, rope, rows)?;
    let d = shape.dim;
    let hd = shape.head_dim;
    let nq = shape.q_heads;
    let nkv = shape.kv_heads;
    let groups = nq / nkv;
    let q_dim = nq * hd;
    let kv_dim = nkv * hd;
    let ff = shape.ffn;
    let tri = triangle(rows)?;
    product(nq, tri)?;

    let (n1, inv1) = norm_rows(x, w.attn_norm, rows, d, shape.eps);
    let qg = project(&n1, w.q_gate, rows, d, 2 * q_dim);
    let mut q_raw = vec![0.0f32; rows * q_dim];
    let mut gate_z = vec![0.0f32; rows * q_dim];
    for t in 0..rows {
        for h in 0..nq {
            let src = t * 2 * q_dim + h * 2 * hd;
            let dst = t * q_dim + h * hd;
            q_raw[dst..dst + hd].copy_from_slice(&qg[src..src + hd]);
            gate_z[dst..dst + hd].copy_from_slice(&qg[src + hd..src + 2 * hd]);
        }
    }
    let k_raw = project(&n1, w.k, rows, d, kv_dim);
    let v = project(&n1, w.v, rows, d, kv_dim);
    let (mut q_rot, inv_q) = norm_rows(&q_raw, w.q_norm, rows * nq, hd, shape.eps);
    let (mut k_rot, inv_k) = norm_rows(&k_raw, w.k_norm, rows * nkv, hd, shape.eps);
    rotate(&mut q_rot, rows, nq, hd, rope);
    rotate(&mut k_rot, rows, nkv, hd, rope);

    let scale = 1.0 / (hd as f32).sqrt();
    let mut probs = vec![0.0f32; nq * tri];
    let mut ctx = vec![0.0f32; rows * q_dim];
    for h in 0..nq {
        let kvh = h / groups;
        for t in 0..rows {
            let base = h * tri + t * (t + 1) / 2;
            let q = &q_rot[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
            let row = &mut probs[base..base + t + 1];
            for (s, score) in row.iter_mut().enumerate() {
                let k = &k_rot[s * kv_dim + kvh * hd..s * kv_dim + (kvh + 1) * hd];
                let mut acc = 0.0f32;
                for j in 0..hd {
                    acc += q[j] * k[j];
                }
                *score = acc * scale;
            }
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for p in row.iter_mut() {
                *p = (*p - max).exp();
                sum += *p;
            }
            for p in row.iter_mut() {
                *p /= sum;
            }
            let c = &mut ctx[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
            for (s, &p) in row.iter().enumerate() {
                let vv = &v[s * kv_dim + kvh * hd..s * kv_dim + (kvh + 1) * hd];
                for j in 0..hd {
                    c[j] += p * vv[j];
                }
            }
        }
    }
    let ctx_gated: Vec<f32> = ctx
        .iter()
        .zip(&gate_z)
        .map(|(&c, &z)| c * sigmoid(z))
        .collect();
    let o = project(&ctx_gated, w.o, rows, q_dim, d);
    let x1: Vec<f32> = x.iter().zip(&o).map(|(a, b)| a + b).collect();

    let (n2, inv2) = norm_rows(&x1, w.ffn_norm, rows, d, shape.eps);
    let g_pre = project(&n2, w.gate, rows, d, ff);
    let u = project(&n2, w.up, rows, d, ff);
    let act: Vec<f32> = g_pre
        .iter()
        .zip(&u)
        .map(|(&g, &u)| g * sigmoid(g) * u)
        .collect();
    let down = project(&act, w.down, rows, ff, d);
    let y: Vec<f32> = x1.iter().zip(&down).map(|(a, b)| a + b).collect();
    if !y.iter().all(|value| value.is_finite()) {
        return Err(SeqError::NonFinite("a block output"));
    }
    Ok((
        y,
        BlockCache {
            rows,
            shape: *shape,
            rope_cos: rope_rows(&rope.cos, rows, rope.half)?.to_vec(),
            rope_sin: rope_rows(&rope.sin, rows, rope.half)?.to_vec(),
            x: x.to_vec(),
            inv1,
            n1,
            q_raw,
            k_raw,
            inv_q,
            inv_k,
            q_rot,
            k_rot,
            v,
            probs,
            ctx,
            gate_z,
            ctx_gated,
            x1,
            inv2,
            n2,
            g_pre,
            u,
            act,
        },
    ))
}

/// The block backward pass for the output gradient `dy`, `[rows, dim]`.
///
/// Returns the input gradient and a gradient for every weight.
pub fn block_backward(
    dy: &[f32],
    cache: &BlockCache,
    shape: &BlockShape,
    w: &BlockWeights<'_>,
    rope: &RopeTable,
) -> Result<(Vec<f32>, BlockGrads), SeqError> {
    shape.check(w)?;
    if cache.shape != *shape {
        return Err(SeqError::Shape(
            "the cache was made with another block shape",
        ));
    }
    let rows = cache.rows;
    check_len("dy", dy.len(), product(rows, shape.dim)?)?;
    check_len("cache", cache.x.len(), rows * shape.dim)?;
    check_rope(shape, rope, rows)?;
    let same = |table: &[f32], cached: &[f32]| -> Result<bool, SeqError> {
        Ok(rope_rows(table, rows, rope.half)?
            .iter()
            .map(|v| v.to_bits())
            .eq(cached.iter().map(|v| v.to_bits())))
    };
    if !same(&rope.cos, &cache.rope_cos)? || !same(&rope.sin, &cache.rope_sin)? {
        return Err(SeqError::Shape(
            "the rotary table differs from the forward pass",
        ));
    }
    let d = shape.dim;
    let hd = shape.head_dim;
    let nq = shape.q_heads;
    let nkv = shape.kv_heads;
    let groups = nq / nkv;
    let q_dim = nq * hd;
    let kv_dim = nkv * hd;
    let ff = shape.ffn;
    let tri = triangle(rows)?;

    let down = linear_backward_seq(&cache.act, w.down, dy, rows, ff, d)?;
    let mut d_gate = vec![0.0f32; rows * ff];
    let mut d_up = vec![0.0f32; rows * ff];
    for i in 0..rows * ff {
        let g = cache.g_pre[i];
        let s = sigmoid(g);
        d_up[i] = down.d_x[i] * g * s;
        d_gate[i] = down.d_x[i] * cache.u[i] * (s * (1.0 + g * (1.0 - s)));
    }
    let gate = linear_backward_seq(&cache.n2, w.gate, &d_gate, rows, d, ff)?;
    let up = linear_backward_seq(&cache.n2, w.up, &d_up, rows, d, ff)?;
    let d_n2: Vec<f32> = gate.d_x.iter().zip(&up.d_x).map(|(a, b)| a + b).collect();
    let mut dx1 = dy.to_vec();
    let mut g_ffn_norm = vec![0.0f32; d];
    norm_backward(
        &cache.x1,
        w.ffn_norm,
        &cache.inv2,
        &d_n2,
        d,
        &mut dx1,
        &mut g_ffn_norm,
    );

    let o = linear_backward_seq(&cache.ctx_gated, w.o, &dx1, rows, q_dim, d)?;
    let mut d_ctx = vec![0.0f32; rows * q_dim];
    let mut d_z = vec![0.0f32; rows * q_dim];
    for i in 0..rows * q_dim {
        let s = sigmoid(cache.gate_z[i]);
        d_ctx[i] = o.d_x[i] * s;
        d_z[i] = o.d_x[i] * cache.ctx[i] * (s * (1.0 - s));
    }

    let scale = 1.0 / (hd as f32).sqrt();
    let mut d_q = vec![0.0f32; rows * q_dim];
    let mut d_k = vec![0.0f32; rows * kv_dim];
    let mut d_v = vec![0.0f32; rows * kv_dim];
    let mut d_p = vec![0.0f32; rows];
    for h in 0..nq {
        let kv_head = h / groups;
        for t in 0..rows {
            let base = h * tri + t * (t + 1) / 2;
            let row = &cache.probs[base..base + t + 1];
            let q_at = t * q_dim + h * hd;
            let mut dot = 0.0f32;
            for s in 0..=t {
                let v_at = s * kv_dim + kv_head * hd;
                let mut acc = 0.0f32;
                for j in 0..hd {
                    acc += d_ctx[q_at + j] * cache.v[v_at + j];
                }
                d_p[s] = acc;
                dot += row[s] * acc;
            }
            for s in 0..=t {
                let kv_at = s * kv_dim + kv_head * hd;
                let ds = row[s] * (d_p[s] - dot) * scale;
                for j in 0..hd {
                    d_q[q_at + j] += ds * cache.k_rot[kv_at + j];
                    d_k[kv_at + j] += ds * cache.q_rot[q_at + j];
                    d_v[kv_at + j] += row[s] * d_ctx[q_at + j];
                }
            }
        }
    }
    rotate_back(&mut d_q, rows, nq, hd, rope);
    rotate_back(&mut d_k, rows, nkv, hd, rope);
    let mut d_q_raw = vec![0.0f32; rows * q_dim];
    let mut g_q_norm = vec![0.0f32; hd];
    norm_backward(
        &cache.q_raw,
        w.q_norm,
        &cache.inv_q,
        &d_q,
        hd,
        &mut d_q_raw,
        &mut g_q_norm,
    );
    let mut d_k_raw = vec![0.0f32; rows * kv_dim];
    let mut g_k_norm = vec![0.0f32; hd];
    norm_backward(
        &cache.k_raw,
        w.k_norm,
        &cache.inv_k,
        &d_k,
        hd,
        &mut d_k_raw,
        &mut g_k_norm,
    );
    let mut d_qg = vec![0.0f32; rows * 2 * q_dim];
    for t in 0..rows {
        for h in 0..nq {
            let dst = t * 2 * q_dim + h * 2 * hd;
            let src = t * q_dim + h * hd;
            d_qg[dst..dst + hd].copy_from_slice(&d_q_raw[src..src + hd]);
            d_qg[dst + hd..dst + 2 * hd].copy_from_slice(&d_z[src..src + hd]);
        }
    }
    let qg = linear_backward_seq(&cache.n1, w.q_gate, &d_qg, rows, d, 2 * q_dim)?;
    let k = linear_backward_seq(&cache.n1, w.k, &d_k_raw, rows, d, kv_dim)?;
    let v = linear_backward_seq(&cache.n1, w.v, &d_v, rows, d, kv_dim)?;
    let d_n1: Vec<f32> = qg
        .d_x
        .iter()
        .zip(&k.d_x)
        .zip(&v.d_x)
        .map(|((a, b), c)| a + b + c)
        .collect();
    let mut dx = dx1;
    let mut g_attn_norm = vec![0.0f32; d];
    norm_backward(
        &cache.x,
        w.attn_norm,
        &cache.inv1,
        &d_n1,
        d,
        &mut dx,
        &mut g_attn_norm,
    );
    Ok((
        dx,
        BlockGrads {
            attn_norm: g_attn_norm,
            q_gate: qg.d_w,
            k: k.d_w,
            v: v.d_w,
            o: o.d_w,
            q_norm: g_q_norm,
            k_norm: g_k_norm,
            ffn_norm: g_ffn_norm,
            gate: gate.d_w,
            up: up.d_w,
            down: down.d_w,
        },
    ))
}

#[cfg(test)]
mod tests;
