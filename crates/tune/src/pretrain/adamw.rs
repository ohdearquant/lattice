//! AdamW over one flat plane of every trained tensor, with global-norm clipping.
//!
//! Every physical tensor takes part in every committed update, so one count of
//! completed updates drives both bias corrections. Tensors are laid out in byte order
//! of their names, and a tied tensor appears once. The per-element arithmetic is that
//! of [`AdamState::step`](crate::lora::AdamState::step) with `decoupled = true`, so a
//! step matches it bit for bit. A step is staged and checked before it replaces the
//! state; a refused step leaves the state untouched.
//!
//! The moment file is ASCII `LTADAM01`, the u64 count of completed updates, the u64
//! scalar count N, the 32-byte digest of the tensor layout, then N f32 first moments
//! and N f32 second moments, little-endian: 56 + 8N bytes. The masters are stored
//! with the model, not here.

use std::collections::BTreeMap;

/// The eight bytes a moment file starts with.
pub const ADAM_MAGIC: [u8; 8] = *b"LTADAM01";

const ADAM_HEADER: usize = 56;

/// Why an optimizer operation was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum OptimError {
    /// A hyperparameter is out of its range.
    #[error("bad optimizer setting: {0}")]
    BadConfig(&'static str),
    /// A value that must be finite is not.
    #[error("{0} is not finite")]
    NonFinite(&'static str),
    /// A flat plane has the wrong length.
    #[error("a plane of {found} values, the layout holds {expected}")]
    PlaneLength {
        /// The layout's scalar count.
        expected: usize,
        /// The length given.
        found: usize,
    },
    /// A named tensor has the wrong length.
    #[error("tensor {name} has {found} values, its shape holds {expected}")]
    TensorLength {
        /// The tensor name.
        name: String,
        /// Values its shape holds.
        expected: usize,
        /// Values given.
        found: usize,
    },
    /// A tensor name appears twice.
    #[error("tensor {0} appears twice")]
    DuplicateTensor(String),
    /// A tensor of the layout was not given.
    #[error("tensor {0} is missing")]
    MissingTensor(String),
    /// A tensor not in the layout was given.
    #[error("tensor {0} is not in the layout")]
    UnknownTensor(String),
    /// A tensor's shape holds no values.
    #[error("tensor {0} holds no values")]
    EmptyTensor(String),
    /// The layout holds no tensors.
    #[error("the layout holds no tensors")]
    NoTensors,
    /// A size does not fit its integer type.
    #[error("{0} overflows")]
    Overflow(&'static str),
    /// The next update number is past the range the bias correction accepts.
    #[error("the update count is past the i32 range")]
    StepOverflow,
    /// A moment file is malformed.
    #[error("bad moment file: {0}")]
    BadState(&'static str),
    /// A moment file was written for another tensor layout.
    #[error("the moment file was written for another layout")]
    LayoutMismatch,
}

/// Whether a tensor takes weight decay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecayGroup {
    /// Matrices, the embedding table included.
    Decay,
    /// Scales, which take none.
    NoDecay,
}

/// One tensor's place in the flat plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSlot {
    /// The tensor name.
    pub name: String,
    /// The row-major shape.
    pub shape: Vec<usize>,
    /// The first scalar of the tensor in the plane.
    pub offset: usize,
    /// The number of scalars, the product of the shape.
    pub len: usize,
    /// Whether it takes weight decay.
    pub decay: DecayGroup,
}

/// The trained tensors in byte order of their names, packed into one plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamLayout {
    tensors: Vec<TensorSlot>,
    scalars: usize,
}

impl ParamLayout {
    /// Lay out `tensors` by name. A name may appear once and a shape must hold values.
    pub fn new(
        tensors: impl IntoIterator<Item = (String, Vec<usize>, DecayGroup)>,
    ) -> Result<Self, OptimError> {
        let mut by_name = BTreeMap::new();
        for (name, shape, decay) in tensors {
            if by_name.contains_key(&name) {
                return Err(OptimError::DuplicateTensor(name));
            }
            by_name.insert(name, (shape, decay));
        }
        if by_name.is_empty() {
            return Err(OptimError::NoTensors);
        }
        let mut slots = Vec::with_capacity(by_name.len());
        let mut offset = 0usize;
        for (name, (shape, decay)) in by_name {
            let len = shape
                .iter()
                .try_fold(1usize, |total, &dim| total.checked_mul(dim))
                .ok_or(OptimError::Overflow("a tensor size"))?;
            if len == 0 {
                return Err(OptimError::EmptyTensor(name));
            }
            let next = offset
                .checked_add(len)
                .ok_or(OptimError::Overflow("the scalar count"))?;
            slots.push(TensorSlot {
                name,
                shape,
                offset,
                len,
                decay,
            });
            offset = next;
        }
        // A complete layout must fit both f32 moment planes in one encoded Vec.
        if offset > (isize::MAX as usize - ADAM_HEADER) / 8 {
            return Err(OptimError::Overflow("the moment file length"));
        }
        Ok(Self {
            tensors: slots,
            scalars: offset,
        })
    }

    /// The tensors in plane order.
    pub fn tensors(&self) -> &[TensorSlot] {
        &self.tensors
    }

    /// The scalar count N.
    pub fn scalars(&self) -> usize {
        self.scalars
    }

    fn moment_bytes(&self) -> usize {
        ADAM_HEADER + 8 * self.scalars
    }

    /// Pack named tensors into one plane. Every tensor of the layout must be given
    /// exactly once with its full length, and nothing else; an explicit zero counts.
    pub fn flatten(&self, tensors: &[(&str, &[f32])]) -> Result<Vec<f32>, OptimError> {
        let mut given: BTreeMap<&str, &[f32]> = BTreeMap::new();
        for &(name, values) in tensors {
            if given.insert(name, values).is_some() {
                return Err(OptimError::DuplicateTensor(name.to_owned()));
            }
        }
        let mut ordered = Vec::with_capacity(self.tensors.len());
        for slot in &self.tensors {
            let values = given
                .remove(slot.name.as_str())
                .ok_or_else(|| OptimError::MissingTensor(slot.name.clone()))?;
            if values.len() != slot.len {
                return Err(OptimError::TensorLength {
                    name: slot.name.clone(),
                    expected: slot.len,
                    found: values.len(),
                });
            }
            ordered.push(values);
        }
        if let Some(name) = given.keys().next() {
            return Err(OptimError::UnknownTensor((*name).to_owned()));
        }
        let mut plane = Vec::with_capacity(self.scalars);
        for values in ordered {
            plane.extend_from_slice(values);
        }
        Ok(plane)
    }
}

/// The AdamW hyperparameters of one update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWConfig {
    /// The learning rate of this update.
    pub lr: f32,
    /// The first-moment decay, in `[0, 1)`.
    pub beta1: f32,
    /// The second-moment decay, in `[0, 1)`.
    pub beta2: f32,
    /// The denominator floor, positive.
    pub eps: f32,
    /// Decoupled weight decay for [`DecayGroup::Decay`] tensors, at least zero.
    pub weight_decay: f32,
}

impl AdamWConfig {
    fn check(&self) -> Result<(), OptimError> {
        let all = [self.lr, self.beta1, self.beta2, self.eps, self.weight_decay];
        if !all.iter().all(|value| value.is_finite()) {
            return Err(OptimError::NonFinite("a hyperparameter"));
        }
        if self.lr < 0.0 {
            return Err(OptimError::BadConfig("the learning rate is negative"));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(OptimError::BadConfig("a beta is outside [0, 1)"));
        }
        if self.eps <= 0.0 {
            return Err(OptimError::BadConfig("epsilon is not positive"));
        }
        if self.weight_decay < 0.0 {
            return Err(OptimError::BadConfig("the weight decay is negative"));
        }
        Ok(())
    }
}

/// Scale `grads` in place so their Euclidean norm is at most `max_norm`, and return
/// the norm before scaling. The norm is taken once over the whole plane, so clip the
/// summed gradient of an update, never a microbatch. A nonfinite gradient or norm is
/// refused and the gradients are left as they were.
pub fn clip_grad_norm(grads: &mut [f32], max_norm: f32) -> Result<f64, OptimError> {
    if !max_norm.is_finite() || max_norm <= 0.0 {
        return Err(OptimError::BadConfig(
            "the clip norm is not finite and positive",
        ));
    }
    let mut sum = 0f64;
    for &grad in grads.iter() {
        if !grad.is_finite() {
            return Err(OptimError::NonFinite("a gradient"));
        }
        sum += f64::from(grad) * f64::from(grad);
    }
    let norm = sum.sqrt();
    if !norm.is_finite() {
        return Err(OptimError::NonFinite("the gradient norm"));
    }
    if norm > f64::from(max_norm) {
        let scale = f64::from(max_norm) / norm;
        for grad in grads.iter_mut() {
            *grad = (f64::from(*grad) * scale) as f32;
        }
    }
    Ok(norm)
}

/// Masters, moments and the completed-update count of one flat AdamW run.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatAdamW {
    layout: ParamLayout,
    params: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    step: u64,
}

impl FlatAdamW {
    /// Start from finite masters `params`, laid out by `layout`, with zero moments.
    pub fn new(layout: ParamLayout, params: Vec<f32>) -> Result<Self, OptimError> {
        check_plane(&layout, &params)?;
        if !params.iter().all(|value| value.is_finite()) {
            return Err(OptimError::NonFinite("a master weight"));
        }
        let scalars = layout.scalars;
        Ok(Self {
            layout,
            params,
            m: vec![0.0; scalars],
            v: vec![0.0; scalars],
            step: 0,
        })
    }

    /// The tensor layout.
    pub fn layout(&self) -> &ParamLayout {
        &self.layout
    }

    /// The master weights.
    pub fn params(&self) -> &[f32] {
        &self.params
    }

    /// The first and second moments.
    pub fn moments(&self) -> (&[f32], &[f32]) {
        (&self.m, &self.v)
    }

    /// The number of completed updates.
    pub fn completed_steps(&self) -> u64 {
        self.step
    }

    /// Apply one update with the plane `grads`, already summed, normalized and
    /// clipped. Every scalar takes part; the state changes only if every new value is
    /// finite.
    pub fn step(&mut self, grads: &[f32], config: &AdamWConfig) -> Result<(), OptimError> {
        config.check()?;
        check_plane(&self.layout, grads)?;
        if !grads.iter().all(|value| value.is_finite()) {
            return Err(OptimError::NonFinite("a gradient"));
        }
        let next = self.step.checked_add(1).ok_or(OptimError::StepOverflow)?;
        let t = i32::try_from(next).map_err(|_| OptimError::StepOverflow)?;
        let (lr, beta1, beta2, eps) = (config.lr, config.beta1, config.beta2, config.eps);
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);

        let mut params = self.params.clone();
        let mut m = self.m.clone();
        let mut v = self.v.clone();
        for slot in &self.layout.tensors {
            let weight_decay = match slot.decay {
                DecayGroup::Decay => config.weight_decay,
                DecayGroup::NoDecay => 0.0,
            };
            for i in slot.offset..slot.offset + slot.len {
                let g = grads[i];
                m[i] = beta1 * m[i] + (1.0 - beta1) * g;
                v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
                let m_hat = m[i] / bc1;
                let v_hat = v[i] / bc2;
                // An infinite denominator can silently turn a finite update into zero.
                if !v_hat.is_finite() {
                    return Err(OptimError::NonFinite("the corrected second moment"));
                }
                if weight_decay != 0.0 {
                    params[i] -= lr * weight_decay * params[i];
                }
                params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
            }
        }
        let finite = |plane: &[f32]| plane.iter().all(|value| value.is_finite());
        if !(finite(&params) && finite(&m) && finite(&v)) {
            return Err(OptimError::NonFinite("the updated state"));
        }
        self.params = params;
        self.m = m;
        self.v = v;
        self.step = next;
        Ok(())
    }

    /// Encode the moments and the completed-update count, bound to `layout_sha256`.
    pub fn to_bytes(&self, layout_sha256: [u8; 32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.layout.moment_bytes());
        out.extend_from_slice(&ADAM_MAGIC);
        out.extend_from_slice(&self.step.to_le_bytes());
        out.extend_from_slice(&(self.layout.scalars as u64).to_le_bytes());
        out.extend_from_slice(&layout_sha256);
        for value in self.m.iter().chain(&self.v) {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    /// Decode a moment file written by [`FlatAdamW::to_bytes`] and reattach the masters
    /// `params`. Refuses a file written for another layout, any length but 56 + 8N, a
    /// nonfinite or negative second moment, nonzero moments before the first update,
    /// nonfinite masters, and an update count above `i32::MAX`.
    pub fn from_bytes(
        bytes: &[u8],
        layout: ParamLayout,
        params: Vec<f32>,
        layout_sha256: [u8; 32],
    ) -> Result<Self, OptimError> {
        check_plane(&layout, &params)?;
        if !params.iter().all(|value| value.is_finite()) {
            return Err(OptimError::NonFinite("a master weight"));
        }
        if bytes.len() < ADAM_HEADER {
            return Err(OptimError::BadState("shorter than the header"));
        }
        if bytes[..8] != ADAM_MAGIC {
            return Err(OptimError::BadState("bad magic"));
        }
        let scalars = u64_at(bytes, 16);
        if scalars != layout.scalars as u64 {
            return Err(OptimError::BadState(
                "the scalar count differs from the layout",
            ));
        }
        if bytes[24..56] != layout_sha256 {
            return Err(OptimError::LayoutMismatch);
        }
        if bytes.len() != layout.moment_bytes() {
            return Err(OptimError::BadState("the length is not 56 + 8N"));
        }
        let step = u64_at(bytes, 8);
        if step > i32::MAX as u64 {
            return Err(OptimError::StepOverflow);
        }
        let floats = |start: usize| -> Vec<f32> {
            bytes[start..start + 4 * layout.scalars]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let m = floats(ADAM_HEADER);
        let v = floats(ADAM_HEADER + 4 * layout.scalars);
        if !m.iter().chain(&v).all(|value| value.is_finite()) {
            return Err(OptimError::NonFinite("a moment"));
        }
        if v.iter().any(|&value| value < 0.0) {
            return Err(OptimError::BadState("a second moment is negative"));
        }
        if step == 0 && m.iter().chain(&v).any(|&value| value != 0.0) {
            return Err(OptimError::BadState(
                "nonzero moments before the first update",
            ));
        }
        Ok(Self {
            layout,
            params,
            m,
            v,
            step,
        })
    }
}

fn check_plane(layout: &ParamLayout, plane: &[f32]) -> Result<(), OptimError> {
    if plane.len() != layout.scalars {
        return Err(OptimError::PlaneLength {
            expected: layout.scalars,
            found: plane.len(),
        });
    }
    Ok(())
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(raw)
}

#[cfg(test)]
mod tests;
