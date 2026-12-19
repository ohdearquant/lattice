//! Seeded initial weights for pre-training.
//!
//! Each tensor draws from its own SplitMix64 stream, keyed by the first little-endian
//! u64 of SHA-256 over `I1v1`, the run seed and the tensor name, so a tensor's values
//! never depend on another tensor or on the order tensors are created. Draw i of a
//! stream is the SplitMix64 mixer applied to `key + (i + 1) * 0x9e3779b97f4a7c15`.
//! Draws 2j and 2j + 1 map their high 52 bits x to `(x + 1/2) / 2^52` and become two
//! normal samples by the f64 Box-Muller transform, cosine first, scaled by the
//! standard deviation and cast once to f32. The integer draws are exact on every
//! platform; the normals use the platform's f64 `ln`, `cos` and `sin`, so a run pins
//! its math build beside [`INIT_STREAM_VERSION`].

use std::collections::BTreeMap;
use std::f64::consts::PI;

use sha2::{Digest, Sha256};

/// The stream version, hashed into every stream key.
pub const INIT_STREAM_VERSION: &[u8] = b"I1v1";

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// The largest standard deviation [`init_tensor`] accepts. A uniform draw is at least
/// 2^-53, so a unit normal sample is below 8.6 in magnitude and every scaled sample
/// stays inside the f32 range.
pub const MAX_STD: f64 = f32::MAX as f64 / 16.0;

/// Why an initialization was refused.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum InitError {
    /// A standard deviation is not finite, positive and at most [`MAX_STD`].
    #[error("standard deviation {0} is not finite, positive and at most MAX_STD")]
    BadStd(f64),
    /// A layer count of zero.
    #[error("the layer count is zero")]
    NoLayers,
    /// A tensor name appears twice.
    #[error("tensor {0} appears twice")]
    DuplicateName(String),
    /// Two tensors would draw from the same stream.
    #[error("tensors {first} and {second} share a stream key")]
    DuplicateStream {
        /// The first name.
        first: String,
        /// The second name.
        second: String,
    },
}

/// How a normalization scale is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormParam {
    /// The model multiplies by `1 + gamma`; the identity is gamma = 0.
    OnePlusGamma,
    /// The model multiplies by the stored scale; the identity is 1.
    Direct,
}

/// How one tensor starts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TensorInit {
    /// Normal samples with this standard deviation, from the tensor's own stream.
    Normal {
        /// The standard deviation.
        std: f64,
    },
    /// The identity of a normalization scale.
    Norm(NormParam),
}

/// The SplitMix64 output mixer.
pub fn splitmix64(state: u64) -> u64 {
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The stream key of tensor `name` under run seed `seed`.
pub fn stream_key(seed: u64, name: &str) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(INIT_STREAM_VERSION);
    hasher.update(seed.to_le_bytes());
    hasher.update(name.as_bytes());
    let digest = hasher.finalize();
    let mut first = [0u8; 8];
    first.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(first)
}

fn draw(key: u64, index: u64) -> u64 {
    splitmix64(key.wrapping_add(index.wrapping_add(1).wrapping_mul(GOLDEN)))
}

fn unit(bits: u64) -> f64 {
    ((bits >> 12) as f64 + 0.5) / (1u64 << 52) as f64
}

/// `len` normal samples with standard deviation `std` from the stream of `name`.
pub fn init_tensor(name: &str, seed: u64, len: usize, std: f64) -> Result<Vec<f32>, InitError> {
    if !std.is_finite() || std <= 0.0 || std > MAX_STD {
        return Err(InitError::BadStd(std));
    }
    let key = stream_key(seed, name);
    let mut out = Vec::with_capacity(len);
    let mut pair = 0u64;
    while out.len() < len {
        let u1 = unit(draw(key, 2 * pair));
        let u2 = unit(draw(key, 2 * pair + 1));
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = 2.0 * PI * u2;
        out.push((radius * angle.cos() * std) as f32);
        if out.len() < len {
            out.push((radius * angle.sin() * std) as f32);
        }
        pair += 1;
    }
    Ok(out)
}

/// `len` identity values of a normalization scale stored as `param`.
pub fn init_norm(len: usize, param: NormParam) -> Vec<f32> {
    let identity = match param {
        NormParam::OnePlusGamma => 0.0,
        NormParam::Direct => 1.0,
    };
    vec![identity; len]
}

/// The standard deviation of a projection that writes into the residual stream of a
/// model with `layers` blocks: `std / sqrt(2 layers)`.
pub fn residual_std(std: f64, layers: u32) -> Result<f64, InitError> {
    if !std.is_finite() || std <= 0.0 || std > MAX_STD {
        return Err(InitError::BadStd(std));
    }
    if layers == 0 {
        return Err(InitError::NoLayers);
    }
    Ok(std / (2.0 * f64::from(layers)).sqrt())
}

/// Initialize every tensor of `specs` under run seed `seed`, keyed by name. A name may
/// appear once, and no two sampled tensors may share a stream key.
pub fn init_tensors(
    seed: u64,
    specs: &[(&str, usize, TensorInit)],
) -> Result<BTreeMap<String, Vec<f32>>, InitError> {
    let mut streams = Vec::new();
    for &(name, _, init) in specs {
        if matches!(init, TensorInit::Normal { .. }) {
            streams.push((name, stream_key(seed, name)));
        }
    }
    reject_shared_streams(&streams)?;
    let mut out = BTreeMap::new();
    for &(name, len, init) in specs {
        if out.contains_key(name) {
            return Err(InitError::DuplicateName(name.to_owned()));
        }
        let values = match init {
            TensorInit::Normal { std } => init_tensor(name, seed, len, std)?,
            TensorInit::Norm(param) => init_norm(len, param),
        };
        out.insert(name.to_owned(), values);
    }
    Ok(out)
}

fn reject_shared_streams(streams: &[(&str, u64)]) -> Result<(), InitError> {
    let mut seen: BTreeMap<u64, &str> = BTreeMap::new();
    for &(name, key) in streams {
        if let Some(first) = seen.insert(key, name) {
            if first == name {
                return Err(InitError::DuplicateName(name.to_owned()));
            }
            return Err(InitError::DuplicateStream {
                first: first.to_owned(),
                second: name.to_owned(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
