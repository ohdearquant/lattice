//! FxHash for in-memory tables and fingerprints. Not collision resistant against chosen input.
//!
//! The algorithm and constants are those of `rustc-hash` 2.1 (Apache-2.0 OR MIT, the Rust Project
//! Developers), and the tests hold every value equal to that crate's. A 32-bit target hashes to
//! different values than a 64-bit one, so a hash must not be stored or sent.

use std::hash::Hasher;

#[cfg(target_pointer_width = "64")]
const K: usize = 0xf135_7aea_2e62_a9c5;
#[cfg(not(target_pointer_width = "64"))]
const K: usize = 0x93d7_65dd;

// The product leaves the most entropy in the top bits, and tables index with the low ones.
const ROTATE: u32 = if cfg!(target_pointer_width = "64") {
    26
} else {
    15
};

const SEED1: u64 = 0x243f_6a88_85a3_08d3;
const SEED2: u64 = 0x1319_8a2e_0370_7344;
// Keeps a run of zero bytes from collapsing the state to zero.
const ZERO_GUARD: u64 = 0xa409_3822_299f_31d0;

/// Multiplicative hasher for keys the process produced itself.
#[derive(Clone, Debug, Default)]
pub struct FxHasher {
    hash: usize,
}

impl FxHasher {
    #[inline]
    fn add(&mut self, word: usize) {
        self.hash = self.hash.wrapping_add(word).wrapping_mul(K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.write_u64(hash_bytes(bytes));
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as usize);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(i as usize);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as usize);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i as usize);
        #[cfg(not(target_pointer_width = "64"))]
        self.add((i >> 32) as usize);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.write_u64(i as u64);
        self.write_u64((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash.rotate_left(ROTATE) as u64
    }
}

#[inline]
fn mix(x: u64, y: u64) -> u64 {
    if cfg!(any(
        target_pointer_width = "64",
        target_arch = "aarch64",
        target_arch = "x86_64"
    )) {
        let full = u128::from(x) * u128::from(y);
        full as u64 ^ (full >> 64) as u64
    } else {
        // A 128-bit product is slow on a 32-bit target, so cross the halves instead.
        let a = u64::from(x as u32) * (y >> 32);
        let b = (x >> 32) * u64::from(y as u32);
        a ^ b.rotate_right(32)
    }
}

#[inline]
fn word(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[inline]
fn half_word(b: &[u8]) -> u64 {
    u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    let (mut s0, mut s1) = (SEED1, SEED2);
    if len > 16 {
        // The last block may overlap the tail read below, so stop one byte short of the end.
        for block in bytes[..len - 1].chunks_exact(16) {
            let t = mix(s0 ^ word(block), ZERO_GUARD ^ word(&block[8..]));
            s0 = s1;
            s1 = t;
        }
        s0 ^= word(&bytes[len - 16..]);
        s1 ^= word(&bytes[len - 8..]);
    } else if len >= 8 {
        s0 ^= word(bytes);
        s1 ^= word(&bytes[len - 8..]);
    } else if len >= 4 {
        s0 ^= half_word(bytes);
        s1 ^= half_word(&bytes[len - 4..]);
    } else if len > 0 {
        s0 ^= u64::from(bytes[0]);
        s1 ^= u64::from(bytes[len - 1]) << 8 | u64::from(bytes[len / 2]);
    }
    mix(s0, s1) ^ len as u64
}

#[cfg(test)]
mod tests;
