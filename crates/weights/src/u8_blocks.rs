//! Blocks of 8-bit codes for 32 weights of one row.
//!
//! A block takes 36 little-endian bytes: an f16 scale, an f16 offset and 32 unsigned codes.
//! `weight = code * scale + offset`, and the scale is positive.

use lattice_inference_core::InferenceError::{self, InvalidInput, InvalidSafetensors};

use crate::half_bits::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_finite_f16_bits};

/// Weights of one block.
pub const U8_BLOCK_WEIGHTS: usize = 32;
/// Bytes of one block.
pub const U8_BLOCK_BYTES: usize = 4 + U8_BLOCK_WEIGHTS;

fn pair(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

/// Append the blocks of little-endian BF16 weights to `blocks`.
///
/// The offset is the smallest weight of a block and the scale is the distance to the largest one
/// divided by 255, both rounded to f16. The codes are the nearest ones for the rounded values. A
/// scale that rounds to zero becomes 1.
///
/// # Errors
///
/// Refuses an incomplete block, a weight that is not finite, and a scale or an offset without a
/// finite f16 value.
pub fn pack_bf16(weights: &[u8], blocks: &mut Vec<u8>) -> Result<(), InferenceError> {
    if !weights.len().is_multiple_of(2 * U8_BLOCK_WEIGHTS) {
        return Err(InvalidInput(format!(
            "{} bytes of BF16 weights are not whole blocks of {U8_BLOCK_WEIGHTS}",
            weights.len()
        )));
    }
    blocks.reserve(weights.len() / (2 * U8_BLOCK_WEIGHTS) * U8_BLOCK_BYTES);
    for block in weights.chunks_exact(2 * U8_BLOCK_WEIGHTS) {
        let mut values = [0.0_f32; U8_BLOCK_WEIGHTS];
        for (value, bytes) in values.iter_mut().zip(block.chunks_exact(2)) {
            *value = bf16_bits_to_f32(pair(bytes));
        }
        if !values.iter().all(|value| value.is_finite()) {
            return Err(InvalidInput("an 8-bit block needs finite weights".into()));
        }
        let min = values.iter().copied().fold(f32::INFINITY, f32::min);
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let half = |what: &str, value: f32| {
            f32_to_finite_f16_bits(value).map_err(|_| {
                InvalidInput(format!(
                    "the {what} {value} of an 8-bit block has no finite f16 value"
                ))
            })
        };
        let offset = half("offset", min)?;
        let mut scale = half("scale", (max - min) / 255.0)?;
        if scale == 0 {
            scale = 0x3c00;
        }
        blocks.extend(scale.to_le_bytes());
        blocks.extend(offset.to_le_bytes());
        let (scale, offset) = (f16_bits_to_f32(scale), f16_bits_to_f32(offset));
        let code = |value: f32| ((value - offset) / scale).round().clamp(0.0, 255.0) as u8;
        blocks.extend(values.map(code));
    }
    Ok(())
}

/// The weights of whole blocks.
pub fn unpack(blocks: &[u8]) -> Vec<f32> {
    let blocks = blocks.chunks_exact(U8_BLOCK_BYTES);
    let mut weights = Vec::with_capacity(blocks.len() * U8_BLOCK_WEIGHTS);
    for block in blocks {
        let (scale, offset) = (
            f16_bits_to_f32(pair(block)),
            f16_bits_to_f32(pair(&block[2..])),
        );
        weights.extend(
            block[4..]
                .iter()
                .map(|&code| f32::from(code) * scale + offset),
        );
    }
    weights
}

/// Check that every weight of the blocks in `bytes` is finite and that no scale is zero or negative.
///
/// # Errors
///
/// Returns an error with the first such block, or if the last one is incomplete.
pub fn check_blocks(name: &str, bytes: &[u8]) -> Result<(), InferenceError> {
    let blocks = bytes.chunks_exact(U8_BLOCK_BYTES);
    if !blocks.remainder().is_empty() {
        return Err(InvalidSafetensors(format!(
            "{name}: {} bytes are not whole 8-bit blocks",
            bytes.len()
        )));
    }
    const INFINITY: u16 = 0x7c00;
    let bad = blocks.enumerate().find(|(_, block)| {
        !(1..INFINITY).contains(&pair(block)) || pair(&block[2..]) & INFINITY == INFINITY
    });
    match bad {
        None => Ok(()),
        Some((i, block)) => Err(InvalidSafetensors(format!(
            "{name}: 8-bit block {i} has scale {} and offset {}",
            f16_bits_to_f32(pair(block)),
            f16_bits_to_f32(pair(&block[2..]))
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    fn pack(values: &[f32]) -> Vec<u8> {
        let mut blocks = vec![7];
        pack_bf16(&bf16(values), &mut blocks).unwrap();
        // What was there stays.
        assert_eq!(blocks.remove(0), 7);
        assert_eq!(blocks.len(), values.len() / 32 * U8_BLOCK_BYTES);
        check_blocks("packed", &blocks).unwrap();
        blocks
    }

    #[test]
    fn exact_weights_come_back() {
        // Two blocks with ranges of 255 steps, written from their definition.
        let first: [f32; 32] = std::array::from_fn(|i| (i * 255 / 31) as f32 - 100.0);
        let second: [f32; 32] = std::array::from_fn(|i| (255 - i * 255 / 31) as f32 / 512.0);
        let values = [first, second].concat();
        let blocks = pack(&values);
        assert_eq!(blocks[..4], [0x00, 0x3c, 0x40, 0xd6]);
        assert_eq!(blocks[36..40], [0x00, 0x18, 0x00, 0x00]);
        assert_eq!((blocks[4], blocks[35]), (0, 255));
        assert_eq!((blocks[40], blocks[71]), (255, 0));
        assert_eq!(unpack(&blocks), values);
    }

    #[test]
    fn each_code_is_the_nearest_for_the_rounded_scale_and_offset() {
        let value = |i: usize| ((i * 7919 % 4093) as f32 - 2046.0) / 3000.0;
        let values: Vec<f32> = (0..32 * 500)
            .map(|i| f32::from_bits(value(i).to_bits() & 0xffff_0000))
            .collect();
        let blocks = pack(&values);
        let mut rounded = 0;
        for (block, values) in blocks.chunks_exact(36).zip(values.chunks_exact(32)) {
            let scale = f16_bits_to_f32(pair(block));
            let offset = f16_bits_to_f32(pair(&block[2..]));
            let min = values.iter().copied().fold(f32::INFINITY, f32::min);
            let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            rounded += usize::from(scale != (max - min) / 255.0);
            for (&code, &value) in block[4..].iter().zip(values) {
                let error = |code: f32| (code * scale + offset - value).abs();
                let best = (0..256)
                    .map(|code| error(code as f32))
                    .fold(f32::INFINITY, f32::min);
                assert!(error(f32::from(code)) <= best + 1e-7, "{code} for {value}");
                // Half a step, and what the rounded scale loses over 255 steps.
                assert!(best <= 0.57 * scale, "{value}");
            }
        }
        assert!(rounded > 100, "{rounded}");
    }

    #[test]
    fn a_block_without_a_range_keeps_its_value() {
        for value in [0.0, -1.5, 1e-30] {
            let blocks = pack(&[value; 32]);
            assert_eq!(blocks[..2], [0x00, 0x3c]);
            let expected = if value == 1e-30 { 0.0 } else { value };
            assert_eq!(unpack(&blocks), [expected; 32]);
        }
    }

    #[test]
    fn weights_without_a_finite_form_are_refused() {
        let with = |i: usize, value: f32| {
            let mut values = [0.5; 64];
            values[32 + i] = value;
            pack_bf16(&bf16(&values), &mut Vec::new())
                .unwrap_err()
                .to_string()
        };
        for i in [0, 31] {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert!(with(i, value).contains("finite weights"), "{value}");
            }
            assert!(with(i, 1e38).contains("the scale"));
            assert!(with(i, -1e6).contains("the offset"));
        }
        let error = pack_bf16(&[0; 62], &mut Vec::new()).unwrap_err();
        assert!(error.to_string().contains("whole blocks"), "{error}");
    }

    #[test]
    fn the_check_finds_a_bad_scale_or_offset_in_any_block() {
        let good = pack(&[0.25; 96]);
        for block in 0..3 {
            for (at, bits, found) in [
                (0, 0x0000_u16, "scale 0 "),
                (0, 0x8000, "scale -0 "),
                (0, 0xbc00, "scale -1 "),
                (0, 0x7c00, "scale inf "),
                (0, 0x7e00, "scale NaN "),
                (2, 0x7c00, "offset inf"),
                (2, 0xfc00, "offset -inf"),
                (2, 0x7e00, "offset NaN"),
            ] {
                let mut blocks = good.clone();
                blocks[36 * block + at..][..2].copy_from_slice(&bits.to_le_bytes());
                let error = check_blocks("w", &blocks).unwrap_err().to_string();
                assert!(
                    error.contains(&format!("w: 8-bit block {block} ")),
                    "{error}"
                );
                assert!(error.contains(found), "{found}: {error}");
            }
        }
        let error = check_blocks("w", &good[1..]).unwrap_err().to_string();
        assert!(error.contains("not whole"), "{error}");
    }
}
