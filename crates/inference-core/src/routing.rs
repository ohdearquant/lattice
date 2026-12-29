/// Sigmoid for expert scores that are ranked after adding a bias.
///
/// Replaces `1 / (1 + exp(-x))` with the Metal sequence, saturated at
/// `|x| = 80`. A NaN input returns NaN. When the bias cancels the score,
/// even a one-bit change can select another expert.
#[inline]
pub fn routing_sigmoid(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let a = x.abs().min(80.0);
    let k = (a * std::f32::consts::LOG2_E).round_ties_even();
    // Split ln(2) so the reduced argument keeps its low bits even near 80.
    let r = k.mul_add(f32::from_bits(0x3f31_7200), -a);
    let r = k.mul_add(f32::from_bits(0x35bf_be8e), r);
    let p = (1.0_f32 / 5040.0).mul_add(r, 1.0 / 720.0);
    let p = p.mul_add(r, 1.0 / 120.0);
    let p = p.mul_add(r, 1.0 / 24.0);
    let p = p.mul_add(r, 1.0 / 6.0);
    let p = p.mul_add(r, 0.5);
    let p = p.mul_add(r, 1.0);
    let p = p.mul_add(r, 1.0);
    let e = p * f32::from_bits((127 - k as u32) << 23);
    (if x < 0.0 { e } else { 1.0 }) / (1.0 + e)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biased_router_rounding_is_stable() {
        for (x, bits) in [
            (f32::NEG_INFINITY, 0x05bf_ecba),
            (-80.0, 0x05bf_ecba),
            (-65.125, 0x1084_0224),
            (-12.25, 0x36a0_8fa6),
            (-5.875, 0x3b37_8fc1),
            (-3.75, 0x3cbc_3b0a),
            (-1.0, 0x3e89_b2b1),
            (-0.34375, 0x3ed4_6d9e),
            (-0.0, 0x3f00_0000),
            (0.5, 0x3f1f_597f),
            (1.0, 0x3f3b_26a8),
            (f32::INFINITY, 0x3f80_0000),
        ] {
            assert_eq!(routing_sigmoid(x).to_bits(), bits, "{x}");
        }
        assert!(routing_sigmoid(f32::NAN).is_nan());
        for i in -32768..=32768 {
            let x = i as f32 / 400.0;
            let actual = routing_sigmoid(x);
            let input = f64::from(x);
            let reference = (1.0 / (1.0 + (-input.clamp(-80.0, 80.0)).exp())) as f32;
            assert!(actual.to_bits().abs_diff(reference.to_bits()) <= 3, "{x}");
        }
    }
}
