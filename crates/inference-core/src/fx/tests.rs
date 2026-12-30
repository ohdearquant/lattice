use super::FxHasher;
use std::hash::{Hash, Hasher};

fn both(write: impl Fn(&mut dyn Hasher)) -> (u64, u64) {
    let mut ours = FxHasher::default();
    let mut reference = rustc_hash::FxHasher::default();
    write(&mut ours);
    write(&mut reference);
    (ours.finish(), reference.finish())
}

fn next(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *seed ^ *seed >> 29
}

#[test]
fn every_byte_length_matches_the_reference() {
    let mut seed = 7;
    let random: Vec<u8> = (0..4096).map(|_| next(&mut seed) as u8).collect();
    for source in [&random, &vec![0; 4096], &vec![255; 4096]] {
        for len in (0..=300).chain([1023, 1024, 1025, 4095, 4096]) {
            let (ours, reference) = both(|h| h.write(&source[..len]));
            assert_eq!(ours, reference, "{len} bytes");
        }
    }
}

#[test]
fn every_integer_width_matches_the_reference_in_sequence() {
    let mut seed = 11;
    for _ in 0..10_000 {
        let v = next(&mut seed);
        let wide = u128::from(v) << 64 | u128::from(next(&mut seed));
        let (ours, reference) = both(|h| {
            h.write_u8(v as u8);
            h.write_u16(v as u16);
            h.write_u32(v as u32);
            h.write_u64(v);
            h.write_u128(wide);
            h.write_usize(v as usize);
            h.write_i64(v as i64);
        });
        assert_eq!(ours, reference, "{v:#x} {wide:#x}");
    }
}

#[test]
fn std_hash_impls_match_the_reference() {
    fn check<T: Hash>(value: T) {
        let mut ours = FxHasher::default();
        let mut reference = rustc_hash::FxHasher::default();
        value.hash(&mut ours);
        value.hash(&mut reference);
        assert_eq!(ours.finish(), reference.finish());
    }
    check("<|im_end|>");
    check([3_u8; 32]);
    check(Some(9_u32));
    check((1_u64, 2_u64));
    for len in 0..200_u32 {
        check((0..len).collect::<Vec<u32>>());
    }
}
