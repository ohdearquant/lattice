use super::*;
use crate::lora::AdamState;

const HASH: [u8; 32] = [7; 32];

fn one(name: &str, shape: Vec<usize>, decay: DecayGroup) -> (String, Vec<usize>, DecayGroup) {
    (name.to_owned(), shape, decay)
}

fn worked() -> AdamWConfig {
    AdamWConfig {
        lr: 0.125,
        beta1: 0.5,
        beta2: 0.75,
        eps: 2.0,
        weight_decay: 0.25,
    }
}

/// A fixed pseudo-random sequence in [-1, 1).
fn values(seed: u32, n: usize) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

#[test]
fn the_worked_example_gives_the_specified_values() {
    let layout = ParamLayout::new([one("w", vec![1], DecayGroup::Decay)]).expect("layout");
    let mut adam = FlatAdamW::new(layout, vec![2.0]).expect("state");
    adam.step(&[2.0], &worked()).expect("step");
    assert_eq!(adam.params(), &[1.875]);
    assert_eq!(adam.moments(), (&[1.0][..], &[1.0][..]));
    adam.step(&[2.0], &worked()).expect("step");
    assert_eq!(adam.params(), &[449.0 / 256.0]);
    assert_eq!(adam.moments(), (&[1.5][..], &[1.75][..]));
    assert_eq!(adam.completed_steps(), 2);
}

#[test]
fn a_step_matches_adam_state_bit_for_bit() {
    let layout = ParamLayout::new([
        one("b.scale", vec![3], DecayGroup::NoDecay),
        one("a.weight", vec![2, 3], DecayGroup::Decay),
    ])
    .expect("layout");
    assert_eq!(layout.tensors()[0].name, "a.weight");
    assert_eq!((layout.tensors()[1].offset, layout.scalars()), (6, 9));
    let start = values(1, 9);
    let mut flat = FlatAdamW::new(layout.clone(), start.clone()).expect("state");
    let mut reference = AdamState::new();
    let mut weight = start[..6].to_vec();
    let mut scale = start[6..].to_vec();
    let config = AdamWConfig {
        lr: 3e-3,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.1,
    };
    for round in 0..4 {
        let grads = values(100 + round, 9);
        flat.step(&grads, &config).expect("step");
        let (lr, b1, b2, eps, wd) = (
            config.lr,
            config.beta1,
            config.beta2,
            config.eps,
            config.weight_decay,
        );
        reference.step(
            "a.weight",
            &mut weight,
            &grads[..6],
            lr,
            b1,
            b2,
            eps,
            wd,
            true,
        );
        reference.step(
            "b.scale",
            &mut scale,
            &grads[6..],
            lr,
            b1,
            b2,
            eps,
            0.0,
            true,
        );
    }
    let bits = |plane: &[f32]| {
        plane
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    let expected: Vec<f32> = weight.iter().chain(&scale).copied().collect();
    assert_eq!(bits(flat.params()), bits(&expected));

    // AdamState writes, per key in byte order: name length, name, count, n, m, v.
    let encoded = reference.to_bytes();
    let mut at = 4;
    let mut m = Vec::new();
    let mut v = Vec::new();
    for _ in 0..2 {
        let name_len = u32::from_le_bytes(encoded[at..at + 4].try_into().expect("len")) as usize;
        at += 4 + name_len;
        assert_eq!(u64_at(&encoded, at), 4);
        let n = u64_at(&encoded, at + 8) as usize;
        at += 16;
        let read = |from: usize| -> Vec<f32> {
            encoded[from..from + 4 * n]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        m.extend(read(at));
        v.extend(read(at + 4 * n));
        at += 8 * n;
    }
    let (flat_m, flat_v) = flat.moments();
    assert_eq!(bits(flat_m), bits(&m));
    assert_eq!(bits(flat_v), bits(&v));
}

#[test]
fn global_clipping_rounds_once_in_flat_order() {
    let mut g = [1.0, 3.0];
    let r = clip_grad_norm(&mut g, 1.0).expect("clip");
    assert_eq!(r.to_bits(), 0x4009_4c58_3ada_5b53);
    assert_eq!(g.map(f32::to_bits), [0x3ea1_e89b, 0x3f72_dce9]);

    // Adding one to 2^54 rounds away, but eight ones summed first survive.
    let mut ordered = [1.0; 9];
    ordered[0] = 134_217_728.0;
    assert_eq!(clip_grad_norm(&mut ordered, f32::MAX), Ok(134_217_728.0));
    ordered.reverse();
    let r = clip_grad_norm(&mut ordered, f32::MAX).expect("norm");
    assert_eq!(r.to_bits(), 134_217_728.0f64.to_bits() + 1);
}

#[test]
fn the_norm_is_clipped_once_over_the_plane() {
    let mut grads = [3.0, 4.0];
    assert_eq!(clip_grad_norm(&mut grads, 2.5), Ok(5.0));
    assert_eq!(grads, [1.5, 2.0]);

    let mut small = [3.0, 4.0];
    assert_eq!(clip_grad_norm(&mut small, 10.0), Ok(5.0));
    assert_eq!(small, [3.0, 4.0]);

    let mut zero = [0.0, 0.0, 0.0];
    assert_eq!(clip_grad_norm(&mut zero, 1.0), Ok(0.0));
    assert_eq!(zero, [0.0, 0.0, 0.0]);

    let mut mixed = [0.0, 6.0, 8.0];
    assert_eq!(clip_grad_norm(&mut mixed, 5.0), Ok(10.0));
    assert_eq!(mixed, [0.0, 3.0, 4.0]);

    // Microbatch gradients are summed first: opposite parts cancel before the norm.
    let (first, second) = ([10.0f32, 0.0], [-10.0f32, 1.0]);
    let mut summed = [first[0] + second[0], first[1] + second[1]];
    assert_eq!(clip_grad_norm(&mut summed, 1.0), Ok(1.0));
    assert_eq!(summed, [0.0, 1.0]);

    let mut poisoned = [1.0, f32::NAN];
    assert_eq!(
        clip_grad_norm(&mut poisoned, 1.0),
        Err(OptimError::NonFinite("a gradient"))
    );
    assert_eq!(poisoned[0], 1.0);
    let mut huge = [f32::MAX, f32::MAX];
    let r = clip_grad_norm(&mut huge, 1.0).expect("clip");
    assert_eq!(r.to_bits(), 0x47f6_a09e_4fde_9d66);
    assert_eq!(huge.map(f32::to_bits), [0x3f35_04f3; 2]);
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let mut grads = [3.0, 4.0];
        assert!(clip_grad_norm(&mut grads, bad).is_err(), "{bad}");
        assert_eq!(grads, [3.0, 4.0]);
    }
}

#[test]
fn a_finite_moment_can_overflow_during_bias_correction() {
    let layout = ParamLayout::new([one("w", vec![1], DecayGroup::NoDecay)]).expect("layout");
    let mut adam = FlatAdamW::new(layout, vec![2.0]).expect("state");
    let before = adam.clone();
    let g = 2.0f32.powi(64);
    assert_eq!(
        adam.step(&[g], &worked()),
        Err(OptimError::NonFinite("the corrected second moment"))
    );
    assert_eq!(adam, before);
}

#[test]
fn a_refused_step_leaves_the_state_unchanged() {
    let layout = ParamLayout::new([
        one("w", vec![2], DecayGroup::Decay),
        one("s", vec![1], DecayGroup::NoDecay),
    ])
    .expect("layout");
    let mut adam = FlatAdamW::new(layout, vec![2.0, -1.0, 0.5]).expect("state");
    adam.step(&[0.5, 0.25, -1.0], &worked()).expect("step");
    let before = adam.clone();

    assert_eq!(
        adam.step(&[0.5, f32::NAN, 0.0], &worked()),
        Err(OptimError::NonFinite("a gradient"))
    );
    assert_eq!(adam, before);

    let blow_up = AdamWConfig {
        lr: f32::MAX,
        weight_decay: f32::MAX,
        ..worked()
    };
    assert_eq!(
        adam.step(&[0.5, 0.25, -1.0], &blow_up),
        Err(OptimError::NonFinite("the updated state"))
    );
    assert_eq!(adam, before);

    assert_eq!(
        adam.step(&[0.5, 0.25], &worked()),
        Err(OptimError::PlaneLength {
            expected: 3,
            found: 2
        })
    );
    for bad in [
        AdamWConfig {
            beta1: 1.0,
            ..worked()
        },
        AdamWConfig {
            beta2: -0.1,
            ..worked()
        },
        AdamWConfig {
            eps: 0.0,
            ..worked()
        },
        AdamWConfig {
            weight_decay: -0.1,
            ..worked()
        },
        AdamWConfig {
            lr: -1.0,
            ..worked()
        },
        AdamWConfig {
            lr: f32::NAN,
            ..worked()
        },
    ] {
        assert!(adam.step(&[0.0, 0.0, 0.0], &bad).is_err(), "{bad:?}");
    }
    assert_eq!(adam, before);

    // An explicit zero gradient still takes part: the moments decay and the clock moves.
    adam.step(&[0.0, 0.0, 0.0], &worked()).expect("zero step");
    assert_eq!(adam.completed_steps(), 2);
    assert_ne!(adam.moments().0, before.moments().0);
}

#[test]
fn scales_take_no_weight_decay() {
    let layout = ParamLayout::new([
        one("w", vec![1], DecayGroup::Decay),
        one("s", vec![1], DecayGroup::NoDecay),
    ])
    .expect("layout");
    let mut adam = FlatAdamW::new(layout, vec![2.0, 2.0]).expect("state");
    adam.step(&[0.0, 0.0], &worked()).expect("step");
    assert_eq!(adam.params(), &[2.0, 1.9375]);
}

#[test]
fn the_layout_orders_by_name_and_checks_coverage() {
    let layout = ParamLayout::new([
        one("b", vec![2], DecayGroup::Decay),
        one("B", vec![1, 3], DecayGroup::NoDecay),
    ])
    .expect("layout");
    let names: Vec<&str> = layout
        .tensors()
        .iter()
        .map(|slot| slot.name.as_str())
        .collect();
    assert_eq!(names, vec!["B", "b"]);
    assert_eq!(layout.tensors()[1].offset, 3);
    assert_eq!(
        layout.flatten(&[("b", &[4.0, 5.0]), ("B", &[1.0, 2.0, 3.0])]),
        Ok(vec![1.0, 2.0, 3.0, 4.0, 5.0])
    );
    assert_eq!(
        layout.flatten(&[("b", &[4.0, 5.0])]),
        Err(OptimError::MissingTensor("B".to_owned()))
    );
    assert_eq!(
        layout.flatten(&[("b", &[4.0, 5.0]), ("B", &[1.0, 2.0, 3.0]), ("c", &[0.0])]),
        Err(OptimError::UnknownTensor("c".to_owned()))
    );
    assert_eq!(
        layout.flatten(&[("b", &[4.0]), ("B", &[1.0, 2.0, 3.0])]),
        Err(OptimError::TensorLength {
            name: "b".to_owned(),
            expected: 2,
            found: 1
        })
    );
    assert_eq!(
        layout.flatten(&[("b", &[4.0, 5.0]), ("b", &[4.0, 5.0])]),
        Err(OptimError::DuplicateTensor("b".to_owned()))
    );
    assert_eq!(
        ParamLayout::new([
            one("x", vec![1], DecayGroup::Decay),
            one("x", vec![2], DecayGroup::Decay)
        ]),
        Err(OptimError::DuplicateTensor("x".to_owned()))
    );
    assert_eq!(
        ParamLayout::new([one("x", vec![2, 0], DecayGroup::Decay)]),
        Err(OptimError::EmptyTensor("x".to_owned()))
    );
    assert_eq!(ParamLayout::new(Vec::new()), Err(OptimError::NoTensors));
}

#[test]
fn the_layout_must_fit_a_complete_moment_file() {
    let max = (isize::MAX as usize - ADAM_HEADER) / 8;
    let layout = |n| ParamLayout::new([one("w", vec![n], DecayGroup::Decay)]);
    assert!(layout(max).is_ok());
    for n in [max + 1, usize::MAX] {
        assert_eq!(
            layout(n),
            Err(OptimError::Overflow("the moment file length"))
        );
    }
}

#[test]
fn the_moment_file_round_trips_and_refuses_damage() {
    let layout = ParamLayout::new([
        one("w", vec![2, 2], DecayGroup::Decay),
        one("s", vec![2], DecayGroup::NoDecay),
    ])
    .expect("layout");
    let mut adam = FlatAdamW::new(layout.clone(), values(3, 6)).expect("state");
    adam.step(&values(4, 6), &worked()).expect("step");
    adam.step(&values(5, 6), &worked()).expect("step");
    let bytes = adam.to_bytes(HASH);
    assert_eq!(bytes.len(), 56 + 8 * 6);
    assert_eq!(&bytes[..8], b"LTADAM01");
    assert_eq!(u64_at(&bytes, 8), 2);
    assert_eq!(u64_at(&bytes, 16), 6);

    let restored = FlatAdamW::from_bytes(&bytes, layout.clone(), adam.params().to_vec(), HASH)
        .expect("restore");
    assert_eq!(restored, adam);
    let mut continued = restored;
    adam.step(&values(6, 6), &worked()).expect("step");
    continued.step(&values(6, 6), &worked()).expect("step");
    assert_eq!(continued, adam);

    let params = || adam.params().to_vec();
    let refused = |bytes: &[u8]| FlatAdamW::from_bytes(bytes, layout.clone(), params(), HASH).err();
    assert_eq!(
        FlatAdamW::from_bytes(&bytes, layout.clone(), params(), [8; 32]).err(),
        Some(OptimError::LayoutMismatch)
    );
    assert!(refused(&bytes[..bytes.len() - 1]).is_some());
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(refused(&trailing).is_some());
    assert!(refused(&bytes[..40]).is_some());
    let mut magic = bytes.clone();
    magic[0] = b'X';
    assert_eq!(refused(&magic), Some(OptimError::BadState("bad magic")));
    let mut count = bytes.clone();
    count[16] = 7;
    assert!(refused(&count).is_some());
    let mut nan = bytes.clone();
    nan[56..60].copy_from_slice(&f32::NAN.to_le_bytes());
    assert_eq!(refused(&nan), Some(OptimError::NonFinite("a moment")));
    let mut negative = bytes.clone();
    negative[56 + 24..56 + 28].copy_from_slice(&(-1.0f32).to_le_bytes());
    assert_eq!(
        refused(&negative),
        Some(OptimError::BadState("a second moment is negative"))
    );
    let mut unstarted = bytes.clone();
    unstarted[8..16].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(
        refused(&unstarted),
        Some(OptimError::BadState(
            "nonzero moments before the first update"
        ))
    );
    assert_eq!(
        FlatAdamW::from_bytes(&bytes, layout.clone(), vec![0.0; 5], HASH).err(),
        Some(OptimError::PlaneLength {
            expected: 6,
            found: 5
        })
    );

    let fresh = FlatAdamW::new(layout.clone(), params()).expect("fresh");
    let zero = fresh.to_bytes(HASH);
    assert_eq!(
        FlatAdamW::from_bytes(&zero, layout, params(), HASH),
        Ok(fresh)
    );
}

#[test]
fn the_update_count_stays_in_the_i32_range() {
    let layout = ParamLayout::new([one("w", vec![1], DecayGroup::Decay)]).expect("layout");
    let limit = i32::MAX as u64;
    let mut adam = FlatAdamW::new(layout.clone(), vec![1.0]).expect("state");
    adam.step = limit - 1;
    adam.step(&[1.0], &worked()).expect("last update");
    assert_eq!(adam.completed_steps(), limit);

    let mut bytes = adam.to_bytes(HASH);
    let load = |b: &[u8]| FlatAdamW::from_bytes(b, layout.clone(), adam.params().to_vec(), HASH);
    let mut last = load(&bytes).expect("restore the last update");
    assert_eq!(last, adam);
    assert_eq!(last.step(&[1.0], &worked()), Err(OptimError::StepOverflow));
    assert_eq!(last, adam);

    for count in [limit + 1, u64::MAX] {
        bytes[8..16].copy_from_slice(&count.to_le_bytes());
        assert_eq!(load(&bytes), Err(OptimError::StepOverflow));
    }
    bytes[24] ^= 1;
    assert_eq!(load(&bytes), Err(OptimError::LayoutMismatch));
}
