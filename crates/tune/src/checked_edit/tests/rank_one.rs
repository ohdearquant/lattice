use super::*;
use crate::lora::{LoraAdapter, LoraConfig, LoraLayer};

type Row = [f32; 2];
const KEY: &str = "ffn_output";
const TIE: Row = [0., f32::from_bits(0x3300_0000)];

fn adapter(a: f32, b: Row) -> LoraAdapter {
    let layer = LoraLayer {
        a: vec![0., a],
        b: b.to_vec(),
        d_in: 2,
        d_out: 2,
        rank: 1,
    };
    assert!(layer.a.iter().chain(&layer.b).all(|x| x.is_finite()));
    let config = LoraConfig {
        rank: 1,
        alpha: 0.5,
        target_modules: vec![KEY.into()],
        dtype: "f32".into(),
    };
    LoraAdapter::new(config, [((0, KEY.into()), layer)].into()).unwrap()
}

fn forward(net: &mut Network, x: Row) -> Row {
    net.forward(&x).unwrap().try_into().unwrap()
}

fn overlay(net: &mut Network, adapter: &LoraAdapter, x: Row) -> Row {
    let mut y = forward(net, x);
    adapter.apply(0, KEY, &x, &mut y);
    y
}

#[test]
fn two_rows_require_more_than_one_weight() {
    let bytes = base();
    let cases = [
        case(Target, &[2., 1.], &[7., 4.]),
        case(Target, &[0., -2.], &[-3., -10.]),
        CASES[2],
    ];
    reject(
        &bytes,
        request(&bytes),
        &cases,
        None,
        ImpossibleSingleWeight(0),
        0,
    );
}

fn check_overlay(adapter: &LoraAdapter) {
    let bytes = base();
    let mut net = decode(&bytes).unwrap();
    let f = f32::from_bits;
    let up = f(0x3f80_0001);
    let near = f(0xbfff_ffff);
    let edge = f(0xbfff_fffe);
    for (x, original, expected) in [
        ([2., 1.], [4., 3.], [7., 4.]),
        ([0., -2.], [3., -8.], [-3., -10.]),
        ([1., 0.], [3., -1.], [3., -1.]),
        ([0., 1.], [0., 1.], [3., 2.]),
        (TIE, [1., near], [up, near]),
        ([0., f(0x3280_0000)], [1., -2.], [1., -2.]),
        ([0., f(0x3380_0000)], [f(0x3f7f_ffff), edge], [up, edge]),
    ] {
        let y = overlay(&mut net, adapter, x);
        assert_eq!(y.map(f32::to_bits), expected.map(f32::to_bits), "{x:?}");
        let unloaded = forward(&mut net, x);
        assert_eq!(
            unloaded.map(f32::to_bits),
            original.map(f32::to_bits),
            "{x:?}"
        );
    }
    assert_eq!(net.to_bytes(), bytes);
}

#[test]
fn rank_one_changes_both_rows_and_leaves_the_base_intact() {
    check_overlay(&adapter(2., [3., 1.]));
}

#[test]
fn merging_before_forward_changes_rounding() {
    let mut net = decode(&base()).unwrap();
    net.layer_mut(0)
        .unwrap()
        .weights_mut()
        .copy_from_slice(&[2., 2., 1., 4.]);
    let merged = forward(&mut net, TIE).map(f32::to_bits);
    let live =
        overlay(&mut decode(&base()).unwrap(), &adapter(2., [3., 1.]), TIE).map(f32::to_bits);
    assert_eq!(merged, [0x3f80_0000, 0xbfff_ffff]);
    assert_eq!(live, [0x3f80_0001, 0xbfff_ffff]);
    assert_ne!(live, merged);
}

#[test]
fn different_factors_can_give_identical_outputs() {
    check_overlay(&adapter(4., [1.5, 0.5]));
}

#[test]
fn finite_factors_can_overflow_on_the_second_target() {
    let small = f32::MIN_POSITIVE;
    let extreme = adapter(f32::from_bits(0x7f00_0000), [3. * small, small]);
    let y = overlay(&mut decode(&base()).unwrap(), &extreme, [0., -2.]);
    assert_eq!(y, [f32::NEG_INFINITY; 2]);
}
