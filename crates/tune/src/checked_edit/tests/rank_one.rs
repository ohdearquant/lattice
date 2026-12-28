use super::*;
use crate::lora::{LoraAdapter, LoraConfig, LoraLayer};

type Row = [f32; 2];
const KEY: &str = "ffn_output";
const TIE: Row = [0., f32::from_bits(0x3300_0000)];

const PROBES: [(Row, Row, Row); 7] = {
    let up = f32::from_bits(0x3f80_0001);
    let near = f32::from_bits(0xbfff_ffff);
    let edge = f32::from_bits(0xbfff_fffe);
    [
        ([2., 1.], [4., 3.], [7., 4.]),
        ([0., -2.], [3., -8.], [-3., -10.]),
        ([1., 0.], [3., -1.], [3., -1.]),
        ([0., 1.], [0., 1.], [3., 2.]),
        (TIE, [1., near], [up, near]),
        ([0., f32::from_bits(0x3280_0000)], [1., -2.], [1., -2.]),
        (
            [0., f32::from_bits(0x3380_0000)],
            [f32::from_bits(0x3f7f_ffff), edge],
            [up, edge],
        ),
    ]
};

fn adapter(a: Row, b: Row) -> LoraAdapter {
    let layer = LoraLayer {
        a: a.to_vec(),
        b: b.to_vec(),
        d_in: 2,
        d_out: 2,
        rank: 1,
    };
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
    let b = base();
    let cases = [
        case(Target, &[2., 1.], &[7., 4.]),
        case(Target, &[0., -2.], &[-3., -10.]),
        CASES[2],
    ];
    reject(&b, request(&b), &cases, None, ImpossibleSingleWeight(0), 0);
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Approval {
    base: Hash,
    target: (usize, String),
    shape: [usize; 3],
    dtype: String,
    alpha: u32,
    scale: u32,
    factors: [[u32; 2]; 2],
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Record {
    version: u8,
    overlay: bool,
    approval: Approval,
    cases: [Hash; 7],
    outputs: [[u32; 2]; 7],
}

fn approval(bytes: &[u8], adapter: &LoraAdapter) -> Result<Approval> {
    if bytes.len() != 45 || bytes != base() {
        return Err(Base);
    }
    let cfg = adapter.config();
    let (target, layer) = adapter.layers().iter().next().ok_or(Layout)?;
    let shape = [layer.d_in, layer.rank, layer.d_out];
    if adapter.layers().len() != 1
        || target.0 != 0
        || target.1 != KEY
        || shape != [2, 1, 2]
        || layer.a.len() != 2
        || layer.b.len() != 2
        || cfg.rank != 1
        || cfg.dtype != "f32"
        || cfg.target_modules.as_slice() != std::slice::from_ref(&target.1)
    {
        return Err(Layout);
    }
    let scale = cfg.scale();
    if !cfg.alpha.is_finite()
        || !scale.is_finite()
        || !layer.a.iter().chain(&layer.b).all(|v| v.is_finite())
    {
        return Err(NonFinite);
    }
    if cfg.alpha != 0.5 || scale != 0.5 {
        return Err(Layout);
    }
    Ok(Approval {
        base: Sha256::digest(bytes).into(),
        target: target.clone(),
        shape,
        dtype: cfg.dtype.clone(),
        alpha: cfg.alpha.to_bits(),
        scale: scale.to_bits(),
        factors: [&layer.a, &layer.b].map(|row| [row[0].to_bits(), row[1].to_bits()]),
    })
}

fn baseline_row(net: &mut Network, i: usize) -> Result<Row> {
    let (x, original, _) = PROBES[i];
    let y = forward(net, x);
    if !y.into_iter().all(f32::is_finite) {
        return Err(NonFinite);
    }
    if y.map(f32::to_bits) != original.map(f32::to_bits) {
        return Err(WrongBaseline(i));
    }
    Ok(y)
}

fn checked(
    bytes: &[u8],
    adapter: &LoraAdapter,
    replay: Option<&Record>,
    calls: &mut usize,
) -> Result<Record> {
    let approval = approval(bytes, adapter)?;
    let mut cases = [[0; 32]; 7];
    for (i, (x, original, expected)) in PROBES.iter().enumerate() {
        if ![x, original, expected]
            .into_iter()
            .flatten()
            .all(|v| v.is_finite())
        {
            return Err(NonFinite);
        }
        let keep = matches!(i, 2 | 5);
        if keep != (original == expected) {
            return Err(Cases);
        }
        cases[i] = case_hash((i, &case(if keep { Preserve } else { Target }, x, expected)));
    }
    if replay
        .is_some_and(|r| r.version != 1 || !r.overlay || r.approval != approval || r.cases != cases)
    {
        return Err(Replay);
    }
    let mut net = decode(bytes)?;
    let mut outputs = [[0; 2]; 7];
    let result = PROBES
        .into_iter()
        .enumerate()
        .try_for_each(|(i, (x, _, expected))| {
            let mut y = baseline_row(&mut net, i)?;
            *calls += 1;
            adapter.apply(0, KEY, &x, &mut y);
            baseline_row(&mut net, i)?;
            if !y.into_iter().all(f32::is_finite) {
                return Err(NonFinite);
            }
            outputs[i] = y.map(f32::to_bits);
            if outputs[i] != expected.map(f32::to_bits) {
                return Err(Miss(i));
            }
            Ok(())
        });
    if net.to_bytes() != bytes {
        return Err(Audit);
    }
    result?;
    let record = Record {
        version: 1,
        overlay: true,
        approval,
        cases,
        outputs,
    };
    if replay.is_some_and(|r| r != &record) {
        return Err(Replay);
    }
    Ok(record)
}

fn run(adapter: &LoraAdapter, replay: Option<&Record>) -> (Result<Record>, usize) {
    let mut calls = 0;
    let bytes = base();
    let result = checked(&bytes, adapter, replay, &mut calls);
    assert_eq!(bytes, base());
    (result, calls)
}

fn ordinary() -> LoraAdapter {
    adapter([0., 2.], [3., 1.])
}

fn approved() -> Record {
    let (outcome, calls) = run(&ordinary(), None);
    assert_eq!(calls, 7);
    outcome.unwrap()
}

#[test]
fn rank_one_changes_both_rows_and_leaves_the_base_intact() {
    let record = approved();
    let factors = [[0u32, 0x4000_0000], [0x4040_0000, 0x3f80_0000]];
    assert_eq!(record.approval.factors, factors);
    assert_eq!(record.cases[2], case_hash((2, &CASES[2])));
    let ordered = hash("9d7ee9fb6074731c7b0e91cf7c2a9296dd3444c8d10315aa4acc4a0a2cc547a7");
    assert_eq!(Sha256::digest(record.cases.as_flattened())[..], ordered);
    assert_eq!(record.outputs[4], [0x3f80_0001, 0xbfff_ffff]);
    assert_eq!(run(&ordinary(), Some(&record)), (Ok(record), 7));
}

fn premerged() -> Network {
    let mut net = decode(&base()).unwrap();
    let layer = net.layer_mut(0).unwrap();
    layer.weights_mut().copy_from_slice(&[2., 2., 1., 4.]);
    net
}

#[test]
fn a_later_edit_only_protects_supplied_answers() {
    let b = base();
    let (first, prior) = checked_edit(&b, request(&b), &CASES, None).unwrap();
    let next = Request {
        base: hash("c152380b6245c2246a80a9ac221615794aefeeb9eac2f2ab59c1fa379b91d0fb"),
        layer: 0,
        output: 1,
        input: Some(1),
        old: 3f32.to_bits(),
        new: 4f32.to_bits(),
    };
    assert_eq!(prior.result, next.base);
    let target = case(Target, &[0., 1.], &[3., 2.]);
    let cases = [target, CASES[2]];
    reject(&b, next, &cases, None, Base, 0);
    let (second, receipt) = checked_edit(&first, next, &cases, None).unwrap();
    let expected = premerged().to_bytes();
    let digest = hash("86333dfded6eada6879a797c7a5dce579fb97d791d3335e11468f32daa3d28f8");
    assert_eq!(Hash::from(Sha256::digest(&expected)), digest);
    assert_eq!(receipt.result, digest);
    assert_eq!(second, expected);

    let mut net = decode(&second).unwrap();
    for (old, (x, _, now)) in CASES[..2].iter().zip(PROBES) {
        assert_eq!(x, old.input);
        assert_eq!(forward(&mut net, x), now);
        assert_ne!(now, old.expected);
        let keep = case(Preserve, old.input, old.expected);
        let checks = [target, keep, CASES[2]];
        reject(&first, next, &checks, None, Miss(1), 1);
    }
}

#[test]
fn merging_before_forward_changes_rounding() {
    let merged = forward(&mut premerged(), TIE).map(f32::to_bits);
    let live = overlay(&mut decode(&base()).unwrap(), &ordinary(), TIE).map(f32::to_bits);
    assert_eq!(merged, [0x3f80_0000, 0xbfff_ffff]);
    assert_eq!(live, [0x3f80_0001, 0xbfff_ffff]);
    assert_ne!(live, merged);
}

#[test]
fn different_factors_can_give_identical_outputs() {
    let scaled = adapter([0., 4.], [1.5, 0.5]);
    let (result, calls) = run(&scaled, None);
    assert_eq!(calls, 7);
    assert_eq!(result.unwrap().outputs, approved().outputs);
}

fn extreme() -> LoraAdapter {
    let small = f32::MIN_POSITIVE;
    adapter([0., f32::from_bits(0x7f00_0000)], [3. * small, small])
}

#[test]
fn finite_factors_can_overflow_on_the_second_target() {
    let adapter = extreme();
    approval(&base(), &adapter).unwrap();
    let y = overlay(&mut decode(&base()).unwrap(), &adapter, [0., -2.]);
    assert_eq!(y, [f32::NEG_INFINITY; 2]);
}

#[test]
fn replay_binds_factors() {
    let scaled = adapter([0., 4.], [1.5, 0.5]);
    let r = approved();
    assert_eq!(run(&scaled, Some(&r)), (Err(Replay), 0));
    let signed = adapter([-0., 2.], [3., 1.]);
    assert_eq!(run(&signed, Some(&r)), (Err(Replay), 0));
}

#[test]
fn premerge_refused_before_apply() {
    let mut r = approved();
    r.overlay = false;
    assert_eq!(run(&ordinary(), Some(&r)), (Err(Replay), 0));
}

#[test]
fn overflow_is_nonfinite() {
    assert_eq!(run(&extreme(), None), (Err(NonFinite), 2));
}

#[test]
fn replay_checks_output_bits() {
    let mut r = approved();
    r.outputs[4][0] ^= 1;
    assert_eq!(run(&ordinary(), Some(&r)), (Err(Replay), 7));
}

#[test]
fn replay_refuses_changed_inputs_before_apply() {
    let original = approved();
    let changes: &[fn(&mut Record)] = &[
        |r| r.version = 2,
        |r| r.approval.base[0] ^= 1,
        |r| r.approval.target.0 = 1,
        |r| r.approval.target.1.clear(),
        |r| r.approval.shape.swap(0, 1),
        |r| r.approval.dtype.clear(),
        |r| r.approval.alpha ^= 1,
        |r| r.approval.scale ^= 1,
        |r| r.approval.factors[0][0] ^= 1 << 31,
        |r| r.approval.factors[1].swap(0, 1),
        |r| r.cases.swap(0, 1),
    ];
    for alter in changes {
        let mut r = original.clone();
        alter(&mut r);
        assert_eq!(run(&ordinary(), Some(&r)), (Err(Replay), 0));
    }
}

#[test]
fn invalid_factors_and_stale_bytes_never_apply() {
    for v in NON_FINITE {
        assert_eq!(run(&adapter([0., v], [3., 1.]), None), (Err(NonFinite), 0));
        assert_eq!(run(&adapter([0., 2.], [v, 1.]), None), (Err(NonFinite), 0));
    }
    let mut stale = base();
    stale[25] ^= 1;
    let mut calls = 0;
    assert_eq!(checked(&stale, &ordinary(), None, &mut calls), Err(Base));
    assert_eq!(calls, 0);
}
