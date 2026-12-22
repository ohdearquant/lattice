use super::{Role::*, *};

mod rank_one;

const fn case<'a>(role: Role, input: &'a [f32], expected: &'a [f32]) -> Case<'a> {
    Case {
        role,
        input,
        expected,
    }
}

const NON_FINITE: [f32; 3] = [f32::NEG_INFINITY, f32::INFINITY, f32::NAN];
const CASES: [Case<'static>; 3] = [
    case(Target, &[2., 1.], &[7., 3.]),
    case(Target, &[0., -2.], &[-3., -8.]),
    case(Preserve, &[1., 0.], &[3., -1.]),
];

fn base() -> Vec<u8> {
    let layer = Layer::with_weights(
        2,
        2,
        vec![2., -1., 1., 3.],
        vec![1., -2.],
        Activation::Linear,
    )
    .unwrap();
    Network::new(vec![layer]).unwrap().to_bytes()
}

fn request(bytes: &[u8]) -> Request {
    Request {
        base: Sha256::digest(bytes).into(),
        layer: 0,
        output: 0,
        input: Some(1),
        old: (-1f32).to_bits(),
        new: 2f32.to_bits(),
    }
}

fn reject(
    b: &[u8],
    r: Request,
    cases: &[Case<'_>],
    replay: Option<&Receipt>,
    why: Refusal,
    writes: usize,
) {
    let before = b.to_vec();
    let mut calls = 0;
    let result = with_writer(b, r, cases, replay, |l, row, col, value| {
        calls += 1;
        l.set_weight(row, col, value)
    });
    assert_eq!(result.err(), Some(why));
    assert_eq!(calls, writes);
    assert_eq!(b, before);
}

fn hash(hex: &str) -> Hash {
    std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
}

#[test]
fn off_diagonal_bytes_and_receipt() {
    let b = base();
    let r = request(&b);
    let mut live = Network::from_bytes(&b).unwrap();
    live.forward(&[2., 1.]).unwrap();
    let (bytes, receipt) = checked_edit(&b, r, &CASES, None).unwrap();
    let mut expected = b.clone();
    assert_eq!(b.len(), 45);
    expected[25..29].copy_from_slice(&2f32.to_le_bytes());
    assert_eq!(bytes, expected);
    assert_eq!(live.to_bytes(), b);
    assert_eq!(live.activations(0), Some([4., 3.].as_slice()));
    assert_eq!(
        r.base,
        hash("a9c6f40a98c90e9460012d0d629ddffece39aadc4296b0cdfec1c3e6c584898e")
    );
    assert_eq!(
        receipt,
        Receipt {
            version: 1,
            request: r,
            result: hash("c152380b6245c2246a80a9ac221615794aefeeb9eac2f2ab59c1fa379b91d0fb"),
            cases: vec![
                hash("e4c7035676c12a41329976b1cd1d9a622f50283a3a5a6dba8c11c24d12afb98a"),
                hash("c8f7773566ba2409b33fafa9d45dff74b3591ade059cdf200630cdbfebae262a"),
                hash("2e97169a1204cb9227b716cefa2a12f5c4c349b52049169e9f837f154e5065f0"),
            ],
        }
    );
    let replay = checked_edit(&b, r, &CASES, Some(&receipt)).unwrap();
    assert_eq!(replay, (expected, receipt));
}

#[test]
fn result_digest_is_required() {
    let b = base();
    let r = request(&b);
    let (_, mut forged) = checked_edit(&b, r, &CASES, None).unwrap();
    forged.result[31] ^= 1;
    reject(&b, r, &CASES, Some(&forged), Replay, 1);
}

#[test]
fn replay_binds_independent_inputs_before_writing() {
    let b = base();
    let r = request(&b);
    let (edited, receipt) = checked_edit(&b, r, &CASES, None).unwrap();
    reject(&edited, r, &CASES, Some(&receipt), Base, 0);
    let deny =
        |s, cases: &[Case<'_>], record: &Receipt| reject(&b, s, cases, Some(record), Replay, 0);
    deny(Request { layer: 1, ..r }, &CASES, &receipt);
    deny(Request { output: 1, ..r }, &CASES, &receipt);
    for input in [Some(0), None] {
        deny(Request { input, ..r }, &CASES, &receipt);
    }
    deny(Request { old: 0, ..r }, &CASES, &receipt);
    deny(Request { new: 0, ..r }, &CASES, &receipt);
    let mut altered = receipt.clone();
    altered.request.base[0] ^= 1;
    deny(r, &CASES, &altered);
    altered.request = r;
    altered.version = 2;
    deny(r, &CASES, &altered);
    altered.version = 1;
    altered.cases[0][0] ^= 1;
    deny(r, &CASES, &altered);
    deny(r, &[CASES[1], CASES[0], CASES[2]], &receipt);
    deny(r, &CASES[1..], &receipt);
    for changed in [
        case(Target, &[1., 0.], &[3., -1.]),
        case(Preserve, &[1., -0.], &[3., -1.]),
        case(Preserve, &[1., 0.], &[3., 0.]),
    ] {
        deny(r, &[CASES[0], CASES[1], changed], &receipt);
    }
}

#[test]
fn old_bits_precede_writes() {
    let mut b = base();
    let r = request(&b);
    reject(&b, Request { old: 0, ..r }, &CASES, None, Stale, 0);
    reject(&b, Request { new: r.old, ..r }, &CASES, None, NoChange, 0);
    b[25..29].copy_from_slice(&(-0f32).to_le_bytes());
    reject(&b, r, &CASES, None, Base, 0);
    let mut zero = request(&b);
    zero.old = 0;
    reject(&b, zero, &CASES, None, Stale, 0);
    zero.old = (-0f32).to_bits();
    zero.new = 0;
    reject(&b, zero, &CASES, None, NoChange, 0);
}

#[test]
fn malformed_or_unaddressable_base_never_reaches_the_writer() {
    let b = base();
    let r = request(&b);
    for bad in [
        Request {
            layer: usize::MAX,
            ..r
        },
        Request { output: 2, ..r },
        Request {
            input: Some(2),
            ..r
        },
        Request {
            input: Some(usize::MAX),
            ..r
        },
    ] {
        reject(&b, bad, &CASES, None, Bounds, 0);
    }
    reject(&b, Request { input: None, ..r }, &CASES, None, Bias, 0);
    let mut trailing = b.clone();
    trailing.push(0);
    for bad in [&b[..44], trailing.as_slice(), &[]] {
        reject(bad, request(bad), &CASES, None, Layout, 0);
    }
    for bits in NON_FINITE.map(f32::to_bits) {
        reject(&b, Request { old: bits, ..r }, &CASES, None, NonFinite, 0);
        reject(&b, Request { new: bits, ..r }, &CASES, None, NonFinite, 0);
        for at in [21, 25, 41] {
            let mut bad = b.clone();
            bad[at..at + 4].copy_from_slice(&bits.to_le_bytes());
            reject(&bad, request(&bad), &CASES, None, NonFinite, 0);
        }
    }
}

#[test]
fn roles_full_vectors_and_baseline_are_mandatory() {
    let b = base();
    let before = |cases: &[Case<'_>], why| reject(&b, request(&b), cases, None, why, 0);
    for cases in [&CASES[..0], &CASES[..2], &CASES[2..]] {
        before(cases, Cases);
    }
    before(&[case(Target, &[2.], &[7., 3.]), CASES[2]], Cases);
    before(&[case(Target, &[2., 1.], &[7.]), CASES[2]], Cases);
    for x in NON_FINITE {
        before(&[case(Target, &[2., x], &[7., 3.]), CASES[2]], NonFinite);
        before(&[case(Target, &[2., 1.], &[7., x]), CASES[2]], NonFinite);
    }
    before(
        &[case(Target, &[2., 1.], &[4., 3.]), CASES[2]],
        AlreadyMet(0),
    );
    before(
        &[CASES[0], case(Preserve, &[1., 0.], &[3., 1.])],
        WrongBaseline(1),
    );
    before(
        &[CASES[0], case(Preserve, &[2., 1.], &[4., 3.])],
        Conflict(1),
    );
    before(
        &[case(Target, &[2., 1.], &[7., 4.]), CASES[2]],
        ImpossibleSingleWeight(0),
    );
    before(
        &[case(Target, &[2., 1.], &[4., 4.]), CASES[2]],
        ImpossibleCoordinate(0),
    );
}

#[test]
fn a_failed_candidate_is_discarded_after_one_write() {
    let b = base();
    let r = request(&b);
    let mut cases = CASES.to_vec();
    cases.push(case(Preserve, &[0., 1.], &[0., 1.]));
    reject(&b, r, &cases, None, Miss(3), 1);
    let mut wrong = r;
    wrong.new = 1f32.to_bits();
    reject(&b, wrong, &CASES, None, Miss(0), 1);
    let near = [7f32.next_up(), 3.];
    let target = case(Target, &[2., 1.], &near);
    reject(&b, r, &[target, CASES[2]], None, Miss(0), 1);
    let signed = case(Preserve, &[-0., -2.], &[3., -8.]);
    reject(&b, r, &[CASES[1], signed], None, Miss(1), 1);
    let huge = case(Target, &[f32::MAX, 0.], &[1., -2.]);
    reject(&b, r, &[huge, CASES[2]], None, Forward(0), 0);
    wrong.new = f32::MAX.to_bits();
    reject(&b, wrong, &CASES[1..], None, Forward(0), 1);
}

#[test]
fn a_setter_must_write_exactly_the_addressed_slot() {
    let b = base();
    for accepted in [false, true] {
        let outcome = with_writer(&b, request(&b), &CASES, None, |_, _, _, _| accepted);
        assert_eq!(outcome.err(), Some(Write));
    }
    for prefix in [false, true] {
        let outcome = with_writer(&b, request(&b), &CASES, None, |l, r, c, v| {
            if prefix {
                l.weights_mut()[0] = 3.;
            } else {
                l.biases_mut()[1] = -3.;
            }
            l.set_weight(r, c, v)
        });
        assert_eq!(outcome.err(), Some(Audit));
        assert_eq!(b, base());
    }
}

#[test]
fn address_crosses_a_leaky_layer_and_a_rectangular_row() {
    let hidden = vec![1., 0., 0., 1., 1., 1.];
    let output = vec![1., 0., 0., 0., 0., -1.];
    let leaky = Activation::LeakyReLU(0.5);
    let first = Layer::with_weights(2, 3, hidden, vec![0., 0., 1.], leaky).unwrap();
    let last = Layer::with_weights(3, 2, output, vec![1., 1.], Activation::Linear).unwrap();
    let mut b = Network::new(vec![first, last]).unwrap().to_bytes();
    let cases = [
        case(Target, &[-2., -1.], &[0., -1.]),
        case(Preserve, &[0., -1.], &[1., 1.]),
    ];
    let corner = |bytes: &[u8]| Request {
        layer: 1,
        output: 1,
        input: Some(2),
        ..request(bytes)
    };
    // Both edits fit the same examples. The corner alone hides a transpose.
    let first_col = Request {
        input: Some(0),
        old: 0,
        new: 3f32.to_bits(),
        ..corner(&b)
    };
    for (r, slot, value) in [(corner(&b), 90..94, 2f32), (first_col, 82..86, 3.)] {
        let (edited, _) = checked_edit(&b, r, &cases, None).unwrap();
        let mut expected = b.clone();
        expected[slot].copy_from_slice(&value.to_le_bytes());
        assert_eq!(edited, expected);
    }
    for slope in NON_FINITE {
        b[21..25].copy_from_slice(&slope.to_le_bytes());
        reject(&b, corner(&b), &cases, None, NonFinite, 0);
    }
}

#[test]
fn hidden_fanout_and_softmax_can_change_two_rows() {
    let hidden = Layer::with_weights(1, 1, vec![-1.], vec![0.], Activation::Linear).unwrap();
    let output = Layer::with_weights(1, 2, vec![1., 2.], vec![0., 0.], Activation::Linear).unwrap();
    let b = Network::new(vec![hidden, output]).unwrap().to_bytes();
    let r = Request {
        input: Some(0),
        ..request(&b)
    };
    let cases = [
        case(Target, &[1.], &[2., 4.]),
        case(Preserve, &[0.], &[0., 0.]),
    ];
    checked_edit(&b, r, &cases, None).unwrap();
    let final_row = Request {
        layer: 1,
        old: 1f32.to_bits(),
        ..r
    };
    reject(&b, final_row, &cases, None, ImpossibleCoordinate(0), 0);

    let coupled =
        Layer::with_weights(1, 2, vec![-1., 0.], vec![0., 0.], Activation::Softmax).unwrap();
    let b = Network::new(vec![coupled]).unwrap().to_bytes();
    let r = Request {
        input: Some(0),
        new: 0,
        ..request(&b)
    };
    let cases = [
        case(Target, &[1.], &[0.5, 0.5]),
        case(Preserve, &[0.], &[0.5, 0.5]),
    ];
    checked_edit(&b, r, &cases, None).unwrap();
}

#[test]
fn bounds_precede_even_replay_and_decode() {
    let b = base();
    let r = request(&b);
    let mut cases = [CASES[2]; 64];
    cases[0] = CASES[0];
    let (_, record) = checked_edit(&b, r, &cases, None).unwrap();
    let big = vec![0u8; 2 * 1024 * 1024 + 1];
    let values = vec![0.; 65_536];
    let pair = |n| [case(Target, &values[..n], &[7., 3.]), CASES[2]];
    assert_eq!(check_limits(&big[1..], &pair(65_530)), Ok(()));
    for replay in [None, Some(&record)] {
        reject(&big, r, &CASES, replay, Limit, 0);
        reject(&b, r, &[CASES[0]; 65], replay, Limit, 0);
        reject(&b, r, &pair(65_531), replay, Limit, 0);
    }
}

fn check_slot(width: usize, height: usize, row: usize, col: usize) -> usize {
    let zeros = Layer::zeros(width, height, Activation::Linear).unwrap();
    let b = Network::new(vec![zeros]).unwrap().to_bytes();
    let r = Request {
        input: Some(col),
        output: row,
        old: 0,
        ..request(&b)
    };
    let mut x = vec![0.; width];
    x[col] = 1.;
    let mut y = vec![0.; height];
    y[row] = 2.;
    let (actual, _) = checked_edit(
        &b,
        r,
        &[
            case(Target, &x, &y),
            case(Preserve, &vec![0.; width], &vec![0.; height]),
        ],
        None,
    )
    .unwrap();
    let at = 21 + 4 * (row * width + col);
    let mut expected = b;
    expected[at..at + 4].copy_from_slice(&2f32.to_le_bytes());
    assert_eq!(actual, expected);
    actual.len()
}

#[test]
fn width_512_fits() {
    assert_eq!(check_slot(512, 512, 0, 1), 1_050_645);
}

proptest::proptest! {
    #[test]
    fn row_major_slot(row in 0..8usize, col in 0..8usize, tail in 0..5usize) {
        check_slot(col + 1 + tail, row + 2, row, col);
    }
}
