use super::*;
use crate::dense::DenseFormat;
use crate::measurement::gpu_test_lock;
use crate::testing::{Gpu, Random, floats};
use crate::{ELEMENT_THREADS, element_dispatch, msl};
use lattice_inference_core::routing_sigmoid;

mod products;

const PROBE: &str = r#"
kernel void probe_caps(
    device const float4* values [[buffer(0)]],
    device float2* output       [[buffer(1)]],
    constant uint& count        [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < count) {
        const float4 v = values[i];
        output[i] = float2(expert_sigmoid(v.x), expert_capped(v.x, v.y, v.z, v.w));
    }
}
"#;

fn gpu() -> Option<Gpu> {
    Gpu::new(
        &[
            msl::GEMV_DENSE,
            msl::GEMV_Q4,
            msl::EXPERTS,
            msl::GEMV_PACKED,
            msl::PACKED_EXPERTS,
            PROBE,
        ]
        .join("\n"),
    )
}

fn kernels(gpu: &Gpu) -> PackedExpertKernels {
    PackedExpertKernels::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap()
}

fn capped(gate: f64, up: f64, a: f64, b: f64) -> f64 {
    (a * (gate / a).tanh()) / (1.0 + (-gate).exp()) * (b * (up / b).tanh())
}

#[test]
fn the_sigmoid_matches_cpu_bits_and_the_caps_stay_finite() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let pipeline = make_pipeline(
        &gpu.device,
        &gpu.library,
        "probe_caps",
        ELEMENT_THREADS,
        InferenceError::Inference,
    )
    .unwrap();
    let edges = [
        0.0f32,
        -0.0,
        1e-30,
        -1e-30,
        1.0,
        -1.0,
        100.0,
        -100.0,
        1e30,
        -1e30,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut cases = Vec::new();
    for gate in edges {
        for up in edges {
            for [a, b] in [[4.0, 25.0], [0.75, 3.5]] {
                cases.push([gate, up, a, b]);
            }
        }
    }
    for n in 0..=115 {
        let middle = (n as f32 + 0.5) * std::f32::consts::LN_2;
        for value in [middle.next_down(), middle, middle.next_up()] {
            for x in [value, -value] {
                cases.push([x, 1.0, 4.0, 25.0]);
            }
        }
    }
    for x in [
        80.0f32,
        -80.0,
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
    ] {
        for gate in [x.next_up(), x.next_down(), x] {
            cases.push([gate, 1.0, 4.0, 25.0]);
        }
    }
    let mut random = Random(0xbd6c_84b7_1511_4574);
    for exponent in 0..=255 {
        for _ in 0..256 {
            let bits = (random.next() as u32 & 0x807f_ffff) | (exponent << 23);
            cases.push([f32::from_bits(bits), 1.0, 4.0, 25.0]);
        }
    }
    let input = gpu.buffer(&cases);
    let result = gpu.buffer(&vec![f32::NAN; cases.len() * 2]);
    gpu.run(|enc| {
        enc.set_compute_pipeline_state(&pipeline);
        bind(enc, 0, &input);
        bind(enc, 1, &result);
        scalar(enc, 2, &(cases.len() as u32));
        element_dispatch(enc, cases.len() as u32);
    });
    let values = floats(&result);
    assert_eq!(values.len(), cases.len() * 2);
    for (case, pair) in cases.into_iter().zip(values.chunks_exact(2)) {
        let x = case[0];
        if x.is_nan() {
            assert!(pair[0].is_nan() && pair[1].is_nan());
            continue;
        }
        assert_eq!(pair[0].to_bits(), routing_sigmoid(x).to_bits(), "{x:?}");
        let [gate, up, a, b] = case.map(f64::from);
        let expected = capped(gate, up, a, b);
        assert!(pair[1].is_finite(), "{case:?}");
        assert!(
            (f64::from(pair[1]) - expected).abs() <= 3e-6 * expected.abs().max(1e-30),
            "{case:?} gave {} instead of {expected}",
            pair[1]
        );
    }
}

#[derive(Clone)]
struct Setup {
    router: DenseMatrix,
    matrices: [PackedSlots; 2],
    options: CappedOptions,
    bias: Vec<f32>,
    multipliers: Option<Vec<[f32; 2]>>,
}

fn router(gpu: &Gpu, scores: &[f32], hidden: usize) -> DenseMatrix {
    let mut weights = vec![0.0_f32; scores.len() * hidden];
    for (row, &value) in weights.chunks_exact_mut(hidden).zip(scores) {
        row[0] = value;
    }
    DenseMatrix::new(
        &gpu.buffer(&weights),
        0,
        [scores.len(), hidden],
        DenseFormat::F32,
    )
    .unwrap()
}

impl Setup {
    fn zero(gpu: &Gpu, experts: usize, slots: usize, chosen: usize, nv: bool) -> Self {
        let stream = |bytes: usize| SlotMatrices {
            buffer: gpu.buffer(&vec![0u8; bytes * slots]),
            offset: 0,
            stride: bytes as u64,
        };
        let matrix = |n: usize| PackedSlots {
            codes: stream(if nv { n / 2 } else { n }),
            scales: stream(n / if nv { 16 } else { 32 }),
        };
        Self {
            router: router(gpu, &vec![0.0; experts], 32),
            options: CappedOptions {
                width: 32,
                slots,
                chosen,
                route_scale: 8.0,
                gate_cap: 4.0,
                up_cap: 25.0,
            },
            bias: vec![0.0; experts],
            matrices: [matrix(2048), matrix(1024)],
            multipliers: nv.then(|| vec![[1.0; 2]; experts]),
        }
    }

    fn layer(&self, gpu: &Gpu) -> Result<ExpertLayer<CappedExperts>, InferenceError> {
        let encoding = self
            .multipliers
            .as_deref()
            .map_or(ExpertEncoding::Mxfp8, ExpertEncoding::Nvfp4);
        ExpertLayer::packed(
            &gpu.device,
            self.router.clone(),
            self.options,
            &self.bias,
            self.matrices.clone(),
            encoding,
        )
    }
}

fn ranked(products: &[f32], bias: &[f32], chosen: usize) -> Vec<usize> {
    let keys: Vec<_> = products
        .iter()
        .zip(bias)
        .map(|(&p, &b)| routing_sigmoid(p) + b)
        .collect();
    let mut ids: Vec<_> = (0..keys.len()).collect();
    ids.sort_by(|&a, &b| match (keys[a].is_nan(), keys[b].is_nan()) {
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (true, true) => std::cmp::Ordering::Equal,
        (false, false) => keys[b].partial_cmp(&keys[a]).unwrap(),
    });
    ids.truncate(chosen);
    ids
}

fn check_routes(
    gpu: &Gpu,
    kernels: &PackedExpertKernels,
    rows: &[f32],
    bias: &[f32],
    chosen: usize,
) {
    let experts = bias.len();
    let count = rows.len() / experts;
    let mut setup = Setup::zero(gpu, experts, 1, chosen, true);
    setup.options.route_scale = 2.5;
    setup.bias.copy_from_slice(bias);
    let layer = setup.layer(gpu).unwrap();
    let scores = gpu.buffer(rows);
    let step = 3 * chosen + 1;
    let routes = gpu.buffer(&vec![0xdead_beefu32; count * step + 16]);
    gpu.run(|enc| kernels.choose(enc, &layer, &scores, &routes, count as u32));
    let words = route_words(&routes, 0, count * step + 16);
    assert_eq!(&words[count * step..], &[0xdead_beef; 16]);
    for (i, row) in rows.chunks_exact(experts).enumerate() {
        let ids = ranked(row, bias, chosen);
        let raw: Vec<_> = ids.iter().map(|&id| routing_sigmoid(row[id])).collect();
        let total = raw.iter().sum::<f32>();
        let record = &words[i * step..(i + 1) * step];
        let choices = read_choices(record, chosen);
        for (rank, actual) in choices.iter().enumerate() {
            let id = ids[rank];
            assert_eq!(actual.id, id, "row {i}, rank {rank}");
            assert_eq!(actual.slot, (id == 0).then_some(0));
            let expected = raw[rank] / (total + 1e-20) * 2.5;
            if expected.is_nan() {
                assert!(actual.weight.is_nan());
            } else {
                assert!(
                    actual.weight.is_finite()
                        && (actual.weight - expected).abs() <= 2e-6 * expected.abs(),
                    "row {i}, rank {rank}: {} != {expected}",
                    actual.weight
                );
            }
        }
        assert_eq!(
            record[3 * chosen] as usize,
            chosen - usize::from(ids.contains(&0))
        );
    }
}

#[test]
fn biased_routes_match_ten_thousand_rows_and_the_edge_cases() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let kernels = kernels(&gpu);
    let mut random = Random(0xe9de_f507_8a5b_2cb4);
    let products = random.grid(128 * 10_000, 1.0 / 16.0);
    let bias = random.grid(128, 1.0 / 512.0);
    check_routes(&gpu, &kernels, &products, &bias, 8);
    let nan = f32::from_bits(0x7fc0_0001);
    let inf = f32::INFINITY;
    let cases = [
        [-2.0, 2.0, 0.0, 0.0],
        [2.0, -2.0, 0.0, 0.0],
        [0.0, -0.0, 0.0, -0.0],
        [-inf, inf, inf, -inf],
        [nan, -inf, -nan, inf],
        [nan, -nan, nan, -nan],
        [-100.0, -80.0, -90.0, -inf],
        [-50.0, -49.0, -48.0, -47.0],
    ];
    let biased = [2.0, -2.0, 0.0, 0.0];
    assert_eq!(ranked(&cases[0], &biased, 1), [0]);
    assert_eq!(ranked(&cases[0], &[0.0; 4], 1), [1]);
    for bias in [biased, [0.0; 4], [nan, -inf, inf, -nan]] {
        for k in [1, 2, 4] {
            check_routes(&gpu, &kernels, cases.as_flattened(), &bias, k);
        }
    }
    let mut last = [0.0; MAX_EXPERTS];
    last[MAX_EXPERTS - 1] = 2.0;
    check_routes(&gpu, &kernels, &[0.0; MAX_EXPERTS], &last, MAX_CHOSEN);
}

#[test]
fn expert_configuration_and_storage_are_checked_before_use() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let base = Setup::zero(&gpu, 4, 3, 2, true);
    let refused = |case: &Setup| assert!(case.layer(&gpu).is_err());
    assert!(base.layer(&gpu).is_ok());
    for (n, k) in [(4, 0), (4, 5), (32, 17), (1025, 1)] {
        refused(&Setup::zero(&gpu, n, 1, k, true));
    }
    refused(&Setup::zero(&gpu, 3, 4, 2, true));
    let mut bad = base.clone();
    bad.options.slots = 0;
    refused(&bad);
    for (width, expected) in [
        (0, "blocks"),
        (31, "blocks"),
        (usize::MAX - 31, "gate/up rows"),
        (1 << 26, "gate/up matrix"),
    ] {
        let mut bad = base.clone();
        bad.options.width = width;
        let err = bad.layer(&gpu).unwrap_err().to_string();
        assert!(err.contains(expected), "{err}");
    }
    let mut bad = base.clone();
    bad.router = router(&gpu, &[0.0; 4], 15);
    refused(&bad);
    let mut mx = Setup::zero(&gpu, 4, 3, 2, false);
    mx.options.width = 16;
    refused(&mx);
    mx.options.width = 32;
    mx.router = router(&gpu, &[0.0; 4], 16);
    refused(&mx);
    for value in [
        -1.0,
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(1),
        f64::MAX as f32,
        f64::MIN_POSITIVE as f32,
    ] {
        for field in 0..3 {
            let mut bad = base.clone();
            match field {
                0 => bad.options.route_scale = value,
                1 => bad.options.gate_cap = value,
                _ => bad.options.up_cap = value,
            }
            refused(&bad);
        }
    }
    let mut bad = base.clone();
    bad.options.gate_cap = f32::MAX;
    refused(&bad);
    for n in [3, 5] {
        let mut bad = base.clone();
        bad.bias.resize(n, 0.0);
        refused(&bad);
        let mut bad = base.clone();
        bad.multipliers.as_mut().unwrap().resize(n, [1.0; 2]);
        refused(&bad);
    }
    for field in 0..2 {
        for value in [-1.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut bad = base.clone();
            bad.multipliers.as_mut().unwrap()[3][field] = value;
            refused(&bad);
        }
    }
    let mut zero = base.clone();
    zero.multipliers.as_mut().unwrap()[3] = [0.0; 2];
    let mut layer = zero.layer(&gpu).unwrap();
    assert!(layer.set_slot(4, None).is_err());
    assert!(layer.set_slot(3, Some(3)).is_err());
    assert!(layer.set_slot(3, Some(2)).is_ok());
    for nv in [false, true] {
        let valid = Setup::zero(&gpu, 4, 3, 2, nv);
        assert!(valid.layer(&gpu).is_ok());
        for i in 0..4 {
            for fault in 0..8 {
                let mut bad = valid.clone();
                let m = &mut bad.matrices[i / 2];
                let stream = if i & 1 == 0 {
                    &mut m.codes
                } else {
                    &mut m.scales
                };
                match fault {
                    0 => stream.offset = 1,
                    1 => stream.offset = u64::MAX,
                    2 => stream.stride -= 1,
                    3 => stream.stride += 1,
                    4 => stream.stride = u64::MAX,
                    5 => stream.stride = 1 << 63,
                    6 => stream.stride = (1 << 63) - 1,
                    _ => {
                        stream.buffer = gpu.buffer(&vec![0u8; stream.buffer.length() as usize - 1])
                    }
                }
                refused(&bad);
            }
        }
    }
}

#[test]
fn invalid_vectors_never_start_scoring() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let kernels = kernels(&gpu);
    let mut setup = Setup::zero(&gpu, 4, 4, 2, true);
    let scoring = gpu.buffer(&[0.0_f32; 128]);
    setup.router = DenseMatrix::new(&scoring, 0, [4, 32], DenseFormat::F32).unwrap();
    let layer = setup.layer(&gpu).unwrap();
    let one = ExpertRoute::new(&gpu.device, 1).unwrap();
    let two = ExpertRoute::new(&gpu.device, 2).unwrap();
    let many = Setup::zero(&gpu, 128, 1, 1, false).layer(&gpu).unwrap();
    let input = gpu.buffer(&[1.0_f32; 64]);
    let inner = gpu.buffer(&[2.0_f32; 64]);
    let output = gpu.buffer(&[3.0_f32; 64]);
    let short = gpu.buffer(&[0_u8; 127]);
    let narrow = gpu.buffer(&[0_u8; 255]);
    // A panic while the encoder is open aborts the process and hides its own
    // message, so the answers are collected here and checked after the run.
    let mut answers = Vec::new();
    gpu.run(|enc| {
        let mut reject = |bank, route, input, inner, output| {
            let buffers = ExpertVectors {
                input,
                inner,
                output,
            };
            answers.push(kernels.encode_layer(enc, bank, route, buffers, ExpertOutput::Replace));
        };
        reject(&layer, &one, &input, &inner, &output);
        reject(&many, &one, &input, &inner, &output);
        reject(&layer, &two, &short, &inner, &output);
        reject(&layer, &two, &input, &narrow, &output);
        reject(&layer, &two, &input, &inner, &short);
        reject(&layer, &two, &inner, &inner, &output);
        reject(&layer, &two, &input, &output, &output);
        for weights in [
            &scoring,
            &setup.matrices[0].codes.buffer,
            &setup.matrices[0].scales.buffer,
            &setup.matrices[1].codes.buffer,
            &setup.matrices[1].scales.buffer,
        ] {
            reject(&layer, &two, &input, weights, &output);
            reject(&layer, &two, &input, &inner, weights);
        }
    });
    assert_eq!(answers.len(), 17);
    for (case, answer) in answers.iter().enumerate() {
        // GemvDense would also reject some of these. The step must reject them
        // itself, before it reaches the scoring pipeline.
        assert!(
            matches!(answer, Err(InferenceError::InvalidInput(text)) if text.contains("expert")),
            "case {case}: {answer:?}"
        );
    }
    assert_eq!(floats(&input), [1.0; 64]);
    assert_eq!(floats(&inner), [2.0; 64]);
    assert_eq!(floats(&output), [3.0; 64]);
    assert_eq!(two.missing(), 0);
    assert_eq!(two.read()[0].weight, 0.0);
}
