use super::*;
use crate::testing::{bits, largest_difference};

fn factors(id: usize) -> [f32; 2] {
    [
        0.25 + (id % 7) as f32 / 8.0,
        0.25 + ((id * 5 + 2) % 11) as f32 / 16.0,
    ]
}

// A few signed nonzero entries per row keep the wide reference cheap even
// for 2,304 columns. Exercise both nibbles and the first and last blocks.
fn entries(id: usize, row: usize, columns: usize) -> [(usize, usize, bool); 5] {
    let seed = id * 37 + row * 71;
    let positions = [0, 1, 2 + seed % (columns - 4), columns - 2, columns - 1];
    std::array::from_fn(|j| {
        let index = (seed + j * 3 + row / 2) % 7;
        (positions[j], index, (id * 5 + row * 3 + j) % 11 < 5)
    })
}

fn power(id: usize, row: usize, group: usize) -> usize {
    (id + row * 3 + group * 7) % 5
}

fn matrix(gpu: &Gpu, ids: &[usize], rows: usize, cols: usize, nv: bool) -> PackedSlots {
    let block = if nv { 16 } else { 32 };
    let bytes = rows * cols / if nv { 2 } else { 1 };
    let scales = rows * cols / block;
    let mut data = vec![0u8; 3 + (bytes + 11) * ids.len()];
    let mut local = vec![0u8; 7 + (scales + 13) * ids.len()];
    for (slot, &id) in ids.iter().enumerate() {
        let start = 3 + slot * (bytes + 11);
        let scale_start = 7 + slot * (scales + 13);
        for row in 0..rows {
            for (col, index, negative) in entries(id, row, cols) {
                let i = row * cols + col;
                let q = power(id, row, col / block) as u8;
                if nv {
                    let code = (index as u8 + 1) | (u8::from(negative) << 3);
                    data[start + i / 2] |= code << (4 * (i & 1));
                    local[scale_start + i / 16] = (3 + q) << 3;
                } else {
                    let code = [0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c][index];
                    data[start + i] = code | (u8::from(negative) << 7);
                    local[scale_start + i / 32] = 123 + q;
                }
            }
        }
    }
    PackedSlots {
        codes: SlotMatrices {
            buffer: gpu.buffer(&data),
            offset: 3,
            stride: (bytes + 11) as u64,
        },
        scales: SlotMatrices {
            buffer: gpu.buffer(&local),
            offset: 7,
            stride: (scales + 13) as u64,
        },
    }
}

fn wide_row(id: usize, row: usize, x: &[f64], nv: bool) -> f64 {
    let block = if nv { 16 } else { 32 };
    entries(id, row, x.len())
        .into_iter()
        .map(|(col, index, negative)| {
            let magnitude = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][index];
            let sign = if negative { -1.0 } else { 1.0 };
            let scale = [0.0625, 0.125, 0.25, 0.5, 1.0][power(id, row, col / block)];
            x[col] * sign * magnitude * scale
        })
        .sum()
}

fn reference(setup: &Setup, ids: &[usize], scores: &[f32], x: &[f32], add: bool) -> Vec<f64> {
    let nv = setup.multipliers.is_some();
    let p = setup.options;
    let x = crate::testing::wide(x);
    let mut y = if add { x.clone() } else { vec![0.0; x.len()] };
    let raw: Vec<_> = ids
        .iter()
        .map(|&id| 1.0 / (1.0 + (-f64::from(scores[id])).exp()))
        .collect();
    let total = raw.iter().sum::<f64>() + 1e-20;
    for (&id, score) in ids.iter().zip(raw) {
        let [first, second] = if nv {
            factors(id).map(f64::from)
        } else {
            [1.0; 2]
        };
        let values: Vec<_> = (0..p.width)
            .map(|j| {
                let gate = wide_row(id, 2 * j, &x, nv) * first;
                let up = wide_row(id, 2 * j + 1, &x, nv) * first;
                capped(gate, up, f64::from(p.gate_cap), f64::from(p.up_cap))
            })
            .collect();
        let weight = score / total * f64::from(p.route_scale);
        for (row, out) in y.iter_mut().enumerate() {
            *out += weight * wide_row(id, row, &values, nv) * second;
        }
    }
    y
}

fn step(
    gpu: &Gpu,
    kernels: &PackedExpertKernels,
    layer: &ExpertLayer<CappedExperts>,
    x: &[f32],
    mode: ExpertOutput,
) -> (Vec<f32>, ExpertRoute) {
    const SENTINEL: f32 = 98765.0;
    let p = layer.bank.params;
    let chosen = p.chosen as usize;
    let scratch = (chosen * p.width as usize).max(layer.params.experts as usize);
    let route = ExpertRoute::new(&gpu.device, chosen).unwrap();
    let mut data = x.to_vec();
    data.push(SENTINEL);
    let input = gpu.buffer(&data);
    let inner = gpu.buffer(&vec![SENTINEL; scratch + 1]);
    let output = if mode == ExpertOutput::Add {
        input.clone()
    } else {
        gpu.buffer(&vec![SENTINEL; x.len() + 1])
    };
    gpu.run(|enc| {
        let buffers = ExpertVectors {
            input: &input,
            inner: &inner,
            output: &output,
        };
        kernels
            .encode_layer(enc, layer, &route, buffers, mode)
            .unwrap();
    });
    let mut y = floats(&output);
    assert_eq!(y.pop(), Some(SENTINEL));
    assert_eq!(floats(&inner)[scratch], SENTINEL);
    if mode == ExpertOutput::Replace {
        assert_eq!(floats(&input), data);
    }
    (y, route)
}

fn fixture(
    gpu: &Gpu,
    shape: [usize; 3],
    ranked_ids: &[usize],
    slots: &[usize],
    nv: bool,
) -> (Setup, Vec<f32>) {
    let [hidden, width, experts] = shape;
    let scores: Vec<_> = (0..experts)
        .map(|id| ((id * 13) % 33) as f32 / 4.0 - 4.0)
        .collect();
    let mut bias = vec![0.0; experts];
    for (rank, &id) in ranked_ids.iter().enumerate() {
        bias[id] = 2.0 * (ranked_ids.len() - rank) as f32;
    }
    let setup = Setup {
        router: router(gpu, &scores, hidden),
        matrices: [
            matrix(gpu, slots, 2 * width, hidden, nv),
            matrix(gpu, slots, hidden, width, nv),
        ],
        options: CappedOptions {
            width,
            slots: slots.len(),
            chosen: ranked_ids.len(),
            route_scale: 8.0,
            gate_cap: 4.0,
            up_cap: 25.0,
        },
        bias,
        multipliers: nv.then(|| (0..experts).map(factors).collect()),
    };
    (setup, scores)
}

fn placed(gpu: &Gpu, setup: &Setup, slots: &[usize]) -> ExpertLayer<CappedExperts> {
    let mut layer = setup.layer(gpu).unwrap();
    for id in 0..slots.len() {
        layer.set_slot(id, None).unwrap();
    }
    for (slot, &id) in slots.iter().enumerate() {
        layer.set_slot(id, Some(slot)).unwrap();
    }
    layer
}

#[test]
fn capped_expert_outputs_match_an_independent_wide_sum_in_rank_order() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let kernels = kernels(&gpu);
    let mut random = Random(0x2382_185e_4617_7411);
    let ids = [127, 3, 97, 42, 88, 2, 99, 64];
    for nv in [true, false] {
        for shape in [
            [32, 32, 4],
            [64, 96, 128],
            [2304, 2304, 128],
            [2304, 1152, 128],
            [48, 16, 4],
        ] {
            let [hidden, _, experts] = shape;
            if hidden == 48 && !nv {
                continue;
            }
            let ranks: &[usize] = if experts == 4 { &[3, 0] } else { &ids };
            let mut slots = ranks.to_vec();
            slots.rotate_right(1);
            let (mut setup, scores) = fixture(&gpu, shape, ranks, &slots, nv);
            if hidden == 64 {
                setup.options.gate_cap = 0.75;
                setup.options.up_cap = 3.5;
                setup.options.route_scale = 3.25;
            }
            let mut x = random.grid(hidden, 1.0 / 128.0);
            x[0] = 1.0;
            for chosen in [1, ranks.len()] {
                setup.options.chosen = chosen;
                let layer = placed(&gpu, &setup, &slots);
                for mode in [ExpertOutput::Replace, ExpertOutput::Add] {
                    let (got, route) = step(&gpu, &kernels, &layer, &x, mode);
                    assert_eq!(route.missing(), 0);
                    for (i, c) in route.read().iter().enumerate() {
                        assert_eq!(c.id, ranks[i]);
                        assert_eq!(c.slot, slots.iter().position(|&s| s == c.id));
                    }
                    let expected = reference(
                        &setup,
                        &ranks[..chosen],
                        &scores,
                        &x,
                        mode == ExpertOutput::Add,
                    );
                    let scale = expected.iter().map(|v| v.abs()).fold(0.0, f64::max);
                    assert!(scale.is_finite() && scale > 0.0 && got.iter().all(|v| v.is_finite()));
                    let diff = largest_difference(&got, &expected);
                    assert!(
                        diff <= 1e-4 * scale,
                        "{shape:?}, nvfp4={nv}, {chosen}, {mode:?}: diff {diff}, scale {scale}"
                    );
                }
            }
        }
    }
}

#[test]
fn multipliers_stay_with_the_expert_when_slots_move() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let kernels = kernels(&gpu);
    let ids = [7, 1, 6, 0];
    let moved = [1, 6, 0, 7];
    let mut x = Random(221).grid(64, 1.0 / 64.0);
    x[0] = 1.0;
    for nv in [true, false] {
        let make = |slots: &[usize]| {
            let (mut setup, _) = fixture(&gpu, [64, 96, 8], &ids, slots, nv);
            setup.options.route_scale = 3.25;
            setup.options.gate_cap = 0.75;
            setup.options.up_cap = 3.5;
            placed(&gpu, &setup, slots)
        };
        let first = make(&ids);
        let mut second = make(&moved);
        let run =
            |l: &ExpertLayer<CappedExperts>| step(&gpu, &kernels, l, &x, ExpertOutput::Replace);
        let (base, seen) = run(&first);
        let (after, route) = run(&second);
        assert_eq!(route.missing(), 0);
        assert!(base.iter().all(|v| v.is_finite()) && base.iter().any(|&v| v != 0.0));
        assert_eq!(bits(&base), bits(&after));
        for (a, b) in seen.read().iter().zip(route.read()) {
            assert_eq!((a.id, a.weight.to_bits()), (b.id, b.weight.to_bits()));
            assert_ne!(a.slot, b.slot);
        }
        for (i, id) in [7, 6].into_iter().enumerate() {
            second.set_slot(id, None).unwrap();
            let (bad, route) = run(&second);
            assert_eq!(route.missing(), i + 1);
            assert!(bad.iter().all(|v| v.is_nan()));
            assert!(route.read().iter().any(|c| c.id == id && c.slot.is_none()));
        }
    }
}

#[test]
fn cancellation_preserves_rank_order_and_starts_from_the_old_output() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let kernels = kernels(&gpu);
    let big = 268435456.0_f32;
    for nv in [true, false] {
        let mut setup = Setup::zero(&gpu, 4, 4, 4, nv);
        setup.options.route_scale = 4.0;
        setup.options.gate_cap = 1.0;
        setup.options.up_cap = 1.0;
        // All raw scores equal. Rank order is 0,2,1,3. The middle unit is
        // lost in +big, +1, -big, +1, but survives in expert id order.
        setup.bias = vec![4.0, 2.0, 3.0, 1.0];
        let [first, second] = &mut setup.matrices;
        let fill = |m: &mut SlotMatrices, b: u8| {
            m.buffer = gpu.buffer(&vec![b; m.buffer.length() as usize]);
        };
        fill(&mut first.codes, if nv { 0x22 } else { 0x38 });
        fill(&mut first.scales, if nv { 56 } else { 127 });
        let mut codes = vec![0u8; second.codes.buffer.length() as usize];
        let mut scales = vec![0u8; second.scales.buffer.length() as usize];
        for id in 0..4 {
            for row in 0..32 {
                let i = id * 32 + row;
                if nv {
                    codes[i * 16] = if id == 1 { 0x0a } else { 0x02 };
                    scales[i * 2] = 56;
                } else {
                    codes[i * 32] = if id == 1 { 0xb8 } else { 0x38 };
                    scales[i] = if id < 2 { 155 } else { 127 };
                }
            }
        }
        second.codes.buffer = gpu.buffer(&codes);
        second.scales.buffer = gpu.buffer(&scales);
        if let Some(factors) = &mut setup.multipliers {
            factors[0][1] = big;
            factors[1][1] = big;
        }
        let layer = setup.layer(&gpu).unwrap();
        let (values, route) = step(&gpu, &kernels, &layer, &[100.0; 32], ExpertOutput::Replace);
        assert_eq!(
            route.read().iter().map(|c| c.id).collect::<Vec<_>>(),
            [0, 2, 1, 3]
        );
        assert_eq!(values, [1.0; 32]);
        // Start from +big and apply -big first. Adding +big after forming the
        // expert sum instead would lose the following unit.
        setup.options.chosen = 2;
        setup.options.route_scale = 2.0;
        setup.bias = vec![0.0, 3.0, 2.0, 1.0];
        let layer = setup.layer(&gpu).unwrap();
        let (values, _) = step(&gpu, &kernels, &layer, &[big; 32], ExpertOutput::Add);
        assert_eq!(values, [1.0; 32]);
    }
}
