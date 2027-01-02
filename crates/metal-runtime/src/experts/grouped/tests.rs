//! Grouped routing and products against a stable sort and independent FP64 sums.

use super::super::tests::{Layer, product, reference_route, router as router_values};
use super::*;
use crate::half::HalfGemmQ4;
use crate::measurement::gpu_test_lock;
use crate::testing::{Gpu, Random, bits, floats, largest_difference, wide};
use crate::{concat_msl, msl};

const SENTINEL: u32 = 0x37ad_cafe;

fn routes(counts: &[usize], chosen: usize) -> Vec<u32> {
    let size = counts.iter().sum::<usize>();
    let m = size / chosen;
    assert_eq!(m * chosen, size);
    assert!(counts.iter().all(|&n| n <= m));
    let ids: Vec<_> = counts
        .iter()
        .enumerate()
        .flat_map(|(id, n)| std::iter::repeat_n(id as u32, *n))
        .collect();
    let mut out = vec![SENTINEL; m * (3 * chosen + 1)];
    for (i, row) in out.chunks_exact_mut(3 * chosen + 1).enumerate() {
        for rank in 0..chosen {
            let slot = (i + rank) % chosen;
            let slot = if i.is_multiple_of(2) {
                slot
            } else {
                chosen - 1 - slot
            };
            let id = ids[slot * m + i];
            row[rank] = id;
            row[2 * chosen + rank] = counts.len() as u32 - 1 - id;
        }
        row[3 * chosen] = 0;
    }
    out
}

fn check_tables(
    gpu: &Gpu,
    grouping: &Grouping,
    p: Shape,
    tiles: Tiles,
    choices: &[u32],
    expected: Option<[u32; 3]>,
) {
    let (m, e, k) = (p.vectors as usize, p.experts as usize, p.chosen as usize);
    let route = gpu.buffer(choices);
    assert_eq!(choices.len(), p.route_words());
    let t = Tables {
        masks: gpu.buffer(&vec![SENTINEL; p.mask_words() + 1]),
        work: gpu.buffer(&[SENTINEL; WORK_WORDS + 1]),
        index: gpu.buffer(&vec![SENTINEL; (m * k).div_ceil(2) + 1]),
    };
    gpu.run(|enc| {
        grouping.ballots(enc, p, &route, &t);
        grouping.jobs(enc, p, tiles, &t);
        grouping.indices(enc, p, &route, &t);
    });
    assert_eq!(bits(&floats(&route)), choices, "intact routes");
    let masks = bits(&floats(&t.masks));
    let work = bits(&floats(&t.work));
    let packed = bits(&floats(&t.index));
    let index: &[u16] = bytemuck::cast_slice(&packed);
    assert_eq!(masks[p.mask_words()], SENTINEL, "last ballot");
    assert_eq!(work[WORK_WORDS], SENTINEL, "last task");
    let clean = [SENTINEL; 2];
    let suffix: &[u16] = bytemuck::cast_slice(&clean);
    assert_eq!(
        &index[m * k..],
        &suffix[4 - (index.len() - m * k)..],
        "last input rank"
    );
    let Some(expected) = expected else {
        assert_eq!(&work[..4], &[0, 0, 0, 1], "invalid population");
        for grid in work[4..28].chunks_exact(4) {
            assert_eq!(grid, [1, 1, 1, 0], "safe invalid grid");
        }
        assert!(
            work[285..].iter().chain(&packed).all(|&v| v == SENTINEL),
            "no invalid jobs or ranks"
        );
        return;
    };
    let mut sorted = Vec::with_capacity(m * k);
    let mut ballots = vec![0; p.mask_words()];
    for (i, row) in choices.chunks_exact(3 * k + 1).enumerate() {
        for (rank, &id) in row[..k].iter().enumerate() {
            sorted.push((id, (i * k + rank) as u16));
            ballots[id as usize * m.div_ceil(32) + i / 32] |= 1u32 << (i % 32);
        }
    }
    sorted.sort_by_key(|v| v.0);
    assert_eq!(work[3], 0, "valid population");
    assert_eq!(masks[..p.mask_words()], ballots, "ballot by expert");
    assert_eq!(&work[..3], &expected, "three tier counts");
    for (pos, &(_, source)) in sorted.iter().enumerate() {
        assert_eq!(index[pos], source, "stable input and rank at {pos}");
    }
    let starts = [285usize, 285 + 512, 285 + 1024, WORK_WORDS];
    let mut cursor = [starts[0], starts[1], starts[2]];
    for id in 0..=256u32 {
        let start = sorted.partition_point(|v| v.0 < id);
        assert_eq!(
            work[28 + id as usize] as usize,
            start,
            "exclusive offset {id}"
        );
        if id as usize >= e {
            continue;
        }
        let n = sorted.partition_point(|v| v.0 <= id) - start;
        if n == 0 {
            continue;
        }
        let tier = tiles.most.iter().filter(|&&most| n > most as usize).count();
        let tile = tiles.rows[tier] as usize;
        for first in (0..n).step_by(tile) {
            let job = work[cursor[tier]];
            assert_eq!(job & 1023, id, "task expert");
            assert_eq!((job >> 10) & 1023, first as u32, "task offset");
            assert_eq!((job >> 20) + 1, (n - first).min(tile) as u32, "task rows");
            cursor[tier] += 1;
        }
    }
    for (tier, &count) in expected.iter().enumerate() {
        assert_eq!(cursor[tier], starts[tier] + count as usize, "jobs written");
        assert!(
            work[cursor[tier]..starts[tier + 1]]
                .iter()
                .all(|&x| x == SENTINEL),
            "unused jobs"
        );
        for (pass, x) in tiles.grid.chunks_exact(3).enumerate() {
            let a = 4 + 4 * (3 * pass + tier);
            let grid = if count == 0 {
                [1, 1, 1, 0]
            } else {
                [x[tier], count, 1, 0]
            };
            assert_eq!(&work[a..a + 4], grid, "grid {pass} tier {tier}");
        }
    }
}

#[test]
fn extreme_populations_keep_every_rank_and_fill_each_table_to_its_limit() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let group = Grouping::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap();
    // The tasks of the FP32 tiles, and of the half-precision ones.
    for (runs, chosen, full, half) in [
        (&[(256, 2)][..], 8, [512, 0, 0], [256, 0, 0]),
        (&[(256, 3)][..], 8, [0, 256, 0], [256, 0, 0]),
        (&[(256, 9)][..], 8, [0, 512, 0], [256, 0, 0]),
        (
            &[(248, 33), (1, 8), (7, 0)][..],
            8,
            [0, 1, 496],
            [1, 248, 0],
        ),
        (
            &[(1, 1009), (6, 993), (1, 481), (248, 3)][..],
            8,
            [0, 248, 240],
            [248, 0, 60],
        ),
        (
            &[(1, 817), (6, 801), (1, 289), (248, 3)][..],
            8,
            [0, 248, 192],
            [248, 0, 52],
        ),
        (&[(8, 931), (248, 3)][..], 8, [0, 248, 240], [248, 0, 64]),
        (&[(8, 962), (248, 2)][..], 8, [496, 0, 248], [248, 0, 64]),
        (&[(8, 1024), (248, 0)][..], 8, [0, 0, 256], [0, 0, 64]),
        (
            &[(1, 64), (1, 65), (1, 128), (1, 129)][..],
            2,
            [0, 0, 14],
            [0, 1, 4],
        ),
        (
            &[
                (1, 1),
                (1, 2),
                (1, 3),
                (1, 4),
                (1, 8),
                (1, 9),
                (1, 16),
                (1, 17),
                (1, 31),
                (1, 32),
                (1, 33),
                (1, 36),
                (12, 8),
            ][..],
            8,
            [3, 19, 7],
            [22, 2, 0],
        ),
        (&[(1, 33)][..], 1, [0, 0, 2], [0, 1, 0]),
        (&[(33, 2)][..], 2, [66, 0, 0], [33, 0, 0]),
        (&[(33, 3)][..], 3, [0, 33, 0], [33, 0, 0]),
    ] {
        let counts: Vec<_> = runs
            .iter()
            .flat_map(|&(n, s)| std::iter::repeat_n(s, n))
            .collect();
        let valid = routes(&counts, chosen);
        let p = Shape {
            vectors: (counts.iter().sum::<usize>() / chosen) as u32,
            experts: counts.len() as u32,
            chosen: chosen as u32,
            width: 512,
            stripe: 256,
        };
        for (tiles, expected) in [(Tiles::full(p, 1), full), (Tiles::half(p), half)] {
            let mut choices = valid.clone();
            check_tables(&gpu, &group, p, tiles, &choices, Some(expected));
            let prev = choices.len() - (3 * chosen + 1);
            choices[prev] = p.experts;
            check_tables(&gpu, &group, p, tiles, &choices, None);
            if chosen > 1 {
                choices[prev] = choices[prev + 1];
                check_tables(&gpu, &group, p, tiles, &choices, None);
            }
        }
    }
}

#[test]
fn the_grids_cover_every_row_of_the_matrices() {
    let p = Shape {
        vectors: 9,
        experts: 7,
        chosen: 3,
        width: 544,
        stripe: 256,
    };
    let (full, half) = (Tiles::full(p, 1), Tiles::half(p));
    assert_eq!(full.grid, [544, 17, 17, 32, 8, 8]);
    assert_eq!(Tiles::full(p, 2).grid, [272, 17, 17, 32, 8, 8]);
    assert_eq!(half.grid, [9, 9, 9, 4, 4, 4]);
    assert_eq!((full.most, full.rows), ([2, 16], [1, 8, 32]));
    assert_eq!((half.most, half.rows), ([32, 64], [32, 64, 128]));
    let narrow = Shape { stripe: 32, ..p };
    assert_eq!(Tiles::half(narrow).grid[3..], [1, 1, 1]);
    // The largest tile can start at the last of the 27 inputs.
    assert_eq!(half::vectors(p.vectors * p.chosen), 26 + 128);
}

const SHADERS: &str = concat_msl!(
    msl::GEMV_Q4,
    msl::GEMV_DENSE,
    msl::EXPERTS,
    msl::GEMM,
    msl::GROUPED_EXPERTS
);

fn gpu() -> Option<Gpu> {
    Gpu::new_apple7(SHADERS)
}

fn router(gpu: &Gpu, n: usize, h: usize) -> DenseMatrix {
    let mut weights = vec![0u16; n * h + 4];
    for e in 0..n {
        weights[2 + e * h + e % h] = 0x3f80;
    }
    DenseMatrix::new(&gpu.buffer(&weights), 4, [n, h], DenseFormat::Bf16).unwrap()
}

fn check_route(batch: &ExpertBatch, i: usize, route: &[(usize, f64)], order: &[usize]) {
    let chosen = batch.read(i).unwrap();
    assert_eq!(chosen.len(), route.len(), "route length");
    for (actual, &(id, weight)) in chosen.iter().zip(route) {
        assert_eq!(actual.id, id, "ranked id in row {i}");
        assert_eq!(actual.slot, Some(order[id]), "slot in row {i}");
        assert!(
            (f64::from(actual.weight) - weight).abs() < 1e-6,
            "softmax weight in row {i}"
        );
    }
}

/// The kernels, and whether their products run on the matrix units.
struct Kernels {
    grouped: GroupedExperts,
    rounds: bool,
}

impl std::ops::Deref for Kernels {
    type Target = GroupedExperts;

    fn deref(&self) -> &GroupedExperts {
        &self.grouped
    }
}

impl Kernels {
    fn all(gpu: &Gpu) -> Vec<Self> {
        let new = |half: Option<HalfGemmQ4>| {
            let error = InferenceError::Inference;
            let grouped = GroupedExperts::new(&gpu.device, &gpu.library, error).unwrap();
            Self {
                rounds: half.is_some(),
                grouped: match &half {
                    Some(half) => grouped.with_half(half),
                    None => grouped,
                },
            }
        };
        let half = HalfGemmQ4::new(&gpu.device, InferenceError::Inference).unwrap();
        if half.is_none() {
            eprintln!("[METAL_TEST_SKIP] context=metal-runtime reason=requires_apple10");
        }
        let half = half.map(|half| new(Some(half)));
        std::iter::once(new(None)).chain(half).collect()
    }

    fn bank(&self, mut bank: ExpertBank) -> ExpertBank {
        // SAFETY: no command uses the weights yet.
        assert!(!self.rounds || unsafe { bank.round_weights() }.unwrap());
        bank
    }

    fn batch(&self, gpu: &Gpu, layer: &ExpertLayer, capacity: usize) -> ExpertBatch {
        let mut batch = ExpertBatch::new(&gpu.device, layer, capacity).unwrap();
        if self.rounds {
            let widest = layer.bank.hidden.max(layer.bank.width);
            batch.round_inputs(&gpu.device, widest as usize, 2).unwrap();
            // What an earlier step left behind.
            let room = &batch.rounded.as_ref().unwrap().room;
            for buffer in [&room.values, &room.scales] {
                let count = buffer.length() as usize / 4;
                // SAFETY: the buffer is shared memory and no command uses it yet.
                unsafe { crate::context::write_at(buffer, 0, &vec![f32::NAN; count]) };
            }
        }
        batch
    }

    fn close(&self, out: &[f32], expected: &[f64], label: &str) {
        let peak = expected.iter().fold(0.0f64, |v, w| v.max(w.abs()));
        let err = largest_difference(out, expected);
        let limit = if self.rounds {
            1e-3 * peak
        } else {
            (1e-5 * peak).min(1e-4)
        };
        assert!(
            err <= limit,
            "{label} max diff {err} at {peak}, rounded: {}",
            self.rounds
        );
    }
}

#[test]
fn all_tiers_gather_their_inputs_and_use_slots_and_ranks_independently() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let mut random = Random(0x20261227);
    let (m, n, k, h, w) = (140, 24, 8, 288, 96);
    let source = Layer::new(&mut random, [h, w], n);
    let mut counts = vec![1, 2, 3, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 140];
    let left = m * k - counts.iter().sum::<usize>();
    counts.extend((0..n - counts.len()).map(|i| (left + i) / 10));
    let schedule = routes(&counts, k);
    let mut x = random.grid(m * h, 1.0 / 256.0);
    let mut expected = Vec::new();
    for (row, s) in x.chunks_exact_mut(h).zip(schedule.chunks_exact(3 * k + 1)) {
        for (rank, &e) in s[..k].iter().enumerate() {
            row[e as usize] = 2.0 - rank as f32 / 8.0;
        }
        let (ids, weights) = reference_route(&row[..n], k);
        let chosen: Vec<_> = ids.into_iter().zip(weights).collect();
        expected.push((source.weighted(&chosen, &wide(row)), chosen));
    }
    let input = gpu.buffer(&x);
    for grouped in &Kernels::all(&gpu) {
        let mut original = None;
        for reverse in [false, true] {
            let mut order: Vec<_> = (0..n).collect();
            if reverse {
                order.reverse();
            }
            let bank = grouped.bank(source.bank(&gpu, &order, reverse));
            let mut layer = ExpertLayer::new(&gpu.device, bank, router(&gpu, n, h), k).unwrap();
            for (id, &slot) in order.iter().enumerate() {
                layer.set_slot(id, Some(slot)).unwrap();
            }
            let mut batch = grouped.batch(&gpu, &layer, m + 1);
            assert!(batch.read(0).is_err(), "no unsubmitted row");
            let inner = gpu.buffer(&vec![-999.0f32; m * k * w + 1]);
            let output = gpu.buffer(&vec![555.0f32; m * h + 1]);
            let v = ExpertVectors {
                input: &input,
                inner: &inner,
                output: &output,
            };
            let control = gpu.buffer(&vec![333.0f32; m * k * w]);
            let reference = grouped
                .step(
                    &layer,
                    &batch,
                    ExpertVectors {
                        inner: &control,
                        ..v
                    },
                    ExpertOutput::Replace,
                    m,
                )
                .unwrap();
            gpu.run(|enc| reference.single_scores(enc).unwrap());
            let scores = floats(&control)[..m * n].to_owned();
            let step = grouped
                .step(&layer, &batch, v, ExpertOutput::Replace, m)
                .unwrap();
            for (row, from) in scores.chunks_exact(n).zip(x.chunks_exact(h)) {
                assert_eq!(row, &from[..n], "individual router scores");
            }
            assert!(step.tile.is_some(), "grouped router at {m}");
            assert_eq!(step.half.is_some(), grouped.rounds);
            gpu.run(|enc| step.scores(enc).unwrap());
            assert_eq!(floats(&inner)[..m * n], scores, "grouped router scores");
            gpu.run(|enc| {
                grouped
                    .encode(enc, &layer, &mut batch, v, ExpertOutput::Replace, m)
                    .unwrap()
            });
            assert!(batch.read(m).is_err(), "unused row");
            let result = floats(&output);
            assert_eq!(result[m * h], 555.0, "output bound");
            assert_eq!(floats(&inner)[m * k * w], -999.0, "scratch bound");
            for (i, (want, route)) in expected.iter().enumerate() {
                check_route(&batch, i, route, &order);
                grouped.close(&result[i * h..(i + 1) * h], want, "weighted products");
            }
            if let Some(old) = &original {
                assert_eq!(
                    &bits(&result),
                    old,
                    "permutation and separate gate/up buffers"
                );
            } else {
                original = Some(bits(&result));
            }
            // Keep the first query, change its neighbours so every choice crosses
            // from a single product to B8 and then B32. Also exercise in-place writes.
            let mixed_route = batch.read(0).unwrap();
            let mixed_result = wide(&result[..h]);
            for count in [2, 3, 4, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129] {
                let same = gpu.buffer(&x[..h].repeat(count));
                let inplace = ExpertVectors {
                    input: &same,
                    inner: &inner,
                    output: &same,
                };
                gpu.run(|enc| {
                    grouped
                        .encode(
                            enc,
                            &layer,
                            &mut batch,
                            inplace,
                            ExpertOutput::Replace,
                            count,
                        )
                        .unwrap()
                });
                assert_eq!(
                    batch.read(0).unwrap(),
                    mixed_route,
                    "changed neighbours at {count}"
                );
                for row in floats(&same).chunks_exact(h) {
                    grouped.close(row, &mixed_result, "neighbour effect");
                    grouped.close(row, &expected[0].0, "in place");
                }
            }
            // One expert occurs in just one row. Poison precisely that row on a miss.
            layer.set_slot(0, None).unwrap();
            gpu.run(|enc| {
                grouped
                    .encode(enc, &layer, &mut batch, v, ExpertOutput::Replace, m)
                    .unwrap()
            });
            let after = floats(&output);
            for (i, (_, route)) in expected.iter().enumerate() {
                let missing = route.iter().any(|&(id, _)| id == 0);
                let read = batch.read(i).unwrap();
                assert_eq!(
                    read.iter().filter(|entry| entry.slot.is_none()).count(),
                    missing as usize,
                    "missing slot"
                );
                let range = i * h..(i + 1) * h;
                if missing {
                    assert!(after[range].iter().all(|v| v.is_nan()), "missing product");
                } else {
                    assert_eq!(
                        bits(&after[range.clone()]),
                        bits(&result[range]),
                        "unaffected row"
                    );
                }
            }
        }
        assert_eq!(floats(&input), x, "input untouched");
    }
}

#[test]
fn all_tile_sizes_reduce_in_rank_order_from_the_shared_result() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let (h, w, k) = (32_usize, 32, 8);
    let source = Layer::cancellation(h, w);
    let order: Vec<_> = (0..k).rev().collect();
    for grouped in &Kernels::all(&gpu) {
        let bank = grouped.bank(source.bank(&gpu, &order, false));
        let table = DenseMatrix::new(
            &gpu.buffer(&vec![0u16; k * h]),
            0,
            [k, h],
            DenseFormat::Bf16,
        )
        .unwrap();
        let mut layer = ExpertLayer::new(&gpu.device, bank, table, k).unwrap();
        for (id, &slot) in order.iter().enumerate() {
            layer.set_slot(id, Some(slot)).unwrap();
        }
        let mut batch = grouped.batch(&gpu, &layer, 1024);
        let inner = gpu.buffer(&vec![f32::NAN; batch.inner_values()]);
        let mut token = vec![0.0f32; h];
        token[0] = 1.0;
        let input = gpu.buffer(&token.repeat(1024));
        let sum = 2f32.powi(-11);
        for m in [1024, 2, 8, 32, 96, 288, 3, 4, 9, 16, 17, 33, 64, 65] {
            for (mode, prior, expected) in [
                (ExpertOutput::Replace, 777.0f32, sum),
                (ExpertOutput::Add, -8192.0, -8192.0 + 2.0 * sum),
            ] {
                let output = gpu.buffer(&vec![prior; m * h]);
                let v = ExpertVectors {
                    input: &input,
                    inner: &inner,
                    output: &output,
                };
                gpu.run(|enc| grouped.encode(enc, &layer, &mut batch, v, mode, m).unwrap());
                assert!(batch.read(m).is_err(), "old ranks after {m} rows");
                for row in floats(&output).chunks_exact(h) {
                    assert_eq!(row[0], expected, "rank sum from {prior} at {m}");
                    assert!(
                        row[1..].iter().all(|&x| x
                            == if mode == ExpertOutput::Add {
                                prior
                            } else {
                                0.0
                            }),
                        "other columns"
                    );
                }
                for (id, choice) in batch.read(m - 1).unwrap().iter().enumerate() {
                    assert_eq!(
                        (choice.id, choice.slot, choice.weight),
                        (id, Some(7 - id), 0.125),
                        "tied route"
                    );
                }
            }
        }
    }
}

#[test]
fn distinct_rows_rank_ties_infinities_and_nans_like_the_cpu() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let grouped =
        GroupedExperts::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap();
    let (h, w, n, k) = (32, 32, 8, 4);
    let source = Layer::new(&mut Random(43), [h, w], n);
    let bank = source.bank(&gpu, &Vec::from_iter(0..n), true);
    let layer = ExpertLayer::new(&gpu.device, bank, router(&gpu, n, h), k).unwrap();
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let rows = [
        [inf, 1.0, -inf, nan, inf, inf, 2.0, 3.0],
        [nan; 8],
        [-inf, nan, -inf, nan, -inf, nan, nan, nan],
        [
            1.0,
            1.0,
            -0.0,
            0.0,
            1.0,
            f32::from_bits(1.0f32.to_bits() + 1),
            nan,
            -inf,
        ],
        [-inf, nan, 2.0, -1.0, 0.0, nan, nan, -inf],
    ];
    let m = rows.len();
    let mut batch = ExpertBatch::new(&gpu.device, &layer, m).unwrap();
    let mut scores = vec![999.0f32; batch.inner_values()];
    scores[..m * n].copy_from_slice(rows.as_flattened());
    let data = gpu.buffer(&vec![0.0f32; m * h]);
    let v = ExpertVectors {
        input: &data,
        inner: &gpu.buffer(&scores),
        output: &data,
    };
    let step = grouped
        .step(&layer, &batch, v, ExpertOutput::Replace, m)
        .unwrap();
    gpu.run(|enc| {
        step.select(enc);
        grouped
            .group
            .ballots(enc, step.p, &batch.routes, &batch.tables);
        grouped.group.jobs(enc, step.p, step.tiles(), &batch.tables);
    });
    batch.active = m;
    for (i, scores) in rows.iter().enumerate() {
        let (ids, weights) = reference_route(scores, k);
        for (actual, (id, w)) in batch
            .read(i)
            .unwrap()
            .iter()
            .zip(ids.into_iter().zip(weights))
        {
            assert_eq!(actual.id, id, "rank exceptional row {i}");
            assert!(
                (f64::from(actual.weight) - w).abs() <= 1e-6,
                "exceptional weight {i}"
            );
        }
    }
}

#[test]
fn grouped_limits_do_not_shrink_single_step_layers() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let source = Layer::new(&mut Random(409), [32, 32], 1);
    let layer = |e, k| {
        ExpertLayer::new(
            &gpu.device,
            source.bank(&gpu, &[0], false),
            router(&gpu, e, 32),
            k,
        )
        .unwrap()
    };
    for (e, k, label) in [
        (257, 8, "expert limit"),
        (256, 9, "choice limit"),
        (1024, 16, "single only"),
    ] {
        assert!(
            ExpertBatch::new(&gpu.device, &layer(e, k), 2).is_err(),
            "{label}"
        );
    }
    let f32 = DenseMatrix::new(&gpu.buffer(&[0f32; 64]), 0, [2, 32], DenseFormat::F32).unwrap();
    let full = ExpertLayer::new(&gpu.device, source.bank(&gpu, &[0], false), f32, 1).unwrap();
    assert!(
        ExpertBatch::new(&gpu.device, &full, 2).is_err(),
        "BF16 required"
    );
    let valid = layer(256, 8);
    for m in [0, 1, 1025, usize::MAX] {
        assert!(
            ExpertBatch::new(&gpu.device, &valid, m).is_err(),
            "row limit {m}"
        );
    }
    let max = ExpertBatch::new(&gpu.device, &valid, 1024).unwrap();
    assert_eq!(max.tables.work.length(), 7220, "grid and job bytes");
    assert_eq!(max.tables.masks.length(), 32768, "ballot bytes");
    assert_eq!(max.tables.index.length(), 16384, "rank bytes");
    assert_eq!(max.routes.length(), 102400, "route bytes");
    assert_eq!(max.contributions.length(), 1048576, "small output scratch");
    assert_eq!(max.inner_values(), 1024 * 256, "maximum rows");
    let mut big = layer(256, 1);
    let b = ExpertBatch::new(&gpu.device, &big, 3).unwrap();
    assert_eq!(b.inner_values(), 3 * 256, "scores wider than expert");
    big.bank.hidden = 1 << 31;
    assert!(Shape::new(&big, 2).is_err(), "input count overflow");
    big.bank.hidden = 32;
    big.bank.width = 1 << 25;
    assert!(Shape::new(&big, 2).is_err(), "GEMV thread count overflow");
    big.bank.width = 1 << 22;
    assert!(Shape::new(&big, 1024).is_err(), "inner count overflow");
}

#[test]
fn short_and_overlapping_buffers_and_the_wrong_workspace_are_refused() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let grouped =
        GroupedExperts::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap();
    let source = Layer::new(&mut Random(123), [32, 32], 1);
    let bank = source.bank(&gpu, &[0], true);
    let weights = gpu.buffer(&[0u16; 32 * 8]);
    let dense = DenseMatrix::new(&weights, 0, [8, 32], DenseFormat::Bf16).unwrap();
    let layer = ExpertLayer::new(&gpu.device, bank, dense, 1).unwrap();
    let mut batch = ExpertBatch::new(&gpu.device, &layer, 3).unwrap();
    let x = gpu.buffer(&[0.0f32; 64]);
    let y = gpu.buffer(&[0.0f32; 64]);
    let scratch = gpu.buffer(&[0.0f32; 64]);
    let short = gpu.buffer(&[0.0f32; 63]);
    let v = ExpertVectors {
        input: &x,
        inner: &scratch,
        output: &y,
    };
    let queue = crate::command_queue(&gpu.device).unwrap();
    let enc = queue.new_command_buffer().new_compute_command_encoder();
    let mut trials = Vec::new();
    let mode = ExpertOutput::Replace;
    for (name, v, ok) in [
        ("exact sizes", v, true),
        ("in place", ExpertVectors { output: &x, ..v }, true),
        ("short input", ExpertVectors { input: &short, ..v }, false),
        (
            "short output",
            ExpertVectors {
                output: &short,
                ..v
            },
            false,
        ),
        ("short inner", ExpertVectors { inner: &short, ..v }, false),
        (
            "input aliases inner",
            ExpertVectors { inner: &x, ..v },
            false,
        ),
        (
            "output aliases inner",
            ExpertVectors { inner: &y, ..v },
            false,
        ),
    ] {
        trials.push((name, grouped.step(&layer, &batch, v, mode, 2).is_ok(), ok));
        trials.push((
            name,
            grouped.encode(enc, &layer, &mut batch, v, mode, 2).is_ok(),
            ok,
        ));
    }
    for (name, w) in [
        ("gate", &layer.bank.gate.buffer),
        ("up", &layer.bank.up.buffer),
        ("down", &layer.bank.down.buffer),
        ("router", &weights),
    ] {
        for v in [
            ExpertVectors { inner: w, ..v },
            ExpertVectors { output: w, ..v },
        ] {
            trials.push((
                name,
                grouped.step(&layer, &batch, v, mode, 2).is_ok(),
                false,
            ));
            trials.push((
                name,
                grouped.encode(enc, &layer, &mut batch, v, mode, 2).is_ok(),
                false,
            ));
        }
    }
    let limit = batch.limit;
    for (name, p) in [
        (
            "capacity",
            Shape {
                vectors: 1,
                ..limit
            },
        ),
        (
            "experts",
            Shape {
                experts: 7,
                ..limit
            },
        ),
        ("rank count", Shape { chosen: 2, ..limit }),
        ("width", Shape { width: 64, ..limit }),
        (
            "stripe",
            Shape {
                stripe: 64,
                ..limit
            },
        ),
    ] {
        batch.limit = p;
        trials.push((
            name,
            grouped.step(&layer, &batch, v, mode, 2).is_ok(),
            false,
        ));
    }
    enc.end_encoding();
    for (name, seen, want) in trials {
        assert_eq!(seen, want, "validation {name}");
    }
}

#[test]
fn published_matrix_sides_visit_all_columns_at_every_tile_size() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    // A single slot exercises the published strides without a full FP32 bank.
    let (h, w) = (2048, 512);
    let mut rng = Random(94);
    let source = Layer::new(&mut rng, [h, w], 1);
    for grouped in &Kernels::all(&gpu) {
        let bank = grouped.bank(source.bank(&gpu, &[0], false));
        let layer = ExpertLayer::new(&gpu.device, bank, router(&gpu, 1, h), 1).unwrap();
        let mut batch = grouped.batch(&gpu, &layer, 65);
        let x = rng.grid(h, 1.0 / 1024.0);
        let expected = source.weighted(&[(0, 1.0)], &wide(&x));
        let input = gpu.buffer(&x.repeat(65));
        let inner = gpu.buffer(&vec![0.0f32; batch.inner_values()]);
        for m in [2, 9, 33, 65] {
            let output = gpu.buffer(&vec![f32::NAN; m * h]);
            let v = ExpertVectors {
                input: &input,
                inner: &inner,
                output: &output,
            };
            gpu.run(|enc| {
                grouped
                    .encode(enc, &layer, &mut batch, v, ExpertOutput::Replace, m)
                    .unwrap()
            });
            for actual in floats(&output).chunks_exact(h) {
                grouped.close(actual, &expected, "2048 by 512");
            }
        }
    }
}

#[test]
fn all_experts_compete_across_the_router_tile_boundary() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let (n, k, h, m) = (256, 8, 32, 97);
    let mut random = Random(97);
    let mut weights = random.grid(n * h, 1.0 / 256.0);
    let mut inputs = random.grid(m * h, 1.0 / 128.0);
    // Products and sums are exact multiples of 2^-15. The first vector selects
    // the last eight experts, including the final id of the final SIMD group.
    for (id, row) in weights.chunks_exact_mut(h).enumerate() {
        row[0] = id as f32 / 256.0;
    }
    inputs[..h].fill(0.0);
    inputs[0] = 1.0;
    let table = router_values(&gpu, &weights, n, DenseFormat::Bf16);
    let source = Layer::new(&mut random, [h, h], n);
    let order: Vec<_> = (0..n).collect();
    for grouped in &Kernels::all(&gpu) {
        let bank = grouped.bank(source.bank(&gpu, &order, true));
        let layer = ExpertLayer::new(&gpu.device, bank, table.clone(), k).unwrap();
        let mut batch = grouped.batch(&gpu, &layer, m);
        let input = gpu.buffer(&inputs);
        let inner = gpu.buffer(&vec![f32::NAN; batch.inner_values()]);
        let mut expected = Vec::new();
        for x in inputs.chunks_exact(h) {
            let x = wide(x);
            let scores: Vec<_> = product(&weights, &x)
                .into_iter()
                .map(|x| x as f32)
                .collect();
            let (ids, weights) = reference_route(&scores, k);
            let route: Vec<_> = ids.into_iter().zip(weights).collect();
            expected.push((source.weighted(&route, &x), route));
        }
        for count in [2, 15, 16, 96, 97] {
            let v = ExpertVectors {
                input: &input,
                inner: &inner,
                output: &gpu.buffer(&vec![f32::NAN; count * h]),
            };
            gpu.run(|enc| {
                grouped
                    .encode(enc, &layer, &mut batch, v, ExpertOutput::Replace, count)
                    .unwrap()
            });
            let out = floats(v.output);
            for (i, (want, route)) in expected[..count].iter().enumerate() {
                check_route(&batch, i, route, &order);
                grouped.close(&out[i * h..(i + 1) * h], want, "full router");
            }
        }
    }
}

#[test]
fn a_gate_uses_one_sigmoid_per_input_and_keeps_other_layers_routes() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    for kernels in &Kernels::all(&gpu) {
        let mut random = Random(271);
        let (h, w, m) = (64, 32, 65);
        let source = Layer::new(&mut random, [h, w], 2);
        let layer = ExpertLayer::new(
            &gpu.device,
            kernels.bank(source.bank(&gpu, &[0, 1], true)),
            router(&gpu, 2, h),
            2,
        )
        .unwrap();
        let bank = kernels.bank(source.bank(&gpu, &[0], true));
        let gate = GatedExpert::new(bank, router(&gpu, 1, h)).unwrap();
        let mut first = kernels.batch(&gpu, &layer, m);
        let mut next = first.next_layer(&gpu.device, None).unwrap();
        let mut shared = first.next_layer(&gpu.device, Some(&gate)).unwrap();
        assert!(first.check_rows(0).is_err());
        assert!(first.check_rows(8).is_err());
        assert_eq!(shared.inner_values(), m * w);
        let wider = Layer::new(&mut random, [2 * h, w], 1);
        let big = GatedExpert::new(wider.bank(&gpu, &[0], true), router(&gpu, 1, 2 * h)).unwrap();
        assert!(first.next_layer(&gpu.device, Some(&big)).is_err());
        let full =
            DenseMatrix::new(&gpu.buffer(&vec![0f32; h]), 0, [1, h], DenseFormat::F32).unwrap();
        let full = GatedExpert::new(source.bank(&gpu, &[0], true), full).unwrap();
        assert!(first.next_layer(&gpu.device, Some(&full)).is_err());
        for other in [&next, &shared] {
            assert_eq!(other.tables.index.contents(), first.tables.index.contents());
            assert_eq!(other.tables.masks.contents(), first.tables.masks.contents());
            assert_eq!(
                other.contributions.contents(),
                first.contributions.contents()
            );
            assert_ne!(other.tables.work.contents(), first.tables.work.contents());
            assert_ne!(other.routes.contents(), first.routes.contents());
        }
        let mut x = random.grid(m * h, 1.0 / 256.0);
        let mut expected = Vec::new();
        let mut weights = Vec::new();
        for (i, row) in x.chunks_exact_mut(h).enumerate() {
            row[0] = i as f32 / 16.0 - 2.0;
            row[1] = 0.0;
            let weight = 1.0 / (1.0 + (-f64::from(row[0])).exp());
            weights.push(weight);
            expected.extend(source.weighted(&[(0, weight)], &wide(row)));
        }
        let input = gpu.buffer(&x);
        let other = gpu.buffer(&x.iter().map(|v| -v).collect::<Vec<_>>());
        let inner = gpu.buffer(&vec![0f32; first.inner_values()]);
        let output = gpu.buffer(&vec![0f32; m * h]);
        let scratch = gpu.buffer(&vec![f32::NAN; m * h]);
        let v = ExpertVectors {
            input: &input,
            inner: &inner,
            output: &output,
        };
        for count in [m, 8, 16, 33] {
            gpu.run(|enc| {
                let mode = ExpertOutput::Replace;
                kernels
                    .encode(
                        enc,
                        &layer,
                        &mut first,
                        ExpertVectors {
                            output: &scratch,
                            ..v
                        },
                        mode,
                        count,
                    )
                    .unwrap();
                kernels
                    .encode_gated(enc, &gate, &mut shared, v, count)
                    .unwrap();
                kernels
                    .encode(
                        enc,
                        &layer,
                        &mut next,
                        ExpertVectors {
                            input: &other,
                            output: &scratch,
                            ..v
                        },
                        mode,
                        count,
                    )
                    .unwrap();
            });
            for record in [&first, &next, &shared] {
                record.check_rows(count).unwrap();
                assert!(record.check_rows(count - 1).is_err());
                assert!(record.check_rows(count + 1).is_err());
            }
            for (i, &weight) in weights[..count].iter().enumerate() {
                let choice = shared.read(i).unwrap()[0];
                assert_eq!((choice.id, choice.slot), (0, Some(0)));
                assert!((weight - f64::from(choice.weight)).abs() < 1e-6, "gate {i}");
                assert_eq!(first.read(i).unwrap()[0].id, usize::from(x[i * h] < 0.0));
                assert_eq!(next.read(i).unwrap()[0].id, usize::from(x[i * h] > 0.0));
            }
            kernels.close(
                &floats(&output)[..count * h],
                &expected[..count * h],
                "gated expert",
            );
        }
        let short = gpu.buffer(&vec![0f32; m * h - 1]);
        let small = gpu.buffer(&vec![0f32; m * w - 1]);
        let prior = bits(&floats(&output));
        // A panic inside `run` would drop an open encoder, which ends the process without a message.
        let mut refused = Vec::new();
        gpu.run(|enc| {
            for (rows, invalid) in [
                (0, v),
                (1, v),
                (m + 1, v),
                (usize::MAX, v),
                (m, ExpertVectors { input: &short, ..v }),
                (
                    m,
                    ExpertVectors {
                        output: &short,
                        ..v
                    },
                ),
                (m, ExpertVectors { inner: &small, ..v }),
                (
                    m,
                    ExpertVectors {
                        output: &input,
                        ..v
                    },
                ),
                (m, ExpertVectors { inner: &input, ..v }),
                (
                    m,
                    ExpertVectors {
                        inner: &output,
                        ..v
                    },
                ),
            ] {
                let result = kernels.encode_gated(enc, &gate, &mut shared, invalid, rows);
                refused.push(result.is_err());
            }
            let other_layer = kernels.encode_gated(enc, &gate, &mut next, v, m);
            refused.push(other_layer.is_err());
        });
        assert_eq!(refused, [true; 11]);
        assert!(shared.check_rows(0).is_err());
        assert!(shared.check_rows(33).is_err());
        assert_eq!(prior, bits(&floats(&output)));
        let valid = route_words(&first.routes, 0, 33 * 7).to_vec();
        for (row, field, value) in [(0, 6, 1), (17, 5, NO_SLOT), (32, 1, 2)] {
            let mut bad = valid.clone();
            bad[row * 7 + field] = value;
            first.routes = words(&gpu.device, "unavailable expert", &bad).unwrap();
            let err = first.check_rows(33).unwrap_err();
            assert!(err.to_string().contains(&format!("row {row}")));
        }
        first.routes = words(&gpu.device, "routes", &valid).unwrap();
        first.tables.work = words(&gpu.device, "invalid table", &[0, 0, 0, 1]).unwrap();
        assert!(first.check_rows(33).is_err());
    }
}

/// The products take the matrix units only if the weights, the kernels, the room and the number of
/// rows all allow it.
#[test]
fn every_condition_for_rounding_counts() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let kernels = Kernels::all(&gpu);
    let [full, half] = &kernels[..] else { return };
    let (h, w, n, m) = (128, 32, 3, 9);
    let source = Layer::new(&mut Random(7), [h, w], n);
    let bank = || source.bank(&gpu, &[0, 1, 2], true);
    for (which, name) in ["gate", "up", "down"].into_iter().enumerate() {
        // All three matrices have the same number of blocks.
        let bytes = q4_matrix_bytes(w, h).unwrap();
        for slot in 0..n as u64 {
            for first in [0, bytes - 20] {
                let mut bank = bank();
                let matrices = [&bank.gate, &bank.up, &bank.down][which];
                let at = matrices.offset + slot * matrices.stride + first;
                // A block starts with its scale and its offset, two half values.
                let block = [f32::from_bits(0x6c00)];
                // SAFETY: the buffer is shared memory and no command uses it.
                let fits = unsafe {
                    crate::context::write_at(&matrices.buffer, at as usize / 4, &block);
                    bank.round_weights()
                };
                assert!(!fits.unwrap(), "{name} of slot {slot} at {first}");
                assert!(!bank.rounds, "{name} of slot {slot} at {first}");
            }
        }
    }

    let layer = |bank| ExpertLayer::new(&gpu.device, bank, router(&gpu, n, h), 2).unwrap();
    let (checked, unchecked) = (layer(half.bank(bank())), layer(bank()));
    let batch = |room: Option<(usize, u32)>| {
        let mut batch = ExpertBatch::new(&gpu.device, &checked, m).unwrap();
        if let Some((columns, fewest)) = room {
            batch.round_inputs(&gpu.device, columns, fewest).unwrap();
        }
        batch
    };
    let [input, inner, output] = [(); 3].map(|()| gpu.buffer(&vec![0.0f32; m * h]));
    let v = ExpertVectors {
        input: &input,
        inner: &inner,
        output: &output,
    };
    let mode = ExpertOutput::Replace;
    for (name, kernels, layer, room, count, rounds) in [
        ("enough rows", half, &checked, Some((h, 8)), 8, true),
        ("more rows", half, &checked, Some((h, 8)), 9, true),
        ("too few rows", half, &checked, Some((h, 8)), 7, false),
        ("no room", half, &checked, None, 9, false),
        (
            "unchecked weights",
            half,
            &unchecked,
            Some((h, 8)),
            9,
            false,
        ),
        ("no kernels", full, &checked, Some((h, 8)), 9, false),
    ] {
        let first = batch(room);
        let next = first.next_layer(&gpu.device, None).unwrap();
        for batch in [&first, &next] {
            let step = kernels.step(layer, batch, v, mode, count).unwrap();
            assert_eq!(step.half.is_some(), rounds, "{name}");
        }
    }
    let narrow = batch(Some((h / 2, 2)));
    assert!(half.step(&checked, &narrow, v, mode, m).is_err());
}

#[test]
fn an_infinite_input_spoils_only_its_own_row() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = gpu() else { return };
    let (m, h, w, n) = (40, 64, 32, 3);
    let mut random = Random(19);
    let source = Layer::new(&mut random, [h, w], n);
    let x = random.grid(m * h, 1.0 / 256.0);
    for kernels in &Kernels::all(&gpu) {
        let bank = kernels.bank(source.bank(&gpu, &[0, 1, 2], false));
        let layer = ExpertLayer::new(&gpu.device, bank, router(&gpu, n, h), 2).unwrap();
        let mut batch = kernels.batch(&gpu, &layer, m);
        let inner = gpu.buffer(&vec![0.0f32; batch.inner_values()]);
        let mut run = |x: &[f32]| {
            let v = ExpertVectors {
                input: &gpu.buffer(x),
                inner: &inner,
                output: &gpu.buffer(&vec![0.0f32; m * h]),
            };
            gpu.run(|enc| {
                kernels
                    .encode(enc, &layer, &mut batch, v, ExpertOutput::Replace, m)
                    .unwrap()
            });
            floats(v.output)
        };
        let clean = run(&x);
        for (row, value) in [(0, f32::INFINITY), (17, f32::NAN), (39, f32::NEG_INFINITY)] {
            let mut x = x.clone();
            x[row * h + h - 1] = value;
            let spoilt = run(&x);
            for (i, (out, clean)) in spoilt
                .chunks_exact(h)
                .zip(clean.chunks_exact(h))
                .enumerate()
            {
                if i == row {
                    assert!(out.iter().all(|v| !v.is_finite()), "{value} in row {row}");
                } else {
                    kernels.close(out, &wide(clean), "beside a row that is not finite");
                }
            }
        }
    }
}
