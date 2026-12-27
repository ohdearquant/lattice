use super::*;
use crate::measurement::gpu_test_lock;
use crate::msl;
use crate::testing::{Gpu, Random, floats, largest_difference, wide};

fn kernel(gpu: &Gpu) -> MixtureKernel {
    MixtureKernel::new(&gpu.device, &gpu.library, InferenceError::Inference).unwrap()
}

fn mix(
    gpu: &Gpu,
    kernel: &MixtureKernel,
    width: usize,
    epsilon: f32,
    scale: f32,
    states: &[f32],
    queries: &[f32],
) -> Vec<f32> {
    let buffers: Vec<_> = states
        .chunks_exact(width)
        .chain(queries.chunks_exact(width))
        .map(|row| gpu.buffer(&[&[f32::NAN], row].concat()))
        .collect();
    let inputs: Vec<_> = buffers
        .iter()
        .map(|buffer| At { buffer, offset: 4 })
        .collect();
    let (x, q) = inputs.split_at(states.len() / width);
    let out = gpu.buffer(&vec![17.0f32; queries.len() + 2]);
    let mut result = None;
    gpu.run(|enc| {
        result = Some(kernel.encode(
            enc,
            width,
            epsilon,
            scale,
            x,
            q,
            At {
                buffer: &out,
                offset: 4,
            },
        ));
    });
    result.unwrap().unwrap();
    let y = floats(&out);
    assert_eq!([y[0], y[queries.len() + 1]], [17.0; 2]);
    y[1..=queries.len()].to_vec()
}

fn reference(states: &[f32], query: &[f32], epsilon: f32, scale: f32) -> Vec<f64> {
    let mut values = wide(states);
    let width = query.len();
    let mut scores = Vec::new();
    for row in values.chunks_exact_mut(width) {
        let mean = row.iter().map(|x| x * x).sum::<f64>() / width as f64;
        let rms = (mean + f64::from(epsilon)).sqrt();
        for x in row.iter_mut() {
            *x /= rms;
        }
        let dot = row
            .iter()
            .zip(query)
            .map(|(x, &q)| x * f64::from(q))
            .sum::<f64>();
        scores.push(f64::from(scale) * dot);
    }
    let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut out = vec![0.0; width];
    let mut sum = 0.0;
    for (row, score) in values.chunks_exact(width).zip(scores) {
        let w = (score - peak).exp();
        sum += w;
        for (o, x) in out.iter_mut().zip(row) {
            *o += w * x;
        }
    }
    for o in &mut out {
        *o /= sum;
    }
    out
}

#[test]
fn normalized_states_match_wide_attention_per_query() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::STATE_MIXTURE) else {
        return;
    };
    let kernel = kernel(&gpu);
    let mut random = Random(821);
    for width in [1, 7, 33, 128, 256, 2048, 2304, 8192] {
        let epsilon = if width == 7 { 0.125 } else { 1e-6 };
        let scale = (width as f64).sqrt().recip() as f32;
        for n in [1, 2, 5, 8] {
            let mut states = random.grid(width * n, 1.0 / 64.0);
            for value in &mut states[..width] {
                *value /= 1024.0;
            }
            for m in [1, 3, 4] {
                let mut queries = random.grid(width * m, 1.0 / 96.0);
                if m > 1 {
                    queries[..width].fill(0.0);
                }
                let y = mix(&gpu, &kernel, width, epsilon, scale, &states, &queries);
                for (i, (row, query)) in y
                    .chunks_exact(width)
                    .zip(queries.chunks_exact(width))
                    .enumerate()
                {
                    let expected = reference(&states, query, epsilon, scale);
                    let limit = expected.iter().map(|x| x.abs()).fold(0.0, f64::max) * 1e-5;
                    let diff = largest_difference(row, &expected);
                    assert!(
                        diff <= limit,
                        "width {width}, {n} states, query {i} of {m}: {diff} > {limit}"
                    );
                }
            }
        }
    }
}

#[test]
fn zero_nan_and_extreme_scores() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::STATE_MIXTURE) else {
        return;
    };
    let kernel = kernel(&gpu);
    let run = |x: &[f32], scale| {
        mix(
            &gpu,
            &kernel,
            2,
            1e-6,
            scale,
            x,
            &[0.0, 0.0, 1024.0, 0.0, -1024.0, 0.0],
        )
    };
    assert_eq!(run(&[0.0; 4], 0.5), [0.0; 6]);
    assert!(
        run(&[1.0, 2.0, 3.0, f32::NAN], 1.0)
            .iter()
            .all(|x| x.is_nan())
    );
    let x = [-1.0, -1.0, 1.0, 1.0];
    assert_eq!(run(&x, 0.0), [0.0; 6]);
    for scale in [-0.25, 0.5] {
        let sign = f64::from(scale).signum();
        let expected = [0.0, 0.0, sign, sign, -sign, -sign];
        assert!(largest_difference(&run(&x, scale), &expected) < 1e-5);
    }
    // The same two values serve as both input and query. The output begins just after them.
    let shared = gpu.buffer(&[1.0f32, -1.0, 7.0, 7.0]);
    let at = |offset| At {
        buffer: &shared,
        offset,
    };
    let mut result = None;
    gpu.run(|enc| {
        result = Some(kernel.encode(enc, 2, 1e-6, 1.0, &[at(0)], &[at(0)], at(8)));
    });
    result.unwrap().unwrap();
    assert!(largest_difference(&floats(&shared), &[1.0, -1.0, 1.0, -1.0]) < 1e-5);
}

#[test]
fn an_overflowing_score_marks_only_its_own_row() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::STATE_MIXTURE) else {
        return;
    };
    let kernel = kernel(&gpu);
    let big = f32::MAX;
    let queries = [big, big, 0.0, 0.0, -big, -big];
    let run = |states: &[f32]| mix(&gpu, &kernel, 2, 1e-6, 1.0, states, &queries);

    // Scores of the first query: infinity and minus infinity. Of the last: the reverse.
    let y = run(&[1.0, 1.0, -1.0, -1.0]);
    assert!(y[..2].iter().chain(&y[4..]).all(|x| x.is_nan()), "{y:?}");
    assert_eq!(y[2..4], [0.0; 2]);

    // Every score of the last query is minus infinity.
    let y = run(&[1.0, 1.0, 1.0, 1.0]);
    assert!(y[4..].iter().all(|x| x.is_nan()), "{y:?}");
    assert!(largest_difference(&y[2..4], &[1.0; 2]) < 1e-5, "{y:?}");

    // Minus infinity beside a finite score takes no weight.
    let y = run(&[1.0, 1.0, 1.0, -1.0]);
    assert!(largest_difference(&y[4..], &[1.0, -1.0]) < 1e-5, "{y:?}");

    // Partial sums overflow in both directions, so this score is NaN beside a score of zero.
    let states = [[1.0; 64], [0.0; 64]].concat();
    let queries = [[big, -big].repeat(32), vec![0.0; 64]].concat();
    let y = mix(&gpu, &kernel, 64, 1e-6, 1.0, &states, &queries);
    assert!(y[..64].iter().all(|x| x.is_nan()), "{y:?}");
    assert!(largest_difference(&y[64..], &[0.5; 64]) < 1e-5, "{y:?}");
}

#[test]
fn invalid_mixtures_leave_the_buffers_untouched() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::STATE_MIXTURE) else {
        return;
    };
    let kernel = kernel(&gpu);
    let src = gpu.buffer(&[2.0f32; 4]);
    let dst = gpu.buffer(&[7.0f32; 12]);
    let short = gpu.buffer(&[0u8; 7]);
    let short_out = gpu.buffer(&[0u8; 15]);
    let a = At::from(&src);
    let b = At::from(&dst);
    let partial = At { offset: 12, ..b };
    let bad = At { offset: 2, ..a };
    let mut results = Vec::new();
    gpu.run(|enc| {
        let mut check =
            |name, width, eps, scale, states: &[At<'_>], queries: &[At<'_>], out: At<'_>| {
                let result = kernel.encode(enc, width, eps, scale, states, queries, out);
                results.push((name, result));
            };
        for eps in [0.0, -1.0, f32::INFINITY, f32::NAN] {
            check("epsilon", 2, eps, 1.0, &[a], &[a], b);
        }
        for scale in [f32::INFINITY, f32::NAN] {
            check("scale", 2, 1e-6, scale, &[a], &[a], b);
        }
        for (name, width, n, m) in [
            ("no states", 2, 0, 2),
            ("no queries", 2, 2, 0),
            ("too many states", 2, 9, 1),
            ("too many queries", 2, 1, 5),
            ("zero width", 0, 1, 1),
            ("product overflow", usize::MAX, 2, 2),
            ("mixture states exceeds u32", 1 << 31, 2, 1),
            ("mixture queries exceeds u32", 1 << 31, 1, 2),
        ] {
            check(name, width, 1e-6, 1.0, &[a; 9][..n], &[a; 5][..m], b);
        }
        for (name, state, query, out) in [
            ("last state short", At::from(&short), a, b),
            ("last query short", a, At::from(&short), b),
            ("output short", a, a, At::from(&short_out)),
            ("state alignment", bad, a, b),
            ("query alignment", a, bad, b),
            ("output alignment", a, a, At { offset: 2, ..b }),
            ("state overlap", partial, a, b),
            ("query overlap", a, partial, b),
            (
                "output offset overflow",
                a,
                a,
                At {
                    offset: u64::MAX - 3,
                    ..b
                },
            ),
        ] {
            check(name, 2, 1e-6, 1.0, &[a, state], &[a, query], out);
        }
    });
    for (name, result) in results {
        let Err(error) = result else {
            panic!("accepted {name}");
        };
        if name.contains("u32") {
            assert!(error.to_string().contains(name), "{name}: {error}");
        }
    }
    assert_eq!(floats(&src), [2.0; 4]);
    assert_eq!(floats(&dst), [7.0; 12]);
    assert_eq!(floats(&short_out), [0.0; 3]);
}
