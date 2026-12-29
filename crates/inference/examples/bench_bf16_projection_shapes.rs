//! CPU projection shapes of Qwen3-Embedding-0.6B and Qwen3.5-0.8B. Time `matmul_bt` over f32 weights
//! against `matmul_bt_bf16` over the same weights held as bf16 bits.
//!
//! The four default products are the ones each embedding layer runs on the CPU path, as
//! `n x k` weight shapes: fused Q/K/V 4096x1024, output 1024x2048, fused gate/up
//! 6144x1024 and down 1024x3072. For every row count `m` each product runs with a
//! deterministic `[m, k]` input against one weight matrix whose values are exact bf16
//! numbers, so both arms multiply identical values: the f32 arm reads them widened
//! once at setup, the bf16 arm widens tiles on every call into one reused scratch.
//!
//! Before timing, each product's two outputs are compared, and the run exits nonzero
//! when the largest absolute difference exceeds 1e-4 of the largest absolute f32
//! output. Timing: after `--warmup` untimed calls per arm, `--reps` timed repetitions
//! alternate the arm order (f32 first on even repetitions, bf16 first on odd ones), and
//! each call is timed by `Instant` around one product. Per (m, product) the report gives
//! each arm's median and minimum in nanoseconds and the ratio of medians; per m it gives
//! the sum of the four medians per arm and their ratio.
//!
//! Usage:
//!   cargo run --locked --release -p lattice-inference --example bench_bf16_projection_shapes \
//!     -- --m 8 --m 32 --m 128 --m 512 --reps 30 --warmup 5
//!
//! CLI: `--m N` (repeatable; defaults to 8, 32, 128 and 512), `--reps N` (default 30),
//! `--warmup N` (default 5). With `--shapes qwen35-0.8b`, time nine decoder
//! projections and multiply each median by its per-model `count` in `@@sum`.
//! This estimates projection cost only. It excludes the output head and
//! reuses weights across repetitions.

use std::process::ExitCode;
use std::time::Instant;

use lattice_arch::qwen35_config::Qwen35Config;
use lattice_compute::forward::cpu::bf16_matmul::{
    BF16_TILE_ROWS, Bf16MatmulScratch, matmul_bt_bf16,
};
use lattice_compute::forward::cpu::matmul_bt;

type Projection = (&'static str, usize, usize, usize); // name, n, k, count

const PROJECTIONS: [Projection; 4] = [
    ("qkv", 4096, 1024, 1),
    ("o", 1024, 2048, 1),
    ("gate_up", 6144, 1024, 1),
    ("down", 1024, 3072, 1),
];

fn qwen35_projections() -> [Projection; 9] {
    let cfg = Qwen35Config::qwen35_0_8b();
    let h = cfg.hidden_size;
    let f = cfg.intermediate_size;
    let gdn = cfg.num_linear_attention_layers();
    let full = cfg.num_full_attention_layers();
    let layers = cfg.num_hidden_layers;
    [
        ("gdn.qkv", cfg.linear_qkv_dim(), h, gdn),
        ("gdn.z", cfg.linear_output_dim(), h, gdn),
        ("gdn.out", h, cfg.linear_output_dim(), gdn),
        ("ffn.gate", f, h, layers),
        ("ffn.up", f, h, layers),
        ("ffn.down", h, f, layers),
        ("attn.q_gate", 2 * cfg.full_q_dim(), h, full),
        ("attn.kv", cfg.full_kv_dim(), h, 2 * full),
        ("attn.o", h, cfg.full_q_dim(), full),
    ]
}

struct Options {
    qwen35: bool,
    rows: Vec<usize>,
    reps: usize,
    warmup: usize,
}

fn parse_options() -> Result<Options, String> {
    let mut qwen35 = false;
    let mut rows = Vec::new();
    let mut reps = 30;
    let mut warmup = 5;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| -> Result<usize, String> {
            let text = args.next().ok_or_else(|| format!("{name} needs a value"))?;
            text.parse()
                .map_err(|_| format!("{name}: not a count: {text}"))
        };
        match arg.as_str() {
            "--shapes" => {
                if qwen35 || args.next().as_deref() != Some("qwen35-0.8b") {
                    return Err("expected --shapes qwen35-0.8b once".into());
                }
                qwen35 = true;
            }
            "--m" => rows.push(value("--m")?),
            "--reps" => reps = value("--reps")?,
            "--warmup" => warmup = value("--warmup")?,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if rows.is_empty() {
        rows = vec![8, 32, 128, 512];
    }
    if rows.contains(&0) {
        return Err("--m must be at least 1".to_string());
    }
    if reps == 0 {
        return Err("--reps must be at least 1".to_string());
    }
    Ok(Options {
        qwen35,
        rows,
        reps,
        warmup,
    })
}

struct Rng(u64);

impl Rng {
    fn next_unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

fn time(call: impl FnOnce()) -> u128 {
    let start = Instant::now();
    call();
    start.elapsed().as_nanos()
}

fn median_and_min(samples: &mut [u128]) -> (u128, u128) {
    samples.sort_unstable();
    let mid = samples.len() / 2;
    let median = if samples.len().is_multiple_of(2) {
        (samples[mid - 1] + samples[mid]) / 2
    } else {
        samples[mid]
    };
    (median, samples[0])
}

fn check(name: &str, m: usize, reference: &[f32], got: &[f32]) -> Result<(), String> {
    let scale = reference.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    let diff = reference
        .iter()
        .zip(got)
        .fold(0.0f32, |acc, (r, g)| acc.max((r - g).abs()));
    let limit = 1e-4 * scale.max(f32::MIN_POSITIVE);
    if diff.is_nan() || diff > limit {
        return Err(format!(
            "{name} at m={m}: bf16 output differs from f32 by {diff} (largest f32 output {scale})"
        ));
    }
    println!("@@check m={m} proj={name} max_abs_diff={diff:e} max_abs_f32={scale:e}");
    Ok(())
}

fn run() -> Result<(), String> {
    let options = parse_options()?;
    let qwen35 = options.qwen35.then(qwen35_projections);
    let projections = qwen35.as_ref().map_or(&PROJECTIONS[..], |p| &p[..]);
    let profile = if options.qwen35 {
        " shapes=qwen35-0.8b"
    } else {
        ""
    };
    println!(
        "@@config reps={} warmup={} bf16_tile_rows={BF16_TILE_ROWS} rows={:?}{profile}",
        options.reps, options.warmup, options.rows
    );
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let weights: Vec<(Vec<u16>, Vec<f32>)> = projections
        .iter()
        .map(|&(_, n, k, _)| {
            let bits: Vec<u16> = (0..n * k)
                .map(|_| ((rng.next_unit() * 0.05).to_bits() >> 16) as u16)
                .collect();
            let wide = bits
                .iter()
                .map(|&b| f32::from_bits(u32::from(b) << 16))
                .collect();
            (bits, wide)
        })
        .collect();
    let max_k = projections.iter().map(|p| p.2).max().unwrap_or(0);

    for &m in &options.rows {
        let mut scratch = Bf16MatmulScratch::with_capacity(m, max_k);
        let mut sum_f32 = 0u128;
        let mut sum_bf16 = 0u128;
        for (&(name, n, k, count), (bits, wide)) in projections.iter().zip(&weights) {
            let a: Vec<f32> = (0..m * k).map(|_| rng.next_unit()).collect();
            let mut c_f32 = vec![0.0f32; m * n];
            let mut c_bf16 = vec![0.0f32; m * n];
            matmul_bt(&a, wide, &mut c_f32, m, k, n);
            matmul_bt_bf16(&a, bits, &mut c_bf16, m, k, n, &mut scratch);
            check(name, m, &c_f32, &c_bf16)?;

            for _ in 0..options.warmup {
                matmul_bt(&a, wide, &mut c_f32, m, k, n);
                matmul_bt_bf16(&a, bits, &mut c_bf16, m, k, n, &mut scratch);
            }
            let mut t_f32 = Vec::with_capacity(options.reps);
            let mut t_bf16 = Vec::with_capacity(options.reps);
            for rep in 0..options.reps {
                if rep.is_multiple_of(2) {
                    t_f32.push(time(|| matmul_bt(&a, wide, &mut c_f32, m, k, n)));
                    t_bf16.push(time(|| {
                        matmul_bt_bf16(&a, bits, &mut c_bf16, m, k, n, &mut scratch)
                    }));
                } else {
                    t_bf16.push(time(|| {
                        matmul_bt_bf16(&a, bits, &mut c_bf16, m, k, n, &mut scratch)
                    }));
                    t_f32.push(time(|| matmul_bt(&a, wide, &mut c_f32, m, k, n)));
                }
            }
            std::hint::black_box((&c_f32, &c_bf16));

            let (f_med, f_min) = median_and_min(&mut t_f32);
            let (b_med, b_min) = median_and_min(&mut t_bf16);
            let multiplicity = if options.qwen35 {
                format!(" count={count}")
            } else {
                String::new()
            };
            println!(
                "@@row m={m} proj={name} n={n} k={k} f32_median_ns={f_med} f32_min_ns={f_min} bf16_median_ns={b_med} bf16_min_ns={b_min} ratio={:.4}{multiplicity}",
                b_med as f64 / f_med as f64
            );
            sum_f32 += f_med * count as u128;
            sum_bf16 += b_med * count as u128;
        }
        println!(
            "@@sum m={m} f32_ns={sum_f32} bf16_ns={sum_bf16} ratio={:.4}",
            sum_bf16 as f64 / sum_f32 as f64
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("bench_bf16_projection_shapes: {error}");
            ExitCode::FAILURE
        }
    }
}
