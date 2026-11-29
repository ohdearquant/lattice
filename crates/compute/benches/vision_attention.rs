//! CPU vision-tower full-attention timings at two patch counts.
//!
//! Run from the repository root with `scripts/bench-command.sh --label
//! vision-attention --durable -- cargo bench --locked -p lattice-compute --bench
//! vision_attention`. The samples are descriptive, not a statistical gate.

use std::hint::black_box;
use std::time::Instant;

use lattice_compute::vision::multihead_attention_full;

const SAMPLES: usize = 5;
const N_HEADS: usize = 16;
const HEAD_DIM: usize = 64;

fn main() {
    let hidden = N_HEADS * HEAD_DIM;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    for n in [256usize, 576] {
        let qkv: Vec<f32> = (0..n * 3 * hidden)
            .map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5)
            .collect();
        black_box(multihead_attention_full(
            &qkv, n, hidden, N_HEADS, HEAD_DIM, scale,
        ));
        let mut millis: Vec<f64> = (0..SAMPLES)
            .map(|_| {
                let start = Instant::now();
                black_box(multihead_attention_full(
                    black_box(&qkv),
                    n,
                    hidden,
                    N_HEADS,
                    HEAD_DIM,
                    scale,
                ));
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        millis.sort_by(f64::total_cmp);
        println!(
            "multihead_attention_full n={n} heads={N_HEADS} head_dim={HEAD_DIM}: median {:.3} ms, min {:.3} ms, max {:.3} ms over {SAMPLES} samples",
            millis[SAMPLES / 2],
            millis[0],
            millis[SAMPLES - 1]
        );
    }
}
