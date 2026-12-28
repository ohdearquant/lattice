use lattice_compute::attention::gdn::{sigmoid, softplus};

use super::*;

const LENGTHS: [usize; 7] = [1, 2, 3, 7, 8, 64, 1024];

struct Inputs {
    xbc: Vec<f32>,
    gate: Vec<f32>,
    time: Vec<f32>,
    bias: Vec<f32>,
    a: Vec<f32>,
    skip: Vec<f32>,
    weights: [Buffer; 3],
}

impl Inputs {
    fn new(ws: &Workspace) -> Self {
        let heads = ws.config.raw.mamba_num_heads;
        let n = 1024 + 5;
        let a: Vec<_> = series(1, heads).into_iter().map(|v| -v.exp()).collect();
        let bias = series(2, heads);
        let skip = series(3, heads);
        let weights = [&bias, &a, &skip].map(|v| {
            let bytes: &[u8] = bytemuck::cast_slice(v);
            upload_bytes(&ws.context.device, bytes.len(), "scan", [Ok(bytes)]).unwrap()
        });
        let mut time = series(4, heads * n);
        time[heads] = -22.0;
        time[heads * 2 + 1] = 21.0;
        Self {
            xbc: series(5, ws.channels * n),
            gate: series(6, ws.config.mamba_width() * n),
            time,
            bias,
            a,
            skip,
            weights,
        }
    }

    fn scalar(&self, cfg: &NemotronHConfig, row: usize, state: &mut [f32]) -> Vec<f32> {
        let c = &cfg.raw;
        let n = c.ssm_state_size;
        let width = cfg.mamba_width();
        let channels = width + 2 * n * c.n_groups;
        let values = &self.xbc[row * channels..][..channels];
        let (x, bc) = values.split_at(width);
        let (b, read) = bc.split_at(n * c.n_groups);
        let mut out = self.gate[row * width..][..width].to_vec();
        for head in 0..c.mamba_num_heads {
            let group = head / (c.mamba_num_heads / c.n_groups);
            let dt = softplus(self.time[row * c.mamba_num_heads + head] + self.bias[head]);
            let decay = (self.a[head] * dt).exp();
            for lane in 0..c.mamba_head_dim {
                let i = head * c.mamba_head_dim + lane;
                let mut y = 0.0;
                for j in 0..n {
                    let cell = &mut state[i * n + j];
                    *cell = *cell * decay + dt * b[group * n + j] * x[i];
                    y += *cell * read[group * n + j];
                }
                out[i] = (y + self.skip[head] * x[i]) * (out[i] * sigmoid(out[i]));
            }
        }
        out
    }

    fn run(&self, ws: &mut Workspace, memory: &Buffer, start: usize, count: usize) -> Vec<f32> {
        let width = ws.config.mamba_width();
        for (buffer, source, size) in [
            (&ws.rows.io, &self.xbc, ws.channels),
            (&ws.rows.time, &self.time, ws.config.raw.mamba_num_heads),
            (&ws.rows.gate, &self.gate, width),
        ] {
            // SAFETY: the shared buffers are private and no command is outstanding.
            unsafe { context::write_at(buffer, 0, &source[start * size..(start + count) * size]) };
        }
        let [bias, a, skip] = &self.weights;
        let Rows { io, time, gate, .. } = &ws.rows;
        ws.context
            .run(|enc| {
                ws.kernels.scan(
                    enc,
                    [io, time, bias, a, skip, memory, gate],
                    &ws.params(count),
                );
                Ok(())
            })
            .unwrap();
        read(gate, width * count)
    }
}

fn check(name: &str, actual: &[f32], expected: &[f32], exact: bool) {
    assert_eq!(actual.len(), expected.len());
    let largest = expected.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
    assert!(largest > 0.0 && largest.is_finite());
    let mut error = 0.0_f32;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        if exact {
            assert_eq!(a.to_bits(), b.to_bits(), "{name} {i}: {a} vs {b}");
        } else {
            let diff = (a - b).abs();
            assert!(
                diff <= 1e-5 * largest,
                "{name} {i}: {a} vs {b}, max={largest}"
            );
            error = error.max(diff);
        }
    }
    if !exact {
        println!(
            "scan={name} values={} max_abs={error:e} peak={largest:e}",
            actual.len()
        );
    }
}

fn trial(device: &Device, config: NemotronHConfig) {
    let width = config.mamba_width();
    let words = width * config.raw.ssm_state_size;
    let mut ws = Workspace::new(device, &config, 1024).unwrap();
    let input = Inputs::new(&ws);
    let step = floats(device, "step", &[words]).unwrap();
    let chunk = floats(device, "chunk", &[words]).unwrap();
    for used in [0, 5] {
        // SAFETY: private shared storage between synchronous calls.
        unsafe { context::clear(&step) };
        for t in 0..used {
            let _ = input.run(&mut ws, &step, t, 1);
        }
        let initial = read(&step, words);
        assert_eq!(initial.iter().any(|v| *v != 0.0), used != 0);
        let mut cpu = initial.clone();
        let mut rows = Vec::new();
        let mut scalar = Vec::new();
        let mut past = 0;
        for count in LENGTHS {
            for i in past..count {
                rows.extend(input.run(&mut ws, &step, used + i, 1));
                scalar.extend(input.scalar(&config, used + i, &mut cpu));
            }
            past = count;
            // SAFETY: chunk is idle and the initial state is an independent copy.
            unsafe { context::write_at(&chunk, 0, &initial) };
            let grouped = input.run(&mut ws, &chunk, used, count);
            let final_state = read(&chunk, words);
            check("chunk output", &grouped, &rows, true);
            check("chunk state", &final_state, &read(&step, words), true);
            check("output", &grouped, &scalar, false);
            check("state", &final_state, &cpu, false);
            println!("width={width} used={used} rows={count} output_and_state_equal=true");
        }
    }
}

#[test]
fn chunks_match_steps_from_zero_and_from_used_state() {
    let _gpu = gpu_test_lock();
    if let Some(device) = device() {
        trial(&device, tiny());
    }
}

#[test]
#[ignore = "checks 1,024 full-width single steps for both starting states"]
fn full_width_chunks_match_steps() {
    let _gpu = gpu_test_lock();
    if let Some(device) = device() {
        trial(&device, published());
    }
}
