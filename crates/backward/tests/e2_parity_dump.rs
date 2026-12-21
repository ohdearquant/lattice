//! Writes the inputs, upstream gradient and lattice gradients of each backward
//! primitive to disk, so an independent autograd implementation can rebuild the
//! same forward in float64 and compare its gradients with lattice's.
//!
//! Each case is a directory holding raw little-endian `.f32` (or `.u32`) files and
//! a `meta.json` that names the op, its integer and float parameters, its inputs
//! with shapes, the upstream gradient, and the gradients lattice computed, keyed
//! by the input they are taken with respect to. The comparison script
//! `e2_parity_compare.py` beside this file treats every listed input as an
//! autograd leaf, so checking a further gradient (a weight gradient, for
//! example) is one more `Case::grad` call here and needs no change there.
//!
//! The run also writes `cases.txt`, one case directory per line, and the
//! comparison reads only the cases listed there. The list is written under a
//! temporary name and moved into place only after every case is written, so an
//! interrupted run leaves no list and the comparison refuses to start. The
//! output directory must be new or empty: the dump removes and overwrites
//! nothing, and an existing entry there stops the run before any case is
//! written.
//!
//! Run:
//!
//! ```text
//! E2_PARITY_OUT=/path/to/dir cargo test -p lattice-backward --test e2_parity_dump -- --ignored
//! python3 crates/backward/tests/e2_parity_compare.py /path/to/dir
//! ```

use std::fs;
use std::io::Write;
use std::path::PathBuf;

use lattice_arch::qwen35_config::Qwen35Config;
use lattice_backward::attention_gqa::{gqa_backward_with_norm_eps, gqa_forward_with_cache};
use lattice_backward::gdn::{GdnSaved, gdn_backward, gdn_forward_save};
use lattice_backward::ops::{
    cross_entropy_backward, linear_vjp, lora_vjp, rmsnorm_backward, rope_backward, swiglu_backward,
};
use lattice_backward::tape::{rms_norm_forward, swiglu_forward};
use lattice_compute::attention::gdn::GatedDeltaNetWeights;

/// The list of the case directories one run wrote, in the output directory.
const MANIFEST: &str = "cases.txt";
/// The list while the run is still writing cases.
const PARTIAL_MANIFEST: &str = "cases.txt.partial";

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn uniform(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn vec(&mut self, n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform() * amp).collect()
    }
}

struct Case {
    dir: PathBuf,
    op: &'static str,
    params: Vec<String>,
    inputs: Vec<String>,
    input_lens: Vec<(String, usize)>,
    upstream: Option<String>,
    grads: Vec<String>,
    intermediates: Vec<String>,
}

fn shape_json(shape: &[usize]) -> String {
    let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
    format!("[{}]", dims.join(","))
}

fn write_f32(path: PathBuf, data: &[f32]) {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(&path, bytes).expect("write f32 file");
}

impl Case {
    fn new(root: &std::path::Path, name: &str, op: &'static str) -> Self {
        let dir = root.join(name);
        if let Err(error) = fs::create_dir(&dir) {
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                panic!(
                    "case directory {} already exists; the dump removes nothing, so point E2_PARITY_OUT at a new or empty directory",
                    dir.display()
                );
            }
            panic!("cannot create case directory {}: {error}", dir.display());
        }
        Self {
            dir,
            op,
            params: Vec::new(),
            inputs: Vec::new(),
            input_lens: Vec::new(),
            upstream: None,
            grads: Vec::new(),
            intermediates: Vec::new(),
        }
    }

    fn int(&mut self, name: &str, value: usize) {
        self.params.push(format!("\"{name}\": {value}"));
    }

    fn float(&mut self, name: &str, value: f32) {
        self.params
            .push(format!("\"{name}\": {:?}", f64::from(value)));
    }

    fn input(&mut self, name: &str, data: &[f32], shape: &[usize]) {
        assert_eq!(data.len(), shape.iter().product::<usize>(), "{name} shape");
        let file = format!("in_{name}.f32");
        write_f32(self.dir.join(&file), data);
        self.inputs.push(format!(
            "\"{name}\": {{\"file\": \"{file}\", \"dtype\": \"f32\", \"shape\": {}}}",
            shape_json(shape)
        ));
        self.input_lens.push((name.to_string(), data.len()));
    }

    fn input_u32(&mut self, name: &str, data: &[u32], shape: &[usize]) {
        assert_eq!(data.len(), shape.iter().product::<usize>(), "{name} shape");
        let file = format!("in_{name}.u32");
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(self.dir.join(&file), bytes).expect("write u32 file");
        self.inputs.push(format!(
            "\"{name}\": {{\"file\": \"{file}\", \"dtype\": \"u32\", \"shape\": {}}}",
            shape_json(shape)
        ));
    }

    fn upstream(&mut self, data: &[f32], shape: &[usize]) {
        assert_eq!(
            data.len(),
            shape.iter().product::<usize>(),
            "upstream shape"
        );
        write_f32(self.dir.join("upstream.f32"), data);
        self.upstream = Some(format!(
            "{{\"file\": \"upstream.f32\", \"shape\": {}}}",
            shape_json(shape)
        ));
    }

    /// Records lattice's gradient with respect to the input `leaf`.
    fn grad(&mut self, leaf: &str, data: &[f32]) {
        let len = self
            .input_lens
            .iter()
            .find(|(name, _)| name == leaf)
            .map(|(_, len)| *len)
            .unwrap_or_else(|| panic!("{leaf} is not a recorded f32 input"));
        assert_eq!(data.len(), len, "gradient length for {leaf}");
        assert!(
            data.iter().all(|v| v.is_finite()),
            "non-finite gradient for {leaf}"
        );
        let file = format!("lattice_d{leaf}.f32");
        write_f32(self.dir.join(&file), data);
        self.grads.push(format!("\"{leaf}\": \"{file}\""));
    }

    /// Records lattice's gradient with respect to a named intermediate value of
    /// the forward, which the comparison script exposes from its own forward.
    fn intermediate_grad(&mut self, name: &str, data: &[f32]) {
        assert!(
            data.iter().all(|v| v.is_finite()),
            "non-finite gradient for {name}"
        );
        let file = format!("lattice_d{name}.f32");
        write_f32(self.dir.join(&file), data);
        self.intermediates.push(format!("\"{name}\": \"{file}\""));
    }

    fn finish(self) {
        assert!(
            !self.grads.is_empty() || !self.intermediates.is_empty(),
            "case {} records no gradient",
            self.op
        );
        let upstream = self.upstream.unwrap_or_else(|| "null".to_string());
        let meta = format!(
            "{{\n  \"op\": \"{}\",\n  \"params\": {{{}}},\n  \"inputs\": {{{}}},\n  \"upstream\": {},\n  \"grads\": {{{}}},\n  \"intermediate_grads\": {{{}}}\n}}\n",
            self.op,
            self.params.join(", "),
            self.inputs.join(", "),
            upstream,
            self.grads.join(", "),
            self.intermediates.join(", "),
        );
        fs::write(self.dir.join("meta.json"), meta).expect("write meta.json");
        let name = self
            .dir
            .file_name()
            .and_then(|n| n.to_str())
            .expect("case directory name");
        let manifest = self
            .dir
            .parent()
            .expect("case directory has a parent")
            .join(PARTIAL_MANIFEST);
        let mut list = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&manifest)
            .expect("open the case list");
        writeln!(list, "{name}").expect("write the case list");
    }
}

fn output_root() -> PathBuf {
    std::env::var_os("E2_PARITY_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("e2_parity"))
}

fn dump_linear(root: &std::path::Path, rng: &mut Rng) {
    let (d_in, d_out) = (24, 16);
    let w = rng.vec(d_out * d_in, 0.5);
    let x = rng.vec(d_in, 1.0);
    let g = rng.vec(d_out, 1.0);
    let dx = linear_vjp(&w, &g, d_in, d_out);

    let mut case = Case::new(root, "linear", "linear");
    case.input("w", &w, &[d_out, d_in]);
    case.input("x", &x, &[d_in]);
    case.upstream(&g, &[d_out]);
    case.grad("x", &dx);
    case.finish();
}

fn dump_lora(root: &std::path::Path, rng: &mut Rng) {
    let (d_in, d_out, rank, scale) = (24, 16, 4, 2.0f32);
    let x = rng.vec(d_in, 1.0);
    let a = rng.vec(rank * d_in, 0.5);
    let b = rng.vec(d_out * rank, 0.5);
    let g = rng.vec(d_out, 1.0);
    let h: Vec<f32> = (0..rank)
        .map(|r| (0..d_in).map(|j| a[r * d_in + j] * x[j]).sum())
        .collect();
    let (grad_b, grad_a, dx) = lora_vjp(&g, &x, &h, &a, &b, rank, d_in, d_out, scale);

    let mut case = Case::new(root, "lora", "lora");
    case.float("scale", scale);
    case.input("x", &x, &[d_in]);
    case.input("a", &a, &[rank, d_in]);
    case.input("b", &b, &[d_out, rank]);
    case.upstream(&g, &[d_out]);
    case.grad("x", &dx);
    case.grad("a", &grad_a);
    case.grad("b", &grad_b);
    case.finish();
}

fn dump_rmsnorm(root: &std::path::Path, rng: &mut Rng) {
    let (d, eps) = (32, 1e-6f32);
    let x = rng.vec(d, 1.0);
    let w: Vec<f32> = rng.vec(d, 0.2).iter().map(|v| 1.0 + v).collect();
    let g = rng.vec(d, 1.0);
    let (_, inv_rms) = rms_norm_forward(&x, &w, eps);
    let dx = rmsnorm_backward(&x, &w, inv_rms, &g);

    let mut case = Case::new(root, "rmsnorm", "rmsnorm");
    case.float("eps", eps);
    case.input("x", &x, &[d]);
    case.input("w", &w, &[d]);
    case.upstream(&g, &[d]);
    case.grad("x", &dx);
    case.finish();
}

fn dump_rope(root: &std::path::Path, rng: &mut Rng) {
    let (head_dim, rope_dim) = (12, 8);
    let half = rope_dim / 2;
    let x = rng.vec(head_dim, 1.0);
    let angles = rng.vec(half, 3.0);
    let cos: Vec<f32> = angles.iter().map(|a| a.cos()).collect();
    let sin: Vec<f32> = angles.iter().map(|a| a.sin()).collect();
    let g = rng.vec(head_dim, 1.0);
    let dx = rope_backward(&g, &cos, &sin, rope_dim);

    let mut case = Case::new(root, "rope", "rope");
    case.int("rope_dim", rope_dim);
    case.input("x", &x, &[head_dim]);
    case.input("cos", &cos, &[half]);
    case.input("sin", &sin, &[half]);
    case.upstream(&g, &[head_dim]);
    case.grad("x", &dx);
    case.finish();
}

fn dump_swiglu(root: &std::path::Path, rng: &mut Rng) {
    let (hidden, inter) = (16, 24);
    let x = rng.vec(hidden, 1.0);
    let w_gate = rng.vec(inter * hidden, 0.5);
    let w_up = rng.vec(inter * hidden, 0.5);
    let w_down = rng.vec(hidden * inter, 0.5);
    let g = rng.vec(hidden, 1.0);
    let (_, gate_pre, up_pre) = swiglu_forward(&x, &w_gate, &w_up, &w_down, hidden, inter);
    let (dx, dm) = swiglu_backward(
        &g, &gate_pre, &up_pre, &w_down, &w_gate, &w_up, hidden, inter,
    );

    let mut case = Case::new(root, "swiglu", "swiglu");
    case.input("x", &x, &[hidden]);
    case.input("w_gate", &w_gate, &[inter, hidden]);
    case.input("w_up", &w_up, &[inter, hidden]);
    case.input("w_down", &w_down, &[hidden, inter]);
    case.upstream(&g, &[hidden]);
    case.grad("x", &dx);
    case.intermediate_grad("m", &dm);
    case.finish();
}

fn dump_cross_entropy(root: &std::path::Path, rng: &mut Rng) {
    let (seq_len, vocab, completion_start) = (6, 20, 2);
    let logits = rng.vec(seq_len * vocab, 3.0);
    let targets: Vec<u32> = (0..seq_len)
        .map(|_| ((rng.uniform() + 1.0) * 0.5 * vocab as f32) as u32 % vocab as u32)
        .collect();
    let dlogits = cross_entropy_backward(&logits, &targets, seq_len, vocab, completion_start);

    let mut case = Case::new(root, "cross_entropy", "cross_entropy");
    case.int("completion_start", completion_start);
    case.input("logits", &logits, &[seq_len, vocab]);
    case.input_u32("targets", &targets, &[seq_len]);
    case.grad("logits", &dlogits);
    case.finish();
}

fn dump_gqa(root: &std::path::Path, rng: &mut Rng) {
    let (seq_len, hidden, num_q_heads, num_kv_heads, head_dim, rope_dim) = (5, 16, 4, 2, 8, 4);
    let (rank, lora_scale, eps) = (2, 0.5f32, 1e-6f32);
    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let half = rope_dim / 2;

    let x = rng.vec(seq_len * hidden, 1.0);
    let w_q = rng.vec(2 * q_dim * hidden, 0.3);
    let w_k = rng.vec(kv_dim * hidden, 0.3);
    let w_v = rng.vec(kv_dim * hidden, 0.3);
    let w_o = rng.vec(hidden * q_dim, 0.3);
    let q_norm_w = rng.vec(head_dim, 0.1);
    let k_norm_w = rng.vec(head_dim, 0.1);
    let lora_a_q = rng.vec(rank * hidden, 0.3);
    let lora_b_q = rng.vec(2 * q_dim * rank, 0.3);
    let lora_a_v = rng.vec(rank * hidden, 0.3);
    let lora_b_v = rng.vec(kv_dim * rank, 0.3);
    let mut cos = vec![0.0f32; seq_len * half];
    let mut sin = vec![0.0f32; seq_len * half];
    for t in 0..seq_len {
        for i in 0..half {
            let inv_freq = 10000f32.powf(-((2 * i) as f32) / rope_dim as f32);
            let angle = t as f32 * inv_freq;
            cos[t * half + i] = angle.cos();
            sin[t * half + i] = angle.sin();
        }
    }
    let dy = rng.vec(seq_len * hidden, 1.0);

    let (_, cache) = gqa_forward_with_cache(
        &x,
        &w_q,
        &w_k,
        &w_v,
        &w_o,
        &q_norm_w,
        &k_norm_w,
        Some(&lora_a_q),
        Some(&lora_b_q),
        Some(&lora_a_v),
        Some(&lora_b_v),
        rank,
        lora_scale,
        seq_len,
        hidden,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rope_dim,
        &cos,
        &sin,
        eps,
    );
    let grads = gqa_backward_with_norm_eps(
        &dy,
        &cache,
        &w_q,
        &w_k,
        &w_v,
        &w_o,
        &q_norm_w,
        &k_norm_w,
        Some(&lora_a_q),
        Some(&lora_b_q),
        Some(&lora_a_v),
        Some(&lora_b_v),
        rank,
        lora_scale,
        eps,
    );

    let mut case = Case::new(root, "gqa", "gqa");
    case.int("seq_len", seq_len);
    case.int("hidden", hidden);
    case.int("num_q_heads", num_q_heads);
    case.int("num_kv_heads", num_kv_heads);
    case.int("head_dim", head_dim);
    case.int("rope_dim", rope_dim);
    case.int("rank", rank);
    case.float("lora_scale", lora_scale);
    case.float("eps", eps);
    case.input("x", &x, &[seq_len, hidden]);
    case.input("w_q", &w_q, &[2 * q_dim, hidden]);
    case.input("w_k", &w_k, &[kv_dim, hidden]);
    case.input("w_v", &w_v, &[kv_dim, hidden]);
    case.input("w_o", &w_o, &[hidden, q_dim]);
    case.input("q_norm_w", &q_norm_w, &[head_dim]);
    case.input("k_norm_w", &k_norm_w, &[head_dim]);
    case.input("lora_a_q", &lora_a_q, &[rank, hidden]);
    case.input("lora_b_q", &lora_b_q, &[2 * q_dim, rank]);
    case.input("lora_a_v", &lora_a_v, &[rank, hidden]);
    case.input("lora_b_v", &lora_b_v, &[kv_dim, rank]);
    case.input("cos", &cos, &[seq_len, half]);
    case.input("sin", &sin, &[seq_len, half]);
    case.upstream(&dy, &[seq_len, hidden]);
    case.grad("x", &grads.dx);
    case.grad("lora_a_q", &grads.grad_a_q);
    case.grad("lora_b_q", &grads.grad_b_q);
    case.grad("lora_a_v", &grads.grad_a_v);
    case.grad("lora_b_v", &grads.grad_b_v);
    case.finish();
}

fn dump_gdn(root: &std::path::Path, rng: &mut Rng) {
    let (seq_len, hidden, num_kh, num_vh) = (6, 16, 2, 4);
    let (key_dim, value_dim, kernel_size) = (8, 8, 4);
    let (rank, lora_scale) = (2, 0.5f32);
    let qkv_dim = 2 * num_kh * key_dim + num_vh * value_dim;
    let output_dim = num_vh * value_dim;
    let mut cfg = Qwen35Config::qwen35_2b();
    cfg.hidden_size = hidden;
    cfg.linear_num_key_heads = num_kh;
    cfg.linear_num_value_heads = Some(num_vh);
    cfg.linear_key_head_dim = key_dim;
    cfg.linear_value_head_dim = value_dim;
    cfg.linear_conv_kernel_dim = kernel_size;
    let rms_eps = cfg.rms_norm_eps;
    let scale = 1.0 / (key_dim as f32).sqrt();

    let x = rng.vec(seq_len * hidden, 1.0);
    let w_qkv = rng.vec(qkv_dim * hidden, 0.3);
    let w_z = rng.vec(output_dim * hidden, 0.3);
    let w_b = rng.vec(num_vh * hidden, 0.3);
    let w_a = rng.vec(num_vh * hidden, 0.3);
    let conv_w = rng.vec(qkv_dim * kernel_size, 0.5);
    let w_out = rng.vec(hidden * output_dim, 0.3);
    let norm_w: Vec<f32> = rng.vec(value_dim, 0.1).iter().map(|v| 1.0 + v).collect();
    let a_log: Vec<f32> = rng.vec(num_vh, 0.8).iter().map(|v| 0.5 + v).collect();
    let dt_bias = rng.vec(num_vh, 0.1);
    let a_qkv = rng.vec(rank * hidden, 0.3);
    let b_qkv = rng.vec(qkv_dim * rank, 0.3);
    let a_z = rng.vec(rank * hidden, 0.3);
    let b_z = rng.vec(output_dim * rank, 0.3);
    let a_b = rng.vec(rank * hidden, 0.3);
    let b_b = rng.vec(num_vh * rank, 0.3);
    let a_a = rng.vec(rank * hidden, 0.3);
    let b_a = rng.vec(num_vh * rank, 0.3);
    let a_out = rng.vec(rank * output_dim, 0.3);
    let b_out = rng.vec(hidden * rank, 0.3);
    let dy = rng.vec(seq_len * hidden, 1.0);

    let weights = GatedDeltaNetWeights {
        in_proj_qkv: w_qkv.clone().into(),
        in_proj_qkv_rows: qkv_dim,
        in_proj_qkv_cols: hidden,
        in_proj_z: w_z.clone().into(),
        in_proj_z_rows: output_dim,
        in_proj_z_cols: hidden,
        in_proj_b: w_b.clone(),
        in_proj_b_rows: num_vh,
        in_proj_b_cols: hidden,
        in_proj_a: w_a.clone(),
        in_proj_a_rows: num_vh,
        in_proj_a_cols: hidden,
        a_log: a_log.clone(),
        dt_bias: dt_bias.clone(),
        conv1d_weight: conv_w.clone(),
        conv_dim: qkv_dim,
        kernel_size,
        norm_weight: norm_w.clone(),
        out_proj: w_out.clone().into(),
        out_proj_rows: hidden,
        out_proj_cols: output_dim,
    };
    let mut saved = GdnSaved::new(
        seq_len,
        num_kh,
        num_vh,
        key_dim,
        value_dim,
        hidden,
        qkv_dim,
        output_dim,
        kernel_size,
        scale,
        rms_eps,
    );
    let mut out = vec![0.0f32; seq_len * hidden];
    gdn_forward_save(
        &x,
        &weights,
        &cfg,
        &mut saved,
        &mut out,
        Some(&a_qkv),
        Some(&b_qkv),
        Some(&a_z),
        Some(&b_z),
        Some(&a_b),
        Some(&b_b),
        Some(&a_a),
        Some(&b_a),
        Some(&a_out),
        Some(&b_out),
        rank,
        lora_scale,
    );
    let grads = gdn_backward(&dy, &saved, &weights);

    let mut case = Case::new(root, "gdn", "gdn");
    case.int("seq_len", seq_len);
    case.int("num_key_heads", num_kh);
    case.int("num_value_heads", num_vh);
    case.int("key_dim", key_dim);
    case.int("value_dim", value_dim);
    case.int("kernel_size", kernel_size);
    case.float("lora_scale", lora_scale);
    case.float("scale", scale);
    case.float("rms_eps", rms_eps);
    case.input("x", &x, &[seq_len, hidden]);
    case.input("w_qkv", &w_qkv, &[qkv_dim, hidden]);
    case.input("w_z", &w_z, &[output_dim, hidden]);
    case.input("w_b", &w_b, &[num_vh, hidden]);
    case.input("w_a", &w_a, &[num_vh, hidden]);
    case.input("conv_w", &conv_w, &[qkv_dim, kernel_size]);
    case.input("w_out", &w_out, &[hidden, output_dim]);
    case.input("norm_w", &norm_w, &[value_dim]);
    case.input("a_log", &a_log, &[num_vh]);
    case.input("dt_bias", &dt_bias, &[num_vh]);
    case.input("lora_a_qkv", &a_qkv, &[rank, hidden]);
    case.input("lora_b_qkv", &b_qkv, &[qkv_dim, rank]);
    case.input("lora_a_z", &a_z, &[rank, hidden]);
    case.input("lora_b_z", &b_z, &[output_dim, rank]);
    case.input("lora_a_b", &a_b, &[rank, hidden]);
    case.input("lora_b_b", &b_b, &[num_vh, rank]);
    case.input("lora_a_a", &a_a, &[rank, hidden]);
    case.input("lora_b_a", &b_a, &[num_vh, rank]);
    case.input("lora_a_out", &a_out, &[rank, output_dim]);
    case.input("lora_b_out", &b_out, &[hidden, rank]);
    case.upstream(&dy, &[seq_len, hidden]);
    case.grad("x", &grads.dx);
    case.grad("lora_a_qkv", &grads.grad_a_qkv);
    case.grad("lora_b_qkv", &grads.grad_b_qkv);
    case.grad("lora_a_z", &grads.grad_a_z);
    case.grad("lora_b_z", &grads.grad_b_z);
    case.grad("lora_a_b", &grads.grad_a_b);
    case.grad("lora_b_b", &grads.grad_b_b);
    case.grad("lora_a_a", &grads.grad_a_a);
    case.grad("lora_b_a", &grads.grad_b_a);
    case.grad("lora_a_out", &grads.grad_a_out);
    case.grad("lora_b_out", &grads.grad_b_out);
    case.finish();
}

#[test]
#[ignore = "writes parity fixtures for an external autograd comparison; run with --ignored"]
fn dump_backward_parity_cases() {
    let root = output_root();
    fs::create_dir_all(&root).expect("create output root");
    require_empty(&root);
    let mut rng = Rng::new(20_261_219);
    dump_linear(&root, &mut rng);
    dump_lora(&root, &mut rng);
    dump_rmsnorm(&root, &mut rng);
    dump_rope(&root, &mut rng);
    dump_swiglu(&root, &mut rng);
    dump_cross_entropy(&root, &mut rng);
    dump_gqa(&root, &mut rng);
    dump_gdn(&root, &mut rng);
    fs::rename(root.join(PARTIAL_MANIFEST), root.join(MANIFEST)).expect("publish the case list");
    println!("e2 parity cases written to {}", root.display());
}

/// Stops the run when `root` already holds anything, so no earlier file is
/// ever replaced or mixed with this run's cases.
fn require_empty(root: &std::path::Path) {
    let entry = fs::read_dir(root)
        .expect("read the output directory")
        .next();
    assert!(
        entry.is_none(),
        "{} is not empty; the dump writes only into a new or empty directory and removes nothing",
        root.display()
    );
}

fn scratch_root(test: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("e2_parity_dump_tests")
        .join(test);
    if root.exists() {
        fs::remove_dir_all(&root).expect("clear the scratch root");
    }
    fs::create_dir_all(&root).expect("create the scratch root");
    root
}

#[test]
fn an_existing_directory_stops_the_run_and_keeps_its_contents() {
    let root = scratch_root("foreign");
    let foreign = root.join("linear");
    fs::create_dir(&foreign).unwrap();
    // No file inside a directory can show who created it, so none is trusted.
    fs::write(foreign.join(".e2_parity_case"), b"").unwrap();
    fs::write(foreign.join("meta.json"), b"{}").unwrap();
    fs::write(foreign.join("notes.txt"), b"keep").unwrap();
    let attempt = std::panic::catch_unwind(|| Case::new(&root, "linear", "linear"));
    assert!(attempt.is_err(), "an existing directory must stop the run");
    assert_eq!(fs::read(foreign.join("notes.txt")).unwrap(), b"keep");
    assert_eq!(fs::read(foreign.join("meta.json")).unwrap(), b"{}");
}

#[test]
fn a_case_directory_from_an_earlier_run_is_not_replaced() {
    let root = scratch_root("rerun");
    let first = Case::new(&root, "linear", "linear");
    fs::write(first.dir.join("stale.f32"), b"old").unwrap();
    let attempt = std::panic::catch_unwind(|| Case::new(&root, "linear", "linear"));
    assert!(
        attempt.is_err(),
        "a second case of the same name must stop the run"
    );
    assert_eq!(fs::read(first.dir.join("stale.f32")).unwrap(), b"old");
}

#[test]
fn a_non_empty_output_directory_stops_the_run() {
    let root = scratch_root("nonempty");
    fs::write(root.join("cases.txt"), b"keep\n").unwrap();
    assert!(std::panic::catch_unwind(|| require_empty(&root)).is_err());
    assert_eq!(fs::read(root.join("cases.txt")).unwrap(), b"keep\n");
    require_empty(&scratch_root("empty"));
}

#[test]
fn a_finished_case_is_listed_only_under_the_temporary_name() {
    let root = scratch_root("partial");
    let mut case = Case::new(&root, "linear", "linear");
    case.input("x", &[1.0, 2.0], &[2]);
    case.grad("x", &[0.5, 0.5]);
    case.finish();
    assert!(
        !root.join(MANIFEST).exists(),
        "an unfinished run must leave no case list"
    );
    assert_eq!(
        fs::read_to_string(root.join(PARTIAL_MANIFEST)).unwrap(),
        "linear\n"
    );
}
