use sha2::{Digest, Sha256};

use super::*;
use crate::cpu::metal_decoder::{self, CONFIG, GeneratedTensors};
use crate::{Qwen4Config, lora::small_projections};

type Layers = HashMap<(usize, String), LoraLayer>;

fn layers(config: &Qwen4TextConfig) -> Layers {
    small_projections(config)
        .into_iter()
        .map(|(i, name, l)| ((i, name.to_owned()), l))
        .collect()
}

fn path(layer: usize, module: &str) -> String {
    format!("model.language_model.layers.{layer}.{module}.weight")
}

fn digest(hash: &mut Sha256, data: &[f32]) {
    for &v in data {
        hash.update(if v == 0. { 0_u32 } else { v.to_bits() }.to_le_bytes());
    }
}

#[test]
fn all_projections_match_exact_products() {
    let config = Qwen4Config::from_json(CONFIG).unwrap();
    let rows = small_projections(&config.text);
    let layout = config.text.lora_layout();
    let bytes = layout
        .encode(
            rows.iter().map(|(i, name, l)| (*i, *name, l)),
            HashMap::from([("alpha".to_owned(), "4".to_owned())]),
        )
        .unwrap();
    let decoded = layout.decode(&bytes).unwrap();
    let adapter = LoraAdapter::new(&config.text, decoded.layers, decoded.alpha).unwrap();
    let mut basis = Sha256::new();
    let mut swaps = 0;
    for (i, (layer, module, l)) in rows.iter().enumerate() {
        let name = path(*layer, module);
        let (n, k) = (l.d_out, l.d_in);
        let mut w = vec![0.; n * k];
        for (index, v) in w.iter_mut().enumerate() {
            let (r, c) = (index / k, index % k);
            let code = ((i + 1) * 17 + 7 * r + 11 * c + (r % 7) * (c % 11)) % 31;
            *v = (code as f32 - 15.) / 4096.;
        }
        let mut linear = Linear::new(w.clone().into(), n, k);
        linear.update = adapter.update(&name);
        let mut x = vec![0.; k];
        let mut y = vec![0.; n];
        let mut columns = vec![0.; n * k];
        for c in 0..k {
            x[c] = 1.;
            linear.apply_into(&x, &mut y);
            for r in 0..n {
                columns[r * k + c] = y[r];
            }
            x[c] = 0.;
        }
        let mut matrix = Sha256::new();
        digest(&mut matrix, &columns);
        basis.update(matrix.finalize());

        let input = |j: usize| -> Vec<f32> {
            (0..k)
                .map(|c| {
                    let v =
                        ((i + 1) * 11 + (j + 1) * 7 + c * (2 * j + 3) + (c % 13) * (c % 5)) % 15;
                    (v as f32 - 7.) / 8.
                })
                .collect()
        };
        let probe = |linear: &Linear| {
            let mut values = vec![0.; 4 * n];
            for (j, out) in values.chunks_exact_mut(n).enumerate() {
                linear.apply_into(&input(j), out);
            }
            values
        };
        let expected = probe(&linear);
        for (j, actual) in expected.chunks_exact(n).enumerate() {
            let x = input(j);
            let product = |row: &[f32]| -> f64 {
                let terms = row.iter().zip(&x);
                terms.map(|(w, x)| f64::from(*w) * f64::from(*x)).sum()
            };
            let inner = [&l.a[..k], &l.a[k..]].map(product);
            for (r, &value) in actual.iter().enumerate() {
                let b = &l.b[2 * r..][..2];
                let update = f64::from(b[0]) * inner[0] + f64::from(b[1]) * inner[1];
                // Multiples of 2^-23 below 2, exact in f32 and in f64.
                let exact = product(&w[r * k..][..k]) + 2. * update;
                assert_eq!(f64::from(value), exact, "{name}, input {j}, row {r}");
            }
        }
        linear.update = Update::default();
        assert!(probe(&linear) != expected, "missing {name}");
        for (other, (index, key, candidate)) in rows.iter().enumerate() {
            if i != other && (candidate.d_out, candidate.d_in) == (n, k) {
                linear.update = adapter.update(&path(*index, key));
                assert!(probe(&linear) != expected, "swap {i} with {other}");
                swaps += 1;
            }
        }
    }
    assert_eq!(swaps, 258);
    // SHA-256 of the digests of the 26 matrices, from independent integer products over 2^20.
    assert_eq!(
        lattice_inference_core::hex_lower(&basis.finalize()),
        "1eaad0ea57a33ec8c3bef811b8894daabc9c1447d2900050aa7e5d5cdae4ce37"
    );
}

struct Merged<'a> {
    base: &'a mut GeneratedTensors,
    updates: HashMap<String, LoraLayer>,
}

impl TensorSource for Merged<'_> {
    fn has_tensor(&mut self, name: &str) -> Result<bool, InferenceError> {
        self.base.has_tensor(name)
    }

    fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>, InferenceError> {
        self.base.tensor_shape(name)
    }

    fn get_f32_tensor_owned(
        &mut self,
        name: &str,
    ) -> Result<(Vec<f32>, Vec<usize>), InferenceError> {
        let (mut w, shape) = self.base.get_f32_tensor_owned(name)?;
        if let Some(l) = self.updates.remove(name) {
            assert_eq!(shape, [l.d_out, l.d_in]);
            for (index, v) in w.iter_mut().enumerate() {
                let (r, c) = (index / l.d_in, index % l.d_in);
                let delta: f64 = (0..2)
                    .map(|j| f64::from(l.b[2 * r + j]) * f64::from(l.a[j * l.d_in + c]))
                    .sum();
                *v = (f64::from(*v) + 2. * delta) as f32;
            }
        }
        Ok((w, shape))
    }
}

fn greedy(logits: &[f32]) -> usize {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap()
}

fn same_bits(actual: &DecoderStep, expected: &DecoderStep) {
    assert_eq!(actual.choices, expected.choices);
    assert!(
        actual.logits.iter().copied().map(f32::to_bits).eq(expected
            .logits
            .iter()
            .copied()
            .map(f32::to_bits))
    );
}

#[test]
fn full_decoder_matches_independently_merged_weights_and_one_layer_at_a_time() {
    let mut case = metal_decoder::reference();
    let config = &case.config.text;
    let mut source = Merged {
        base: &mut case.weights,
        updates: small_projections(config)
            .into_iter()
            .map(|(i, m, l)| (path(i, m), l))
            .collect(),
    };
    let mut merged = Decoder::load(config, &mut source, CpuWeightStore::F32).unwrap();
    assert!(source.updates.is_empty());
    let adapter = LoraAdapter::new(config, layers(config), 4.).unwrap();
    let mut full = adapter
        .load_decoder(&mut case.weights, CpuWeightStore::F32)
        .unwrap();

    let ends = DecoderEnds::load(config, &mut case.weights, CpuWeightStore::F32).unwrap();
    let mut streams: Vec<_> = case
        .steps
        .iter()
        .map(|(input, _)| ends.embed(input.token).unwrap())
        .collect();
    let mut actual = Vec::new();
    for (input, _) in &case.steps {
        let out = full.step(*input).unwrap();
        let expected = merged.step(*input).unwrap();
        assert_eq!(out.choices, expected.choices, "{input:?}");
        assert_eq!(greedy(&out.logits), greedy(&expected.logits), "{input:?}");
        assert_eq!(out.logits.len(), expected.logits.len());
        for (&a, b) in out.logits.iter().zip(expected.logits) {
            assert!((a - b).abs() <= 1e-3, "{input:?} {a} vs {b}");
        }
        actual.push(out);
    }
    assert!(
        actual
            .iter()
            .zip(&case.steps)
            .any(|(a, (_, b))| a.logits != b.logits)
    );
    for i in 0..config.layers.len() {
        let mut layer = adapter
            .load_layer(i, &mut case.weights, CpuWeightStore::F32)
            .unwrap();
        for ((s, (input, _)), out) in streams.iter_mut().zip(&case.steps).zip(&actual) {
            assert_eq!(layer.step(s, *input).unwrap(), out.choices[i]);
        }
    }
    drop(adapter);
    full.reset();
    for ((s, (input, _)), out) in streams.iter().zip(&case.steps).zip(&actual) {
        assert_eq!(ends.logits(s).unwrap(), out.logits);
        same_bits(&full.step(*input).unwrap(), out);
    }
}

#[test]
fn inactive_updates_keep_logits_bit_identical() {
    let mut case = metal_decoder::reference();
    let config = &case.config.text;
    for zero in 0..3 {
        let mut factors = layers(config);
        for l in factors.values_mut() {
            match zero {
                0 => l.a.fill(0.),
                1 => l.b.fill(0.),
                _ => {}
            }
        }
        let adapter = LoraAdapter::new(config, factors, if zero == 2 { 0. } else { 4. }).unwrap();
        assert!(adapter.weights.is_empty());
        let mut decoder = adapter
            .load_decoder(&mut case.weights, CpuWeightStore::F32)
            .unwrap();
        for (input, expected) in &case.steps {
            same_bits(&decoder.step(*input).unwrap(), expected);
        }
    }
}

#[test]
fn each_projection_changes_the_layer_that_owns_it() {
    let config = Qwen4Config::from_json(CONFIG).unwrap();
    let mut source = GeneratedTensors::new(&config);
    let ends = DecoderEnds::load(&config.text, &mut source, CpuWeightStore::Bf16).unwrap();
    for (i, module, l) in small_projections(&config.text) {
        let single = HashMap::from([((i, module.to_owned()), l)]);
        let adapter = LoraAdapter::new(&config.text, single, 64.).unwrap();
        let mut active = adapter
            .load_layer(i, &mut source, CpuWeightStore::Bf16)
            .unwrap();
        let mut base =
            DecoderLayer::load(&config.text, i, &mut source, CpuWeightStore::Bf16).unwrap();
        let mut changed = false;
        for (j, token) in [5, 17, 2, 9].into_iter().enumerate() {
            let input = StepInput::text(token, j);
            let mut x = ends.embed(token).unwrap();
            let mut y = x.clone();
            active.step(&mut x, input).unwrap();
            base.step(&mut y, input).unwrap();
            assert!(x.iter().chain(&y).all(|v| v.is_finite()));
            changed |= x != y;
        }
        assert!(changed, "inactive {i}.{module}");
    }
}

#[test]
fn bf16_decoders_share_every_factor_once_but_keep_separate_state() {
    let config = Qwen4Config::from_json(CONFIG).unwrap();
    let mut source = GeneratedTensors::new(&config);
    let adapter = LoraAdapter::new(&config.text, layers(&config.text), 4.).unwrap();
    let mut a = adapter
        .load_decoder(&mut source, CpuWeightStore::Bf16)
        .unwrap();
    let mut b = adapter
        .load_decoder(&mut source, CpuWeightStore::Bf16)
        .unwrap();
    assert_eq!(adapter.weights.len(), 26);
    for (key, update) in &adapter.weights {
        assert_eq!(Arc::strong_count(update.0.as_ref().unwrap()), 3, "{key}");
    }
    let first = StepInput::text(5, 0);
    let expected = a.step(first).unwrap();
    a.step(StepInput::text(9, 1)).unwrap();
    same_bits(&b.step(first).unwrap(), &expected);
}

#[test]
fn invalid_factors_fail_before_loading_even_at_zero_scale() {
    let config = Qwen4Config::from_json(CONFIG).unwrap();
    let invalid = |layers, alpha| assert!(LoraAdapter::new(&config.text, layers, alpha).is_err());
    invalid(Layers::new(), 1.);
    let mut rows = small_projections(&config.text);
    let (i, m, l) = rows.pop().unwrap();
    let single = |l| HashMap::from([((i, m.to_owned()), l)]);
    invalid(single(l.clone()), f32::NAN);
    invalid(single(l.clone()), f32::INFINITY);
    invalid(
        HashMap::from([((i, "gate_proj".to_owned()), l.clone())]),
        0.,
    );
    invalid(HashMap::from([((usize::MAX, m.to_owned()), l.clone())]), 0.);
    let mut mixed = layers(&config.text);
    let other = mixed.get_mut(&(i, m.to_owned())).unwrap();
    other.rank = 1;
    other.a.truncate(other.d_in);
    other.b.truncate(other.d_out);
    invalid(mixed, 0.);
    let corrupt = |f: fn(&mut LoraLayer)| {
        let mut bad = l.clone();
        f(&mut bad);
        invalid(single(bad), 0.);
    };
    corrupt(|l| {
        l.rank = 0;
        l.a.clear();
        l.b.clear();
    });
    corrupt(|l| l.rank = usize::MAX);
    corrupt(|l| {
        l.d_in += 1;
        l.a.resize(l.d_in * l.rank, 0.);
    });
    corrupt(|l| {
        l.d_out += 1;
        l.b.resize(l.d_out * l.rank, 0.);
    });
    corrupt(|l| {
        l.a.pop();
    });
    corrupt(|l| l.b.push(0.));
    corrupt(|l| l.a[0] = f32::INFINITY);
    corrupt(|l| l.b[0] = f32::NAN);
}
