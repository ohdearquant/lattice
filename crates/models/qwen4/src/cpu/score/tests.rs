//! Compare the two on-disk paths against independent, eager CPU decoders.

#[path = "../../../tests/common/checkpoint.rs"]
mod checkpoint;

use std::fs;
use std::path::Path;

use lattice_weights::q4_weights::{dequantize_q4_to_f32, quantize_bf16_to_q4};
use lattice_weights::{SafetensorsFile, TensorSource};
use tempfile::tempdir;

use super::*;
use crate::convert::convert_q4;
use crate::cpu::{Decoder, DecoderStep};
use crate::{Qwen4Config, StoredElement, TensorSpec};
use checkpoint::{Matrices, fixture, packed, shard};

const SOURCE: &str = "model.safetensors";

fn eager(root: &Path, specs: &[TensorSpec]) -> [Decoder; 2] {
    let config = Qwen4Config::from_dir(root).unwrap().text;
    let mut source = SafetensorsFile::open(&root.join(SOURCE)).unwrap();
    let mut direct = Matrices::default();
    for spec in specs.iter().filter(|s| s.element == StoredElement::Float) {
        let name = &spec.name;
        let values = if packed(spec) {
            let (bits, shape) = source.get_bf16_bits_owned(name).unwrap().unwrap();
            dequantize_q4_to_f32(&quantize_bf16_to_q4(&bits, &shape).unwrap())
        } else {
            source.get_f32_tensor_owned(name).unwrap().0
        };
        direct.0.insert(name.clone(), (values, spec.shape.clone()));
    }
    let store = CpuWeightStore::F32;
    [
        Decoder::load(&config, &mut source, store).unwrap(),
        Decoder::load(&config, &mut direct, store).unwrap(),
    ]
}

struct Reference {
    rows: Vec<DecoderStep>,
    predictions: Vec<usize>,
    losses: Vec<f64>,
}

fn reference(mut decoder: Decoder, ids: &[u32]) -> Reference {
    let mut rows = Vec::new();
    let mut predictions = Vec::new();
    let mut losses = Vec::new();
    for start in [0usize, 8, 16, 24] {
        decoder.reset();
        for i in start..(start + 16).min(ids.len() - 1) {
            let step = decoder.step(StepInput::text(ids[i], i - start)).unwrap();
            if i == predictions.len() {
                predictions.push(rows.len());
                let total = step.logits.iter().map(|&x| f64::from(x).exp()).sum::<f64>();
                losses.push(total.ln() - f64::from(step.logits[ids[i + 1] as usize]));
            }
            rows.push(step);
        }
    }
    assert_eq!((rows.len(), predictions.len()), (57, 33));
    Reference {
        rows,
        predictions,
        losses,
    }
}

#[test]
fn both_arms_match_their_eager_decoder_at_every_step() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let out = root.join("converted");
    let specs = fixture(root);
    fs::write(root.join(SOURCE), shard(&specs)).unwrap();
    convert_q4(root, &out).unwrap();
    // The eager path uses the single file. Reopen the same tensors from two
    // shards for the layer-wise path, including alternating table parts. One of them lies in a
    // subdirectory.
    let mut map = serde_json::json!({});
    let names = ["parts/b.safetensors", "a.safetensors"];
    fs::create_dir(root.join("parts")).unwrap();
    for (offset, name) in names.into_iter().enumerate() {
        let part: Vec<_> = specs.iter().skip(offset).step_by(2).cloned().collect();
        for spec in &part {
            map[&spec.name] = serde_json::json!(name);
        }
        fs::write(root.join(name), shard(&part)).unwrap();
    }
    fs::write(
        root.join("model.safetensors.index.json"),
        serde_json::json!({"weight_map":map}).to_string(),
    )
    .unwrap();
    let pair = Pair::open(root, &out).unwrap();
    let mut ids: Vec<_> = (0..34).map(|i| i * 7 % 97).collect();
    ids[9] = pair.config.eos_token_ids[0];
    let expected = eager(root, &specs).map(|decoder| reference(decoder, &ids));
    assert_ne!(expected[0].losses, expected[1].losses);
    let mut calls = [0; 2];
    let mut targets = [0; 2];
    let report = compare(&pair, &ids, &ids, 17, 8, |arm, event| {
        let oracle = &expected[arm];
        match event {
            Observation::Layer(layer, row, actual) => {
                assert_eq!(calls[arm], layer * 57 + row);
                assert_eq!(*actual, oracle.rows[row].choices[layer]);
                calls[arm] += 1;
            }
            Observation::Logits(target, actual) => {
                targets[arm] += 1;
                assert_eq!(target, targets[arm]);
                let logits = &oracle.rows[oracle.predictions[target - 1]].logits;
                assert!(
                    actual
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(logits.iter().map(|v| v.to_bits()))
                );
            }
        }
    })
    .unwrap();
    assert_eq!(calls, [57 * pair.config.layers.len(); 2]);
    assert_eq!(targets, [33; 2]);
    assert_eq!(report.targets, 33);
    for (actual, oracle) in [&report.bf16, &report.q4].into_iter().zip(&expected) {
        let sum = oracle.losses.iter().sum::<f64>();
        assert!((actual.sum - sum).abs() < 1e-11);
        assert!((actual.mean - sum / 33.0).abs() < 1e-12);
        assert!((actual.ppl - (sum / 33.0).exp()).abs() < 1e-10);
    }
    let difference = report.q4.mean - report.bf16.mean;
    assert!((report.mean_difference - difference).abs() < 1e-12);
    let sum_sq = expected[0]
        .losses
        .iter()
        .zip(&expected[1].losses)
        .map(|(a, b)| (b - a - difference).powi(2))
        .sum::<f64>();
    assert!((report.standard_error.unwrap() - (sum_sq / (33.0 * 32.0)).sqrt()).abs() < 1e-12);
    let single = compare(&pair, &ids[..2], &ids[..2], 2, 1, |_, _| {}).unwrap();
    assert_eq!((single.targets, single.standard_error), (1, None));
}

#[test]
fn windows_keep_the_first_context_and_score_each_target_once() {
    let cfg = Qwen4Config::from_json(include_str!(
        "../../../tests/fixtures/qwen4_35b_a3b_config.json"
    ))
    .unwrap()
    .text;
    for (n, width, stride, windows, rows) in [
        (2048, 512, 256, 7, 3577),
        (10001, 10001, 10000, 1, 10000),
        (33, 17, 8, 3, 48),
        (4, 2, 1, 3, 3),
    ] {
        let ids = vec![0; n];
        let plan = Plan::new(&cfg, &ids, &ids, width, stride).unwrap();
        assert_eq!((plan.windows.len(), plan.rows), (windows, rows));
        assert_eq!(plan.positions().count(), rows);
        let mut left = vec![None; n - 1];
        for (position, i) in plan.positions() {
            left[i].get_or_insert(i - position);
        }
        for (i, start) in left.into_iter().enumerate() {
            assert_eq!(
                start,
                Some((i + 2).saturating_sub(width).div_ceil(stride) * stride)
            );
        }
    }
    for (width, stride) in [(0, 0), (2, 0), (1, 1), (4, 4), (4, 5), (usize::MAX, 1)] {
        assert!(Plan::new(&cfg, &[0, 1], &[0, 1], width, stride).is_err());
    }
    for bad in [&[][..], &[0], &[0, u32::MAX]] {
        assert!(Plan::new(&cfg, bad, bad, 2, 1).is_err());
    }
    for other in [&[1, 1][..], &[0, 0], &[0, 1, 2]] {
        assert!(Plan::new(&cfg, &[0, 1], other, 2, 1).is_err());
    }
}

#[test]
fn paired_differences_use_the_global_signed_delta_and_sample_error() {
    let ids = [0, 8, 6, 4];
    let rows = |values: [f64; 3]| {
        values
            .into_iter()
            .enumerate()
            .map(|(i, nll)| Loss {
                position: i + 1,
                target: ids[i + 1],
                nll,
            })
            .collect::<Vec<_>>()
    };
    let a = rows([1.0, 2.0, 3.0]);
    let mut b = rows([1.0; 3]);
    let report = Comparison::paired(&ids, &a, &b).unwrap();
    assert_eq!(report.mean_difference, -1.0);
    assert_eq!(report.standard_error, Some((1.0f64 / 3.0).sqrt()));
    assert_eq!(report.delta, 1.0f64.exp() - 2.0f64.exp());
    assert!(report.passes());
    let mut boundary = Comparison::paired(&ids, &a, &a).unwrap();
    boundary.delta = 0.3;
    assert!(boundary.passes());
    boundary.delta = 0.3_f64.next_up();
    assert!(!boundary.passes());
    assert!(!Comparison::paired(&ids, &b, &a).unwrap().passes());
    assert!(Comparison::paired(&ids, &a, &b[..2]).is_err());
    assert!(Comparison::paired(&ids, &a, &rows([f64::NAN; 3])).is_err());
    assert!(Comparison::paired(&ids, &a, &rows([1000.0; 3])).is_err());
    b[1].position = 1;
    assert!(Comparison::paired(&ids, &a, &b).is_err());
    b[1].position = 2;
    b[1].target = 8;
    assert!(Comparison::paired(&ids, &a, &b).is_err());
}

#[test]
fn nll_is_stable_and_checks_the_whole_row() {
    for value in [0.0, f32::MAX, f32::MIN] {
        assert_eq!(nll(&[value, value], 1).unwrap(), 2.0f64.ln());
    }
    assert_eq!(
        nll(&[f32::MAX, f32::MIN], 1).unwrap(),
        2.0 * f64::from(f32::MAX)
    );
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(nll(&[0.0, bad], 0).is_err());
    }
    assert!(nll(&[], 0).is_err());
    assert!(nll(&[0.0], 1).is_err());
}

#[test]
fn scoring_cannot_finish_or_repair_a_conversion() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let out = root.join("converted");
    let mut specs = fixture(root);
    let source = root.join(SOURCE);
    fs::write(&source, shard(&specs)).unwrap();
    assert!(Pair::open(root, &out).is_err());
    assert!(!out.exists());
    convert_q4(root, &out).unwrap();
    let index = out.join("quantize_index.json");
    let original = fs::read(&index).unwrap();
    fs::rename(&index, out.join("saved")).unwrap();
    assert!(Pair::open(root, &out).is_err());
    assert!(!index.exists());
    fs::write(&index, b"[]").unwrap();
    assert!(Pair::open(root, &out).is_err());
    assert_eq!(fs::read(&index).unwrap(), b"[]");
    fs::write(&index, original).unwrap();
    let receipt = out.join(".qwen4/lm_head_weight.q4.json");
    let original = fs::read(&receipt).unwrap();
    fs::write(&receipt, b"{}").unwrap();
    assert!(Pair::open(root, &out).is_err());
    assert_eq!(fs::read(&receipt).unwrap(), b"{}");
    fs::write(&receipt, original).unwrap();
    let tensor = out.join("lm_head_weight.q4");
    let mut bytes = fs::read(&tensor).unwrap();
    fs::rename(&tensor, out.join("matrix")).unwrap();
    assert!(Pair::open(root, &out).is_err());
    assert!(!tensor.exists());
    bytes[44] ^= 1;
    fs::write(&tensor, &bytes).unwrap();
    assert!(Pair::open(root, &out).is_err());
    assert_eq!(fs::read(&tensor).unwrap(), bytes);
    bytes[44] ^= 1;
    fs::write(&tensor, &bytes).unwrap();
    // A file that is replaced by an equal one after the last read, in either directory.
    for path in [&source, &tensor] {
        let pair = Pair::open(root, &out).unwrap();
        let mut replaced = false;
        let score = |change: bool, replaced: &mut bool| {
            compare(&pair, &[1, 2, 3], &[1, 2, 3], 3, 1, |arm, event| {
                if change && matches!((arm, event), (1, Observation::Logits(2, _))) {
                    let copy = root.join("copy");
                    fs::copy(path, &copy).unwrap();
                    fs::rename(&copy, path).unwrap();
                    *replaced = true;
                }
            })
        };
        assert_eq!(score(false, &mut replaced).unwrap().targets, 2);
        let error = score(true, &mut replaced).unwrap_err().to_string();
        assert!(replaced);
        let expected = format!("{} changed after it was verified", path.display());
        assert!(error.contains(&expected), "{error}");
    }
    specs[0].shape.swap(0, 1);
    fs::write(&source, shard(&specs)).unwrap();
    assert!(Pair::open(root, &out).is_err());
}

/// A directory that is replaced while its files are read, and put back before the last check.
#[cfg(unix)]
#[test]
fn only_the_files_that_were_verified_are_read() {
    let dir = tempdir().unwrap();
    let [root, out, aside] = ["model", "converted", "aside"].map(|name| dir.path().join(name));
    fs::create_dir(&root).unwrap();
    let specs = fixture(&root);
    fs::write(root.join(SOURCE), shard(&specs)).unwrap();
    convert_q4(&root, &out).unwrap();
    let pair = Pair::open(&root, &out).unwrap();
    let ids = [1, 2, 3];
    let restore = |place: &Path| {
        fs::remove_dir_all(place).unwrap();
        fs::rename(&aside, place).unwrap();
    };
    // The other names lead to the verified files.
    for (changed, place, copied) in [
        (0, &root, SOURCE),
        (1, &out, "lm_head_weight.q4"),
        (1, &out, "ngram_embedding_shard_3_weight.safetensors"),
    ] {
        let replace = || {
            fs::rename(place, &aside).unwrap();
            fs::create_dir(place).unwrap();
            let mut copies = 0;
            for entry in fs::read_dir(&aside).unwrap() {
                let (from, name) = entry
                    .map(|entry| (entry.path(), entry.file_name()))
                    .unwrap();
                if name.to_str().unwrap().ends_with(copied) {
                    fs::copy(from, place.join(name)).unwrap();
                    copies += 1;
                } else {
                    std::os::unix::fs::symlink(from, place.join(name)).unwrap();
                }
            }
            assert_eq!(copies, 1);
        };
        let result = compare(&pair, &ids, &ids, 3, 1, |arm, event| {
            match (arm == changed, event) {
                (true, Observation::Layer(0, 0, _)) => replace(),
                (true, Observation::Logits(2, _)) => restore(place),
                _ => {}
            }
        });
        let error = result.unwrap_err().to_string();
        assert!(error.contains(copied), "{error}");
        assert!(error.contains("changed after it was verified"), "{error}");
        restore(place);
        let report = compare(&pair, &ids, &ids, 3, 1, |_, _| {}).unwrap();
        assert_eq!(report.targets, 2);
    }
}
