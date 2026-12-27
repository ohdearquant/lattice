//! Check the complete block against the CPU mixer, including the original tiny geometry.

use lattice_metal_runtime::measurement::gpu_test_lock;
use metal::Device;

use super::{Mamba, NemotronHConfig, tiny, tiny_json};
use crate::metal::Workspace;
use crate::metal::tests::{Fixture, account, device, published, series};

fn reference(mut fixture: Fixture<'_>) -> Mamba {
    fixture.complete();
    let key = |suffix: &str| format!("backbone.layers.0.mixer.{suffix}");
    let mut values = |suffix| fixture.small.remove(&key(suffix)).unwrap();
    Mamba {
        input: fixture.matrices.remove(&key("in_proj.weight")).unwrap(),
        kernel: values("conv1d.weight"),
        bias: values("conv1d.bias"),
        a: values("A_log").into_iter().map(|v| -v.exp()).collect(),
        skip: values("D"),
        dt_bias: values("dt_bias"),
        norm: values("norm.weight"),
        output: fixture.matrices.remove(&key("out_proj.weight")).unwrap(),
    }
}

fn compare(got: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(got.len(), expected.len());
    let mut largest = 0.0_f32;
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        let delta = (a - b).abs();
        assert!(delta <= 1e-4, "block element {i}: {a} vs {b}");
        largest = largest.max(delta);
    }
    largest
}

fn check(device: &Device, config: NemotronHConfig) {
    const COUNT: usize = 64;
    let mut ws = Workspace::new(device, &config, COUNT).unwrap();
    let c = &config.raw;
    let width = config.mamba_width();
    let hidden = config.hidden_size();
    let channels = width + 2 * c.n_groups * c.ssm_state_size;
    for seed in [7, 31, 191] {
        let mut weights = Fixture::new(device, &config, seed);
        let block = ws.load(0, &mut weights).unwrap();
        let cpu = reference(weights);
        let mut state = ws.state(&block).unwrap();
        let mut memory = vec![0.0; width * c.ssm_state_size];
        let mut history = vec![0.0; channels * (c.conv_kernel - 1)];
        let mut work = vec![0.0; width + channels + c.mamba_num_heads];
        let input = series(seed + 200, hidden * COUNT);
        let mut expected = vec![0.0; input.len()];
        let mut largest = 0.0_f32;
        for (x, y) in input
            .chunks_exact(hidden)
            .zip(expected.chunks_exact_mut(hidden))
        {
            cpu.apply(c, x, y, &mut work, &mut memory, &mut history);
            let actual = ws.step(&block, &mut state, x).unwrap();
            largest = largest.max(compare(actual, y));
        }
        assert_eq!(state.tokens(), COUNT);
        account(&ws, &state, 1);
        assert!(expected.iter().any(|v| v.abs() > 0.01));
        state.reset();
        let grouped = compare(ws.chunk(&block, &mut state, &input).unwrap(), &expected);
        assert_eq!(state.tokens(), COUNT);
        account(&ws, &state, COUNT);
        state.reset();
        let mut pos = 0;
        let mut split = 0.0_f32;
        for rows in [1, 2, 3, 7, 8, 43] {
            let end = pos + rows * hidden;
            let got = ws.chunk(&block, &mut state, &input[pos..end]).unwrap();
            split = split.max(compare(got, &expected[pos..end]));
            account(&ws, &state, rows);
            pos = end;
        }
        assert_eq!(state.tokens(), COUNT);
        println!(
            "width={width} seed={seed} tokens={COUNT} single={largest:e} chunk={grouped:e} split={split:e}"
        );
    }
}

#[test]
fn small_block_matches_the_cpu() {
    let _gpu = gpu_test_lock();
    if let Some(device) = device() {
        check(&device, tiny());
    }
}

// Keep a packed case in the normal suite. Every head group spans eight heads,
// and the last column of state falls in the second pass over the lanes.
#[test]
fn packed_block_matches_the_cpu() {
    let _gpu = gpu_test_lock();
    if let Some(device) = device() {
        let mut json = tiny_json();
        json["hidden_size"] = 32.into();
        json["mamba_num_heads"] = 16.into();
        json["ssm_state_size"] = 33.into();
        check(
            &device,
            NemotronHConfig::from_json(&json.to_string()).unwrap(),
        );
    }
}

#[test]
#[ignore = "64 tokens on three sets of full-width weights"]
fn full_width_block_matches_the_cpu() {
    let _gpu = gpu_test_lock();
    if let Some(device) = device() {
        check(&device, published());
    }
}
