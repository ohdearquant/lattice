//! Fresh Chronos-2 request allocations with warmed CPU backend infrastructure.
//!
//! The fixtures have at most two GEMM rows and 1,024 multiply-adds. That stays
//! below the Rust matmul row and single-row column split thresholds, so the
//! thread-local counter sees their Rust allocations. Backend storage and RSS
//! are outside the request budget.

use std::hint::black_box;
use std::mem::size_of;
use std::ops::RangeInclusive;
use std::panic::{UnwindSafe, catch_unwind, resume_unwind};

use allocation_counter::{AllocationInfo, measure};
use lattice_forecast::{Chronos2, Chronos2Config, Chronos2Series, QuantileForecast};
use lattice_inference_core::InferenceError;
use lattice_weights::SafetensorsFile;
use serde_json::{Map, Value, json};

fn tensor(
    header: &mut Map<String, Value>,
    data: &mut Vec<u8>,
    name: &str,
    shape: &[usize],
    value: f32,
) {
    let begin = data.len();
    for _ in 0..shape.iter().product::<usize>() {
        data.extend_from_slice(&value.to_le_bytes());
    }
    assert!(
        header
            .insert(
                name.into(),
                json!({
                    "dtype": "F32", "shape": shape, "data_offsets": [begin, data.len()]
                })
            )
            .is_none()
    );
}

fn linear(
    header: &mut Map<String, Value>,
    data: &mut Vec<u8>,
    name: &str,
    output: usize,
    input: usize,
    bias: bool,
) {
    tensor(
        header,
        data,
        &format!("{name}.weight"),
        &[output, input],
        0.0,
    );
    if bias {
        tensor(header, data, &format!("{name}.bias"), &[output], 0.0);
    }
}

fn residual(
    header: &mut Map<String, Value>,
    data: &mut Vec<u8>,
    name: &str,
    input: usize,
    hidden: usize,
    output: usize,
) {
    linear(
        header,
        data,
        &format!("{name}.hidden_layer"),
        hidden,
        input,
        true,
    );
    linear(
        header,
        data,
        &format!("{name}.output_layer"),
        output,
        hidden,
        true,
    );
    linear(
        header,
        data,
        &format!("{name}.residual_layer"),
        output,
        input,
        true,
    );
}

fn tiny_model(num_layers: usize, quantile_count: usize) -> Chronos2 {
    let config = Chronos2Config {
        d_model: 8,
        d_kv: 4,
        num_heads: 2,
        d_ff: 16,
        num_layers,
        layer_norm_epsilon: 1e-6,
        rope_theta: 10_000.0,
        context_length: 64,
        patch_size: 4,
        max_output_patches: 3,
        quantiles: (1..=quantile_count)
            .map(|index| index as f32 / (quantile_count + 1) as f32)
            .collect(),
        time_encoding_scale: 64.0,
        use_arcsinh: true,
        use_reg_token: false,
    };
    let (d, ff, inner) = (config.d_model, config.d_ff, config.num_heads * config.d_kv);
    let mut header = Map::new();
    let mut data = Vec::new();
    tensor(&mut header, &mut data, "shared.weight", &[1, d], 0.0);
    residual(
        &mut header,
        &mut data,
        "input_patch_embedding",
        3 * config.patch_size,
        ff,
        d,
    );
    for block in 0..config.num_layers {
        let prefix = format!("encoder.block.{block}.layer");
        for layer in 0..3 {
            tensor(
                &mut header,
                &mut data,
                &format!("{prefix}.{layer}.layer_norm.weight"),
                &[d],
                1.0,
            );
        }
        for layer in 0..2 {
            let attention = format!("{prefix}.{layer}.self_attention");
            for projection in ["q", "k", "v"] {
                linear(
                    &mut header,
                    &mut data,
                    &format!("{attention}.{projection}"),
                    inner,
                    d,
                    false,
                );
            }
            linear(
                &mut header,
                &mut data,
                &format!("{attention}.o"),
                d,
                inner,
                false,
            );
        }
        linear(
            &mut header,
            &mut data,
            &format!("{prefix}.2.mlp.wi"),
            ff,
            d,
            false,
        );
        linear(
            &mut header,
            &mut data,
            &format!("{prefix}.2.mlp.wo"),
            d,
            ff,
            false,
        );
    }
    tensor(
        &mut header,
        &mut data,
        "encoder.final_layer_norm.weight",
        &[d],
        1.0,
    );
    residual(
        &mut header,
        &mut data,
        "output_patch_embedding",
        d,
        ff,
        config.quantiles.len() * config.patch_size,
    );
    let mut header = serde_json::to_vec(&header).unwrap();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&data);
    let file = SafetensorsFile::from_bytes(bytes).unwrap();
    Chronos2::from_safetensors(config, &file).unwrap()
}

struct FixtureBytes {
    run: usize,
    snapshot: usize,
    time_attention: usize,
}

fn fixture_bytes(config: &Chronos2Config) -> FixtureBytes {
    // The fixtures use one series, one context patch and one output patch.
    let positions = 2;
    let float_bytes = size_of::<f32>();
    let snapshot = positions * config.d_model * float_bytes;
    let patch_inputs = positions * 3 * config.patch_size * float_bytes;
    let key_mask = positions * float_bytes;
    let location_and_scale = size_of::<(f32, f32)>();
    let embeddings = 2 * snapshot; // Context, future and combined encoder state.
    let rotary_tables = 2 * positions * config.d_kv * float_bytes;
    let run = patch_inputs
        + key_mask
        + location_and_scale
        + embeddings
        + rotary_tables
        + size_of::<u64>();

    let normalized_input_and_output = 2 * snapshot;
    let projected_rows = 4 * positions * config.num_heads * config.d_kv * float_bytes;
    let head_major_rows = 3 * positions * config.d_kv * float_bytes;
    let scores = positions * positions * float_bytes;
    FixtureBytes {
        run,
        snapshot,
        time_attention: normalized_input_and_output + projected_rows + head_major_rows + scores,
    }
}

fn assert_budget_boundary<T: std::fmt::Debug>(
    label: &str,
    model: &mut Chronos2,
    accounted_peak_bytes: usize,
    request: impl Fn(&Chronos2) -> Result<T, InferenceError>,
) {
    let rejected_budget_bytes = accounted_peak_bytes - 1;
    model.set_request_memory_budget(Some(rejected_budget_bytes));
    let result = request(model);
    assert!(
        matches!(result, Err(InferenceError::InvalidInput(_))),
        "{label}: budget of {rejected_budget_bytes} bytes must refuse the {accounted_peak_bytes}-byte accounted peak"
    );
    model.set_request_memory_budget(Some(accounted_peak_bytes));
    request(model).expect("a budget equal to the accounted peak must admit the same request");
}

fn assert_observation(
    label: &str,
    observed: AllocationInfo,
    peak_bounds: RangeInclusive<usize>,
    retained_bytes: usize,
    retained_allocations: usize,
) -> usize {
    assert!(
        observed.count_total > 0,
        "{label}: no allocation was observed"
    );
    assert_eq!(
        observed.count_current,
        i64::try_from(retained_allocations).unwrap(),
        "{label}: retained allocations"
    );
    assert_eq!(
        observed.bytes_current,
        i64::try_from(retained_bytes).unwrap(),
        "{label}: live bytes must match the returned buffers"
    );
    let peak_bytes = usize::try_from(observed.bytes_max).unwrap();
    assert!(
        peak_bounds.contains(&peak_bytes),
        "{label}: live-byte peak {peak_bytes} outside {peak_bounds:?}"
    );
    assert!(
        peak_bytes >= retained_bytes,
        "{label}: peak below retained bytes"
    );
    assert!(
        observed.bytes_total >= observed.bytes_max,
        "{label}: peak above cumulative bytes"
    );
    println!(
        "{label}: peak={peak_bytes} bytes, live={retained_bytes} bytes, allocations={}",
        observed.count_total
    );
    peak_bytes
}

fn measure_call<T>(operation: impl FnOnce() -> T + UnwindSafe) -> (T, AllocationInfo) {
    let mut outcome = None;
    // Let measure restore its thread-local stack before propagating a request panic.
    let observed = measure(|| outcome = Some(catch_unwind(operation)));
    let value = match outcome.unwrap() {
        Ok(value) => value,
        Err(payload) => resume_unwind(payload),
    };
    (value, observed)
}

#[test]
fn predict_peak_fits_request_memory_account() {
    let mut model = tiny_model(1, 1);
    let context = [2.0];
    let horizon = 3;
    let fixture = fixture_bytes(model.config());
    let expected_peak_bytes = fixture.run + fixture.time_attention + size_of_val(&context);
    drop(model.predict(&context, horizon).unwrap());

    // The model and input are borrowed; their existing allocations cannot be freed
    // by this call. The result slot starts empty and keeps returned storage live.
    let (result, observed) =
        measure_call(|| black_box(model.predict(black_box(&context), black_box(horizon))));
    let forecast = result.unwrap();
    assert_eq!(forecast.horizon, horizon);
    assert_eq!(forecast.values, [2.0; 3]);
    let peak_bytes = assert_observation(
        "predict",
        observed,
        expected_peak_bytes..=expected_peak_bytes,
        forecast.values.capacity() * size_of::<f32>(),
        usize::from(forecast.values.capacity() > 0),
    );
    assert_budget_boundary("predict", &mut model, peak_bytes, |model| {
        model.predict(&context, horizon)
    });
}

enum TracePeak {
    Encoder,
    Output,
}

fn assert_trace_peak(mut model: Chronos2, phase: TracePeak) {
    let batch = [Chronos2Series {
        context: vec![2.0],
        ..Default::default()
    }];
    drop(model.forward_with_trace(&batch, 1).unwrap());

    let (result, observed) =
        measure_call(|| black_box(model.forward_with_trace(black_box(&batch), black_box(1))));
    let (forecasts, trace) = result.unwrap();
    let config = model.config();
    assert_eq!(forecasts.len(), 1);
    assert_eq!(forecasts[0].horizon, config.patch_size);
    assert_eq!(
        forecasts[0].values.len(),
        config.quantiles.len() * config.patch_size
    );
    assert!(forecasts[0].values.iter().all(|value| *value == 2.0));
    assert_eq!(trace.blocks.len(), config.num_layers);
    let snapshots = std::iter::once(&trace.embeddings)
        .chain(&trace.blocks)
        .chain(std::iter::once(&trace.final_state));
    for state in snapshots.clone() {
        assert_eq!(state.len(), 2 * config.d_model);
        assert!(state.iter().all(|value| *value == 0.0));
    }
    let fixture = fixture_bytes(config);
    let block_count = config.num_layers;
    let descriptor_bytes = size_of::<Vec<f32>>();
    let preceding_descriptor_bytes = (block_count - 1) * descriptor_bytes;
    let descriptor_capacity_bytes = trace.blocks.capacity() * descriptor_bytes;
    let mut preceding_descriptors: Vec<Vec<f32>> = Vec::new();
    for _ in 1..block_count {
        preceding_descriptors.push(Vec::new());
    }
    let preceding_capacity_bytes = preceding_descriptors.capacity() * descriptor_bytes;
    let encoder_bytes = fixture.run + block_count * fixture.snapshot + fixture.time_attention;
    let output_bytes = fixture.run
        + (block_count + 2) * fixture.snapshot
        + config.d_model * size_of::<f32>()
        + (config.d_ff * size_of::<f32>()).max(size_of::<QuantileForecast>())
        + 2 * config.quantiles.len() * config.patch_size * size_of::<f32>();
    let encoder_accounted_peak = encoder_bytes + preceding_descriptor_bytes;
    let output_accounted_peak = output_bytes + block_count * descriptor_bytes;

    // A growth-triggering push has a full old buffer and can transiently hold
    // it beside the new one. The new capacity is bounded by the returned capacity.
    let growth_bytes =
        fixture.run + (block_count + 1) * fixture.snapshot + preceding_descriptor_bytes;
    let before_output_bytes = encoder_bytes.max(growth_bytes);
    let (label, accounted_peak_bytes) = match phase {
        TracePeak::Encoder => {
            assert!(encoder_accounted_peak > output_accounted_peak);
            ("trace encoder", encoder_accounted_peak)
        }
        TracePeak::Output => {
            assert!(output_bytes > before_output_bytes);
            ("trace output", output_accounted_peak)
        }
    };

    // The encoder peak precedes the last block push, so its descriptor buffer has
    // the capacity left by block_count - 1 pushes. At the output peak, the budget
    // excludes the unused slots in the final capacity.
    let allocation_peak_min = encoder_accounted_peak.max(output_bytes + descriptor_capacity_bytes);
    let allocation_peak_max = (encoder_bytes + preceding_capacity_bytes)
        .max(growth_bytes.max(output_bytes) + descriptor_capacity_bytes);
    let retained_bytes = forecasts.capacity() * size_of::<QuantileForecast>()
        + forecasts
            .iter()
            .map(|forecast| forecast.values.capacity() * size_of::<f32>())
            .sum::<usize>()
        + descriptor_capacity_bytes
        + snapshots
            .clone()
            .map(|state| state.capacity() * size_of::<f32>())
            .sum::<usize>();
    let retained_allocations = usize::from(forecasts.capacity() > 0)
        + forecasts.len()
        + usize::from(trace.blocks.capacity() > 0)
        + snapshots.count();
    assert_observation(
        label,
        observed,
        allocation_peak_min..=allocation_peak_max,
        retained_bytes,
        retained_allocations,
    );
    println!(
        "{label}: accounted_peak={accounted_peak_bytes} bytes, descriptor_capacity={}",
        trace.blocks.capacity()
    );
    assert_budget_boundary(label, &mut model, accounted_peak_bytes, |model| {
        model.forward_with_trace(&batch, 1)
    });
}

#[test]
fn trace_encoder_peak_counts_preceding_block_descriptors() {
    assert_trace_peak(tiny_model(5, 1), TracePeak::Encoder);
}

#[test]
fn trace_output_peak_counts_all_block_descriptors() {
    assert_trace_peak(tiny_model(4, 16), TracePeak::Output);
}

#[test]
fn allocation_instrument_observes_zeroed_storage_and_growth() {
    let (values, zeroed) = measure_call(|| black_box(vec![0_u8; 64]));
    assert_eq!(zeroed.count_total, 1);
    assert_eq!(zeroed.count_current, 1);
    assert_eq!(zeroed.bytes_current, values.capacity() as i64);
    assert_eq!(zeroed.bytes_max, values.capacity() as u64);
    assert!(zeroed.bytes_max >= 64);
    drop(values);

    let (values, growth) = measure_call(|| {
        let mut values = black_box(Vec::<u8>::with_capacity(16));
        values.extend_from_slice(&[1; 16]);
        values.reserve_exact(64);
        black_box(values)
    });
    assert!(
        growth.count_total >= 2,
        "growth did not reach the allocator"
    );
    assert_eq!(growth.count_current, 1);
    assert_eq!(growth.bytes_current, values.capacity() as i64);
    assert!(growth.bytes_max >= values.capacity() as u64);
    assert!(values.capacity() >= 80);
}
