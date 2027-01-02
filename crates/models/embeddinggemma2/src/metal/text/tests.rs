//! The GPU against the CPU layers of the published shape, with random weights.

use super::*;
use crate::storage::Pages;
use lattice_metal_runtime::measurement::gpu_test_lock;
use std::sync::OnceLock;

/// True (after saying so) when this machine has no Metal device and the run is not enforcing one.
fn skip_without_device() -> bool {
    if Device::system_default().is_some() {
        return false;
    }
    let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
    assert!(!enforce, "Metal device required under enforcement");
    eprintln!("SKIP embeddinggemma2 Metal: no Metal device");
    true
}

/// Values in `[-1, 1)`.
fn random(mut seed: u64) -> impl Iterator<Item = f32> {
    std::iter::repeat_with(move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 40) as f32) / (1u64 << 23) as f32 - 1.0
    })
}

fn pass() -> &'static Arc<TextPass> {
    static PASS: OnceLock<Arc<TextPass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let mut seed = 0;
        let layers = TextLayers::read_into(Pages::new().unwrap(), |name, shape, _, out| {
            // A query norm near the published one keeps several keys in the softmax.
            let (middle, spread) = match name {
                _ if shape.len() == 2 => (0.0, 0.1),
                _ if name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") => {
                    (0.3, 0.1)
                }
                _ => (1.0, 0.2),
            };
            seed += 1;
            for (value, v) in out.iter_mut().zip(random(seed)) {
                *value = ((middle + spread * v).to_bits() >> 16) as u16;
            }
            Ok::<_, lattice_encoder_embeddinggemma2::Error>(())
        });
        Arc::new(TextPass::Encoder(layers.unwrap()))
    })
}

fn rows(count: usize, seed: u64) -> Vec<f32> {
    random(seed)
        .take(count * W as usize)
        .map(|v| 3.0 * v)
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn cpu_sums(rows: &[f32], width: usize) -> Vec<u32> {
    bits(&pass().sums(rows, width, &mut || false).unwrap())
}

/// A state on each route for the products.
fn states() -> [TextState; 2] {
    [true, false].map(|units| TextState::with_units(pass(), units).unwrap())
}

#[test]
fn the_matrix_units_run_where_the_gpu_has_them() {
    let _gpu = gpu_test_lock();
    if skip_without_device() {
        return;
    }
    let [with, without] = states();
    let units = matrix_units(&with.ctx.device, runtime).unwrap();
    assert_eq!(
        with.kernels.products.project.columns,
        if units { 32 } else { 64 }
    );
    assert_eq!(with.kernels.products.few.is_some(), units);
    assert_eq!(without.kernels.products.project.columns, 64);
}

/// The lengths lie on both sides of a full tile of rows, of a text with its scores in threadgroup
/// memory, of a block of query rows, of the window, and of where two commands become one per layer.
#[test]
fn every_length_has_the_bits_of_the_cpu() {
    let _gpu = gpu_test_lock();
    if skip_without_device() {
        return;
    }
    let mut states = states();
    for count in [
        1, 2, 5, 12, 16, 17, 32, 33, 100, 128, 129, 513, 600, 1024, 1025, 1537, 2048, 2049, 2100,
    ] {
        let rows = rows(count, count as u64);
        let want = [512, 768].map(|width| cpu_sums(&rows, width));
        for (route, state) in states.iter_mut().enumerate() {
            for (width, want) in [512, 768].into_iter().zip(&want) {
                let sums = state.sums(&rows, &[count], width).unwrap();
                assert_eq!(sums.len(), 1);
                assert!(
                    bits(&sums[0]) == *want,
                    "{count} rows, {width}, route {route}"
                );
            }
            // Only a pass over more than a pack gives its buffers back.
            assert_eq!(state.scratch.is_some(), count <= PACKED_FORWARD_MAX_TOKENS);
        }
    }
}

#[test]
fn every_output_row_and_narrow_sum_has_the_bits_of_the_cpu() {
    let _gpu = gpu_test_lock();
    if skip_without_device() {
        return;
    }
    let rows = rows(33, 5);
    let want = bits(&pass().states(&rows, &mut || false).unwrap());
    for mut state in states() {
        assert!(bits(&state.states(&rows).unwrap()) == want);
        for width in [1, 511, 513] {
            let sums = state.sums(&rows, &[33], width).unwrap();
            assert!(bits(&sums[0]) == cpu_sums(&rows, width), "{width}");
        }
    }
}

#[test]
fn texts_in_one_pass_do_not_see_each_other() {
    let _gpu = gpu_test_lock();
    if skip_without_device() {
        return;
    }
    let mut states = states();
    for lengths in [
        &[33, 991][..],
        &[991, 33],
        &[511, 513],
        &[1, 32, 33, 5, 12, 12, 12, 12, 12, 12],
    ] {
        let rows = rows(lengths.iter().sum(), lengths[0] as u64);
        let mut rest = &rows[..];
        let want: Vec<_> = lengths
            .iter()
            .map(|len| {
                let (own, later) = rest.split_at(len * W as usize);
                rest = later;
                cpu_sums(own, 768)
            })
            .collect();
        for state in &mut states {
            let sums = state.sums(&rows, lengths, 768).unwrap();
            let got: Vec<_> = sums.iter().map(|sums| bits(sums)).collect();
            assert!(got == want, "{lengths:?}");
        }
    }
}

#[test]
fn refused_input_leaves_the_state_ready() {
    let _gpu = gpu_test_lock();
    if skip_without_device() {
        return;
    }
    let rows = rows(12, 1);
    let want = cpu_sums(&rows, 512);
    let mut nan = rows.clone();
    nan[700] = f32::NAN;
    // The mean of these squares is too large for both processors.
    let huge = vec![1e30; rows.len()];
    assert!(pass().sums(&huge, 512, &mut || false).is_err());
    for mut state in states() {
        for (input, lengths) in [
            (&rows, &[][..]),
            (&rows, &[12, 0]),
            (&rows, &[11]),
            (&rows, &[usize::MAX, 13]),
            (&nan, &[12]),
        ] {
            let error = state.sums(input, lengths, 512).unwrap_err();
            assert!(matches!(error, InferenceError::InvalidInput(_)), "{error}");
        }
        let error = state.sums(&huge, &[12], 512).unwrap_err();
        assert!(error.to_string().contains("non-finite"), "{error}");
        assert!(bits(&state.sums(&rows, &[12], 512).unwrap()[0]) == want);
    }
}

#[test]
fn buffers_grow_in_steps_up_to_a_full_pack() {
    let steps = [32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024];
    for rows in 1..=PACKED_FORWARD_MAX_TOKENS {
        let step = steps.into_iter().find(|&step| step >= rows).unwrap();
        assert_eq!(capacity(rows), step);
    }
    assert_eq!(capacity(1025), 1025);
}

#[test]
fn batches_of_a_long_text_fit_the_shared_buffer() {
    assert!(striped(usize::MAX, 1).is_none());
    assert!(striped(EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS + 1, 1).is_none());
    for n in 1..=EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS {
        assert!(striped(n, 2).is_none());
        if n <= PACKED_FORWARD_MAX_TOKENS {
            assert!(striped(capacity(n), 1).is_none());
            continue;
        }
        let (words, feed) = striped(n, 1).unwrap();
        assert_eq!(capacity(n), n);
        assert!(feed > 0 && feed.is_multiple_of(TILE[1] as usize));
        assert!(feed * (2 * F) as usize <= words);
        assert!(words < n * (2 * F) as usize);
        assert!(n * OUT as usize <= words);
        for d in [256, 512] {
            let batch = QUERIES / (4 * d);
            assert!(batch >= BLOCK && batch.is_multiple_of(BLOCK));
            assert!(batch.is_multiple_of(TILE[1]));
            assert!(n * (2 * W) as usize + (batch * 4 * d) as usize <= words);
        }
    }
}

/// Every output row is finite here, and the sum of the second column is not. It is an error even
/// where the caller asks for the first column alone.
#[test]
fn a_sum_out_of_range_is_refused_as_on_the_cpu() {
    let _gpu = gpu_test_lock();
    if skip_without_device() {
        return;
    }
    let layers = TextLayers::read_into(Pages::new().unwrap(), |name, shape, _, out| {
        out.fill(if shape.len() == 1 { 0x3f80 } else { 0 });
        if name == "embedding_projection.weight" {
            (out[0], out[W as usize]) = (0x3f80, 0x7f40);
        }
        Ok::<_, lattice_encoder_embeddinggemma2::Error>(())
    });
    let pass = Arc::new(TextPass::Encoder(layers.unwrap()));
    let rows = vec![1.0; 2 * W as usize];
    let go = &mut || false;
    assert!(pass.sums(&rows[..W as usize], 1, go).is_ok());
    assert!(pass.sums(&rows, 1, go).is_err());
    assert!(pass.states(&rows, go).is_err());
    for units in [true, false] {
        let mut state = TextState::with_units(&pass, units).unwrap();
        assert!(state.sums(&rows, &[1, 1], 1).is_ok());
        assert!(state.sums(&rows, &[2], 1).is_err());
        assert!(state.states(&rows).is_err());
    }
}
