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
/// Some shorter ones follow a longer one, whose buffers they use.
#[test]
fn every_length_has_the_bits_of_the_cpu() {
    let _gpu = gpu_test_lock();
    if skip_without_device() {
        return;
    }
    let mut states = states();
    for count in [
        1, 2, 5, 12, 16, 17, 32, 33, 100, 128, 129, 513, 600, 1024, 2048, 12, 1600, 1537, 1025,
        1024, 33, 2049, 2100,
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
            // Only a pass over more than two commands can take gives its buffers back.
            assert_eq!(state.scratch.is_some(), count <= NEAR as usize);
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
        assert!(bits(&state.states(Input::Values(&rows)).unwrap()) == want);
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
        &[12, 12, 12][..],
        &[33, 5],
        // The buffers of this one stay, and have too little room for what some of the others need.
        &[2048],
        &[800, 800],
        &[33, 991],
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

/// The largest difference of one number between two vectors of length one.
fn distance(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let unit = |v: &[f32]| -> Vec<f64> {
        let norm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        assert!(norm.is_normal());
        v.iter().map(|x| f64::from(*x) / norm).collect()
    };
    let pairs = unit(a).into_iter().zip(unit(b));
    pairs.map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// The lengths lie at both ends of the range and on both sides of a pack. The second text of each
/// length repeats two rows by turns, so that errors of one sign add up.
#[test]
fn a_long_text_is_quick_and_stays_within_the_limit_of_the_cpu() {
    let _gpu = gpu_test_lock();
    if skip_without_device() {
        return;
    }
    for mut state in states() {
        // The full attention layers must use the angle offset, even in the split pass.
        state.scratch = Some(Scratch::reserve(&state.ctx.device, None, 512, &[128; 4]).unwrap());
        for count in [255, 256, 257, 600, 1024, 1025, 1536, 2048, 2049] {
            let quick = state.kernels.units && split::ROWS.contains(&count);
            let mut turns = rows(2, 7).repeat(count / 2 + 1);
            turns.truncate(count * W as usize);
            for (rows, width) in [
                (rows(count, count as u64), 512),
                (rows(count, count as u64), 768),
                (turns, 512),
            ] {
                let want = pass().sums(&rows, width, &mut || false).unwrap();
                let got = &state
                    .quick_sums(Input::Values(&rows), &[count], width)
                    .unwrap()[0];
                assert_eq!(bits(got) != bits(&want), quick, "{count} rows, {width}");
                let far = distance(got, &want);
                println!("{count} rows, {width}: {far:.2e}");
                assert!(far <= 2e-6, "{count} rows, {width}: {far:e}");
            }
        }
        assert!(!state.kernels.units || matches!(state.split, Some(Some(_))));
    }
}

#[test]
fn repeated_rows_and_several_texts_keep_the_bits_of_the_cpu() {
    let _gpu = gpu_test_lock();
    if skip_without_device() {
        return;
    }
    let mut state = TextState::new(pass()).unwrap();
    // 151 of these 300 rows equal the one before.
    let mut same = rows(148, 5);
    same.extend(rows(1, 3).repeat(152));
    let got = state.quick_sums(Input::Values(&same), &[300], 512).unwrap();
    assert!(bits(&got[0]) == cpu_sums(&same, 512));
    let two = rows(600, 4);
    let got = state
        .quick_sums(Input::Values(&two), &[300, 300], 512)
        .unwrap();
    let (a, b) = two.split_at(300 * W as usize);
    assert!([&got[0], &got[1]].map(|v| bits(v)) == [a, b].map(|v| cpu_sums(v, 512)));
    assert!(state.split.is_none());
}

/// The feed-forward values of the first layer are too large for 16 bits and fit 32.
fn words<'a>(table: &'a crate::words::WordTable, ids: &'a [u32]) -> WordRows<'a> {
    WordRows {
        table,
        ids,
        scale: 1.,
    }
}

fn table() -> (tempfile::TempDir, crate::words::WordTable) {
    use crate::checkpoint::Checkpoint;
    use crate::config::EmbeddingGemma2Config;
    use crate::words::WordTable;
    let dir = tempfile::tempdir().unwrap();
    crate::test_support::write_checkpoint(dir.path()).unwrap();
    let json = std::fs::read_to_string(dir.path().join("config.json")).unwrap();
    let cfg = EmbeddingGemma2Config::from_config_json_str(&json).unwrap();
    let checkpoint = Arc::new(Checkpoint::open(&dir.path().join("model.safetensors")).unwrap());
    let table = WordTable::new(&mut checkpoint.parse().unwrap(), &checkpoint, &cfg).unwrap();
    (dir, table)
}

#[test]
fn an_operand_out_of_range_goes_through_32_bits() {
    let _gpu = gpu_test_lock();
    if skip_without_device() {
        return;
    }
    let mut seed = 0;
    let mut large = false;
    let layers = TextLayers::read_into(Pages::new().unwrap(), |name, shape, _, out| {
        let first = name.contains("layers.0.") && name.ends_with("up_proj.weight");
        large |= first;
        let (middle, spread) = match shape.len() {
            2 if first => (0.0, 1e6),
            2 => (0.0, 0.1),
            _ => (1.0, 0.2),
        };
        seed += 1;
        for (value, v) in out.iter_mut().zip(random(seed)) {
            *value = ((middle + spread * v).to_bits() >> 16) as u16;
        }
        Ok::<_, lattice_encoder_embeddinggemma2::Error>(())
    });
    assert!(large);
    let pass = Arc::new(TextPass::Encoder(layers.unwrap()));
    let rows = rows(300, 6);
    let want = pass.sums(&rows, 512, &mut || false).unwrap();
    let mut state = TextState::new(&pass).unwrap();
    let got = state.quick_sums(Input::Values(&rows), &[300], 512).unwrap();
    assert!(bits(&got[0]) == bits(&want));
    assert!(!state.kernels.units || matches!(state.split, Some(Some(_))));

    let (_dir, table) = table();
    let ids: Vec<_> = (0..300).map(|i| i % 32).collect();
    let words = words(&table, &ids);
    let mut saved = vec![0.; words.len()];
    words.gather(&mut saved, |_, _| {}).unwrap();
    let want = pass.sums(&saved, 512, &mut || false).unwrap();
    let old = state
        .quick_sums(Input::Values(&saved), &[300], 512)
        .unwrap();
    assert!(bits(&old[0]) == bits(&want));

    let passes = std::cell::Cell::new(0usize);
    let quick = state.kernels.units;
    let got = state
        .run(Input::Words(words), &[300], W, true, |out| {
            let sums = finite_sums(out, W);
            assert_eq!(sums.is_err(), quick && passes.get() == 0);
            passes.set(passes.get() + 1);
            sums
        })
        .unwrap();
    assert_eq!(passes.get(), 1 + usize::from(quick));
    assert!(bits(&got) == bits(&old[0]));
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
fn positions_grow_independently_of_the_pack() {
    let _gpu = gpu_test_lock();
    if skip_without_device() {
        return;
    }
    let device = Device::system_default().unwrap();
    let a = Scratch::reserve(&device, None, 384, &[12; 32]).unwrap();
    assert_eq!((a.rows, a.angle_rows), (384, 32));
    let input = a.input.clone();
    let b = Scratch::reserve(&device, Some(a), 100, &[100]).unwrap();
    assert_eq!((b.rows, b.angle_rows), (384, 128));
    assert_eq!(input.contents(), b.input.contents());
    let angles = b.angles.clone();
    let c = Scratch::reserve(&device, Some(b), 512, &[64; 8]).unwrap();
    assert_eq!((c.rows, c.angle_rows), (512, 128));
    assert_eq!(angles.contents(), c.angles.contents());
    assert_eq!((c.angle_start(256), c.angle_start(512)), (0, 128 * 256));
}

#[test]
fn buffers_grow_in_steps() {
    let steps = [
        32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048,
    ];
    for rows in 1..=NEAR as usize {
        let step = steps.into_iter().find(|&step| step >= rows).unwrap();
        assert_eq!(capacity(rows), step);
    }
    assert_eq!(capacity(2049), 2049);
}

#[test]
fn packed_has_room_for_each_batch_of_a_long_text() {
    let all = (2 * F) as usize;
    for n in 1..=EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS {
        assert_eq!(packed_values(n, 2), n * all);
        let room = packed_values(capacity(n), 1);
        if n <= PACKED_FORWARD_MAX_TOKENS {
            assert!(room >= n * all);
            continue;
        }
        assert!(room >= n * OUT as usize);
        for heads in [4 * 256, 4 * 512] {
            let batch = QUERIES / heads;
            assert!(batch >= BLOCK && batch.is_multiple_of(BLOCK) && batch.is_multiple_of(TILE[1]));
            let rows = if n <= NEAR as usize {
                n
            } else {
                batch as usize
            };
            assert!(n * (2 * W) as usize + rows * heads as usize <= room);
        }
    }
    let n = EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS + 1;
    assert_eq!(packed_values(n, 1), n * all);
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
        assert!(state.states(Input::Values(&rows)).is_err());
    }
}

#[test]
fn a_partial_upload_does_not_survive_a_file_error() {
    use std::io::Read;
    let _gpu = gpu_test_lock();
    if skip_without_device() {
        return;
    }
    let (dir, table) = table();
    let mut state = TextState::new(pass()).unwrap();
    let fresh: Vec<_> = (0..17).collect();
    let want = state.states(Input::Words(words(&table, &fresh))).unwrap();
    // Only word zero is left. Fail on word one after growing input and writing 64 rows.
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(dir.path().join("model.safetensors"))
        .unwrap();
    let stamp = file.metadata().unwrap().modified().unwrap();
    let mut header = [0; 8];
    file.read_exact(&mut header).unwrap();
    file.set_len(8 + u64::from_le_bytes(header) + 2 * u64::from(W))
        .unwrap();
    let mut partial = [0; 65];
    partial[64] = 1;
    let got = state.quick_sums(Input::Words(words(&table, &partial)), &[65], 512);
    assert!(
        matches!(got, Err(InferenceError::Io(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof)
    );
    assert!(state.scratch.is_none());
    let changed = state.quick_sums(Input::Words(words(&table, &[0; 9])), &[9, 0], 512);
    assert!(matches!(
        changed,
        Err(InferenceError::InvalidSafetensors(_))
    ));
    let unreadable = state.quick_sums(Input::Words(words(&table, &[1; 9])), &[9, 0], 512);
    assert!(matches!(unreadable, Err(InferenceError::Io(_))));
    crate::test_support::write_checkpoint(dir.path()).unwrap();
    file.set_modified(stamp).unwrap();
    let got = state.states(Input::Words(words(&table, &fresh))).unwrap();
    assert!(bits(&got) == bits(&want));
}
