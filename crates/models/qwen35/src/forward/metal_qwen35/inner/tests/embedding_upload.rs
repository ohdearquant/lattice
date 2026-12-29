use super::*;
use lattice_compute::forward::cpu::weight_matrix::{WeightMatrix, WeightView};

fn test_device() -> Option<Device> {
    let device = Device::system_default();
    assert!(
        device.is_some() || std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
        "Metal device required"
    );
    device
}

#[test]
fn f32_upload_preserves_minimum_length() {
    use lattice_inference_core::InferenceError;
    use lattice_metal_runtime::{BufferPolicy, UploadCopy, ZeroLengthPolicy, upload};
    let _gpu = gpu_test_lock();
    let Some(device) = test_device() else { return };
    let policy = BufferPolicy {
        zero_length: ZeroLengthPolicy::MinimumF32,
        invalid: InferenceError::InvalidInput,
        runtime: InferenceError::Inference,
    };
    let empty = upload(&device, &[], "empty", policy, UploadCopy::Direct).unwrap();
    assert!(empty.length() >= 4);
    let values = [-0.0f32, 1.0, f32::from_bits(0x7fc00003)];
    let data = upload(&device, &values, "values", policy, UploadCopy::Direct).unwrap();
    assert!(data.length() >= 12);
    let expected: Vec<_> = values.iter().flat_map(|x| x.to_ne_bytes()).collect();
    assert_eq!(snapshot_initialized_bytes(&data, 12), expected);
}

// Freeze the scalar packer independently of the production block encoder.
fn old_q8(src: &[f32]) -> Vec<u8> {
    let mut packed = Vec::with_capacity(src.len() / 32 * 34);
    for block in src.chunks_exact(32) {
        assert!(block.iter().all(|v| v.is_finite()));
        let amax = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        packed.extend_from_slice(&f32_to_f16(d).to_ne_bytes());
        for &v in block {
            packed.push((v * id).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    packed
}

fn check_tables(device: &Device, bits: &[u16], cols: usize) {
    check_shared(device, bits, cols);
    let mut words = Vec::with_capacity(bits.len() + 1);
    words.extend_from_slice(bits);
    let original = (words.as_ptr(), words.len(), words.capacity());
    let (table, head) = buffers::owned_bf16_tables(device, words, bits.len() / cols, cols).unwrap();
    let f16 = table.owned_words().unwrap();
    assert_eq!((f16.as_ptr(), f16.len(), f16.capacity()), original);
    let lookup = f16.as_ptr_range();
    let start = head.contents() as usize;
    let end = start
        .checked_add(usize::try_from(head.length()).unwrap())
        .unwrap();
    assert!(end <= lookup.start as usize || lookup.end as usize <= start);
    for (i, (row, actual)) in bits.chunks(1 << 20).zip(f16.chunks(1 << 20)).enumerate() {
        let chunk = WeightMatrix::Bf16(row.to_vec());
        let old = make_buffer_f16(device, &chunk.to_f32(), "reference");
        let expected = snapshot_shared_bytes(&old);
        assert!(
            actual
                .iter()
                .copied()
                .flat_map(u16::to_ne_bytes)
                .eq(expected),
            "owned F16 chunk {i}"
        );
    }
    check_head(&head, bits);
}

fn check_shared(device: &Device, bits: &[u16], cols: usize) {
    let (lookup, head) = buffers::bf16_tables(device, bits, bits.len() / cols, cols).unwrap();
    let f16 = snapshot_shared_bytes(&lookup);
    assert_eq!(f16.len(), bits.len() * 2);
    for (i, row) in bits.chunks(1 << 20).enumerate() {
        let chunk = WeightMatrix::Bf16(row.to_vec());
        let old = make_buffer_f16(device, &chunk.to_f32(), "reference");
        let start = i * (1 << 21);
        let expected = snapshot_shared_bytes(&old);
        assert!(
            f16[start..start + row.len() * 2] == expected[..],
            "F16 chunk {i}"
        );
    }
    drop(f16);
    check_head(&head, bits);
}

fn check_head(head: &Buffer, bits: &[u16]) {
    let q8 = snapshot_shared_bytes(head);
    assert_eq!(q8.len(), bits.len() / 32 * 34);
    for (i, row) in bits.chunks(1 << 20).enumerate() {
        let chunk = WeightMatrix::Bf16(row.to_vec());
        let expected = old_q8(&chunk.to_f32());
        let start = i * (1 << 20) / 32 * 34;
        let actual = &q8[start..start + expected.len()];
        assert!(
            actual == expected.as_slice(),
            "Q8 chunk {i} byte {:?}",
            actual.iter().zip(&expected).position(|(a, b)| a != b)
        );
    }
    eprintln!(
        "compared {} F16 bytes and {} Q8 bytes",
        bits.len() * 2,
        q8.len()
    );
}

#[test]
fn finite_table_bytes() {
    let _gpu = gpu_test_lock();
    let Some(device) = test_device() else { return };
    let mut words: Vec<_> = (0..=u16::MAX)
        .map(|v| if v & 0x7f80 == 0x7f80 { 0 } else { v })
        .collect();
    words.extend_from_slice(&[0; 32]);
    words.extend_from_slice(&[0x8000; 32]);
    words.extend(
        [0x42fe, 0xc2fe, 0x3f00, 0xbf00, 0x3fc0, 0xbfc0]
            .into_iter()
            .chain([0; 26]),
    );
    check_tables(&device, &words, 32);
}

#[test]
fn every_lookup_word() {
    let _gpu = gpu_test_lock();
    let Some(device) = test_device() else { return };
    let words: Vec<_> = (0..=u16::MAX).collect();
    let source = WeightMatrix::Bf16(words.clone());
    let old = make_buffer_f16(&device, &source.to_f32(), "reference");
    let new = buffers::bf16_lookup(&device, words.as_chunks::<32>().0).unwrap();
    let expected = snapshot_shared_bytes(&old);
    assert!(snapshot_shared_bytes(&new) == expected);
    let mut words = words;
    buffers::convert_lookup(&mut words);
    assert!(words.into_iter().flat_map(u16::to_ne_bytes).eq(expected));
}

#[test]
fn tied_q8_uses_original_bf16_words() {
    let _gpu = gpu_test_lock();
    let Some(device) = test_device() else { return };
    let mut words = vec![0u16; 192];
    words[..3].copy_from_slice(&[0x3720, 0x33e0, 0xb3e0]);
    words[160] = 0x3720;
    words[191] = 0xb3e0;
    let (_, head) = buffers::owned_bf16_tables(&device, words, 3, 64).unwrap();
    let q = snapshot_shared_bytes(&head);
    assert_eq!(
        [q[3], q[4], q[203]],
        [1, 255, 255],
        "Q8 before F16 rounding"
    );
}

/// `blocks` blocks of 32 weights in [-1, 1), as full-precision f32 values or as bf16 bits.
fn weights(blocks: u32, seed: u32, bf16: bool) -> WeightMatrix {
    let values = (0..blocks * 32).map(|i| {
        let step = (i + seed).wrapping_mul(2_654_435_761) >> 8;
        step as f32 / 8_388_608.0 - 1.0
    });
    if bf16 {
        WeightMatrix::Bf16(values.map(|v| (v.to_bits() >> 16) as u16).collect())
    } else {
        values.collect()
    }
}

#[test]
fn quant_upload_matches_packing_the_whole_matrix() {
    let _gpu = gpu_test_lock();
    let Some(device) = test_device() else { return };
    // 65 blocks leave one behind after a full Q4_0 run, and 128 fill two runs exactly.
    for (first, second) in [(65, 3), (3, 65), (128, 1)] {
        for (a, b) in [(true, true), (false, false), (true, false)] {
            let (a, b) = (weights(first, 1, a), weights(second, 90_001, b));
            let whole = [a.to_f32(), b.to_f32()].concat();
            let q8 = make_buffer_q8_0(&device, &[a.view(), b.view()], "parts").unwrap();
            assert!(snapshot_shared_bytes(&q8) == old_q8(&whole));
            let q4 = make_buffer_q4_0(&device, &[a.view(), b.view()], "parts").unwrap();
            assert!(snapshot_shared_bytes(&q4) == quantize_row_q4_0(&whole).unwrap());
        }
    }
}

#[test]
fn quant_upload_refuses_bad_weights_by_name() {
    let _gpu = gpu_test_lock();
    let Some(device) = test_device() else { return };
    let first = weights(65, 1, true);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut second = weights(3, 2, false);
        second.as_f32_mut().unwrap()[2 * 32 + 31] = bad;
        let q8 = make_buffer_q8_0(&device, &[first.view(), second.view()], "L3.gate_up.q8").err();
        let start =
            format!("L3.gate_up.q8: Q8_0 weight block 67 contains a non-finite value ({bad})");
        assert!(q8.as_ref().is_some_and(|e| e.starts_with(&start)), "{q8:?}");
        let q4 = make_buffer_q4_0(&device, &[first.view(), second.view()], "L3.gate_up.q4").err();
        assert!(
            q4.as_ref()
                .is_some_and(|e| e.starts_with("L3.gate_up.q4: ") && e.contains("non-finite")),
            "{q4:?}"
        );
    }
    // 33 and 31 weights fill two blocks together, but not one matrix at a time.
    let (long, short) = (
        WeightMatrix::F32(vec![0.0; 33]),
        WeightMatrix::F32(vec![0.0; 31]),
    );
    for make in [make_buffer_q8_0, make_buffer_q4_0] {
        assert_eq!(
            make(&device, &[long.view(), short.view()], "ragged")
                .err()
                .as_deref(),
            Some("ragged: 33 weights do not fill blocks of 32")
        );
        assert!(make(&device, &[], "empty").is_err());
    }
}

#[test]
fn nonfinite_at_row_end() {
    let _gpu = gpu_test_lock();
    let Some(device) = test_device() else { return };
    for exceptional in [0x7fc1, 0x7f80, 0xff80] {
        let mut bits = [0u16; 192];
        bits[191] = exceptional;
        let source = WeightMatrix::Bf16(bits.to_vec());
        let expected = quantize_row_q8_0(&source.to_f32()).unwrap_err();
        let actual = buffers::bf16_tables(&device, &bits, 3, 64).err();
        assert!(expected.contains("block 5 contains a non-finite value"));
        let owned = buffers::owned_bf16_tables(&device, bits.to_vec(), 3, 64).err();
        assert_eq!(owned, actual);
        assert_eq!(actual, Some(expected));
        bits.swap(0, 191);
        let early = buffers::owned_bf16_tables(&device, bits.to_vec(), 3, 64)
            .err()
            .unwrap();
        assert!(early.contains("block 0 contains a non-finite value"));
    }
}

#[test]
fn reject_bad_geometry_and_incomplete_writes() {
    let _gpu = gpu_test_lock();
    let Some(device) = test_device() else { return };
    for (rows, cols) in [(0, 32), (1, 0), (2, 16), (1, 64), (usize::MAX, 32)] {
        assert!(buffers::bf16_tables(&device, &[0; 32], rows, cols).is_err());
        assert!(buffers::owned_bf16_tables(&device, vec![0; 32], rows, cols).is_err());
    }
    let upload = |bytes, chunks: Vec<Result<[u8; 2], String>>| {
        lattice_metal_runtime::upload_bytes(&device, bytes, "checked", chunks)
    };
    for len in [0, 1, 3, usize::MAX] {
        assert!(upload(len, vec![Ok([1, 2])]).is_err());
    }
    assert!(upload(3, vec![Ok([1, 2]), Ok([3, 4])]).is_err());
    assert_eq!(
        upload(4, vec![Ok([1, 2]), Err("late failure".into())])
            .err()
            .as_deref(),
        Some("late failure")
    );
    let odd = lattice_metal_runtime::upload_bytes(&device, 3, "odd", [Ok([1]), Ok([2]), Ok([3])])
        .unwrap();
    assert_eq!(snapshot_shared_bytes(&odd), [1, 2, 3]);
}

#[test]
#[ignore = "requires the pinned Decider 0.8B checkpoint and a Metal device"]
fn real_table_bytes() {
    use crate::model::qwen35::{CpuWeightStore, Qwen35LoadOptions, Qwen35Model};

    let _gpu = gpu_test_lock();
    let device = Device::system_default().unwrap();
    let dir = std::path::PathBuf::from(std::env::var_os("LATTICE_MODEL_DIR").unwrap());
    let options = Qwen35LoadOptions::default()
        .with_max_positions(1024)
        .with_cpu_weight_store(CpuWeightStore::Bf16);
    let model = Qwen35Model::from_safetensors_with_options(&dir, options).unwrap();
    let WeightView::Bf16(bits) = model.weights().embed_tokens.view() else {
        panic!("compact table required")
    };
    assert_eq!(
        (model.config().vocab_size, model.config().hidden_size),
        (248320, 1024)
    );
    assert!(model.config().tie_word_embeddings);
    assert_eq!(bits.len(), 248320 * 1024);
    check_tables(&device, bits, 1024);
}

#[test]
fn f32_lookup_rounding_and_partial_tables_match_the_whole_upload() {
    let _gpu = gpu_test_lock();
    let Some(device) = test_device() else { return };
    let compare = |matrix: WeightView<'_>| {
        let expected = make_buffer_f16(&device, &matrix.to_f32(), "reference");
        let actual = buffers::f16_lookup(&device, matrix).unwrap();
        assert_eq!(actual.length(), matrix.len() as u64 * 2);
        assert!(snapshot_shared_bytes(&actual) == snapshot_shared_bytes(&expected));
    };
    let mut values = Vec::new();
    for h in 0u16..=0x7bff {
        let next = if h == 0x7bff {
            65_536.0
        } else {
            f16_to_f32(h + 1)
        };
        let mid = f16_to_f32(h).midpoint(next);
        for (v, expected) in [
            (mid.next_down(), h),
            (mid, h + (h & 1)),
            (mid.next_up(), h + 1),
        ] {
            assert_eq!(f32_to_f16(v), expected);
            assert_eq!(f32_to_f16(-v), expected | 0x8000);
            values.extend([v, -v]);
        }
    }
    compare(WeightView::F32(&values));
    let special = [
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0xffc1_4321),
    ];
    for start in [0, 30, 61, 95] {
        values[start..start + special.len()].copy_from_slice(&special);
    }
    let bf16: Vec<_> = values[..128]
        .iter()
        .map(|v| (v.to_bits() >> 16) as u16)
        .collect();
    for n in [1, 3, 31, 32, 33, 63, 64, 65, 96, 127, 128] {
        compare(WeightView::F32(&values[..n]));
        compare(WeightView::Bf16(&bf16[..n]));
    }
    assert!(buffers::f16_lookup(&device, WeightView::F32(&[])).is_err());
    for (rows, cols) in [(0, 32), (2, 17), (usize::MAX, 2)] {
        let lookup = buffers::f16_lookup(&device, WeightView::F32(&values[..32])).unwrap();
        assert!(EmbeddingTable::f16(lookup, rows, cols).is_err());
    }
    let odd = buffers::f16_lookup(&device, WeightView::F32(&values[..33])).unwrap();
    assert!(EmbeddingTable::f16(odd, 3, 11).is_ok());
}
