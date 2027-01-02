//! Decode-attention kernels against the CPU reference.

use super::*;
// -----------------------------------------------------------------------
// decode_attention parity tests
//
// Compare the old 3-pass reference kernel against the new flash GQA kernel
// for all 6 required configurations and key edge cases.
//
// Tolerance gate (from optimization_plan.md §5):
//   max_abs_diff <= 5e-2, mean_abs_diff <= 5e-3
// Measured in optimizations.md: max_abs_diff < 1e-7 for all 6 configs.
// -----------------------------------------------------------------------

#[test]
fn flash_partition_capacity_covers_the_peak_across_the_switch() {
    let mut peak = 0;
    for len in 1..=65_537u32 {
        let expected = if len < 32_768 { 128 } else { 256 };
        assert_eq!(flash_partition_tokens(len), expected, "live length {len}");
        peak = peak.max(len.div_ceil(expected));
        assert_eq!(
            flash_partition_capacity(len as usize),
            peak as usize,
            "capacity {len}"
        );
    }
}

/// The decode dispatch takes its partition width from the live cache length,
/// so the partials it writes and the rows the reduce pass reads change shape at
/// 32K. On each side of the switch the dispatch must write exactly the
/// partitions that width implies, inside the buffer sized at construction, and
/// reduce them to the value every V row carries.
#[test]
fn dispatch_decode_attention_partitions_follow_the_live_cache_length() {
    let _gpu_guard = gpu_test_lock();
    if Device::system_default().is_none() {
        return;
    }
    const MAX_CACHE: usize = 32_769;
    let (mut cfg, weights) = tiny_metal_qwen35_fixture();
    cfg.max_position_embeddings = MAX_CACHE;
    let state = MetalQwen35State::new(&weights, &cfg, MAX_CACHE).expect("tiny Metal state");

    let head_dim = cfg.head_dim;
    let q_heads = cfg.num_attention_heads;
    let kv_heads = cfg.num_key_value_heads;
    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let stride = head_dim + 2;
    let partials = &state.session.activations.attn_partials;
    let rows = partials.length() as usize / (stride * 4);
    assert_eq!(rows, flash_partition_capacity(MAX_CACHE) * q_heads);

    let k = &state.session.kv_cache.k_bufs[0];
    let v = &state.session.kv_cache.v_bufs[0];
    let q = &state.session.activations.q_separated;
    let out = &state.session.activations.attn_out;
    // Zero queries and keys give every position the same score, and every V
    // row is 1.0, so the reduced output is 1.0 whatever the partition count.
    // SAFETY: StorageModeShared buffers, no GPU work in flight, writes stay
    // inside each buffer's length.
    unsafe {
        std::ptr::write_bytes(k.contents() as *mut u8, 0, k.length() as usize);
        std::ptr::write_bytes(q.contents() as *mut u8, 0, q.length() as usize);
        let elems = MAX_CACHE * kv_dim;
        if state.use_kv_f16 {
            std::slice::from_raw_parts_mut(v.contents() as *mut u16, elems).fill(0x3C00);
        } else {
            std::slice::from_raw_parts_mut(v.contents() as *mut f32, elems).fill(1.0);
        }
    }

    // Rows left from an earlier, longer step stay finite, and the reduce pass
    // folds in every finite row it is told to read. Stale rows carry an
    // accumulator no written row can hold, so a row count read past the
    // written partitions moves the output away from 1.0.
    const STALE_ACC: f32 = -5.0;
    for len in [32_767u32, 32_768, 32_769] {
        let partition = flash_partition_tokens(len);
        let expected = len.div_ceil(partition) as usize * q_heads;
        assert!(expected <= rows, "length {len}: {expected} rows > {rows}");
        // SAFETY: StorageModeShared f32 buffers, no GPU work in flight.
        unsafe {
            for row in
                std::slice::from_raw_parts_mut(partials.contents() as *mut f32, rows * stride)
                    .chunks_mut(stride)
            {
                row[0] = 0.0;
                row[1] = 1.0;
                row[2..].fill(STALE_ACC);
            }
            std::slice::from_raw_parts_mut(out.contents() as *mut f32, q_dim).fill(f32::NAN);
        }

        let cmd = state.engine.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        state.dispatch_decode_attention(
            enc,
            k,
            v,
            len,
            head_dim as u32,
            q_heads as u32,
            kv_heads as u32,
            q_dim as u32,
            kv_dim as u32,
            1.0 / (head_dim as f32).sqrt(),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        // SAFETY: StorageModeShared f32 buffers, GPU work completed.
        let (written, output) = unsafe {
            (
                std::slice::from_raw_parts(partials.contents() as *const f32, rows * stride),
                std::slice::from_raw_parts(out.contents() as *const f32, q_dim),
            )
        };
        let filled: Vec<bool> = written
            .chunks(stride)
            .map(|row| row[2] != STALE_ACC)
            .collect();
        assert!(
            filled[..expected].iter().all(|&f| f),
            "length {len}: a partition row below {expected} was not written"
        );
        assert_eq!(
            filled.iter().filter(|&&f| f).count(),
            expected,
            "length {len}: partition width {partition} implies {expected} rows"
        );
        for (index, &value) in output.iter().enumerate() {
            assert!(
                (value - 1.0).abs() < 1e-5,
                "length {len}: output {index} is {value}, expected 1.0"
            );
        }
    }
}

fn xorshift32_parity(state: &mut u32) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    (x as f32 / u32::MAX as f32) - 0.5
}

/// Run old reference kernel and new flash kernel on identical inputs.
/// Returns `(max_abs_diff, mean_abs_diff, nan_count)`.
fn parity_check(
    device: &Device,
    queue: &CommandQueue,
    pipe_ref: &ComputePipelineState,
    pipe_flash: &ComputePipelineState,
    pipe_partial: &ComputePipelineState,
    pipe_reduce: &ComputePipelineState,
    num_q_heads: u32,
    num_kv_heads: u32,
    cache_len: u32,
) -> (f32, f32, usize) {
    const HEAD_DIM: u32 = 256;
    let partition = flash_partition_tokens(cache_len);
    const DIRECT_THRESHOLD: u32 = METAL_FLASH_DIRECT_MAX_TOKENS as u32;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let q_dim = num_q_heads * HEAD_DIM;
    let kv_dim = num_kv_heads * HEAD_DIM;
    let num_partitions = cache_len.div_ceil(partition);

    let q_buf = device.new_buffer((q_dim as u64) * 4, MTLResourceOptions::StorageModeShared);
    let k_buf = device.new_buffer(
        (cache_len as u64) * (kv_dim as u64) * 4,
        MTLResourceOptions::StorageModeShared,
    );
    let v_buf = device.new_buffer(
        (cache_len as u64) * (kv_dim as u64) * 4,
        MTLResourceOptions::StorageModeShared,
    );
    let out_ref = device.new_buffer((q_dim as u64) * 4, MTLResourceOptions::StorageModeShared);
    let out_flash = device.new_buffer((q_dim as u64) * 4, MTLResourceOptions::StorageModeShared);
    let partials_buf = device.new_buffer(
        (num_partitions as u64) * (num_q_heads as u64) * ((HEAD_DIM + 2) as u64) * 4,
        MTLResourceOptions::StorageModeShared,
    );

    let mut rng: u32 = 0xDEAD_BEEF;
    // SAFETY: buffers are StorageModeShared, freshly allocated, correctly sized.
    unsafe {
        let q = std::slice::from_raw_parts_mut(q_buf.contents() as *mut f32, q_dim as usize);
        for v in q.iter_mut() {
            *v = xorshift32_parity(&mut rng);
        }
        let k = std::slice::from_raw_parts_mut(
            k_buf.contents() as *mut f32,
            (cache_len * kv_dim) as usize,
        );
        for v in k.iter_mut() {
            *v = xorshift32_parity(&mut rng);
        }
        let vd = std::slice::from_raw_parts_mut(
            v_buf.contents() as *mut f32,
            (cache_len * kv_dim) as usize,
        );
        for v in vd.iter_mut() {
            *v = xorshift32_parity(&mut rng);
        }
    }

    // Reference: one threadgroup per Q head
    {
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe_ref);
        enc.set_buffer(0, Some(&q_buf), 0);
        enc.set_buffer(1, Some(&k_buf), 0);
        enc.set_buffer(2, Some(&v_buf), 0);
        enc.set_buffer(3, Some(&out_ref), 0);
        enc.set_bytes(4, 4, &cache_len as *const u32 as *const _);
        enc.set_bytes(5, 4, &HEAD_DIM as *const u32 as *const _);
        enc.set_bytes(6, 4, &num_q_heads as *const u32 as *const _);
        enc.set_bytes(7, 4, &num_kv_heads as *const u32 as *const _);
        enc.set_bytes(8, 4, &q_dim as *const u32 as *const _);
        enc.set_bytes(9, 4, &kv_dim as *const u32 as *const _);
        enc.set_bytes(10, 4, &scale as *const f32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(num_q_heads as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    // Flash: the same direct/partitioned split as `dispatch_decode_attention`.
    {
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        if cache_len <= DIRECT_THRESHOLD {
            enc.set_compute_pipeline_state(pipe_flash);
            enc.set_buffer(0, Some(&q_buf), 0);
            enc.set_buffer(1, Some(&k_buf), 0);
            enc.set_buffer(2, Some(&v_buf), 0);
            enc.set_buffer(3, Some(&out_flash), 0);
            enc.set_bytes(4, 4, &cache_len as *const u32 as *const _);
            enc.set_bytes(5, 4, &HEAD_DIM as *const u32 as *const _);
            enc.set_bytes(6, 4, &num_q_heads as *const u32 as *const _);
            enc.set_bytes(7, 4, &num_kv_heads as *const u32 as *const _);
            enc.set_bytes(8, 4, &q_dim as *const u32 as *const _);
            enc.set_bytes(9, 4, &kv_dim as *const u32 as *const _);
            enc.set_bytes(10, 4, &scale as *const f32 as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(num_kv_heads as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.end_encoding();
        } else {
            enc.set_compute_pipeline_state(pipe_partial);
            enc.set_buffer(0, Some(&q_buf), 0);
            enc.set_buffer(1, Some(&k_buf), 0);
            enc.set_buffer(2, Some(&v_buf), 0);
            enc.set_buffer(3, Some(&partials_buf), 0);
            enc.set_bytes(4, 4, &cache_len as *const u32 as *const _);
            enc.set_bytes(5, 4, &HEAD_DIM as *const u32 as *const _);
            enc.set_bytes(6, 4, &num_q_heads as *const u32 as *const _);
            enc.set_bytes(7, 4, &num_kv_heads as *const u32 as *const _);
            enc.set_bytes(8, 4, &q_dim as *const u32 as *const _);
            enc.set_bytes(9, 4, &kv_dim as *const u32 as *const _);
            enc.set_bytes(10, 4, &scale as *const f32 as *const _);
            enc.set_bytes(11, 4, &partition as *const u32 as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(num_kv_heads as u64, num_partitions as u64, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.set_compute_pipeline_state(pipe_reduce);
            enc.set_buffer(0, Some(&partials_buf), 0);
            enc.set_buffer(1, Some(&out_flash), 0);
            enc.set_bytes(2, 4, &num_q_heads as *const u32 as *const _);
            enc.set_bytes(3, 4, &num_kv_heads as *const u32 as *const _);
            enc.set_bytes(4, 4, &num_partitions as *const u32 as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(num_kv_heads as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.end_encoding();
        }
        cmd.commit();
        cmd.wait_until_completed();
    }

    // SAFETY: both command buffers completed; buffers are f32 StorageModeShared.
    unsafe {
        let a = std::slice::from_raw_parts(out_ref.contents() as *const f32, q_dim as usize);
        let b = std::slice::from_raw_parts(out_flash.contents() as *const f32, q_dim as usize);
        let mut max_d = 0.0f32;
        let mut sum_d = 0.0f32;
        let mut nans = 0usize;
        for (x, y) in a.iter().zip(b.iter()) {
            if !y.is_finite() {
                nans += 1;
            }
            let d = (x - y).abs();
            if d > max_d {
                max_d = d;
            }
            sum_d += d;
        }
        (max_d, sum_d / a.len() as f32, nans)
    }
}

/// Compile all three flash pipelines and the reference pipeline once.
/// Returns None on non-Metal systems (test is skipped).
fn build_parity_pipelines(
    device: &Device,
) -> Option<(
    ComputePipelineState,
    ComputePipelineState,
    ComputePipelineState,
    ComputePipelineState,
)> {
    let opts = CompileOptions::new();
    let lib_ref = device
        .new_library_with_source(MSL_DECODE_REFERENCE, &opts)
        .ok()?;
    let fn_ref = lib_ref
        .get_function("decode_attention_reference", None)
        .ok()?;
    let pipe_ref = device
        .new_compute_pipeline_state_with_function(&fn_ref)
        .ok()?;

    let lib_flash = device
        .new_library_with_source(MSL_SOURCE, &opts)
        .expect("MSL_SOURCE must compile");
    let pipe_flash = device
        .new_compute_pipeline_state_with_function(
            &lib_flash
                .get_function("decode_attention", None)
                .expect("decode_attention not in MSL_SOURCE"),
        )
        .expect("decode_attention pipeline");
    let pipe_partial = device
        .new_compute_pipeline_state_with_function(
            &lib_flash
                .get_function("decode_attention_flash_partial", None)
                .expect("decode_attention_flash_partial not in MSL_SOURCE"),
        )
        .expect("flash_partial pipeline");
    let pipe_reduce = device
        .new_compute_pipeline_state_with_function(
            &lib_flash
                .get_function("decode_attention_flash_reduce", None)
                .expect("decode_attention_flash_reduce not in MSL_SOURCE"),
        )
        .expect("flash_reduce pipeline");

    Some((pipe_ref, pipe_flash, pipe_partial, pipe_reduce))
}

const STRICT_MAX_ABS_TOL: f32 = 1e-4;

#[test]
fn gqa4_partial_route_selection_keeps_generic_fallback() {
    use super::super::dispatch::{decode_partial_uses_gqa4, select_decode_partial};

    let pick = |kv_f16: bool, q_heads: u32, kv_heads: u32| {
        select_decode_partial(
            kv_f16,
            q_heads,
            kv_heads,
            "generic",
            "gqa4",
            "generic_f16",
            "gqa4_f16",
        )
    };
    assert_eq!(pick(false, 8, 2), "gqa4");
    assert_eq!(pick(true, 8, 2), "gqa4_f16");
    assert_eq!(pick(false, 16, 2), "generic");
    assert_eq!(pick(true, 16, 2), "generic_f16");
    assert_eq!(pick(false, 0, 0), "generic");
    assert!(!decode_partial_uses_gqa4(0, 0));
    assert!(!decode_partial_uses_gqa4(u32::MAX, u32::MAX));
}

#[test]
fn gqa4_partial_matches_generic_and_cpu_reference() {
    use super::super::dispatch::select_decode_partial;

    let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
    let Some(device) = Device::system_default() else {
        assert!(!enforce, "Metal device required for GQA4 parity");
        eprintln!("GQA4_PARITY skipped: no Metal device");
        return;
    };
    let _gpu_guard = gpu_test_lock();
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let library = device
        .new_library_with_source(MSL_SOURCE, &CompileOptions::new())
        .expect("production Metal source must compile");
    let pipeline = |name: &str| {
        let function = library.get_function(name, None).expect("kernel missing");
        device
            .new_compute_pipeline_state_with_function(&function)
            .expect("kernel pipeline must compile")
    };
    let reduce = pipeline("decode_attention_flash_reduce");

    for use_f16 in [false, true] {
        let generic_name = if use_f16 {
            "decode_attention_flash_partial_f16"
        } else {
            "decode_attention_flash_partial"
        };
        let selected = |q_heads: u32| -> &'static str {
            select_decode_partial(
                use_f16,
                q_heads,
                2,
                "decode_attention_flash_partial",
                "decode_attention_flash_partial_gqa4",
                "decode_attention_flash_partial_f16",
                "decode_attention_flash_partial_f16_gqa4",
            )
        };
        let generic = pipeline(generic_name);
        let gqa4_name = selected(8);
        assert_ne!(
            gqa4_name, generic_name,
            "eight query heads over two KV heads must select the GQA4 kernel"
        );
        let gqa4 = pipeline(gqa4_name);
        eprintln!(
            "GQA4_RESOURCES f16={use_f16} generic={} specialized={}",
            generic.static_threadgroup_memory_length(),
            gqa4.static_threadgroup_memory_length()
        );

        for cache_len in [129u32, 256, 257, 1024, 4096] {
            gqa4_parity_case(
                &device, &queue, &generic, &gqa4, &reduce, 8, cache_len, use_f16,
            );
        }
        let fallback_name = selected(16);
        assert_eq!(
            fallback_name, generic_name,
            "sixteen query heads over two KV heads must keep the generic kernel"
        );
        let fallback = pipeline(fallback_name);
        gqa4_parity_case(
            &device, &queue, &generic, &fallback, &reduce, 16, 129, use_f16,
        );
    }
    eprintln!("GQA4_PARITY exercised=true f32=true f16=true");
}

#[allow(clippy::too_many_arguments)]
fn gqa4_parity_case(
    device: &Device,
    queue: &CommandQueue,
    generic: &ComputePipelineState,
    gqa4: &ComputePipelineState,
    reduce: &ComputePipelineState,
    q_heads: u32,
    cache_len: u32,
    use_f16: bool,
) {
    const HEAD_DIM: u32 = 256;
    const KV_HEADS: u32 = 2;
    const KV_DIM: u32 = KV_HEADS * HEAD_DIM;
    assert!(
        cache_len > METAL_FLASH_DIRECT_MAX_TOKENS as u32,
        "cache length {cache_len} takes the direct kernel, not the partial kernel"
    );
    let q_dim = q_heads * HEAD_DIM;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let mut rng = 0xA92F_176Bu32;
    let mut q: Vec<f32> = (0..q_dim).map(|_| xorshift32_parity(&mut rng)).collect();
    let mut k: Vec<f32> = (0..cache_len * KV_DIM)
        .map(|_| xorshift32_parity(&mut rng))
        .collect();
    let mut v: Vec<f32> = (0..cache_len * KV_DIM)
        .map(|_| xorshift32_parity(&mut rng))
        .collect();
    for qh in 0..q_heads as usize {
        q[qh * HEAD_DIM as usize] = 0.25;
    }
    let negative_infinity_tokens = if cache_len == 129 { 128 } else { 1 };
    for t in 0..negative_infinity_tokens {
        k[t * KV_DIM as usize] = f32::NEG_INFINITY;
    }
    let options = MTLResourceOptions::StorageModeShared;
    let q_buf = device.new_buffer_with_data(q.as_ptr() as *const _, (q.len() * 4) as u64, options);
    let (k_buf, v_buf) = if use_f16 {
        let k_bits: Vec<u16> = k
            .iter_mut()
            .map(|value| {
                let half = lattice_weights::f16_weights::F16::from_f32(*value);
                *value = half.to_f32();
                half.0
            })
            .collect();
        let v_bits: Vec<u16> = v
            .iter_mut()
            .map(|value| {
                let half = lattice_weights::f16_weights::F16::from_f32(*value);
                *value = half.to_f32();
                half.0
            })
            .collect();
        (
            device.new_buffer_with_data(
                k_bits.as_ptr() as *const _,
                (k_bits.len() * 2) as u64,
                options,
            ),
            device.new_buffer_with_data(
                v_bits.as_ptr() as *const _,
                (v_bits.len() * 2) as u64,
                options,
            ),
        )
    } else {
        (
            device.new_buffer_with_data(k.as_ptr() as *const _, (k.len() * 4) as u64, options),
            device.new_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, options),
        )
    };

    let run = |partial: &ComputePipelineState, partition: u32| {
        let num_parts = cache_len.div_ceil(partition);
        let sentinel = vec![f32::NAN; q_dim as usize];
        let output =
            device.new_buffer_with_data(sentinel.as_ptr() as *const _, (q_dim * 4) as u64, options);
        let partials =
            device.new_buffer((num_parts * q_heads * (HEAD_DIM + 2) * 4) as u64, options);
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(partial);
        enc.set_buffer(0, Some(&q_buf), 0);
        enc.set_buffer(1, Some(&k_buf), 0);
        enc.set_buffer(2, Some(&v_buf), 0);
        enc.set_buffer(3, Some(&partials), 0);
        enc.set_bytes(4, 4, &cache_len as *const u32 as *const _);
        enc.set_bytes(5, 4, &HEAD_DIM as *const u32 as *const _);
        enc.set_bytes(6, 4, &q_heads as *const u32 as *const _);
        enc.set_bytes(7, 4, &KV_HEADS as *const u32 as *const _);
        enc.set_bytes(8, 4, &q_dim as *const u32 as *const _);
        enc.set_bytes(9, 4, &KV_DIM as *const u32 as *const _);
        enc.set_bytes(10, 4, &scale as *const f32 as *const _);
        enc.set_bytes(11, 4, &partition as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(KV_HEADS as u64, num_parts as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.set_compute_pipeline_state(reduce);
        enc.set_buffer(0, Some(&partials), 0);
        enc.set_buffer(1, Some(&output), 0);
        enc.set_bytes(2, 4, &q_heads as *const u32 as *const _);
        enc.set_bytes(3, 4, &KV_HEADS as *const u32 as *const _);
        enc.set_bytes(4, 4, &num_parts as *const u32 as *const _);
        enc.dispatch_thread_groups(MTLSize::new(KV_HEADS as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), metal::MTLCommandBufferStatus::Completed);
        // SAFETY: the shared output buffer holds q_dim f32 values and the command completed.
        unsafe {
            std::slice::from_raw_parts(output.contents() as *const f32, q_dim as usize).to_vec()
        }
    };

    let mut expected = vec![0.0f64; q_dim as usize];
    for qh in 0..q_heads as usize {
        let kvh = qh / (q_heads / KV_HEADS) as usize;
        let mut scores = Vec::with_capacity(cache_len as usize);
        for t in 0..cache_len as usize {
            let mut dot = 0.0f64;
            for d in 0..HEAD_DIM as usize {
                dot += f64::from(q[qh * HEAD_DIM as usize + d])
                    * f64::from(k[t * KV_DIM as usize + kvh * HEAD_DIM as usize + d]);
            }
            scores.push(dot * f64::from(scale));
        }
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let norm: f64 = weights.iter().sum();
        for d in 0..HEAD_DIM as usize {
            for (t, weight) in weights.iter().enumerate() {
                expected[qh * HEAD_DIM as usize + d] +=
                    weight * f64::from(v[t * KV_DIM as usize + kvh * HEAD_DIM as usize + d]);
            }
            expected[qh * HEAD_DIM as usize + d] /= norm;
        }
    }
    // A 257-row cache leaves a one-row tail at either width.
    let tolerance = if cache_len == 257 {
        8.0 * f32::EPSILON
    } else {
        STRICT_MAX_ABS_TOL
    };
    for partition in [
        flash_partition_tokens(32_767),
        flash_partition_tokens(32_768),
    ] {
        let generic_out = run(generic, partition);
        let specialized_out = run(gqa4, partition);
        for (index, ((&baseline, &candidate), &reference)) in generic_out
            .iter()
            .zip(&specialized_out)
            .zip(&expected)
            .enumerate()
        {
            assert!(
                (baseline - candidate).abs() < STRICT_MAX_ABS_TOL,
                "generic mismatch {cache_len} {partition} {use_f16} {index}"
            );
            for value in [baseline, candidate] {
                assert!(value.is_finite());
                assert!(
                    (f64::from(value) - reference).abs() < f64::from(tolerance),
                    "CPU mismatch {cache_len} {partition} {use_f16} {index}: {value} vs {reference}"
                );
            }
        }
    }
}

fn assert_decode_attention_parity_case(
    device: &Device,
    queue: &CommandQueue,
    pipes: &(
        ComputePipelineState,
        ComputePipelineState,
        ComputePipelineState,
        ComputePipelineState,
    ),
    num_q_heads: u32,
    num_kv_heads: u32,
    cache_len: u32,
) {
    let (pipe_ref, pipe_flash, pipe_partial, pipe_reduce) = pipes;
    let (max_d, mean_d, nans) = parity_check(
        device,
        queue,
        pipe_ref,
        pipe_flash,
        pipe_partial,
        pipe_reduce,
        num_q_heads,
        num_kv_heads,
        cache_len,
    );
    assert_eq!(
        nans, 0,
        "{num_q_heads}Q/{num_kv_heads}KV cache={cache_len}: NaN in flash output"
    );
    assert!(
        max_d < STRICT_MAX_ABS_TOL,
        "{num_q_heads}Q/{num_kv_heads}KV cache={cache_len}: max_abs_diff={max_d:.3e}, mean_abs_diff={mean_d:.3e}, tolerance={STRICT_MAX_ABS_TOL:.3e}"
    );
}

/// Strict parity gate: required matrix {128,512,2048} × {8Q/2KV,16Q/2KV}, tolerance 1e-4.
#[test]
fn test_decode_attention_parity_required_matrix() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let Some(pipes) = build_parity_pipelines(&device) else {
        return;
    };

    for &(num_q_heads, num_kv_heads) in &[(8u32, 2u32), (16u32, 2u32)] {
        for &cache_len in &[128u32, 512u32, 2048u32] {
            assert_decode_attention_parity_case(
                &device,
                &queue,
                &pipes,
                num_q_heads,
                num_kv_heads,
                cache_len,
            );
        }
    }
}

// --- 6 required configurations ---

#[test]
fn test_decode_attention_parity_8q2kv_512() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let Some((pr, pf, pp, prr)) = build_parity_pipelines(&device) else {
        return;
    };
    let (max_d, _mean_d, nans) = parity_check(&device, &queue, &pr, &pf, &pp, &prr, 8, 2, 512);
    assert_eq!(nans, 0, "8Q/2KV cache=512: NaN in flash output");
    assert!(
        max_d < STRICT_MAX_ABS_TOL,
        "8Q/2KV cache=512: max_abs_diff={max_d:.3e} > {STRICT_MAX_ABS_TOL:.3e}"
    );
}

#[test]
fn test_decode_attention_parity_8q2kv_4096() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let Some((pr, pf, pp, prr)) = build_parity_pipelines(&device) else {
        return;
    };
    let (max_d, _mean_d, nans) = parity_check(&device, &queue, &pr, &pf, &pp, &prr, 8, 2, 4096);
    assert_eq!(nans, 0, "8Q/2KV cache=4096: NaN in flash output");
    assert!(
        max_d < STRICT_MAX_ABS_TOL,
        "8Q/2KV cache=4096: max_abs_diff={max_d:.3e} > {STRICT_MAX_ABS_TOL:.3e}"
    );
}

#[test]
#[ignore = "slow: reference kernel ~721ms at cache_len=32768; run with --include-ignored"]
fn test_decode_attention_parity_8q2kv_32768() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let Some((pr, pf, pp, prr)) = build_parity_pipelines(&device) else {
        return;
    };
    let (max_d, _mean_d, nans) = parity_check(&device, &queue, &pr, &pf, &pp, &prr, 8, 2, 32768);
    assert_eq!(nans, 0, "8Q/2KV cache=32768: NaN in flash output");
    assert!(
        max_d < STRICT_MAX_ABS_TOL,
        "8Q/2KV cache=32768: max_abs_diff={max_d:.3e} > {STRICT_MAX_ABS_TOL:.3e}"
    );
}

#[test]
fn test_decode_attention_parity_16q2kv_512() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let Some((pr, pf, pp, prr)) = build_parity_pipelines(&device) else {
        return;
    };
    let (max_d, _mean_d, nans) = parity_check(&device, &queue, &pr, &pf, &pp, &prr, 16, 2, 512);
    assert_eq!(nans, 0, "16Q/2KV cache=512: NaN in flash output");
    assert!(
        max_d < STRICT_MAX_ABS_TOL,
        "16Q/2KV cache=512: max_abs_diff={max_d:.3e} > {STRICT_MAX_ABS_TOL:.3e}"
    );
}

#[test]
fn test_decode_attention_parity_16q2kv_4096() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let Some((pr, pf, pp, prr)) = build_parity_pipelines(&device) else {
        return;
    };
    let (max_d, _mean_d, nans) = parity_check(&device, &queue, &pr, &pf, &pp, &prr, 16, 2, 4096);
    assert_eq!(nans, 0, "16Q/2KV cache=4096: NaN in flash output");
    assert!(
        max_d < STRICT_MAX_ABS_TOL,
        "16Q/2KV cache=4096: max_abs_diff={max_d:.3e} > {STRICT_MAX_ABS_TOL:.3e}"
    );
}

#[test]
#[ignore = "slow: reference kernel ~723ms at cache_len=32768; run with --include-ignored"]
fn test_decode_attention_parity_16q2kv_32768() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let Some((pr, pf, pp, prr)) = build_parity_pipelines(&device) else {
        return;
    };
    let (max_d, _mean_d, nans) = parity_check(&device, &queue, &pr, &pf, &pp, &prr, 16, 2, 32768);
    assert_eq!(nans, 0, "16Q/2KV cache=32768: NaN in flash output");
    assert!(
        max_d < STRICT_MAX_ABS_TOL,
        "16Q/2KV cache=32768: max_abs_diff={max_d:.3e} > {STRICT_MAX_ABS_TOL:.3e}"
    );
}

// --- Edge cases ---

/// cache_len=1: first-token decode. The only cached token gets weight 1.0,
/// so flash output must equal the old reference exactly (same f32 arithmetic).
#[test]
fn test_decode_attention_edge_cache_len_1() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let Some((pr, pf, pp, prr)) = build_parity_pipelines(&device) else {
        return;
    };
    // Use 8Q/2KV; first token is on the direct path.
    let (max_d, mean_d, nans) = parity_check(&device, &queue, &pr, &pf, &pp, &prr, 8, 2, 1);
    assert_eq!(nans, 0, "cache_len=1: NaN in output");
    // Tighter tolerance: single-token softmax = 1.0 exactly, output = V[0]
    assert!(
        max_d <= 1e-5,
        "cache_len=1: max_abs_diff={max_d:.3e} (expected near 0)"
    );
    assert!(
        mean_d <= 1e-6,
        "cache_len=1: mean_abs_diff={mean_d:.3e} (expected near 0)"
    );
}

/// cache_len=257: crosses the 256-token TILE_TOKENS boundary.
#[test]
fn test_decode_attention_edge_cache_len_257() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let Some((pr, pf, pp, prr)) = build_parity_pipelines(&device) else {
        return;
    };
    let (max_d, _mean_d, nans) = parity_check(&device, &queue, &pr, &pf, &pp, &prr, 8, 2, 257);
    assert_eq!(nans, 0, "cache_len=257: NaN in output");
    assert!(
        max_d < STRICT_MAX_ABS_TOL,
        "cache_len=257: max_abs_diff={max_d:.3e} > {STRICT_MAX_ABS_TOL:.3e}"
    );
}

/// cache_len=513: partitioned, with a one-token last partition.
#[test]
fn test_decode_attention_edge_cache_len_513() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let Some((pr, pf, pp, prr)) = build_parity_pipelines(&device) else {
        return;
    };
    let (max_d, _mean_d, nans) = parity_check(&device, &queue, &pr, &pf, &pp, &prr, 8, 2, 513);
    assert_eq!(nans, 0, "cache_len=513: NaN in output");
    assert!(
        max_d < STRICT_MAX_ABS_TOL,
        "cache_len=513: max_abs_diff={max_d:.3e} > {STRICT_MAX_ABS_TOL:.3e}"
    );
}

/// cache_len=1025: partitioned, with a one-token last partition.
#[test]
fn test_decode_attention_edge_cache_len_1025() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let Some((pr, pf, pp, prr)) = build_parity_pipelines(&device) else {
        return;
    };
    let (max_d, _mean_d, nans) = parity_check(&device, &queue, &pr, &pf, &pp, &prr, 8, 2, 1025);
    assert_eq!(nans, 0, "cache_len=1025: NaN in output");
    assert!(
        max_d < STRICT_MAX_ABS_TOL,
        "cache_len=1025: max_abs_diff={max_d:.3e} > {STRICT_MAX_ABS_TOL:.3e}"
    );
}

/// Cache lengths on both sides of the direct/partitioned switch, of each
/// partition edge and of the kernels' 256-token tile, for both GQA shapes.
/// The partitioned kernel clamps each tile to its partition's end, so with
/// partitions shorter than a tile every partition reads one partial tile.
/// The switch and partition lengths derive from the production constants;
/// the tile edges and the long lengths are fixed.
#[test]
fn test_decode_attention_parity_partition_boundaries() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let Some(pipes) = build_parity_pipelines(&device) else {
        return;
    };

    let direct = METAL_FLASH_DIRECT_MAX_TOKENS as u32;
    let part = METAL_FLASH_PARTITION_TOKENS as u32;
    let mut lens = vec![
        1,
        direct - 1,
        direct,
        direct + 1,
        part - 1,
        part,
        part + 1,
        2 * part - 1,
        2 * part,
        2 * part + 1,
        255,
        256,
        257,
        2048,
        4096,
    ];
    lens.sort_unstable();
    lens.dedup();
    for &(num_q_heads, num_kv_heads) in &[(8u32, 2u32), (16u32, 2u32)] {
        for &cache_len in &lens {
            assert_decode_attention_parity_case(
                &device,
                &queue,
                &pipes,
                num_q_heads,
                num_kv_heads,
                cache_len,
            );
        }
    }
}

// ── Route-logic unit tests (pure Rust, no Metal device needed) ────────

#[test]
fn sampling_route_legacy_helper_all_cases() {
    // k=0 → always CPU
    assert_eq!(
        choose_gpu_topk_route(0, true, true),
        GpuTopkRoute::CpuFallback,
        "k=0"
    );
    // compact_env=false → always CPU
    assert_eq!(
        choose_gpu_topk_route(1, false, false),
        GpuTopkRoute::CpuFallback,
        "k=1, compact_env=false"
    );
    assert_eq!(
        choose_gpu_topk_route(50, false, true),
        GpuTopkRoute::CpuFallback,
        "k=50, compact_env=false"
    );
    // k=1, compact_env=true → CpuFallback (GPU 2.70× slower than CPU NEON after R1)
    assert_eq!(
        choose_gpu_topk_route(1, true, false),
        GpuTopkRoute::CpuFallback,
        "k=1, compact_env=true, no select"
    );
    assert_eq!(
        choose_gpu_topk_route(1, true, true),
        GpuTopkRoute::CpuFallback,
        "k=1, compact_env=true, select"
    );
    // k=2..=64, compact_env=true, no selection_env → CpuFallback
    for k in [2usize, 10, 50, 64] {
        assert_eq!(
            choose_gpu_topk_route(k, true, false),
            GpuTopkRoute::CpuFallback,
            "k={k}, no LATTICE_COMPACT_TOPK_SELECT"
        );
    }
    // k=50 with both env flags → HierarchicalK50 (R2 experimental).
    assert_eq!(
        choose_gpu_topk_route(50, true, true),
        GpuTopkRoute::HierarchicalK50,
        "k=50 with both env flags must use HierarchicalK50"
    );
    // Other k>1 values must not enter any GPU route.
    for k in [2usize, 10, 49, 51, 64, 65, 128, 256] {
        assert_eq!(
            choose_gpu_topk_route(k, true, true),
            GpuTopkRoute::CpuFallback,
            "k={k} must not enter any GPU top-k route"
        );
    }
    // k>256 → always CpuFallback
    assert_eq!(
        choose_gpu_topk_route(257, true, true),
        GpuTopkRoute::CpuFallback,
        "k=257"
    );
    assert_eq!(
        choose_gpu_topk_route(1000, true, true),
        GpuTopkRoute::CpuFallback,
        "k=1000"
    );
}

#[test]
fn sampling_route_block_helper_gate() {
    assert_eq!(
        choose_gpu_block_topk_route(8, 0.9, true, false),
        GpuTopkRoute::CpuFallback,
        "top_p<1.0 without the approx gate must stay exact"
    );
    assert_eq!(
        choose_gpu_block_topk_route(8, 0.9, true, true),
        GpuTopkRoute::BlockTopK { local_k: 8 },
        "top_p<1.0 WITH the explicit approx gate may take the block route"
    );
    assert_eq!(
        choose_gpu_block_topk_route(0, 1.0, true, false),
        GpuTopkRoute::CpuFallback,
        "top_k=0 means top-k DISABLED (full-distribution sampling), \
                 not greedy; BlockArgmax here would collapse sampling to top-1"
    );
    assert_eq!(
        choose_gpu_block_topk_route(1, 1.0, true, false),
        GpuTopkRoute::BlockArgmax
    );
    for &k in &[8u32, 16, 40, 64] {
        assert_eq!(
            choose_gpu_block_topk_route(k as usize, 1.0, true, false),
            GpuTopkRoute::BlockTopK { local_k: k },
            "k={k} must map to BlockTopK"
        );
    }
    assert_eq!(
        choose_gpu_block_topk_route(50, 1.0, true, false),
        GpuTopkRoute::CpuFallback,
        "k=50 has no precompiled Stage-1 variant; must fall back exact"
    );
    assert_eq!(
        choose_gpu_block_topk_route(8, 1.0, false, false),
        GpuTopkRoute::CpuFallback,
        "LATTICE_COMPACT_TOPK unset must stay exact regardless of k"
    );
}

fn compact_sampling_config(top_k: usize) -> GenerateConfig {
    let mut config = GenerateConfig::default();
    config.top_k = top_k;
    config.top_p = 1.0;
    config.repetition_penalty = 1.0;
    config
}

fn compact_sampling_environment() -> SamplingRouteEnvironment {
    SamplingRouteEnvironment {
        compact: true,
        selection: true,
        approximate_top_p: false,
    }
}

/// `SamplingRouteEnvironment::current()` reads `LATTICE_COMPACT_TOPK` through
/// `env_switch_enabled`, by value, not presence (#1614): `=0` must disable
/// compact routing rather than enable it by merely being present.
#[test]
fn sampling_route_environment_reads_compact_topk_by_value_not_presence() {
    let disabled = with_compact_topk_env("0", SamplingRouteEnvironment::current);
    assert!(
        !disabled.compact,
        "LATTICE_COMPACT_TOPK=0 must not enable compact routing by presence"
    );

    let enabled = with_compact_topk_env("1", SamplingRouteEnvironment::current);
    assert!(
        enabled.compact,
        "LATTICE_COMPACT_TOPK=1 must still enable compact routing"
    );
}

#[test]
fn sampling_route_plan_composes_block_first_then_legacy_fallback() {
    for (top_k, expected_route, expected_topk) in [
        (1, GpuTopkRoute::BlockArgmax, 1),
        (8, GpuTopkRoute::BlockTopK { local_k: 8 }, 8),
        (16, GpuTopkRoute::BlockTopK { local_k: 16 }, 16),
        (40, GpuTopkRoute::BlockTopK { local_k: 40 }, 40),
        (64, GpuTopkRoute::BlockTopK { local_k: 64 }, 64),
    ] {
        let plan = plan_sampling_route(
            &compact_sampling_config(top_k),
            false,
            compact_sampling_environment(),
        );
        assert_eq!(
            plan,
            SamplingRoutePlan {
                use_compact: true,
                compact_route: expected_route,
                compact_topk: expected_topk,
            },
            "top_k={top_k}"
        );
    }

    let legacy_plan = plan_sampling_route(
        &compact_sampling_config(50),
        false,
        compact_sampling_environment(),
    );
    assert_eq!(
        legacy_plan,
        SamplingRoutePlan {
            use_compact: true,
            compact_route: GpuTopkRoute::HierarchicalK50,
            compact_topk: 50,
        }
    );
}

/// `plan_sampling_route` no longer takes a caller-distinguishing logprobs
/// policy: every caller (direct, streaming, prefix-cache generation)
/// reaches this function only once its own `check_logprobs_not_set`
/// preflight has already rejected `logprobs: Some(_)` for paths that
/// don't support it, or (streaming) captures logprobs itself and must
/// keep full logits. Both configurations below are reachable states a
/// real caller can pass in: `logprobs: None` (every caller, after its
/// own preflight) and `logprobs: Some(_)` (the streaming caller, which
/// has no such preflight and captures logprobs directly).
#[test]
fn sampling_route_plan_requires_full_logits_when_logprobs_requested() {
    let no_logprobs = compact_sampling_config(1);
    assert!(
        plan_sampling_route(&no_logprobs, false, compact_sampling_environment()).use_compact,
        "no logprobs requested must stay eligible for compact sampling"
    );

    let with_logprobs = {
        let mut config = compact_sampling_config(1);
        config.min_p = 0.0;
        config.logprobs = Some(5);
        config
    };
    assert_eq!(
        plan_sampling_route(&with_logprobs, false, compact_sampling_environment()),
        SamplingRoutePlan {
            use_compact: false,
            compact_route: GpuTopkRoute::CpuFallback,
            compact_topk: 0,
        },
        "a requested logprobs capture requires full logits"
    );
}

#[test]
fn sampling_route_plan_preserves_grammar_and_repetition_gates() {
    let penalized = {
        let mut config = compact_sampling_config(8);
        config.min_p = 0.0;
        config.repetition_penalty = 1.1;
        config
    };
    assert!(
        !plan_sampling_route(&penalized, false, compact_sampling_environment(),).use_compact,
        "non-empty history with a repetition penalty requires full logits"
    );
    assert!(
        plan_sampling_route(&penalized, true, compact_sampling_environment(),).use_compact,
        "an empty history preserves the existing repetition-penalty exception"
    );

    use lattice_grammar::{GrammarEngine, GrammarSpec};
    let grammar = GrammarEngine::new(
        &GrammarSpec::Gbnf("root ::= \"a\"\n".to_string()),
        vec![b"a".to_vec()],
    )
    .expect("trivial grammar must compile");
    let constrained = {
        let mut config = compact_sampling_config(8);
        config.min_p = 0.0;
        config.grammar = Some(std::sync::Arc::new(grammar));
        config
    };
    assert!(
        !plan_sampling_route(&constrained, false, compact_sampling_environment(),).use_compact,
        "grammar-constrained decoding requires full logits"
    );
}

#[test]
fn sampling_route_state_transition_preserves_enabled_result_and_clears_fallback() {
    let sentinel = crate::sampling::Candidate {
        token_id: 17,
        logit: 3.5,
    };
    let mut compact_route = GpuTopkRoute::CpuFallback;
    let mut compact_topk = 0;
    let mut compact_result = vec![sentinel];

    let enabled = plan_sampling_route(
        &compact_sampling_config(8),
        false,
        compact_sampling_environment(),
    );
    assert!(apply_sampling_route_plan(
        enabled,
        &mut compact_route,
        &mut compact_topk,
        &mut compact_result,
    ));
    assert_eq!(compact_route, GpuTopkRoute::BlockTopK { local_k: 8 });
    assert_eq!(compact_topk, 8);
    assert_eq!(
        compact_result,
        vec![sentinel],
        "eligible routing preserves the existing compact_result until prefill replaces it"
    );

    let disabled = plan_sampling_route(
        &compact_sampling_config(8),
        false,
        SamplingRouteEnvironment {
            compact: false,
            selection: true,
            approximate_top_p: true,
        },
    );
    assert!(!apply_sampling_route_plan(
        disabled,
        &mut compact_route,
        &mut compact_topk,
        &mut compact_result,
    ));
    assert_eq!(compact_route, GpuTopkRoute::CpuFallback);
    assert_eq!(compact_topk, 0);
    assert!(
        compact_result.is_empty(),
        "fallback routing must clear stale compact candidates"
    );
}

/// Direct generation's `logprobs: Some(_)` admission is rejected by
/// `prepare_direct_generation`'s shared `GenerationEntryContract::MetalDirect`
/// capability check, strictly before either of the two paths that mutate
/// `InferenceSession::compact_route` / `compact_topk` /
/// `compact_result` can run: `reset_state()` and route planning
/// (`plan_sampling_route`). `generate()` propagates that `Err` via
/// `?` immediately after the `prepare_direct_generation` call, so a rejected
/// request must leave route state untouched.
///
/// This replaces a prior test that only proved the ordering held in
/// the *source text* (`prepare_direct_generation` found lexically before
/// `configure_sampling_route`, with an unbounded "rest of the file"
/// slice as the search space). A source-text match cannot tell
/// whether the matched `configure_sampling_route` call even belongs
/// to `generate()`, and it cannot catch a caller that stores
/// `prepare_direct_generation`'s `Result` in a local, calls
/// `configure_sampling_route` unconditionally, and only applies `?`
/// afterward: textual order is preserved, the guard's `Err` is still
/// returned, yet route state has already been mutated. This test
/// proves the real invariant behaviourally instead: seed route state
/// to values `plan_sampling_route` would never leave in place for a
/// rejected request, run the real `generate()`, and assert the
/// seeded state survives untouched.
///
/// Note the boundary this test does *not* cover: a `max_new_tokens:
/// 0` request short-circuits to `GenerationPreparation::Complete` inside
/// `prepare_direct_generation` *before* the logprobs capability check ever
/// runs, so a zero-budget request with `logprobs: Some(_)` is never
/// rejected at all -- it returns `Ok` and never touches sampling
/// routing either way. That path is untested here and must not be
/// read as if this test covered it.
///
/// Mutation sensitivity: reordering `generate()` to call
/// `plan_sampling_route` before applying `prepare_direct_generation`'s
/// `?` -- even while keeping the *textual* prepare-before-configure
/// ordering -- lets this rejected request mutate `compact_route` /
/// `compact_topk` / `compact_result` before the error is returned, so
/// the "state unchanged" assertions below fail.
#[test]
fn direct_generate_rejects_logprobs_before_configuring_sampling_route() {
    let Some(_) = metal::Device::system_default() else {
        panic!(
            "this behavioural admission-order proof requires a real \
                     Metal device and must fail closed rather than silently \
                     skip -- a skipped run would report a pass over \
                     assertions that never executed"
        );
    };
    let _gpu_guard = gpu_test_lock();
    use crate::generation::GenerateConfig;

    let tokenizer = single_char_vocab_tokenizer();
    let (cfg, weights) = tiny_hybrid_fixture();
    let mut state = MetalQwen35State::new(&weights, &cfg, 32).expect("tiny hybrid fixture");

    // Sentinel values `plan_sampling_route` would never produce for
    // this (rejected) request: a real route/topk pair, and a
    // non-empty result buffer. If route planning runs at
    // all, `apply_sampling_route_plan` unconditionally overwrites
    // `compact_route`/`compact_topk` from its plan and clears
    // `compact_result` whenever `use_compact` is false -- which it
    // always is here, since `logprobs: Some(_)` forces
    // `logprobs_eligible = false`.
    let sentinel_route = GpuTopkRoute::BlockArgmax;
    let sentinel_topk = 7usize;
    let sentinel_result = vec![crate::sampling::Candidate {
        token_id: 99,
        logit: 1.23,
    }];
    state.session.compact_route = sentinel_route;
    state.session.compact_topk = sentinel_topk;
    state.session.compact_result = sentinel_result.clone();

    let gen_cfg = {
        let mut config = GenerateConfig::default();
        config.min_p = 0.0;
        config.max_new_tokens = 4;
        config.temperature = 0.0;
        config.top_k = 1;
        config.top_p = 1.0;
        config.repetition_penalty = 1.0;
        config.seed = Some(42);
        config.stop_token_ids = vec![];
        config.enable_thinking = true;
        config.enable_mtp = Some(false);
        config.grammar = None;
        config.stop_strings = vec![];
        config.reasoning_budget = None;
        config.logprobs = Some(0);
        config
    };

    let result = state.generate("a", &tokenizer, &gen_cfg);
    assert!(
        matches!(
            result,
            Err(lattice_inference_core::InferenceError::InvalidInput(_))
        ),
        "logprobs: Some(_) with a nonzero budget must be rejected with \
                 InvalidInput; got {result:?}"
    );

    assert_eq!(
        state.session.compact_route, sentinel_route,
        "a rejected logprobs request must not mutate compact_route -- \
                 route planning must be unreachable once the \
                 preflight guard errors"
    );
    assert_eq!(
        state.session.compact_topk, sentinel_topk,
        "a rejected logprobs request must not mutate compact_topk"
    );
    assert_eq!(
        state.session.compact_result, sentinel_result,
        "a rejected logprobs request must not mutate compact_result"
    );
}

// ── GPU-CPU argmax parity tests (requires Metal device) ──────────────

#[test]
fn test_gpu_argmax_parity_k1() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = lattice_metal_runtime::command_queue(&device).unwrap();
    let opts = CompileOptions::new();
    let library = device
        .new_library_with_source(MSL_SOURCE, &opts)
        .expect("MSL compile");
    let first_fn = library
        .get_function("logits_argmax_first", None)
        .expect("logits_argmax_first");
    let merge_fn = library
        .get_function("logits_argmax_merge", None)
        .expect("logits_argmax_merge");
    let first_pipe = device
        .new_compute_pipeline_state_with_function(&first_fn)
        .expect("argmax_first pipeline");
    let merge_pipe = device
        .new_compute_pipeline_state_with_function(&merge_fn)
        .expect("argmax_merge pipeline");

    // Dispatch GPU argmax and return the winning token_id.
    let gpu_argmax = |logits: &[f32]| -> u32 {
        let vocab_size = logits.len() as u32;
        let groups = vocab_size.div_ceil(1024);
        let in_buf = make_buffer(&device, logits, "logits");
        // scratch_a: groups × TopKCandidate (8 bytes = float logit + uint token_id)
        let scratch_a_zeros: Vec<f32> = vec![0.0; (groups as usize) * 2];
        let scratch_a = make_buffer(&device, &scratch_a_zeros, "scratch_a");
        // scratch_b: 1 TopKCandidate
        let scratch_b = make_buffer(&device, &[0.0f32; 2], "scratch_b");

        let cmd = queue.new_command_buffer();
        {
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&first_pipe);
            enc.set_buffer(0, Some(&in_buf), 0);
            enc.set_buffer(1, Some(&scratch_a), 0);
            enc.set_bytes(2, 4, &vocab_size as *const u32 as *const _);
            enc.dispatch_thread_groups(MTLSize::new(groups as u64, 1, 1), MTLSize::new(1024, 1, 1));
            enc.set_compute_pipeline_state(&merge_pipe);
            enc.set_buffer(0, Some(&scratch_a), 0);
            enc.set_buffer(1, Some(&scratch_b), 0);
            enc.set_bytes(2, 4, &groups as *const u32 as *const _);
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1024, 1, 1));
            enc.end_encoding();
        }
        cmd.commit();
        cmd.wait_until_completed();

        // SAFETY: command buffer completed; scratch_b layout is
        // TopKCandidate { float logit; uint token_id; } — token_id at bytes [4..8].
        unsafe {
            let ptr = scratch_b.contents() as *const u8;
            let token_id_bytes = std::slice::from_raw_parts(ptr.add(4), 4);
            u32::from_le_bytes([
                token_id_bytes[0],
                token_id_bytes[1],
                token_id_bytes[2],
                token_id_bytes[3],
            ])
        }
    };

    // Mirror of sampling.rs:argmax_f32 — NaN never beats a real value.
    let cpu_argmax = |logits: &[f32]| -> u32 {
        let mut best_idx = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i as u32;
            }
        }
        best_idx
    };

    struct Case {
        name: &'static str,
        logits: Vec<f32>,
        expect_gpu_eq_cpu: bool,
    }

    // When all values are NaN the CPU returns 0 (initial best_idx) but the
    // GPU returns UINT_MAX (sentinel token_id).  This is a documented
    // divergence; in practice logits never contain only NaN at inference time.
    let cases: Vec<Case> = vec![
        Case {
            name: "single element",
            logits: vec![1.0f32],
            expect_gpu_eq_cpu: true,
        },
        Case {
            name: "small random (5 elem)",
            logits: vec![0.1f32, 0.9, 0.3, 0.7, 0.5],
            expect_gpu_eq_cpu: true,
        },
        Case {
            name: "sorted descending (max first)",
            logits: (0u32..256).rev().map(|i| i as f32).collect(),
            expect_gpu_eq_cpu: true,
        },
        Case {
            name: "reverse sorted (max last)",
            logits: (0u32..256).map(|i| i as f32).collect(),
            expect_gpu_eq_cpu: true,
        },
        Case {
            name: "all same values (tie → lowest id = 0)",
            logits: vec![1.5f32; 4096],
            expect_gpu_eq_cpu: true,
        },
        Case {
            name: "full vocab 248320 random",
            logits: {
                let mut rng = 42u64;
                (0..248_320)
                    .map(|_| {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        ((rng as f64) / (u64::MAX as f64) * 2.0 - 1.0) as f32
                    })
                    .collect()
            },
            expect_gpu_eq_cpu: true,
        },
        Case {
            name: "partial NaN (non-NaN max wins)",
            logits: vec![1.0f32, f32::NAN, 5.0, f32::NAN, 3.0],
            expect_gpu_eq_cpu: true,
        },
        Case {
            name: "-Inf values (finite max wins)",
            logits: vec![f32::NEG_INFINITY, 2.0f32, f32::NEG_INFINITY, 1.0],
            expect_gpu_eq_cpu: true,
        },
    ];

    let mut failures = Vec::new();
    for case in &cases {
        let cpu = cpu_argmax(&case.logits);
        let gpu = gpu_argmax(&case.logits);
        let matches = gpu == cpu;
        if case.expect_gpu_eq_cpu && !matches {
            failures.push(format!("MISMATCH {}: cpu={cpu} gpu={gpu}", case.name));
        }
    }

    assert!(
        failures.is_empty(),
        "GPU-CPU argmax parity failures:\n{}",
        failures.join("\n")
    );
}

fn assert_text_chat_image_rejected<T>(result: Result<T, lattice_inference_core::InferenceError>) {
    match result {
        Err(lattice_inference_core::InferenceError::InvalidInput(message)) => {
            assert_eq!(message, TEXT_CHAT_IMAGE_ERROR);
        }
        Err(error) => panic!("inline image returned the wrong error: {error}"),
        Ok(_) => panic!("text-only chat entry point silently accepted an inline image"),
    }
}

#[test]
fn text_chat_image_guard_rejects_without_a_metal_device() {
    assert_text_chat_image_rejected(reject_inline_images_for_text_chat(&[
        ChatMessage::user_with_image("beforeafter", vec![1, 2, 3], "before".len()),
    ]));
}

#[test]
fn text_chat_entrypoints_reject_inline_images_before_generation() {
    let Some(_) = Device::system_default() else {
        return;
    };
    let _guard = gpu_test_lock();
    let (cfg, weights) = tiny_metal_qwen35_fixture();
    let mut state = MetalQwen35State::new(&weights, &cfg, 32).expect("tiny Metal chat state");
    let tokenizer = minimal_bpe_tokenizer();
    let gen_cfg = GenerateConfig::default();
    let messages = [ChatMessage::user_with_image(
        "beforeafter",
        vec![0x89, b'P', b'N', b'G'],
        "before".len(),
    )];

    assert_text_chat_image_rejected(state.chat_completion(&messages, &tokenizer, &gen_cfg));
    assert_text_chat_image_rejected(state.chat_completion_streaming(
        &messages,
        &tokenizer,
        &gen_cfg,
        |_, _| true,
    ));
    assert_text_chat_image_rejected(state.chat_completion_streaming_with_cancel(
        &messages,
        &tokenizer,
        &gen_cfg,
        |_, _| true,
        || false,
    ));
    assert_text_chat_image_rejected(state.chat_completion_streaming_with_prefix_cache(
        lattice_compute::kv_cache::CrossTurnSlotId::DEFAULT,
        &messages,
        &tokenizer,
        &gen_cfg,
        |_, _| true,
    ));
    assert_text_chat_image_rejected(
        state.chat_completion_streaming_with_prefix_cache_and_cancel(
            lattice_compute::kv_cache::CrossTurnSlotId::DEFAULT,
            &messages,
            &tokenizer,
            &gen_cfg,
            |_, _| true,
            || false,
        ),
    );
}

fn rotate_embedding_rows_for_test(
    weights: &mut ModelWeights,
    hidden: usize,
    rot: &lattice_quant::quarot::hadamard::RandomizedHadamard,
) {
    for row in weights
        .embed_tokens
        .as_f32_mut()
        .unwrap()
        .chunks_exact_mut(hidden)
    {
        rot.apply(row).unwrap();
    }
}

// ADR-051 §"Verification" line 213: MTP draft-logit equivalence test.
// Verifies that counter-rotating MTP inputs (apply_inverse) and re-rotating the
// MTP output (apply) before the shared lm_head produces logits identical to the
// unrotated reference path, within Metal f16/Q8 quantization tolerance.
#[test]
fn mtp_draft_logit_equivalence_with_quarot_counter_rotation() {
    let _gpu_guard = gpu_test_lock();
    let Some(_) = Device::system_default() else {
        return;
    };

    let (mut cfg, reference_weights) = tiny_metal_qwen35_fixture();
    cfg.mtp_num_hidden_layers = 1;

    let seed = 0x51_51_51_u64;
    let rotation =
        lattice_quant::quarot::hadamard::RandomizedHadamard::new(seed, cfg.hidden_size).unwrap();

    // Build rotated weights independently (ModelWeights has no Clone).
    let (_, mut rotated_weights) = tiny_metal_qwen35_fixture();
    rotate_embedding_rows_for_test(&mut rotated_weights, cfg.hidden_size, &rotation);

    let mut reference_state =
        metal_state_with_synthetic_mtp_for_test(&reference_weights, &cfg, None);
    let mut rotated_state =
        metal_state_with_synthetic_mtp_for_test(&rotated_weights, &cfg, Some(rotation.clone()));

    // Inject a realistic pre-final hidden state. Both paths get the same
    // mathematical vector; the rotated path gets R applied so that
    // apply_inverse inside mtp_forward_one recovers the original.
    let h_original: Vec<f32> = (0..cfg.hidden_size)
        .map(|i| ((i as f32) * 0.013).sin() * 0.25)
        .collect();
    let mut h_rotated = h_original.clone();
    rotation.apply(&mut h_rotated).unwrap();
    reference_state.session.last_pre_final_hidden = h_original;
    rotated_state.session.last_pre_final_hidden = h_rotated;

    let reference = reference_state.mtp_forward_one(42_u32, 0_usize).unwrap();
    let rotated = rotated_state.mtp_forward_one(42_u32, 0_usize).unwrap();

    assert_eq!(reference.logits.len(), cfg.vocab_size);
    assert_eq!(rotated.logits.len(), cfg.vocab_size);
    let max_abs_diff = max_abs_diff(&reference.logits, &rotated.logits);
    // Tolerance is wider than the non-rotated golden-logit tests (1e-4) because
    // the Hadamard rotation spreads each embedding row across all 512 dimensions,
    // and the subsequent f16 roundtrip in embed_tokens + RMSNorm amplification
    // (~sqrt(hidden)) introduces ~0.02 per-logit error on the rotated path.
    // A missing or wrong counter-rotation would produce O(10) error, so 0.05
    // is tight enough to catch implementation defects.
    assert!(
        max_abs_diff < 0.05,
        "MTP draft logits diverged after QuaRot counter-rotation: max_abs_diff={max_abs_diff}"
    );
}

/// `mtp_pre_fc_rmsnorm` must apply the shifted `(1.0 + gamma)` convention,
/// not plain `gamma`. Hand-computed: x=[2,2,2,2], gamma=[0.5,0.5,0.5,0.5],
/// eps=0 -> sum_sq=16, mean=4, inv_rms=0.5. Shifted: 2*0.5*(1+0.5)=1.5.
/// Plain gamma would give 2*0.5*0.5=0.5 -- a clean, non-degenerate
/// (non-zero, non-one) numeric difference, not a sign-only tolerance.
#[test]
fn mtp_pre_fc_rmsnorm_applies_shifted_convention() {
    let mut x = vec![2.0f32; 4];
    let gamma = vec![0.5f32; 4];
    MetalQwen35State::mtp_pre_fc_rmsnorm(&mut x, &gamma, 0.0);
    for &v in &x {
        assert!(
            (v - 1.5).abs() < 1e-6,
            "got {v}, expected 1.5 under the shifted (1.0 + gamma) convention \
                     (2 * inv_rms(0.5) * (1.0 + 0.5)); plain gamma would give 0.5"
        );
    }
}
