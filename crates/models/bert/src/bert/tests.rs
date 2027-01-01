use super::*;
use approx::assert_relative_eq;
use lattice_compute::forward::cpu::add_bias_gelu_erf;
use lattice_compute::pool::{cls_pool, l2_normalize, mean_pool};
use std::sync::Mutex;

#[path = "../../tests/support/bert_checkpoint.rs"]
mod checkpoint_support;
mod packed_scratch_dump;

fn gelu(x: &mut [f32]) {
    let dim = x.len();
    add_bias_gelu_erf(x, &vec![0.0; dim], dim);
}

#[test]
fn encode_working_set_guard_refuses_long_input_and_accepts_bge_presets() {
    let config = BertConfig::bge_small();
    let error = check_encode_working_set(32768, &config)
        .unwrap_err()
        .to_string();
    for expected in [
        "seq_len=32768",
        "hidden_size=384",
        "num_attention_heads=12",
        "intermediate_size=1536",
        "computed_bytes=5062524928",
        "cap_bytes=4294967296",
    ] {
        assert!(error.contains(expected), "{error}");
    }

    // Only one head's seq_len x seq_len score plane is live at a time.
    let mut many_heads = BertConfig::bge_small();
    many_heads.hidden_size = 8192;
    many_heads.num_attention_heads = 8192;
    check_encode_working_set(2048, &many_heads).unwrap();

    for preset in [
        BertConfig::bge_small(),
        BertConfig::bge_base(),
        BertConfig::bge_large(),
    ] {
        check_encode_working_set(512, &preset).unwrap();
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn encode_working_set_guard_accepts_cap_and_rejects_one_element_more() {
    // Arithmetic-only geometry: one extra intermediate element changes the total by 4 bytes.
    let mut config = BertConfig::bge_small();
    config.hidden_size = 1;
    config.num_attention_heads = 1;
    config.intermediate_size = 1_073_741_809;
    check_encode_working_set(1, &config).unwrap();
    config.intermediate_size += 1;
    let error = check_encode_working_set(1, &config)
        .unwrap_err()
        .to_string();
    assert!(error.contains("computed_bytes=4294967300"), "{error}");
    assert!(error.contains("cap_bytes=4294967296"), "{error}");
}

#[test]
fn encode_working_set_guard_rejects_arithmetic_overflow() {
    let config = BertConfig::bge_small();
    let error = check_encode_working_set(usize::MAX, &config)
        .unwrap_err()
        .to_string();
    assert!(error.contains("computed_bytes=overflow"), "{error}");
    assert!(error.contains("cap_bytes=4294967296"), "{error}");
}

fn tiny_bert_checkpoint() -> tempfile::TempDir {
    checkpoint_support::tiny_bert_checkpoint(1, 1)
}

#[test]
fn encode_checks_working_set_before_allocating_attention_buffers() {
    let dir = tiny_bert_checkpoint();
    let mut model = BertModel::from_directory(dir.path()).unwrap();
    model.config.intermediate_size = usize::MAX;
    let error = model.encode("hello").unwrap_err().to_string();
    assert!(error.contains("intermediate_size="), "{error}");
    assert!(error.contains("cap_bytes=4294967296"), "{error}");
}

#[test]
fn encode_budget_rejects_one_byte_over_cap() {
    let config = BertConfig::bge_small();
    let error = enforce_encode_working_set(
        1,
        None,
        &config,
        Some(MAX_ENCODE_WORKING_SET_BYTES + 1),
        MAX_ENCODE_WORKING_SET_BYTES,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("computed_bytes=4294967297"), "{error}");
}

#[test]
fn packed_encode_checks_working_set_before_allocating_forward_buffers() {
    let dir = tiny_bert_checkpoint();
    let mut model = BertModel::from_directory(dir.path()).unwrap();
    model.config.intermediate_size = usize::MAX;
    let error = model
        .encode_batch(&["hello", "hello"])
        .unwrap_err()
        .to_string();
    assert!(error.contains("total_tokens="), "{error}");
    assert!(error.contains("cap_bytes=4294967296"), "{error}");
}

/// The CPU matmul paths pick their blocking from the row count, so a sub-batch and the
/// whole batch can round the same row differently in the last bit. Measured on x86_64
/// Linux over every text and element of this fixture: 1 ulp under `x86-gemm`, 0 with
/// default features. The bound is ten times that
/// observed maximum: 5 * f32::EPSILON relative, which is 5 ulp at 0.5 rising to 10 ulp
/// just below 1. A NaN or infinite mismatch counts as an unbounded excess.
const SPLIT_REL_TOLERANCE: f32 = 5.0 * f32::EPSILON;

fn assert_split_matches_unsplit(i: usize, split: &[f32], unsplit: &[f32]) {
    assert_eq!(split.len(), unsplit.len(), "text[{i}] embedding length");
    let mut worst: Option<(usize, f32, f32, f32)> = None;
    for (j, (&a, &b)) in split.iter().zip(unsplit).enumerate() {
        let excess = if a == b {
            0.0
        } else {
            (a - b).abs() / (SPLIT_REL_TOLERANCE * a.abs().max(b.abs()))
        };
        let excess = if excess.is_nan() {
            f32::INFINITY
        } else {
            excess
        };
        if worst.is_none_or(|(_, _, _, w)| excess > w) {
            worst = Some((j, a, b, excess));
        }
    }
    if let Some((j, a, b, excess)) = worst {
        assert!(
            excess <= 1.0,
            "text[{i}]: split and unsplit encodes differ beyond {SPLIT_REL_TOLERANCE:e} relative; \
             worst element {j}: {a} vs {b} ({excess:.2}x the bound)"
        );
    }
}

#[test]
fn split_tolerance_rejects_non_finite_mismatch_after_the_first_element() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let result = std::panic::catch_unwind(|| {
            assert_split_matches_unsplit(0, &[0.5, bad, 0.25], &[0.5, 0.75, 0.25]);
        });
        assert!(
            result.is_err(),
            "a {bad} mismatch at element 1 was accepted"
        );
    }
    let result = std::panic::catch_unwind(|| {
        assert_split_matches_unsplit(0, &[0.5, f32::NAN], &[0.5, f32::NAN]);
    });
    assert!(result.is_err(), "a NaN on both paths was accepted");
    assert_split_matches_unsplit(0, &[0.5, 0.75], &[0.5, 0.75 + f32::EPSILON / 2.0]);
}

#[test]
fn packed_batch_over_cap_is_split_and_matches_unsplit_output() {
    let dir = tiny_bert_checkpoint();
    let model = BertModel::from_directory(dir.path()).unwrap();
    let texts = [
        "hello world foo bar hello world",
        "foo",
        "bar hello",
        "world world foo",
        "hello",
        "bar foo bar foo bar",
    ];
    let lengths: Vec<usize> = model
        .tokenizer
        .tokenize_batch(&texts)
        .iter()
        .map(|input| input.real_length)
        .collect();
    let longest = lengths.iter().copied().max().unwrap();
    let total: usize = lengths.iter().sum();
    let cap = packed_encode_working_set_bytes(Some(longest * 2), longest, &model.config).unwrap();
    let whole = packed_encode_working_set_bytes(Some(total), longest, &model.config).unwrap();
    assert!(
        whole > cap,
        "fixture must exceed the cap as one batch: {whole} <= {cap}"
    );

    let split = model.encode_batch_packed_capped(&texts, cap).unwrap();
    let unsplit = model
        .encode_batch_packed_capped(&texts, MAX_ENCODE_WORKING_SET_BYTES)
        .unwrap();
    assert_eq!(split.len(), texts.len());
    for (i, (a, b)) in split.iter().zip(&unsplit).enumerate() {
        assert_split_matches_unsplit(i, a, b);
    }
    assert!(
        unsplit.windows(2).any(|pair| pair[0] != pair[1]),
        "fixture embeddings must differ across texts"
    );
}

#[test]
fn packed_batch_refuses_only_a_single_sequence_over_cap() {
    let dir = tiny_bert_checkpoint();
    let model = BertModel::from_directory(dir.path()).unwrap();
    let texts = ["hello world foo bar hello world", "foo"];
    let longest = model.tokenizer.tokenize_batch(&texts)[0].real_length;
    let cap = packed_encode_working_set_bytes(Some(longest), longest, &model.config).unwrap() - 1;
    let error = model
        .encode_batch_packed_capped(&texts, cap)
        .unwrap_err()
        .to_string();
    assert!(error.contains(&format!("cap_bytes={cap}")), "{error}");
    assert!(
        error.contains(&format!("total_tokens={longest}")),
        "{error}"
    );
}

#[test]
fn packed_guard_counts_one_head_score_scratch() {
    let mut config = BertConfig::bge_small();
    config.hidden_size = 8192;
    config.num_attention_heads = 8192;
    assert!(
        check_packed_encode_working_set(Some(1024), 512, &config, MAX_ENCODE_WORKING_SET_BYTES)
            .is_ok()
    );
    let error = check_packed_encode_working_set(None, 512, &config, MAX_ENCODE_WORKING_SET_BYTES)
        .unwrap_err()
        .to_string();
    assert!(error.contains("total_tokens=overflow"), "{error}");
    assert!(error.contains("computed_bytes=overflow"), "{error}");
}

#[test]
#[ignore = "requires LATTICE_INFERENCE_MODEL_DIR"]
fn test_encode_output_shape_and_l2_norm() {
    let model_dir =
        lattice_model_io::test_support::require_checkpoint_dir("LATTICE_INFERENCE_MODEL_DIR");

    let model = BertModel::from_directory(Path::new(&model_dir)).unwrap();
    let embedding = model.encode("hello world").unwrap();
    assert_eq!(embedding.len(), model.dimensions());
    let norm = (embedding.iter().map(|x| x * x).sum::<f32>()).sqrt();
    assert_relative_eq!(norm, 1.0, epsilon = 1e-4);
}

/// Guards `BertModel::from_bytes` against real model files: a directory
/// with `model.safetensors` + `config.json` + `tokenizer.json` (unlike
/// `LATTICE_INFERENCE_MODEL_DIR` above, `from_bytes` needs both JSON files
/// explicitly since it has no config-from-shape inference or vocab.txt
/// fallback). Asserts the from-bytes embedding matches `from_directory`'s
/// output for the same model bit-for-bit within float tolerance.
#[test]
#[ignore = "requires LATTICE_INFERENCE_BYTES_MODEL_DIR"]
fn test_from_bytes_matches_from_directory() {
    let model_dir =
        lattice_model_io::test_support::require_checkpoint_dir("LATTICE_INFERENCE_BYTES_MODEL_DIR");
    let dir = Path::new(&model_dir);

    let weights_bytes = fs::read(dir.join("model.safetensors")).unwrap();
    let config_json = fs::read_to_string(dir.join("config.json")).unwrap();
    let tokenizer_json = fs::read_to_string(dir.join("tokenizer.json")).unwrap();

    let mut model = BertModel::from_bytes(weights_bytes, &config_json, &tokenizer_json)
        .expect("from_bytes should load a real BGE-family model directory");
    // BGE v1.5 uses CLS pooling per its model card; from_bytes has no
    // per-model pooling table (that lives in lattice-embed's
    // `EmbeddingModel::bert_pooling`), so the test sets it explicitly.
    model.set_pooling(BertPooling::CLS);

    let embedding = model.encode("hello world").unwrap();
    assert_eq!(embedding.len(), model.dimensions());
    let norm = (embedding.iter().map(|x| x * x).sum::<f32>()).sqrt();
    assert_relative_eq!(norm, 1.0, epsilon = 1e-4);

    let mut reference = BertModel::from_directory(dir)
        .expect("from_directory should also load the same model directory");
    reference.set_pooling(BertPooling::CLS);
    let reference_embedding = reference.encode("hello world").unwrap();

    assert_eq!(embedding.len(), reference_embedding.len());
    for (a, b) in embedding.iter().zip(reference_embedding.iter()) {
        assert!(
            (a - b).abs() < 1e-4,
            "from_bytes and from_directory embeddings diverge: {a} vs {b}"
        );
    }
}

// -------------------------------------------------------------------------
// Batched forward parity
//
// Guards the `encode_batch` rewrite: the fused batched forward path
// (`forward_batch` + `multi_head_attention_batched`) must produce the same
// per-text embeddings as looping `encode()` one text at a time. This catches
// the two correctness traps a naive batch-flattening introduces: cross-sequence
// attention leakage through the padding mask, and position-id drift for any
// sequence after the first (see forward_batch's embedding-lookup comment).
//
// A loop of scalar encodes could also pass these numerical comparisons.
// -------------------------------------------------------------------------

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = (a.iter().map(|x| x * x).sum::<f32>()).sqrt();
    let nb = (b.iter().map(|x| x * x).sum::<f32>()).sqrt();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na * nb)
}

fn assert_batch_matches_solo(model: &BertModel, texts: &[&str], case: &str) {
    let pooling = model.pooling();
    let batched = model.encode_batch(texts).unwrap();
    assert_eq!(batched.len(), texts.len(), "{case} {pooling:?}");
    for (i, (row, text)) in batched.iter().zip(texts).enumerate() {
        let solo = model.encode(text).unwrap();
        assert_eq!(row.len(), model.dimensions(), "{case} {pooling:?} row {i}");
        assert_eq!(row.len(), solo.len(), "{case} {pooling:?} row {i}");
        let cos = cosine(row, &solo);
        let max_abs_diff = row
            .iter()
            .zip(&solo)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos >= 0.99999 && max_abs_diff <= 1e-4,
            "{case} {pooling:?} text[{i}] ({text:?}): batched vs solo cosine {cos} (min 0.99999), \
             max-abs-diff {max_abs_diff} (max 1e-4)"
        );
    }
}

#[test]
fn bert_encoder_reports_each_tokenized_row_once() {
    use crate::BertEncoder;
    use lattice_arch::encoder::Encoder;
    use std::sync::Arc;

    let dir = tiny_bert_checkpoint();
    let mut model = BertModel::from_directory(dir.path()).unwrap();
    model.limit_input_tokens(8).unwrap();
    model.config.max_position_embeddings = 6;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let model = Arc::new(model.with_tokenization_trace(Arc::clone(&calls)));
    let encoder = BertEncoder::new(Arc::clone(&model)).unwrap();
    let texts = [
        "hello world foo bar hello world foo",
        "foo",
        "hello world",
        "foo",
    ];
    for n in [0, 1, texts.len()] {
        let batch = &texts[..n];
        let counts: Vec<_> = batch
            .iter()
            .map(|s| model.embedding_token_counts(s))
            .collect();
        let expected = model.encode_batch(batch).unwrap();
        let previous = std::mem::take(&mut *calls.lock().unwrap());
        assert_eq!(previous.iter().sum::<usize>(), 2 * n);

        let rows = encoder.encode_texts(batch).unwrap();
        let passes = std::mem::take(&mut *calls.lock().unwrap());
        assert_eq!(passes, if n == 0 { vec![] } else { vec![n] });
        assert_eq!(rows.len(), n);
        for (i, row) in rows.iter().enumerate() {
            let usage = row.usage();
            let pair = (usage.before_truncation(), usage.embedded());
            assert_eq!(pair, [(9, 6), (3, 3), (4, 4), (3, 3)][i]);
            assert_eq!(pair, (counts[i].before_truncation, counts[i].embedded));
            assert!(
                row.vector()
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(expected[i].iter().map(|x| x.to_bits()))
            );
        }
    }
}

#[test]
fn ordered_l2_matches_the_unnormalized_bert_pool_in_single_and_packed_calls() {
    use lattice_arch::encoder::Encoder;
    use lattice_compute::pool::l2_normalize_ordered;
    let dir = tiny_bert_checkpoint();
    let mut model = BertModel::from_directory(dir.path()).unwrap();
    // Pin a one-ulp difference even when the forward backend changes.
    model.weights.layers[0].ffn_layer_norm_weight.data = &[0.0; 4];
    model.weights.layers[0].ffn_layer_norm_bias.data = &[1.0, 3.0, 0.0, 0.0];
    let (input, mut buffers) = tokenize_and_buffers(&model, "hello");
    let hidden = model.forward_tokenized(&input, &mut buffers);
    let len = model.usable_len(&input);
    let mut expected = mean_pool(
        &hidden,
        &input.attention_mask[..len],
        len,
        model.dimensions(),
    );
    assert_eq!(expected, [1.0, 3.0, 0.0, 0.0]);
    l2_normalize_ordered(&mut expected).unwrap();
    assert_eq!(expected[1].to_bits(), 0x3f72dce9);
    assert_eq!(model.encode("hello").unwrap()[1].to_bits(), 0x3f72dce8);
    let model = model.with_ordered_l2();
    assert_eq!(model.encode("hello").unwrap(), expected);
    let batch = model.encode_batch(&["hello", "foo bar"]).unwrap();
    assert_eq!(batch, [expected.clone(), expected]);
    let encoder = crate::BertEncoder::new(std::sync::Arc::new(model)).unwrap();
    assert_eq!(
        encoder.identity().normalization(),
        Normalization::L2OrderedF64V1
    );
}

#[test]
fn tiny_batch_matches_scalar_for_all_pooling_modes() {
    let dir = checkpoint_support::tiny_bert_checkpoint(1, 2);
    let full = "bar ".repeat(30);
    let texts = ["hello", "foo hello world", full.as_str(), "hello"];
    for pooling in BertPooling::ALL {
        let mut model = BertModel::from_directory(dir.path()).unwrap();
        model.set_pooling(pooling);
        for (text, len) in texts.into_iter().zip([3, 5, 32, 3]) {
            let counts = model.embedding_token_counts(text);
            assert_eq!((counts.before_truncation, counts.embedded), (len, len));
        }
        assert_batch_matches_solo(&model, &texts, "tiny");
    }
}

#[test]
#[ignore = "requires LATTICE_INFERENCE_MODEL_DIR"]
fn test_encode_batch_matches_per_item_encode_mixed_lengths() {
    let model_dir =
        lattice_model_io::test_support::require_checkpoint_dir("LATTICE_INFERENCE_MODEL_DIR");
    let model = BertModel::from_directory(Path::new(&model_dir)).unwrap();

    // Mixed lengths (short to long) force real padding across the batch.
    let short = "hi";
    let medium = "the quick brown fox jumps over the lazy dog";
    let long_text = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod \
            tempor incididunt ut labore et dolore magna aliqua ut enim ad minim veniam quis \
            nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat duis \
            aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat \
            nulla pariatur excepteur sint occaecat cupidatat non proident sunt in culpa qui \
            officia deserunt mollit anim id est laborum";
    let texts = [
        short,
        medium,
        long_text,
        "another sentence",
        short,
        medium,
        "one more",
        long_text,
    ];
    assert_batch_matches_solo(&model, &texts, "mixed");
}

#[test]
#[ignore = "requires LATTICE_INFERENCE_MODEL_DIR"]
fn test_encode_batch_boundary_max_and_min_length() {
    let model_dir =
        lattice_model_io::test_support::require_checkpoint_dir("LATTICE_INFERENCE_MODEL_DIR");
    let model = BertModel::from_directory(Path::new(&model_dir)).unwrap();

    // One sequence at exactly the model's max position length, one at length 1
    // (single real token beyond [CLS]/[SEP] framing) -- the widest padding gap
    // this path can produce.
    let max_len_text = "word ".repeat(model.config().max_position_embeddings);
    assert_batch_matches_solo(&model, &[&max_len_text, "a"], "boundary");
}

// -------------------------------------------------------------------------
// Packed vs padded batched-encode parity (#677, mutation-sensitive)
//
// Guards the packed/varlen batched-encode rewrite: `encode_batch_packed`'s
// packed `cu_seqlens`-indexed forward pass must match `encode_batch_padded_reference`'s
// independently computed pre-#677 padded forward pass (preserved verbatim as a
// `#[cfg(test)]`-only reference; see `forward_batch_padded_reference` and
// `crate::bert::padded_reference::multi_head_attention_batched_padded_reference`).
//
// Both sides call `encode_batch_packed`/`encode_batch_padded_reference`
// directly, bypassing the public `encode_batch`'s single-item shortcut
// (which calls `encode()` and never touches either batched kernel), so a
// batch of size 1 genuinely exercises the packed kernel's degenerate
// one-segment `cu_seqlens = [0, total]` case instead of trivially matching
// by construction.
//
// Parametrized over four shapes; the max-variance shape ([1, 2, 128]-ish
// real tokens) is the one most likely to expose an off-by-one in the
// per-sequence `cu_seqlens[b]`/`cu_seqlens[b + 1]` window that
// `multi_head_attention_batched` indexes with -- a wrong offset there
// shows up as a large divergence on the longest sequence, not a rounding
// difference, since it would pull in (or drop) real rows from a
// neighboring sequence's attention window.
//
// NOT literal bit-for-bit equality. Measured directly on this model: any
// sequence that is the batch's longest (so the padded reference never
// actually padded it) comes back exactly bit-identical (`max_abs_diff ==
// 0.0`), but a sequence that WAS padded in the reference lands within
// ~2e-7 absolute of the packed output, not `0`. Isolated with a standalone
// harness varying only attention's total row count (real rows identical,
// extra masked padding rows appended): `multi_head_attention`'s output for
// the same real rows shifts by 1 ULP once the masked-out row count
// changes, even though `exp(-inf) == 0` zeroes every padding contribution
// algebraically. Apple's Accelerate `cblas_sgemm` (the `matmul_bt`
// backend on this platform) and the SIMD softmax reduction are not
// proven shape-invariant at the bit level for a fixed set of real
// rows plus a varying number of masked rows; only the row COUNT changes,
// but that changes GEMM tiling/blocking and reduction order, which
// reassociates the sum. This is the same class of accepted f32
// reassociation already documented elsewhere in this crate (e.g. the
// LoRA adapter reorder in `forward_with_hook`), just measured here to a
// much tighter bound than that convention's cosine/max-abs-diff check
// because this parity claim is far stronger (identical kernel, only the
// row count and per-sequence real length differ). `TOLERANCE` below is
// ~45x the largest diff measured across all four shapes on this model,
// and still 10x tighter than the crate's existing batched-vs-solo parity
// tolerance (1e-4) -- a genuine `cu_seqlens` indexing bug pulls in a
// neighboring sequence's rows and blows through it by several orders of
// magnitude, not a rounding-scale amount; that class stays caught.
// -------------------------------------------------------------------------

#[test]
#[ignore = "requires LATTICE_INFERENCE_MODEL_DIR"]
fn encode_batch_packed_matches_padded() {
    let model_dir =
        lattice_model_io::test_support::require_checkpoint_dir("LATTICE_INFERENCE_MODEL_DIR");
    let model = BertModel::from_directory(Path::new(&model_dir)).unwrap();

    let short = "hi";
    let medium = "the quick brown fox jumps over the lazy dog";
    let long_text = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod \
            tempor incididunt ut labore et dolore magna aliqua ut enim ad minim veniam quis \
            nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat duis \
            aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat \
            nulla pariatur excepteur sint occaecat cupidatat non proident sunt in culpa qui \
            officia deserunt mollit anim id est laborum";
    let uniform_64 = "word ".repeat(64);
    let one_word = "a";
    let two_words = "hi there";
    let long_128 = "word ".repeat(128);

    let shapes: Vec<(&str, Vec<&str>)> = vec![
        ("single_row", vec![medium]),
        (
            "uniform_three_same_length",
            vec![
                uniform_64.as_str(),
                uniform_64.as_str(),
                uniform_64.as_str(),
            ],
        ),
        (
            "max_variance_1_2_128",
            vec![one_word, two_words, long_128.as_str()],
        ),
        ("mixed_5_30_100", vec![short, medium, long_text]),
    ];

    // ~45x the largest max-abs-diff measured across all four shapes on this
    // model (2.2e-7), and 10x tighter than the crate's existing batched-vs-solo
    // parity tolerance (1e-4, see `test_encode_batch_matches_per_item_encode_mixed_lengths`).
    const TOLERANCE: f32 = 1e-5;

    for (name, texts) in shapes {
        let packed = model.encode_batch_packed(&texts).unwrap();
        let padded = model.encode_batch_padded_reference(&texts);

        assert_eq!(packed.len(), padded.len(), "{name}: output count mismatch");
        for (i, (p, q)) in packed.iter().zip(padded.iter()).enumerate() {
            assert_eq!(
                p.len(),
                q.len(),
                "{name}: text[{i}] embedding length mismatch"
            );
            let max_abs_diff = p
                .iter()
                .zip(q.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs_diff <= TOLERANCE,
                "{name}: text[{i}] packed vs padded max_abs_diff {max_abs_diff} exceeds {TOLERANCE}"
            );
        }
    }
}

// -------------------------------------------------------------------------
// FFN-intermediate LoRA-adapter reorder correctness (#675, mutation-sensitive)
//
// `forward_with_hook` calls `apply_ffn_intermediate_lora_and_activation`,
// which runs `lora.apply("ffn_intermediate", ...)` before the fused
// `add_bias_gelu_erf` kernel, on the argument that the bias-add and the
// adapter delta are both additions into the same buffer ahead of a single
// GELU, so their relative order does not matter as long as both land
// before GELU (see that function's and `forward_with_hook`'s doc comments
// for the accepted-reassociation argument).
//
// Two tests cover this, both of which must fail if the ordering regresses
// to add_bias_gelu_erf-then-adapter (delta landing after GELU instead of
// before):
//   - `test_ffn_intermediate_stage_lora_delta_lands_before_gelu` runs by
//     default (no `#[ignore]`): it calls
//     `apply_ffn_intermediate_lora_and_activation` directly against small
//     synthetic buffers, so it needs no downloaded model and always runs
//     in CI.
//   - `test_ffn_intermediate_lora_delta_lands_before_gelu` is the
//     end-to-end version through a real `BertModel` and a real adapter
//     hook reachable the way `CrossEncoderModel::score_with_hook` reaches
//     it; it is `#[ignore]`d and gated on `LATTICE_INFERENCE_MODEL_DIR`
//     because building a real BERT-family model in-process needs a
//     downloaded checkpoint (safetensors weights, config, and tokenizer),
//     which this crate does not synthesize for tests.
// -------------------------------------------------------------------------

/// Default (non-`#[ignore]`) unit test: exercises
/// `apply_ffn_intermediate_lora_and_activation` directly against small,
/// fixed synthetic buffers, with no model required, so this runs in CI
/// by default.
#[test]
fn test_ffn_intermediate_stage_lora_delta_lands_before_gelu() {
    // Small, fixed sizes and values -- deterministic, no RNG dependency.
    let seq_len = 2;
    let hidden_size = 3;
    let intermediate_size = 4;
    let used_hidden = seq_len * hidden_size;
    let used_intermediate = seq_len * intermediate_size;

    let hidden: Vec<f32> = (0..used_hidden).map(|i| 0.1 * (i as f32 + 1.0)).collect();
    let weight: Vec<f32> = (0..intermediate_size * hidden_size)
        .map(|i| 0.05 * (i as f32 + 1.0))
        .collect();
    let bias: Vec<f32> = (0..intermediate_size)
        .map(|i| 0.01 * (i as f32 + 1.0))
        .collect();
    let delta = 0.05_f32;

    let mut raw = vec![0.0f32; used_intermediate];
    matmul_bt(
        &hidden,
        &weight,
        &mut raw,
        seq_len,
        hidden_size,
        intermediate_size,
    );

    // Production composition under test: the same function
    // `forward_with_hook` calls.
    let hook = CapturingDeltaHook {
        target_module: "ffn_intermediate",
        delta,
        captured_x: Mutex::new(Vec::new()),
    };
    let mut produced = raw.clone();
    apply_ffn_intermediate_lora_and_activation(
        &hook,
        0,
        &hidden,
        &mut produced,
        &bias,
        hidden_size,
        intermediate_size,
    );

    // (a) The adapter must actually reach the result.
    let mut without_delta = raw.clone();
    add_bias(&mut without_delta, &bias, intermediate_size);
    gelu(&mut without_delta);
    let max_abs_diff_vs_no_delta = produced
        .iter()
        .zip(without_delta.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs_diff_vs_no_delta > 1e-3,
        "an active ffn_intermediate adapter must move the output; \
             max-abs-diff vs no-delta was only {max_abs_diff_vs_no_delta}"
    );

    // (b) Independent reference that hardcodes "delta lands before gelu"
    // via separate, unfused matmul_bt/add_bias/gelu calls.
    let mut reference = raw;
    add_bias(&mut reference, &bias, intermediate_size);
    for v in reference.iter_mut() {
        *v += delta;
    }
    gelu(&mut reference); // separate, unfused gelu -- independent of the fused bias

    let max_abs_diff_vs_reference = produced
        .iter()
        .zip(reference.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs_diff_vs_reference < 1e-5,
        "apply_ffn_intermediate_lora_and_activation does not match the \
             delta-lands-before-gelu reference: max-abs-diff {max_abs_diff_vs_reference}"
    );
}

/// `LoraHook` that captures the FFN block's input activation (`x`) for one
/// target module and adds a constant delta to that projection's output.
///
/// Capturing `x` rather than `output` keeps the reference computation in
/// the test below independent of where the hook actually fires relative
/// to bias/GELU: `x` is produced before the FFN block starts, so its
/// value does not depend on the ordering under test.
struct CapturingDeltaHook {
    target_module: &'static str,
    delta: f32,
    captured_x: Mutex<Vec<f32>>,
}

impl LoraHook for CapturingDeltaHook {
    fn apply(&self, _layer_idx: usize, module: &str, x: &[f32], output: &mut [f32]) {
        if module != self.target_module {
            return;
        }
        self.captured_x.lock().unwrap().extend_from_slice(x);
        for o in output.iter_mut() {
            *o += self.delta;
        }
    }
}

/// Build a `TokenizedInput` + fresh `AttentionBuffers` for one text, the
/// same way `BertModel::encode` does internally.
fn tokenize_and_buffers(
    model: &BertModel,
    text: &str,
) -> (lattice_tokenizer::TokenizedInput, AttentionBuffers) {
    let input = model.tokenizer.tokenize(text);
    let seq_len = input.real_length;
    let buffers = AttentionBuffers::new(
        seq_len,
        model.config.hidden_size,
        model.config.num_attention_heads,
        model.config.intermediate_size,
    );
    (input, buffers)
}

#[test]
#[ignore = "requires LATTICE_INFERENCE_MODEL_DIR"]
fn test_ffn_intermediate_lora_delta_lands_before_gelu() {
    let model_dir =
        lattice_model_io::test_support::require_checkpoint_dir("LATTICE_INFERENCE_MODEL_DIR");
    let mut model = BertModel::from_directory(Path::new(&model_dir)).unwrap();

    // Truncate to a single transformer layer so the adapter's effect does
    // not cascade through further layers: the reference below is then a
    // direct, checkable reconstruction of exactly one FFN block.
    model.weights.layers.truncate(1);
    model.fused_qkv.truncate(1);
    model.config.num_hidden_layers = 1;

    let text = "the quick brown fox jumps over the lazy dog";
    let delta = 0.05_f32;

    // Baseline: no adapter.
    let (input, mut buffers) = tokenize_and_buffers(&model, text);
    let baseline = model.forward_tokenized_with_hook(&input, &mut buffers, &NoopLoraHook);

    // With adapter: a constant delta added to the ffn_intermediate
    // projection, capturing its input activation as it flows through.
    let hook = CapturingDeltaHook {
        target_module: "ffn_intermediate",
        delta,
        captured_x: Mutex::new(Vec::new()),
    };
    let (input2, mut buffers2) = tokenize_and_buffers(&model, text);
    let with_delta = model.forward_tokenized_with_hook(&input2, &mut buffers2, &hook);

    // (a) The adapter must actually reach the result -- otherwise this
    // whole path is dead and the rest of the test proves nothing.
    let max_abs_diff_vs_baseline = with_delta
        .iter()
        .zip(baseline.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs_diff_vs_baseline > 1e-3,
        "an active ffn_intermediate adapter must move the output; \
             max-abs-diff vs no-op baseline was only {max_abs_diff_vs_baseline}"
    );

    // (b) Build a reference that hardcodes "delta lands before GELU"
    // using separate, unfused kernel calls (matmul_bt / add_bias / gelu
    // one at a time), so it does not just replay whatever internal order
    // forward_with_hook happens to use.
    let seq_len = input2.real_length;
    let hidden_size = model.config.hidden_size;
    let intermediate_size = model.config.intermediate_size;
    let used_hidden = seq_len * hidden_size;
    let used_intermediate = seq_len * intermediate_size;
    let layer = &model.weights.layers[0];

    let captured_x = hook.captured_x.lock().unwrap().clone();
    assert_eq!(captured_x.len(), used_hidden);

    let mut raw = vec![0.0f32; used_intermediate];
    matmul_bt(
        &captured_x,
        layer.ffn_intermediate_weight.data,
        &mut raw,
        seq_len,
        hidden_size,
        intermediate_size,
    );
    add_bias(
        &mut raw,
        layer.ffn_intermediate_bias.data,
        intermediate_size,
    );
    for v in raw.iter_mut() {
        *v += delta;
    }
    gelu(&mut raw); // separate, unfused gelu -- independent of the fused bias

    let mut reference = vec![0.0f32; used_hidden];
    matmul_bt(
        &raw,
        layer.ffn_output_weight.data,
        &mut reference,
        seq_len,
        intermediate_size,
        hidden_size,
    );
    add_bias(&mut reference, layer.ffn_output_bias.data, hidden_size);
    for i in 0..used_hidden {
        reference[i] += captured_x[i];
    }
    layer_norm(
        &mut reference,
        layer.ffn_layer_norm_weight.data,
        layer.ffn_layer_norm_bias.data,
        hidden_size,
        model.config.layer_norm_eps,
    );

    assert_eq!(reference.len(), with_delta.len());
    let max_abs_diff_vs_reference = reference
        .iter()
        .zip(with_delta.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs_diff_vs_reference < 1e-4,
        "forward_with_hook's ffn_intermediate output does not match the \
             delta-lands-before-gelu reference: max-abs-diff {max_abs_diff_vs_reference}"
    );
}

// -------------------------------------------------------------------------
// Deterministic pooling tests (P1-E3)
//
// These tests use fixed hidden-state tensors — no model weights needed.
// They validate the pooling routing at the kernel level: CLS extracts
// position 0, mean computes an attention-mask-weighted average, and L2
// normalisation produces a unit vector in both cases.
// -------------------------------------------------------------------------

/// Fixed 2-token, 4-dim hidden-state tensor.
///
/// Token 0 (CLS):  [1.0, 0.0, 0.0, 0.0]
/// Token 1 (word): [0.0, 1.0, 0.0, 0.0]
/// Both tokens are real (attention_mask = [1, 1]).
fn hidden_2x4() -> (Vec<f32>, Vec<u32>) {
    let hidden = vec![
        1.0_f32, 0.0, 0.0, 0.0, // token 0 (CLS)
        0.0_f32, 1.0, 0.0, 0.0, // token 1 (word)
    ];
    let mask = vec![1_u32, 1];
    (hidden, mask)
}

/// CLS pooling returns the first-token hidden state ([1,0,0,0]), then L2 normalises.
///
/// The CLS token is already unit-length here, so after L2 it stays [1,0,0,0].
/// This matches the BGE model-card recipe: `model_output[0][:, 0]` + L2.
#[test]
fn test_cls_pool_extracts_first_token_and_l2_unit_norm() {
    let (hidden, _mask) = hidden_2x4();
    let seq_len = 2;
    let hidden_size = 4;

    let mut pooled = cls_pool(&hidden, seq_len, hidden_size);

    // Before L2: should be the CLS row [1,0,0,0].
    assert_eq!(
        pooled,
        vec![1.0, 0.0, 0.0, 0.0],
        "CLS row mismatch before L2"
    );

    l2_normalize(&mut pooled);

    // CLS row is already unit-length → unchanged.
    let norm: f32 = pooled.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert_relative_eq!(norm, 1.0, epsilon = 1e-6);
    assert_relative_eq!(pooled[0], 1.0, epsilon = 1e-6);
    assert_relative_eq!(pooled[1], 0.0, epsilon = 1e-6);
}

/// Mean pooling with uniform mask averages all tokens, then L2 normalises.
///
/// With hidden = [[1,0,0,0],[0,1,0,0]] and mask [1,1],
/// mean = [0.5, 0.5, 0, 0].  After L2: [1/√2, 1/√2, 0, 0] ≈ [0.7071, 0.7071, 0, 0].
///
/// This matches the E5/MiniLM model-card recipe: masked mean pooling + L2.
#[test]
fn test_mean_pool_averages_masked_tokens_and_l2_unit_norm() {
    let (hidden, mask) = hidden_2x4();
    let seq_len = 2;
    let hidden_size = 4;

    let mut pooled = mean_pool(&hidden, &mask, seq_len, hidden_size);

    // Before L2: mean of [1,0,0,0] and [0,1,0,0] = [0.5, 0.5, 0, 0].
    assert_relative_eq!(pooled[0], 0.5, epsilon = 1e-6);
    assert_relative_eq!(pooled[1], 0.5, epsilon = 1e-6);
    assert_relative_eq!(pooled[2], 0.0, epsilon = 1e-6);
    assert_relative_eq!(pooled[3], 0.0, epsilon = 1e-6);

    l2_normalize(&mut pooled);

    let norm: f32 = pooled.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert_relative_eq!(norm, 1.0, epsilon = 1e-6);

    // L2 of [0.5, 0.5, 0, 0]: magnitude = √0.5, so normalised = [1/√2, 1/√2, 0, 0].
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    assert_relative_eq!(pooled[0], inv_sqrt2, epsilon = 1e-5);
    assert_relative_eq!(pooled[1], inv_sqrt2, epsilon = 1e-5);
}

/// CLS and mean pooling of the same hidden states produce DIFFERENT vectors.
///
/// This is the key correctness guarantee for P1-E3: using the wrong pooling
/// strategy for a model produces a meaningfully different embedding.
#[test]
fn test_cls_and_mean_produce_different_embeddings() {
    let (hidden, mask) = hidden_2x4();
    let seq_len = 2;
    let hidden_size = 4;

    let mut cls = cls_pool(&hidden, seq_len, hidden_size);
    let mut mean = mean_pool(&hidden, &mask, seq_len, hidden_size);

    l2_normalize(&mut cls);
    l2_normalize(&mut mean);

    // CLS = [1, 0, 0, 0],  mean = [1/√2, 1/√2, 0, 0] — these differ.
    assert_ne!(
        cls, mean,
        "CLS and mean pooling must produce different unit vectors"
    );
}

/// Mean pooling with a padding mask ignores masked positions.
///
/// With hidden = [[1,0,0,0],[0,1,0,0]] and mask [1, 0],
/// only token 0 contributes: mean = [1, 0, 0, 0].
#[test]
fn test_mean_pool_respects_padding_mask() {
    let hidden = vec![
        1.0_f32, 0.0, 0.0, 0.0, // token 0 (real)
        0.0_f32, 1.0, 0.0, 0.0, // token 1 (pad, mask=0)
    ];
    let mask = vec![1_u32, 0]; // second token is padding
    let seq_len = 2;
    let hidden_size = 4;

    let pooled = mean_pool(&hidden, &mask, seq_len, hidden_size);

    // Only token 0 is unmasked → mean = [1,0,0,0].
    assert_relative_eq!(pooled[0], 1.0, epsilon = 1e-6);
    assert_relative_eq!(pooled[1], 0.0, epsilon = 1e-6);
}

#[test]
fn bert_model_pool_has_an_arm_for_every_pooling_variant() {
    // CLS ([1,0,0,0]) and the masked mean ([0.5,0.5,0,0]) differ here, so a variant routed to
    // the wrong reduction fails, and a variant with no expectation below fails by name.
    let (hidden, mask) = hidden_2x4();
    for pooling in BertPooling::ALL {
        let expected = match pooling {
            BertPooling::Mean => mean_pool(&hidden, &mask, 2, 4),
            BertPooling::CLS => cls_pool(&hidden, 2, 4),
            other => panic!(
                "no expectation for {other:?}: give BertModel::pool an arm, then add it here"
            ),
        };
        assert_eq!(
            pool_hidden_states(pooling, &hidden, &mask, 2, 4),
            expected,
            "{pooling:?}"
        );
    }
}

#[test]
fn attention_projection_view_reads_each_attention_tensor_of_the_layer() {
    use lattice_weights::{Tensor1D, Tensor2D};

    let (hidden, kv) = (4, 2);
    let lens = [
        hidden * hidden,
        hidden,
        kv * hidden,
        kv,
        kv * hidden,
        kv,
        hidden * hidden,
        hidden,
    ];
    let attention: [Vec<f32>; 8] = std::array::from_fn(|i| vec![i as f32 + 1.0; lens[i]]);
    let unused = vec![0.0f32; hidden * hidden];
    let row = &unused[..hidden];
    fn matrix(data: &[f32], rows: usize, cols: usize) -> Tensor2D<'_> {
        Tensor2D { data, rows, cols }
    }
    fn vector(data: &[f32]) -> Tensor1D<'_> {
        Tensor1D {
            data,
            len: data.len(),
        }
    }
    let a = &attention;
    let layer = TransformerLayerWeights {
        query_weight: matrix(&a[0], hidden, hidden),
        query_bias: vector(&a[1]),
        key_weight: matrix(&a[2], kv, hidden),
        key_bias: vector(&a[3]),
        value_weight: matrix(&a[4], kv, hidden),
        value_bias: vector(&a[5]),
        attn_output_weight: matrix(&a[6], hidden, hidden),
        attn_output_bias: vector(&a[7]),
        attn_layer_norm_weight: vector(row),
        attn_layer_norm_bias: vector(row),
        ffn_intermediate_weight: matrix(&unused, hidden, hidden),
        ffn_intermediate_bias: vector(row),
        ffn_output_weight: matrix(&unused, hidden, hidden),
        ffn_output_bias: vector(row),
        ffn_layer_norm_weight: vector(row),
        ffn_layer_norm_bias: vector(row),
    };

    let view = bert_attention_projections(&layer);
    let weights = [
        (view.query_weight, 0, hidden),
        (view.key_weight, 2, kv),
        (view.value_weight, 4, kv),
        (view.output_weight, 6, hidden),
    ];
    for (tensor, index, rows) in weights {
        assert!(
            std::ptr::eq(tensor.data, a[index].as_slice()),
            "weight {index}"
        );
        assert_eq!((tensor.rows, tensor.cols), (rows, hidden), "weight {index}");
    }
    let biases = [
        (view.query_bias, 1),
        (view.key_bias, 3),
        (view.value_bias, 5),
        (view.output_bias, 7),
    ];
    for (tensor, index) in biases {
        assert!(
            std::ptr::eq(tensor.data, a[index].as_slice()),
            "bias {index}"
        );
        assert_eq!(tensor.len, lens[index], "bias {index}");
    }
}

#[test]
fn inferred_safetensors_geometry_is_validated_before_both_directory_loads() {
    use lattice_weights::test_fixtures::bert_namespace::{Tensor, safetensors_bytes};

    let tensors = [
        Tensor::new("embeddings.word_embeddings.weight", &[6, 0], vec![]),
        Tensor::new("embeddings.position_embeddings.weight", &[8, 0], vec![]),
        Tensor::new("embeddings.token_type_embeddings.weight", &[2, 0], vec![]),
        Tensor::new("encoder.layer.0.intermediate.dense.weight", &[6, 0], vec![]),
    ];
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("model.safetensors"),
        safetensors_bytes(&tensors),
    )
    .unwrap();
    fs::write(
        dir.path().join("vocab.txt"),
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\nfoo\nbar\n",
    )
    .unwrap();
    for result in [
        BertModel::from_directory(dir.path()),
        BertModel::from_directory_with_report(dir.path()),
    ] {
        match result {
            Err(error) => {
                let message = error.to_string();
                assert!(
                    message.contains(
                        "invalid BERT config inferred from safetensors: hidden_size must be > 0"
                    ),
                    "unexpected error: {message}"
                );
                assert!(
                    !message.contains("config.json"),
                    "unexpected error: {message}"
                );
            }
            Ok(_) => panic!("zero-width inferred configuration was accepted"),
        }
    }
}

fn inferred_layer_fixture(extra_names: &[String]) -> Vec<u8> {
    use lattice_weights::test_fixtures::bert_namespace::{Tensor, safetensors_bytes};

    let mut tensors = vec![
        Tensor::new(
            "embeddings.word_embeddings.weight",
            &[6, 32],
            vec![0.0; 6 * 32],
        ),
        Tensor::new(
            "embeddings.position_embeddings.weight",
            &[8, 32],
            vec![0.0; 8 * 32],
        ),
        Tensor::new(
            "embeddings.token_type_embeddings.weight",
            &[2, 32],
            vec![0.0; 2 * 32],
        ),
        Tensor::new(
            "encoder.layer.0.intermediate.dense.weight",
            &[6, 32],
            vec![0.0; 6 * 32],
        ),
    ];
    tensors.extend(
        extra_names
            .iter()
            .map(|name| Tensor::new(name, &[1], vec![1.0])),
    );
    safetensors_bytes(&tensors)
}

#[test]
fn inferred_layer_count_overflow_is_reported_by_both_directory_loads() {
    let dir = tempfile::tempdir().unwrap();
    let name = format!("encoder.layer.{}.probe", usize::MAX);
    fs::write(
        dir.path().join("model.safetensors"),
        inferred_layer_fixture(&[name]),
    )
    .unwrap();
    fs::write(
        dir.path().join("vocab.txt"),
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\nfoo\nbar\n",
    )
    .unwrap();
    let expected = format!(
        "Inference error: inferred BERT layer index {} overflows layer count",
        usize::MAX
    );
    for result in [
        BertModel::from_directory(dir.path()),
        BertModel::from_directory_with_report(dir.path()),
    ] {
        match result {
            Err(error) => assert_eq!(error.to_string(), expected),
            Ok(_) => panic!("overflowing inferred layer count was accepted"),
        }
    }
}

#[test]
fn inferred_layer_count_keeps_existing_name_parsing() {
    let out_of_range = format!("encoder.layer.{}0.probe", usize::MAX);
    for (extra_names, expected) in [
        (vec!["encoder.layer.0".to_owned()], 1),
        (vec!["encoder.layer.0002.extra".to_owned()], 3),
        (vec!["encoder.layer.2".to_owned()], 3),
        (vec!["encoder.layer.2.".to_owned()], 3),
        (
            vec![
                "encoder.layer.not_a_number.probe".to_owned(),
                "encoder.layer..probe".to_owned(),
                out_of_range,
            ],
            1,
        ),
    ] {
        let file = SafetensorsFile::from_bytes(inferred_layer_fixture(&extra_names)).unwrap();
        assert_eq!(
            infer_config_from_safetensors(&file)
                .unwrap()
                .num_hidden_layers,
            expected
        );
    }
}
