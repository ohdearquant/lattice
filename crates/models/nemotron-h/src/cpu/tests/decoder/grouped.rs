//! Prompts whose tokens run together.

use lattice_metal_runtime::half::HalfGemmQ4;

use super::*;

/// A decoder that never rounds factors to half precision.
fn exact(
    device: &Device,
    config: &NemotronHConfig,
    packed: bool,
    format: HistoryFormat,
) -> gpu::Decoder {
    let mut weights = Weights::new(device, config, packed);
    gpu::Decoder::with_rounding(device, config, format, &mut weights, false).unwrap()
}

/// The room for rows that run together, on a GPU that runs any of them together.
fn room(device: &Device, rows: usize) -> usize {
    if device.supports_family(::metal::MTLGPUFamily::Apple7) {
        rows
    } else {
        0
    }
}

/// The chosen experts have more values between their matrices than the shared one, and more than a
/// token has.
fn wide() -> NemotronHConfig {
    let mut json: serde_json::Value = serde_json::from_str(&small_config("EM")).unwrap();
    json["moe_intermediate_size"] = 128.into();
    NemotronHConfig::from_json(&json.to_string()).unwrap()
}

const LENGTHS: [usize; 17] = [
    1, 7, 8, 9, 16, 23, 24, 33, 64, 65, 255, 256, 257, 1023, 1024, 1025, 1033,
];

/// Prompts of all lengths, each followed by three single tokens.
fn lengths(decoder: &mut gpu::Decoder, ids: &[u32], expected: &[Reference], limit: f32) -> f32 {
    let mut largest = 0.0f32;
    for length in LENGTHS {
        let mut sequence = decoder.sequence(length + 3).unwrap();
        for (start, end) in [
            (0, length),
            (length, length + 1),
            (length + 1, length + 2),
            (length + 2, length + 3),
        ] {
            let expected = &expected[end - 1];
            let error = check_run(decoder, &mut sequence, &ids[start..end], expected, limit);
            largest = largest.max(error);
            assert_eq!(sequence.tokens(), end);
        }
    }
    largest
}

#[test]
fn prompts_of_any_length_match_the_cpu() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let ids = prompt(11, 1036);
    // The last layer keeps nothing of a token if it holds experts.
    let mut configs = ["MEME*EM*", "MEME*EME", "M*EM", "E"].map(config).to_vec();
    configs.push(wide());
    for config in configs {
        let layers = config.layers();
        let expected = reference(&device, &config, &ids);
        for packed in [true, false] {
            let mut decoder = exact(&device, &config, packed, HistoryFormat::F32);
            let largest = lengths(&mut decoder, &ids, &expected, 1e-4);
            assert_eq!(decoder.room(), room(&device, 1024));
            println!("{layers:?} packed={packed} largest={largest:e}");
        }
    }
}

#[test]
fn rounded_products_of_a_prompt_stay_close() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let ids = prompt(12, 1036);
    let matrix_units = HalfGemmQ4::new(&device, InferenceError::Inference).unwrap();
    // Only the chosen experts round, and the last layer runs a single token if it holds experts.
    let cases = [
        (config("M*"), false),
        (config("ME"), false),
        (config("EM"), true),
        (wide(), true),
        (config("MEME*EM*"), true),
    ];
    for (config, rounds) in cases {
        let layers = config.layers();
        let expected = reference(&device, &config, &ids);
        let mut decoder = load(&device, &config, true, HistoryFormat::F32);
        // The last one has more room than it needs.
        for length in LENGTHS.into_iter().chain([200]) {
            let mut sequence = decoder.sequence(length).unwrap();
            let logits = decoder.prefill(&mut sequence, &ids[..length]).unwrap();
            let pairs = logits.iter().zip(&expected[length - 1].0);
            let largest = pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            println!("{layers:?} {length}: {largest:e}");
            let rounded = rounds && matrix_units.is_some() && length >= 256;
            let limit = if rounded { 1e-2 } else { 1e-4 };
            assert!(largest < limit, "{length} tokens");
            // A Mamba layer soon forgets the rounding of 1,024 rows in the exact ones after them.
            let shows = largest > 1e-4;
            assert!(shows == rounded || length > 1024, "{length} tokens");
        }
    }
}

#[test]
fn weights_beyond_half_precision_are_not_rounded() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let config = config("M*EM");
    let ids = prompt(17, 300);
    let weights = |packed| {
        let mut weights = Weights::new(&device, &config, packed);
        weights.scaled = Some(("layers.2.mixer.experts.3.down_proj", 16_384.0));
        weights
    };
    let expected = reference_of(weights(false), &config, &ids);
    let format = HistoryFormat::F32;
    let mut decoder = gpu::Decoder::load(&device, &config, format, &mut weights(true)).unwrap();
    let mut sequence = decoder.sequence(300).unwrap();
    let error = check_run(&mut decoder, &mut sequence, &ids, &expected[299], 1e-2);
    println!("largest={error:e}");
}

#[test]
fn a_prompt_can_come_in_parts() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let config = config("MEME*EME");
    let prompts = [prompt(13, 500), prompt(14, 500)];
    let expected = prompts
        .each_ref()
        .map(|ids| reference(&device, &config, ids));
    let mut decoder = exact(&device, &config, true, HistoryFormat::F32);
    let mut sequences = [500, 700].map(|capacity| decoder.sequence(capacity).unwrap());
    // The storage of the decoder grows while both sequences are under way.
    let parts = [[9, 3], [1, 40], [30, 8], [7, 300], [350, 17], [103, 132]];
    for _ in 0..2 {
        for part in parts {
            for (i, count) in part.into_iter().enumerate() {
                let start = sequences[i].tokens();
                let end = start + count;
                let (ids, expected) = (&prompts[i][start..end], &expected[i][end - 1]);
                check_run(&mut decoder, &mut sequences[i], ids, expected, 1e-4);
            }
        }
        for sequence in &mut sequences {
            assert_eq!(sequence.tokens(), 500);
            sequence.reset();
        }
    }
    assert_eq!(decoder.room(), room(&device, 350));
}

// Rounded keys can change which expert is best, so only equal keys give equal choices.
#[test]
fn a_half_precision_history_is_the_same_after_a_prompt() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let config = config("MEME*EM*");
    let ids = prompt(15, 300);
    let mut decoder = exact(&device, &config, true, HistoryFormat::F16);
    let mut steps = decoder.sequence(300).unwrap();
    let mut expected = Vec::new();
    for &id in &ids {
        let logits = decoder.step(&mut steps, id).unwrap().to_vec();
        let layers = decoder.experts().unwrap().into_iter();
        let experts = layers.map(|layer| layer.iter().map(|e| e.id as u32).collect());
        expected.push((logits, experts.collect()));
    }
    let mut together = decoder.sequence(300).unwrap();
    for (start, end) in [(0, 200), (200, 201), (201, 299), (299, 300)] {
        let expected = &expected[end - 1];
        check_run(
            &mut decoder,
            &mut together,
            &ids[start..end],
            expected,
            1e-4,
        );
    }
}

#[test]
fn refused_and_failed_prompts_leave_a_usable_sequence() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let config = config("ME*E");
    let ids = prompt(16, 1060);
    let expected = reference(&device, &config, &ids);
    let mut weights = Weights::new(&device, &config, true);
    weights.spoiled = Some("embeddings");
    let format = HistoryFormat::F32;
    let mut decoder =
        gpu::Decoder::with_rounding(&device, &config, format, &mut weights, false).unwrap();
    let mut other = exact(&device, &config, true, format);
    let mut sequence = decoder.sequence(1060).unwrap();
    let refused = |result: Result<&[f32]>, why: &str| {
        let error = result.unwrap_err().to_string();
        assert!(error.contains(why), "{why}: {error}");
    };
    assert!(decoder.experts().is_err());

    let check = |decoder: &mut _, sequence: &mut _, start: usize, end: usize| {
        let ids = &ids[start..end];
        check_run(decoder, sequence, ids, &expected[end - 1], 1e-4);
    };
    check(&mut decoder, &mut sequence, 0, 20);
    refused(decoder.prefill(&mut sequence, &[]), "no tokens");
    refused(decoder.prefill(&mut sequence, &[1; 1041]), "full");
    let vocab = config.vocab_size() as u32;
    for count in [3, 12] {
        let mut outside = vec![1; count];
        outside[count / 2] = vocab;
        refused(decoder.prefill(&mut sequence, &outside), "vocabulary");
    }
    refused(other.prefill(&mut sequence, &[1; 12]), "another decoder");
    assert_eq!(sequence.tokens(), 20);
    check(&mut decoder, &mut sequence, 20, 40);

    // A token in the middle whose values are not finite, in a short and in a grouped prompt, and
    // in the second part of a long one.
    for (count, bad, done) in [(3, 1, 41), (12, 5, 40), (1020, 700, 40), (1020, 1019, 40)] {
        let mut spoiled = ids[40..40 + count].to_vec();
        spoiled[bad] = SPOILED;
        refused(decoder.prefill(&mut sequence, &spoiled), "non-finite");
        assert_eq!(sequence.tokens(), done, "{count} tokens");
        assert!(decoder.experts().is_err());
        refused(decoder.prefill(&mut sequence, &ids[40..60]), "reset");
        sequence.reset();
        check(&mut decoder, &mut sequence, 0, 40);
    }
    sequence.reset();
    let mut spoiled = ids[..1040].to_vec();
    spoiled[1030] = SPOILED;
    refused(decoder.prefill(&mut sequence, &spoiled), "non-finite");
    assert_eq!(sequence.tokens(), 1024);
    assert!(decoder.experts().is_err());
    refused(decoder.step(&mut sequence, 1), "reset");
    sequence.reset();
    check(&mut decoder, &mut sequence, 0, 1060);

    // Attention can hide such a value from all later tokens, and the head can add one.
    let config = super::config("*");
    let mut hidden = ids[..40].to_vec();
    hidden[7] = SPOILED;
    for (part, tokens) in [
        ("embeddings", &hidden[..]),
        ("lm_head", &ids[..40]),
        ("lm_head", &ids[..1]),
    ] {
        let mut weights = Weights::new(&device, &config, true);
        weights.spoiled = Some(part);
        let mut decoder = gpu::Decoder::load(&device, &config, format, &mut weights).unwrap();
        let mut sequence = decoder.sequence(40).unwrap();
        refused(decoder.prefill(&mut sequence, tokens), "non-finite");
        assert_eq!(sequence.tokens(), 0);
        assert!(decoder.experts().is_err());
    }
}
