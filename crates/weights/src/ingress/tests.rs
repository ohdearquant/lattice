use super::*;

#[test]
fn accepts_finite_values_including_signed_zero_and_subnormal() {
    let values = [0.0, -0.0, 1.0, -1.0, f32::MIN_POSITIVE / 2.0, f32::MAX];
    reset_decoded_f32_finite_check_count();
    let shape = [values.len()];
    let tensor = IngestedTensor::decoded_f32("test", "t", &shape, "F32", &values);
    validate_ingested_tensor(tensor).unwrap();
    let checks = decoded_f32_finite_check_count();
    assert_eq!(checks, values.len());
    assert_ne!(checks, 0, "the test scan observable must collect checks");
}

fn assert_bad_value(values: &[f32], dtype: &'static str, index: usize) {
    let len = values.len();
    let shape = [len];
    let tensor = IngestedTensor::decoded_f32("test", "t", &shape, dtype, values);
    let err = validate_ingested_tensor(tensor).unwrap_err();
    assert_eq!(
        err.to_string(),
        format!(
            "Invalid safetensors file: test: tensor t ({dtype}) has non-finite value {} \
             at element index {index} of {len} (shape [{len}])",
            values[index]
        )
    );
}

#[test]
fn rejects_nan() {
    assert_bad_value(&[1.0, f32::NAN, 3.0], "F32", 1);
}

#[test]
fn rejects_positive_infinity() {
    assert_bad_value(&[1.0, f32::INFINITY], "F16", 1);
}

#[test]
fn rejects_negative_infinity() {
    assert_bad_value(&[f32::NEG_INFINITY, 2.0], "BF16", 0);
}

#[test]
fn reports_first_non_finite_across_groups_and_tail() {
    let mut values = [1.0; 515];
    for index in [514, 257, 256, 255, 0] {
        values[index] = if index == 256 {
            f32::NEG_INFINITY
        } else {
            f32::NAN
        };
        assert_bad_value(&values, "F32", index);
    }
}

#[test]
fn rejects_shape_product_overflow() {
    let values: [f32; 0] = [];
    let huge_shape = [usize::MAX, 2];
    let tensor = IngestedTensor::decoded_f32("test", "t", &huge_shape, "F32", &values);
    let err = validate_ingested_tensor(tensor).expect_err("overflow must be rejected");
    assert!(err.to_string().contains("overflows"));
}

#[test]
fn q8_source_shape_product_overflow_is_invalid_input() {
    let shape = [usize::MAX, 2];
    let tensor = IngestedTensor::q8_source("in-memory Q8", "q_proj", &shape, &[]);
    let err = validate_ingested_tensor(tensor).expect_err("overflow must be rejected");
    let InferenceError::InvalidInput(message) = err else {
        panic!("expected InvalidInput for Q8 source shape overflow, got: {err}");
    };
    assert_eq!(
        message,
        format!("in-memory Q8: tensor q_proj shape {shape:?} overflows usize element count")
    );
}

#[test]
fn q8_shape_product_overflow_is_invalid_input() {
    let shape = [usize::MAX, 2];
    let tensor = IngestedTensor::q8("in-memory Q8", "q_proj", &shape, &[], &[]);
    let err = validate_ingested_tensor(tensor).expect_err("overflow must be rejected");
    let InferenceError::InvalidInput(message) = err else {
        panic!("expected InvalidInput for Q8 data shape overflow, got: {err}");
    };
    assert_eq!(
        message,
        format!("in-memory Q8: tensor q_proj shape {shape:?} overflows usize element count")
    );
}

#[test]
fn serialized_shape_product_overflow_remains_invalid_safetensors() {
    let shape = [usize::MAX, 2];
    for tensor in [
        IngestedTensor::decoded_f32("checkpoint", "q_proj", &shape, "F32", &[]),
        IngestedTensor::decoded_f32_known_finite("checkpoint", "q_proj", &shape, "F16", &[]),
        IngestedTensor::native_q4("checkpoint", "q_proj", &shape, 0, 0),
    ] {
        let err = validate_ingested_tensor(tensor).expect_err("overflow must be rejected");
        let InferenceError::InvalidSafetensors(message) = err else {
            panic!("expected InvalidSafetensors for serialized shape overflow, got: {err}");
        };
        assert_eq!(
            message,
            format!("checkpoint: tensor q_proj shape {shape:?} overflows usize element count")
        );
    }
}

#[test]
fn accepts_finite_q8_source_and_quantized_payload() {
    let shape = [2, 2];
    let values = [0.0, -0.0, 1.0, -1.0];
    let data = [0, 0, 127, -127];
    let scales = [1.0, 1.0 / 127.0];
    for tensor in [
        IngestedTensor::q8_source("in-memory Q8", "q_proj", &shape, &values),
        IngestedTensor::q8("in-memory Q8", "q_proj", &shape, &data, &scales),
    ] {
        validate_ingested_tensor(tensor).expect("valid Q8 input must remain accepted");
    }
}

#[test]
fn decoder_counts_distinguish_input_from_output() {
    let validator = || DecodedTensorValidator::safetensors("model", "q", &[3], "BF16", 3).unwrap();
    let mut input = validator();
    input.observe_finite();
    input.observe_finite();
    for (result, expected) in [
        (input.finish(), "observed 2"),
        (validator().finish_count(2), "produced 2"),
        (validator().finish_count(4), "produced 4"),
    ] {
        let InferenceError::InvalidSafetensors(message) = result.unwrap_err() else {
            panic!("expected InvalidSafetensors");
        };
        assert_eq!(
            message,
            format!("model: tensor q (BF16) decoder {expected} elements, expected 3 for shape [3]")
        );
    }
}

#[test]
fn rejects_element_count_mismatch() {
    let values = [1.0f32, 2.0, 3.0];
    // Shape says 4 elements, payload only has 3.
    let tensor = IngestedTensor::decoded_f32("test", "t", &[4], "F32", &values);
    let err = validate_ingested_tensor(tensor).expect_err("count mismatch must be rejected");
    assert!(err.to_string().contains("does not match"));
}

#[test]
fn q8_rejects_non_finite_source_with_tensor_attribution() {
    let source_values = [1.0f32, 2.0, f32::NAN, 4.0];
    let tensor = IngestedTensor::q8_source(
        "in-memory Q8 quantization",
        "q_proj",
        &[2, 2],
        &source_values,
    );

    let err = validate_ingested_tensor(tensor).expect_err("NaN must be rejected");
    match err {
        InferenceError::InvalidInput(msg) => {
            assert!(
                msg.contains("q_proj"),
                "error should name the tensor: {msg}"
            );
            assert!(
                msg.contains("element index 2"),
                "error should point at the offending source value: {msg}"
            );
        }
        other => panic!("expected InvalidInput, got: {other}"),
    }
}

fn q8_error(data: &[i8], scales: &[f32]) -> String {
    let tensor = IngestedTensor::q8("in-memory Q8 quantization", "q_proj", &[2, 2], data, scales);
    validate_ingested_tensor(tensor).unwrap_err().to_string()
}

#[test]
fn q8_rejects_quantized_geometry_mismatch() {
    assert!(q8_error(&[1, 2, 3], &[0.5, 1.0]).contains("data element count 3"));
    assert!(q8_error(&[1, 2, 3, 4], &[0.5]).contains("scale count 1"));
}

#[test]
fn q8_rejects_non_positive_scale() {
    for bad in [0.0, -1.0] {
        let err = q8_error(&[1, 2, 3, 4], &[0.5, bad]);
        assert!(
            err.contains("non-positive scale"),
            "unexpected error for scale {bad}: {err}"
        );
    }
}

#[test]
fn q8_rejects_non_finite_scale() {
    assert!(q8_error(&[1, 2, 3, 4], &[0.5, f32::INFINITY]).contains("non-finite scale"));
}

/// Mutation sensitivity: with the `!v.is_finite()` scan removed (or
/// replaced by an always-`Ok` stub), this test's NaN input would pass
/// validation. Verified by temporarily deleting the scan and confirming
/// `rejects_nan` above goes red before restoring it (see PR description
/// for the revert/touch/restore cycle).
#[test]
fn all_of_a_finite_tensor_is_scanned_not_just_the_first_element() {
    let mut values = vec![1.0f32; 64];
    values[63] = f32::NAN;
    assert_bad_value(&values, "F32", 63);
}
