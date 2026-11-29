use super::*;

const EPSILON: f32 = 1e-5;

fn approx_eq(a: f32, b: f32) -> bool {
    (a - b).abs() < EPSILON
}

#[test]
fn test_linear() {
    let act = Activation::Linear;
    assert!(approx_eq(act.forward(0.5), 0.5));
    assert!(approx_eq(act.forward(-1.0), -1.0));
    assert!(approx_eq(act.derivative(0.5), 1.0));
}

#[test]
fn test_sigmoid() {
    let act = Activation::Sigmoid;
    assert!(approx_eq(act.forward(0.0), 0.5));
    assert!(act.forward(10.0) > 0.99);
    assert!(act.forward(-10.0) < 0.01);
    // Derivative at output 0.5
    assert!(approx_eq(act.derivative(0.5), 0.25));
}

#[test]
fn test_tanh() {
    let act = Activation::Tanh;
    assert!(approx_eq(act.forward(0.0), 0.0));
    assert!(act.forward(3.0) > 0.99);
    assert!(act.forward(-3.0) < -0.99);
    // Derivative at output 0
    assert!(approx_eq(act.derivative(0.0), 1.0));
}

#[test]
fn test_relu() {
    let act = Activation::ReLU;
    assert!(approx_eq(act.forward(0.5), 0.5));
    assert!(approx_eq(act.forward(-0.5), 0.0));
    assert!(approx_eq(act.forward(0.0), 0.0));
    assert!(approx_eq(act.derivative(0.5), 1.0));
    assert!(approx_eq(act.derivative(0.0), 0.0));
}

#[test]
fn test_leaky_relu() {
    let alpha = 0.1;
    let act = Activation::LeakyReLU(alpha);
    assert!(approx_eq(act.forward(0.5), 0.5));
    assert!(approx_eq(act.forward(-0.5), -0.05));
    assert!(approx_eq(act.derivative(0.5), 1.0));
    assert!(approx_eq(act.derivative(-0.5), alpha));
}

#[test]
fn test_softmax_batch() {
    let act = Activation::Softmax;
    let mut values = vec![1.0, 2.0, 3.0];
    act.forward_batch(&mut values);

    // Sum should be 1.0
    let sum: f32 = values.iter().sum();
    assert!(approx_eq(sum, 1.0));

    // Values should be in increasing order (since input was increasing)
    assert!(values[0] < values[1]);
    assert!(values[1] < values[2]);
}

#[test]
fn test_softmax_numerical_stability() {
    let act = Activation::Softmax;
    // Large values that would overflow without stability fix
    let mut values = vec![1000.0, 1001.0, 1002.0];
    act.forward_batch(&mut values);

    let sum: f32 = values.iter().sum();
    assert!(approx_eq(sum, 1.0));
    assert!(values.iter().all(|&v| v.is_finite()));
}

#[test]
fn relu_batch_keeps_nan_in_the_vector_body_and_the_scalar_tail() {
    // 17 values: index 3 sits in the first SIMD chunk on both NEON (4 lanes) and AVX2
    // (8 lanes); index 16 is past the last full chunk on both, so it takes the tail.
    let mut values: Vec<f32> = (0..17)
        .map(|i| if i % 2 == 0 { i as f32 } else { -(i as f32) })
        .collect();
    values[3] = f32::NAN;
    values[16] = f32::NAN;
    Activation::ReLU.forward_batch(&mut values);

    assert!(values[3].is_nan(), "NaN in the vector body: {}", values[3]);
    assert!(
        values[16].is_nan(),
        "NaN in the scalar tail: {}",
        values[16]
    );
    for (i, v) in values.iter().enumerate() {
        if i == 3 || i == 16 {
            continue;
        }
        let expect = if i % 2 == 0 { i as f32 } else { 0.0 };
        assert_eq!(*v, expect, "index {i}");
    }
}

#[test]
fn relu_forward_keeps_nan() {
    let out = Activation::ReLU.forward(f32::NAN);
    assert!(out.is_nan(), "ReLU forward of NaN: {out}");
}

#[test]
fn relu_scalar_keeps_nan_and_zeroes_negatives() {
    // The expression the two non-SIMD forward_batch fallbacks apply per element.
    assert!(super::relu_scalar(f32::NAN).is_nan());
    assert_eq!(super::relu_scalar(-2.5), 0.0);
    assert_eq!(super::relu_scalar(2.5), 2.5);
    assert_eq!(super::relu_scalar(-0.0).to_bits(), (-0.0_f32).to_bits());
}

#[test]
fn test_forward_batch_consistency() {
    let activations = vec![
        Activation::Linear,
        Activation::Sigmoid,
        Activation::Tanh,
        Activation::ReLU,
        Activation::LeakyReLU(0.1),
    ];

    for act in activations {
        let values = vec![-1.0, 0.0, 0.5, 1.0];
        let single_results: Vec<f32> = values.iter().map(|&v| act.forward(v)).collect();

        let mut batch_values = values.clone();
        act.forward_batch(&mut batch_values);

        for (single, batch) in single_results.iter().zip(batch_values.iter()) {
            assert!(
                approx_eq(*single, *batch),
                "{act:?}: single={single}, batch={batch}"
            );
        }
    }
}

#[test]
fn test_is_bounded() {
    assert!(!Activation::Linear.is_bounded());
    assert!(Activation::Sigmoid.is_bounded());
    assert!(Activation::Tanh.is_bounded());
    assert!(!Activation::ReLU.is_bounded());
    assert!(!Activation::LeakyReLU(0.1).is_bounded());
    assert!(Activation::Softmax.is_bounded());
}

#[test]
fn test_default_is_relu() {
    assert_eq!(Activation::default(), Activation::ReLU);
}
