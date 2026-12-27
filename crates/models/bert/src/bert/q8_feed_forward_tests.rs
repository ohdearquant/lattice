use super::projection_copies_tests::{assert_same_bits, checkpoint, packed, single};
use super::*;
use lattice_weights::q8_weights::Q8Matrix;

/// Puts the products of a plain loop in the place of the `f32` feed-forward products.
struct PlainLoop<'a> {
    layers: &'a [TransformerLayerWeights<'a>],
    weights: Vec<[Q8Matrix; 2]>,
}

impl<'a> PlainLoop<'a> {
    fn new(model: &'a BertModel) -> Self {
        let layers = &model.weights.layers;
        let rounded = |weight: Tensor2D<'_>| {
            quantize_named_matrix(weight.data, weight.rows, weight.cols, "test", "weight").unwrap()
        };
        Self {
            layers,
            weights: layers
                .iter()
                .map(|layer| [layer.ffn_intermediate_weight, layer.ffn_output_weight].map(rounded))
                .collect(),
        }
    }
}

fn product(row: &[f32], weight: &Q8Matrix, output: &mut [f32]) {
    assert_eq!((row.len(), output.len()), (weight.cols, weight.rows));
    let peak = row.iter().fold(0.0f32, |peak, value| peak.max(value.abs()));
    let steps: Vec<_> = row
        .iter()
        .map(|value| (value * (127.0 / peak)).round_ties_even() as i32)
        .collect();
    for ((output, codes), scale) in output
        .iter_mut()
        .zip(weight.data.chunks_exact(weight.cols))
        .zip(&weight.scales)
    {
        let sum: i32 = steps
            .iter()
            .zip(codes)
            .map(|(a, w)| a * i32::from(*w))
            .sum();
        *output = sum as f32 * (peak / 127.0 * scale);
    }
}

impl LoraHook for PlainLoop<'_> {
    fn apply(&self, layer: usize, module: &str, input: &[f32], output: &mut [f32]) {
        let [intermediate, back] = &self.weights[layer];
        match module {
            // The bias and the activation follow the hook.
            "ffn_intermediate" => product(input, intermediate, output),
            // The bias is in the output already.
            "ffn_output" => {
                product(input, back, output);
                add_bias(
                    output,
                    self.layers[layer].ffn_output_bias.data,
                    output.len(),
                );
            }
            _ => {}
        }
    }
}

/// The converted model, or `None` where the CPU has no kernel for it.
fn converted(dir: &Path) -> Option<BertModel> {
    #[cfg(target_arch = "aarch64")]
    let supported = std::arch::is_aarch64_feature_detected!("i8mm")
        || std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(target_arch = "aarch64"))]
    let supported = false;
    let model = BertModel::from_directory(dir)
        .unwrap()
        .with_q8_feed_forward();
    assert_eq!(model.is_ok(), supported);
    match model {
        Ok(model) => Some(model),
        Err(error) => {
            assert!(error.to_string().contains("i8mm or dotprod"), "{error}");
            None
        }
    }
}

#[test]
fn both_paths_round_exactly_the_feed_forward_products() {
    let dir = checkpoint(3, 48, 4, 100);
    let Some(q8) = converted(dir.path()) else {
        return;
    };
    let original = BertModel::from_directory(dir.path()).unwrap();
    let reference = PlainLoop::new(&original);
    for rows in [1, 2, 7, 16, 17, 40] {
        let want = single(&original, rows, &reference);
        assert_same_bits(
            &format!("single sequence, {rows} rows"),
            &want,
            &single(&q8, rows, &NoopLoraHook),
        );
        assert_ne!(want, single(&original, rows, &NoopLoraHook), "{rows} rows");
        assert_same_bits(
            &format!("packed batch, {rows} rows"),
            &packed(&original, rows, &reference),
            &packed(&q8, rows, &NoopLoraHook),
        );
    }
}

/// The owned `f32` copies still serve the attention output, and only that.
#[test]
fn the_owned_copies_do_not_replace_the_rounded_weights() {
    let dir = checkpoint(2, 384, 12, 1536);
    let Some(q8) = converted(dir.path()) else {
        return;
    };
    let owned = BertModel::from_directory(dir.path())
        .unwrap()
        .with_owned_projection_weights()
        .with_q8_feed_forward()
        .unwrap();
    for rows in [2, 16] {
        assert_same_bits(
            &format!("{rows} rows"),
            &single(&q8, rows, &NoopLoraHook),
            &single(&owned, rows, &NoopLoraHook),
        );
    }
}

#[test]
fn an_adapter_adds_to_the_rounded_products() {
    struct Shift;
    impl LoraHook for Shift {
        fn apply(&self, _: usize, module: &str, _: &[f32], output: &mut [f32]) {
            if module.starts_with("ffn") {
                output.iter_mut().for_each(|value| *value += 0.25);
            }
        }
    }
    struct Both<'a>(PlainLoop<'a>);
    impl LoraHook for Both<'_> {
        fn apply(&self, layer: usize, module: &str, input: &[f32], output: &mut [f32]) {
            self.0.apply(layer, module, input, output);
            Shift.apply(layer, module, input, output);
        }
    }
    let dir = checkpoint(2, 48, 4, 100);
    let Some(q8) = converted(dir.path()) else {
        return;
    };
    let original = BertModel::from_directory(dir.path()).unwrap();
    let want = single(&original, 9, &Both(PlainLoop::new(&original)));
    assert_same_bits("with an adapter", &want, &single(&q8, 9, &Shift));
    assert_ne!(want, single(&q8, 9, &NoopLoraHook));
}

/// The report names the space of the loaded model, which the converted one has left.
#[test]
fn the_load_report_does_not_survive_the_conversion() {
    let dir = checkpoint(1, 48, 4, 100);
    let model = BertModel::from_directory_with_report(dir.path()).unwrap();
    assert!(model.load_report().is_some());
    if let Ok(model) = model.with_q8_feed_forward() {
        assert!(model.load_report().is_none());
    }
}
