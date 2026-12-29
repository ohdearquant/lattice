//! The published Qwen4-35B-A3B configuration and tensor headers.

use lattice_model_qwen4::{
    MixerKind, ModelPart, OutputGate, Qwen4Config, StoredElement, TensorSpec, check_tensor_names,
    expected_tensors, stored_bytes,
};

const CONFIG: &str = include_str!("fixtures/qwen4_35b_a3b_config.json");
// Qwen/Qwen4-35B-A3B at c93e56b88723044caa5fb44d752795e41f7a0cc8.
// Each row records name, type and shape from the 33 safetensors headers in name order.
const HEADERS: &str = include_str!("fixtures/qwen4_35b_a3b_tensor_headers.txt");
/// `metadata.total_size` of the published safetensors index.
const TOTAL_BYTES: u64 = 113_646_523_896;

fn config() -> Qwen4Config {
    Qwen4Config::from_json(CONFIG).expect("the published config is accepted")
}

fn published_names() -> impl Iterator<Item = &'static str> {
    HEADERS.lines().map(|row| row.split_once('\t').unwrap().0)
}

#[test]
fn the_published_config_describes_the_text_decoder() {
    let text = config().text;
    assert_eq!(text.layers.len(), 40);
    assert_eq!(text.vocab_size(), 248_320);
    for (index, &mixer) in text.layers.iter().enumerate() {
        let expected = if index % 4 == 3 {
            MixerKind::SparseAttention
        } else {
            MixerKind::LinearAttention
        };
        assert_eq!(mixer, expected, "layer {index}");
    }
    assert_eq!(text.residual_width(), 8192);
    assert_eq!(text.linear_attention.output_gate, OutputGate::Sigmoid);
    assert_eq!(text.linear_attention.key_width(), 2048);
    assert_eq!(text.linear_attention.value_width(), 4096);
    assert_eq!(text.sparse_attention.token_budget, 2048);
    assert_eq!(text.sparse_attention.group_size, 4);
    assert_eq!(text.rope.rotary_dim, 64);
    assert_eq!(text.eos_token_ids, [248_044]);
    assert_eq!((text.moe.num_experts, text.moe.experts_per_token), (256, 8));
    assert_eq!(
        text.prediction.expect("a prediction layer").layers,
        [MixerKind::SparseAttention]
    );
}

#[test]
fn the_ngram_table_layout_matches_values_computed_apart_from_this_code() {
    let text = config().text;
    let table = text.ngram_table().expect("an n-gram table");
    let ngram = text.ngram().expect("an n-gram table");
    assert_eq!(
        ngram.layer, 1,
        "the config counts layers from one and names layer 2"
    );
    assert_eq!((ngram.max_ngram(), ngram.heads_per_ngram()), (3, 8));
    assert_eq!(ngram.rows_multiple, 512);
    assert_eq!((ngram.num_heads(), ngram.head_dim()), (16, 128));
    assert_eq!(
        table.head_rows,
        [
            10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
            10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
            10_000_303, 10_000_339,
        ]
    );
    assert_eq!(table.head_offsets[..3], [0, 10_000_019, 20_000_098]);
    assert_eq!(table.head_offsets[15], 150_002_747);
    assert_eq!(table.table_rows, 160_003_584);
    assert_eq!(
        table.multipliers,
        [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
    );
}

#[test]
fn every_published_tensor_matches_the_stored_layout() {
    let mut specs = expected_tensors(&config());
    assert_eq!(specs.len(), 1466);
    assert_eq!(HEADERS.lines().count(), specs.len());
    check_tensor_names(&specs, published_names()).expect("the names match");
    specs.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    for (spec, row) in specs.iter().zip(HEADERS.lines()) {
        let dtype = match spec.element {
            StoredElement::Float => "BF16",
            StoredElement::Int64 => "I64",
        };
        let dims = spec
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("x");
        assert_eq!(format!("{}\t{dtype}\t{dims}", spec.name), row);
    }
    assert_eq!(stored_bytes(&specs), Some(TOTAL_BYTES));
}

#[test]
fn a_byte_count_past_64_bits_is_none() {
    let integers = |planes: usize| TensorSpec {
        name: String::from("integers"),
        shape: vec![1 << 30, 1 << 30, planes],
        element: StoredElement::Int64,
        part: ModelPart::Decoder,
    };
    let half = integers(1);
    assert_eq!(stored_bytes(std::slice::from_ref(&half)), Some(1 << 63));
    assert_eq!(stored_bytes(&[half.clone(), half]), None, "the sum");
    assert_eq!(stored_bytes(&[integers(2)]), None, "one tensor");
}

#[test]
fn parts_and_integer_tensors_are_labelled() {
    let specs = expected_tensors(&config());
    let elements = |part: ModelPart| -> u64 {
        let part: Vec<_> = specs.iter().filter(|s| s.part == part).cloned().collect();
        assert!(!part.is_empty());
        stored_bytes(&part).unwrap() / 2
    };
    assert_eq!(elements(ModelPart::NgramTable), 160_003_584 * 128);
    let integers: Vec<_> = specs
        .iter()
        .filter(|spec| spec.element == StoredElement::Int64)
        .map(|spec| spec.name.rsplit('.').next().unwrap())
        .collect();
    assert_eq!(
        integers,
        [
            "layer_multipliers",
            "ngram_heads_vocab_sizes",
            "ngram_heads_offsets"
        ]
    );
}

#[test]
fn a_name_that_is_missing_unknown_or_repeated_is_reported() {
    let specs = expected_tensors(&config());
    let first = published_names().next().unwrap();
    let refusal = |names: Vec<&str>| check_tensor_names(&specs, names).unwrap_err().to_string();

    let missing = refusal(published_names().skip(1).collect());
    assert!(
        missing.contains(&format!("1 missing: {first}")),
        "{missing}"
    );
    let unknown = refusal(published_names().chain(["lm_head.bias"]).collect());
    assert!(unknown.contains("1 unknown: lm_head.bias"), "{unknown}");
    let repeated = refusal(published_names().chain([first]).collect());
    assert!(
        repeated.contains(&format!("1 repeated: {first}")),
        "{repeated}"
    );
    let none = refusal(Vec::new());
    assert!(none.contains("1466 missing: "), "{none}");
}
