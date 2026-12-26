//! The published Qwen4-35B-A3B configuration and tensor names.

use lattice_model_qwen4::{
    MixerKind, ModelPart, OutputGate, Qwen4Config, StoredElement, TensorSpec, check_tensor_names,
    expected_tensors, stored_bytes,
};

const CONFIG: &str = include_str!("fixtures/qwen4_35b_a3b_config.json");
const NAMES: &str = include_str!("fixtures/qwen4_35b_a3b_tensor_names.txt");
/// `metadata.total_size` of the published safetensors index.
const TOTAL_BYTES: u64 = 113_646_523_896;

fn config() -> Qwen4Config {
    Qwen4Config::from_json(CONFIG).expect("the published config is accepted")
}

fn shape_of<'a>(specs: &'a [TensorSpec], name: &str) -> &'a [usize] {
    &specs
        .iter()
        .find(|spec| spec.name == name)
        .unwrap_or_else(|| panic!("{name} is listed"))
        .shape
}

#[test]
fn the_published_config_describes_the_text_decoder() {
    let text = config().text;
    assert_eq!(text.layers.len(), 40);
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
    let ngram = text.ngram.expect("an n-gram table");
    assert_eq!(
        ngram.layer, 1,
        "the config counts layers from one and names layer 2"
    );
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
fn every_published_tensor_is_listed_once_and_the_sizes_add_up() {
    let specs = expected_tensors(&config());
    assert_eq!(specs.len(), 1466);
    check_tensor_names(&specs, NAMES.lines()).expect("the names match");
    assert_eq!(stored_bytes(&specs), Some(TOTAL_BYTES));
}

#[test]
fn a_byte_count_past_64_bits_is_none() {
    let integers = |len: usize| TensorSpec {
        name: String::from("integers"),
        shape: vec![len],
        element: StoredElement::Int64,
        part: ModelPart::Decoder,
    };
    let half = integers(1 << 60);
    assert_eq!(stored_bytes(std::slice::from_ref(&half)), Some(1 << 63));
    assert_eq!(stored_bytes(&[half.clone(), half]), None, "the sum");
    assert_eq!(stored_bytes(&[integers(1 << 61)]), None, "one tensor");
}

#[test]
fn shapes_follow_the_stored_layout() {
    let specs = expected_tensors(&config());
    let layer = "model.language_model.layers";
    for (name, shape) in [
        ("0.linear_attn.in_proj_qkv.weight", vec![8192, 2048]),
        ("0.linear_attn.conv1d.weight", vec![8192, 1, 4]),
        ("3.self_attn.q_proj.weight", vec![8192, 2048]),
        ("3.self_attn.indexer.index_qk_proj.weight", vec![640, 2048]),
        ("39.mlp.experts.gate_up_proj", vec![256, 1024, 2048]),
        ("39.mlp.experts.down_proj", vec![256, 2048, 512]),
        (
            "7.attn_hyper_connection.input_mix_weight_down.weight",
            vec![256, 8192],
        ),
        (
            "1.ple.ple_embedding.ngram_embedding.shard_127.weight",
            vec![1_250_028, 128],
        ),
    ] {
        assert_eq!(
            shape_of(&specs, &format!("{layer}.{name}")),
            shape,
            "{name}"
        );
    }
    assert_eq!(shape_of(&specs, "mtp.pre_fc_norm_hidden.weight"), [8192]);
    assert_eq!(shape_of(&specs, "mtp.pre_fc_norm_embedding.weight"), [2048]);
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
    let first = NAMES.lines().next().unwrap();
    let refusal = |names: Vec<&str>| check_tensor_names(&specs, names).unwrap_err().to_string();

    let missing = refusal(NAMES.lines().skip(1).collect());
    assert!(
        missing.contains(&format!("1 missing: {first}")),
        "{missing}"
    );
    let unknown = refusal(NAMES.lines().chain(["lm_head.bias"]).collect());
    assert!(unknown.contains("1 unknown: lm_head.bias"), "{unknown}");
    let repeated = refusal(NAMES.lines().chain([first]).collect());
    assert!(
        repeated.contains(&format!("1 repeated: {first}")),
        "{repeated}"
    );
    let none = refusal(Vec::new());
    assert!(none.contains("1466 missing: "), "{none}");
}
