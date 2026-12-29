use super::*;

const VOCAB: &str = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\nfoo\nbar\n";
const VOCAB_SIZE: usize = 9;
const MAX_POSITIONS: usize = 512;

/// A checkpoint with real encoder widths and random weights, so every projection runs at the
/// shape a released model uses.
pub(super) fn checkpoint(
    layers: usize,
    hidden: usize,
    heads: usize,
    intermediate: usize,
) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("vocab.txt"), VOCAB).unwrap();
    fs::write(
        dir.path().join("config.json"),
        serde_json::json!({
            "vocab_size": VOCAB_SIZE, "hidden_size": hidden, "num_hidden_layers": layers,
            "num_attention_heads": heads, "intermediate_size": intermediate,
            "max_position_embeddings": MAX_POSITIONS, "type_vocab_size": 2,
            "layer_norm_eps": 1e-12
        })
        .to_string(),
    )
    .unwrap();
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut state = 0x2545_f491u32;
    let mut add = |name: &str, shape: &[usize], fill: Option<f32>| {
        let start = payload.len();
        let len: usize = shape.iter().product();
        for _ in 0..len {
            let value = fill.unwrap_or_else(|| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state as f32 / u32::MAX as f32) * 0.08 - 0.04
            });
            payload.extend_from_slice(&value.to_le_bytes());
        }
        header.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()]
            }),
        );
    };
    add(
        "embeddings.word_embeddings.weight",
        &[VOCAB_SIZE, hidden],
        None,
    );
    add(
        "embeddings.position_embeddings.weight",
        &[MAX_POSITIONS, hidden],
        None,
    );
    add(
        "embeddings.token_type_embeddings.weight",
        &[2, hidden],
        None,
    );
    add("embeddings.LayerNorm.weight", &[hidden], Some(1.0));
    add("embeddings.LayerNorm.bias", &[hidden], None);
    for layer in 0..layers {
        for (name, out, inp) in [
            ("attention.self.query", hidden, hidden),
            ("attention.self.key", hidden, hidden),
            ("attention.self.value", hidden, hidden),
            ("attention.output.dense", hidden, hidden),
            ("intermediate.dense", intermediate, hidden),
            ("output.dense", hidden, intermediate),
        ] {
            add(
                &format!("encoder.layer.{layer}.{name}.weight"),
                &[out, inp],
                None,
            );
            add(&format!("encoder.layer.{layer}.{name}.bias"), &[out], None);
        }
        for name in ["attention.output.LayerNorm", "output.LayerNorm"] {
            add(
                &format!("encoder.layer.{layer}.{name}.weight"),
                &[hidden],
                Some(1.0),
            );
            add(
                &format!("encoder.layer.{layer}.{name}.bias"),
                &[hidden],
                None,
            );
        }
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
    dir
}

fn ids(len: usize, offset: usize) -> Vec<u32> {
    (0..len)
        .map(|i| ((i * 5 + offset) % VOCAB_SIZE) as u32)
        .collect()
}

pub(super) fn single(model: &BertModel, rows: usize, hook: &dyn LoraHook) -> Vec<f32> {
    let config = model.config();
    let mut buffers = AttentionBuffers::new(
        rows,
        config.hidden_size,
        config.num_attention_heads,
        config.intermediate_size,
    );
    model.forward_with_hook(
        &ids(rows, 2),
        &vec![1; rows],
        &vec![0; rows],
        &mut buffers,
        hook,
    )
}

/// Packs sequences whose lengths sum to `rows`, so the batched kernels multiply `rows` rows.
pub(super) fn packed(model: &BertModel, rows: usize, hook: &dyn LoraHook) -> Vec<f32> {
    let lengths: Vec<usize> = if rows >= 4 {
        vec![1, rows / 4, rows - 1 - rows / 4]
    } else {
        vec![rows]
    };
    let mut cu_seqlens = vec![0];
    let mut input_ids = Vec::new();
    for (b, len) in lengths.iter().enumerate() {
        input_ids.extend(ids(*len, b));
        cu_seqlens.push(input_ids.len());
    }
    assert_eq!(input_ids.len(), rows);
    model.forward_batch(&input_ids, &vec![0; rows], &cu_seqlens, hook)
}

pub(super) fn assert_same_bits(case: &str, want: &[f32], got: &[f32]) {
    assert_eq!(want.len(), got.len(), "{case}");
    let mismatches = want
        .iter()
        .zip(got)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        mismatches,
        0,
        "{case}: {mismatches} of {} values differ",
        want.len()
    );
    assert!(want.iter().all(|value| value.is_finite()), "{case}");
}

fn assert_owned_copies_match_mapped(
    layers: usize,
    hidden: usize,
    heads: usize,
    intermediate: usize,
) {
    let dir = checkpoint(layers, hidden, heads, intermediate);
    let mapped = BertModel::from_directory(dir.path()).unwrap();
    let owned = BertModel::from_directory(dir.path())
        .unwrap()
        .with_owned_projection_weights();
    assert_eq!(
        owned.projection_copies.len(),
        if cfg!(target_os = "macos") { layers } else { 0 }
    );
    for rows in [2usize, 16, 128, 512] {
        assert_same_bits(
            &format!("{hidden}-wide single sequence, {rows} rows"),
            &single(&mapped, rows, &NoopLoraHook),
            &single(&owned, rows, &NoopLoraHook),
        );
        assert_same_bits(
            &format!("{hidden}-wide packed batch, {rows} rows"),
            &packed(&mapped, rows, &NoopLoraHook),
            &packed(&owned, rows, &NoopLoraHook),
        );
    }
}

#[test]
fn owned_projection_weights_give_the_same_bits_at_384_wide() {
    assert_owned_copies_match_mapped(2, 384, 12, 1536);
}

#[test]
fn owned_projection_weights_give_the_same_bits_at_768_wide() {
    assert_owned_copies_match_mapped(1, 768, 12, 3072);
}

fn fused_qkv_bytes(config: &BertConfig) -> usize {
    let hidden = config.hidden_size;
    config.num_hidden_layers * (3 * hidden * hidden + 3 * hidden) * 4
}

fn projection_copy_bytes(config: &BertConfig) -> usize {
    let (hidden, intermediate) = (config.hidden_size, config.intermediate_size);
    config.num_hidden_layers * (hidden * hidden + 2 * hidden * intermediate) * 4
}

#[test]
fn owned_weight_bytes_are_unchanged_unless_the_copies_are_asked_for() {
    let dir = checkpoint(2, 384, 12, 1536);
    let model = BertModel::from_directory(dir.path()).unwrap();
    let config = model.config().clone();
    assert!(model.projection_copies.is_empty());
    assert_eq!(model.owned_weight_bytes(), fused_qkv_bytes(&config));

    let model = model.with_owned_projection_weights();
    let added = if cfg!(target_os = "macos") {
        projection_copy_bytes(&config)
    } else {
        0
    };
    assert_eq!(model.owned_weight_bytes(), fused_qkv_bytes(&config) + added);

    let model = model.with_owned_projection_weights();
    assert_eq!(model.owned_weight_bytes(), fused_qkv_bytes(&config) + added);
}

#[test]
fn owned_copies_serve_only_products_of_at_most_16_rows() {
    let dir = checkpoint(1, 384, 12, 1536);
    let model = BertModel::from_directory(dir.path())
        .unwrap()
        .with_owned_projection_weights();
    for rows in [1usize, 2, 16] {
        assert_eq!(
            model.projection_copies_for(0, rows).is_some(),
            cfg!(target_os = "macos"),
            "{rows} rows"
        );
    }
    for rows in [17usize, 32, 512] {
        assert!(
            model.projection_copies_for(0, rows).is_none(),
            "{rows} rows"
        );
    }
}

#[test]
fn documented_copy_sizes_match_the_presets() {
    let megabytes = |config: &BertConfig| projection_copy_bytes(config) as f64 / 1e6;
    assert_eq!(projection_copy_bytes(&BertConfig::bge_small()), 63_700_992);
    assert_eq!(megabytes(&BertConfig::bge_small()).round(), 64.0);
    assert_eq!(projection_copy_bytes(&BertConfig::bge_base()), 254_803_968);
    assert_eq!(megabytes(&BertConfig::bge_base()).round(), 255.0);
}
