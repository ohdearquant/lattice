use std::path::Path;

pub(super) fn write_shard(path: &Path, seed: f32) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, n) in [
        ("embed_tokens.weight", vec![6, 32], 192usize),
        ("norm.weight", vec![32], 32usize),
    ] {
        let start = data.len();
        for i in 0..n {
            let value = if name == "norm.weight" {
                1.0 + seed * 0.01
            } else {
                ((i % 17) as f32 - 8.0) * 0.03 + seed * 0.02
            };
            data.extend_from_slice(&value.to_le_bytes());
        }
        header.insert(
            name.into(),
            serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,data.len()]}),
        );
    }
    let mut json = serde_json::to_vec(&header).unwrap();
    while !json.len().is_multiple_of(8) {
        json.push(b' ');
    }
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&json);
    file.extend_from_slice(&data);
    std::fs::write(path, file).unwrap();
}

pub(super) fn checkpoint(dir: &Path, swapped: bool) {
    std::fs::write(dir.join("config.json"), br#"{"vocab_size":6,"hidden_size":32,"num_hidden_layers":0,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":32,"intermediate_size":32,"max_position_embeddings":8}"#).unwrap();
    std::fs::write(
        dir.join("vocab.txt"),
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\n",
    )
    .unwrap();
    std::fs::write(dir.join("inference_config.json"), br#"{"eos_token_id":3}"#).unwrap();
    write_shard(&dir.join("a.safetensors"), 1.0);
    write_shard(&dir.join("b.safetensors"), 2.0);
    let (a, b) = if swapped {
        ("b.safetensors", "a.safetensors")
    } else {
        ("a.safetensors", "b.safetensors")
    };
    let index = serde_json::json!({"weight_map":{"embed_tokens.weight":a,"norm.weight":b}});
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();
}
