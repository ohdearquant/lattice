use lattice_encoder_e5_small::Tokenizer;
use lattice_encoder_e5_small::write::{self, Dense, Layer, Parts};
use lattice_model_bert::bert::{infer_config_from_safetensors, weight_loading::load_weights};
use lattice_tokenizer::sentencepiece::{EncoderTables, SentencePieceTokenizer};
use lattice_weights::{
    SafetensorsFile, Tensor1D, Tensor2D, TransformerLayerWeights, consumed::WeightDigestMode,
};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

fn tokenizer(t: &EncoderTables) -> Tokenizer<'_> {
    Tokenizer {
        units: &t.units,
        pool: &t.pool,
        classes: &t.classes,
        child_start: &t.child_start,
        edge_byte: &t.edge_byte,
        edge_child: &t.edge_child,
        terminal: &t.terminal,
        scores: &t.scores,
        added: &t.added,
        min_score: t.min_score,
        bos: t.bos,
        eos: t.eos,
        unk: t.unk,
    }
}

fn layer<'a>(l: &TransformerLayerWeights<'a>) -> Layer<'a> {
    let dense = |weight: Tensor2D<'a>, bias: Tensor1D<'a>| Dense {
        weight: weight.data,
        bias: bias.data,
    };
    Layer {
        query: dense(l.query_weight, l.query_bias),
        key: dense(l.key_weight, l.key_bias),
        value: dense(l.value_weight, l.value_bias),
        output: dense(l.attn_output_weight, l.attn_output_bias),
        up: dense(l.ffn_intermediate_weight, l.ffn_intermediate_bias),
        down: dense(l.ffn_output_weight, l.ffn_output_bias),
        attention_norm: [l.attn_layer_norm_weight.data, l.attn_layer_norm_bias.data],
        output_norm: [l.ffn_layer_norm_weight.data, l.ffn_layer_norm_bias.data],
    }
}

pub(super) fn convert(
    dir: &Path,
    output: &Path,
    revision: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    const LIMIT: usize = 512;
    if revision.is_empty()
        || revision
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return Err("revision must be one nonempty word".into());
    }
    if output.try_exists()? {
        return Err(format!("output already exists: {}", output.display()).into());
    }

    let (tables, vocab, hash) = {
        let json = fs::read_to_string(dir.join("tokenizer.json"))?;
        let hash = Sha256::digest(json.as_bytes());
        let model = SentencePieceTokenizer::from_tokenizer_json_str(&json)?.with_max_seq_len(LIMIT);
        (model.encoder_tables()?, model.vocab_size(), hash)
    };
    let (file, report) = SafetensorsFile::open_with_report(
        &dir.join("model.safetensors"),
        "model.safetensors",
        WeightDigestMode::Full,
        &mut |_| {},
    )?;
    let weights = report.content_digest().ok_or("missing weight digest")?;
    let sources = format!(
        "model.safetensors sha256={}\ntokenizer.json sha256={}",
        lattice_inference_core::hex_lower(&weights),
        lattice_inference_core::hex_lower(&hash)
    );

    let config = infer_config_from_safetensors(&file)?;
    let width = config.hidden_size;
    let w = load_weights(&file, config.num_hidden_layers, width)?;
    if w.word_embeddings.rows < vocab {
        return Err("word embeddings do not cover tokenizer ids".into());
    }
    if w.position_embeddings.rows < LIMIT {
        return Err("need at least 512 position rows".into());
    }
    let type_zero = &w.token_type_embeddings.data[..width];
    let positions: Vec<_> = w.position_embeddings.data[..LIMIT * width]
        .iter()
        .zip(type_zero.iter().cycle())
        .map(|(&p, &t)| p + t)
        .collect();
    let space = format!("multilingual-e5-small@{revision} mean l2 {width} f32 v1");
    let parts = Parts {
        space: &space,
        sources: &sources,
        query_prefix: "query: ",
        passage_prefix: "passage: ",
        width,
        heads: config.num_attention_heads,
        feed_forward: config.intermediate_size,
        eps: config.layer_norm_eps,
        words: w.word_embeddings.data,
        positions: &positions,
        embedding_norm: [
            w.embedding_layer_norm_weight.data,
            w.embedding_layer_norm_bias.data,
        ],
        layers: w.layers.iter().map(layer).collect(),
        tokenizer: tokenizer(&tables),
    };
    let parent = output
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut out = BufWriter::new(tmp.as_file_mut());
        write::write(&parts, &mut out)?;
        out.flush()?;
    }
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(output).map_err(|err| err.error)?;
    Ok(())
}
