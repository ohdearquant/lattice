//! The text layers on the CPU, run by `lattice-encoder-embeddinggemma2`.

use crate::checkpoint::{detect_prefix, load_bf16_tensor};
use crate::config::{EmbeddingGemma2Config, EmbeddingGemma2LayerKind, EmbeddingGemma2LayerShape};
use lattice_encoder_embeddinggemma2::{Error, TextLayers};
use lattice_inference_core::InferenceError;
use lattice_weights::f32_weights::SafetensorsFile;

/// Input rows are `[tokens, hidden]`, the scaled token embeddings or the image rows between them.
pub(super) enum TextPass {
    Encoder(TextLayers),
    /// The scalar reference of the tests, for a checkpoint of another shape than the published one.
    #[cfg(test)]
    Reference(super::tests::Reference),
}

impl TextPass {
    pub(super) fn load(
        file: &mut SafetensorsFile,
        cfg: &EmbeddingGemma2Config,
    ) -> Result<Self, InferenceError> {
        #[cfg(test)]
        if check_shape(cfg).is_err() {
            return super::tests::Reference::load(file, cfg).map(Self::Reference);
        }
        check_shape(cfg)?;
        let prefix = detect_prefix(file, cfg)?;
        TextLayers::read(|name, shape| {
            load_bf16_tensor(file, &format!("{prefix}{name}"), shape).map_err(ReadError)
        })
        .map(Self::Encoder)
        .map_err(|ReadError(error)| error)
    }

    /// The sum of the output rows in their first `width` columns. `should_cancel` is polled once
    /// at the start and before every layer.
    pub(super) fn sums(
        &self,
        rows: &[f32],
        width: usize,
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<f32>, InferenceError> {
        cancellable(should_cancel, |stop| match self {
            Self::Encoder(layers) => layers.sums(rows, width, stop).map_err(encoder_error),
            #[cfg(test)]
            Self::Reference(reference) => Ok(reference.sums(rows, width, stop)),
        })
    }

    /// Every output row, `[tokens, embedding_dim]`. Polls as [`TextPass::sums`] does, and the
    /// rows add up to the same bits.
    pub(super) fn states(
        &self,
        rows: &[f32],
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<f32>, InferenceError> {
        cancellable(should_cancel, |stop| match self {
            Self::Encoder(layers) => layers.states(rows, stop).map_err(encoder_error),
            #[cfg(test)]
            Self::Reference(reference) => Ok(reference.states(rows, stop)),
        })
    }
}

struct ReadError(InferenceError);

impl From<Error> for ReadError {
    fn from(error: Error) -> Self {
        Self(encoder_error(error))
    }
}

fn encoder_error(error: Error) -> InferenceError {
    InferenceError::Inference(format!("EmbeddingGemma 2 text encoder: {error}"))
}

fn cancellable(
    should_cancel: &mut dyn FnMut() -> bool,
    pass: impl FnOnce(&mut dyn FnMut() -> bool) -> Result<Option<Vec<f32>>, InferenceError>,
) -> Result<Vec<f32>, InferenceError> {
    if should_cancel() {
        return Err(InferenceError::Inference(
            "cancelled before the text encoder".to_string(),
        ));
    }
    let mut layer = 0usize;
    let result = pass(&mut || {
        let stop = should_cancel();
        layer += usize::from(!stop);
        stop
    })?;
    result.ok_or_else(|| InferenceError::Inference(format!("cancelled before text layer {layer}")))
}

const HIDDEN: usize = 512;
const LAYERS: usize = 24;

/// The encoder has the shape of the published checkpoint built in, so every other one is refused.
fn check_shape(cfg: &EmbeddingGemma2Config) -> Result<(), InferenceError> {
    let full = |layer: usize| layer % 6 == 5;
    let published = EmbeddingGemma2Config {
        vocab_size: cfg.vocab_size,
        bos_token_id: cfg.bos_token_id,
        eos_token_id: cfg.eos_token_id,
        hidden_size: HIDDEN,
        intermediate_size: 2048,
        num_hidden_layers: LAYERS,
        num_attention_heads: 4,
        hidden_size_per_layer_input: 512,
        embedding_dim: 768,
        rms_norm_eps: 1e-6,
        sliding_window: 512,
        layer_types: (0..LAYERS)
            .map(|layer| {
                if full(layer) {
                    EmbeddingGemma2LayerKind::Full
                } else {
                    EmbeddingGemma2LayerKind::Sliding
                }
            })
            .collect(),
        layer_shapes: (0..LAYERS)
            .map(|layer| {
                let (head_dim, num_key_value_heads) = if full(layer) { (512, 1) } else { (256, 2) };
                EmbeddingGemma2LayerShape {
                    head_dim,
                    num_key_value_heads,
                }
            })
            .collect(),
        rope_theta_sliding: 10_000.0,
        rope_theta_full: 1_000_000.0,
        embed_scale: (HIDDEN as f32).sqrt(),
    };
    if *cfg == published {
        return Ok(());
    }
    Err(InferenceError::UnsupportedModel(format!(
        "the CPU text encoder runs the published EmbeddingGemma 2 shape only, got {cfg:?}"
    )))
}

#[cfg(test)]
#[test]
fn only_the_published_shape_is_taken() {
    let json = |ff: usize, theta: f64| {
        let layers: Vec<&str> = (0..LAYERS)
            .map(|layer| {
                if layer % 6 == 5 {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();
        let wide: serde_json::Map<String, serde_json::Value> = [5, 11, 17, 23]
            .map(|layer: usize| {
                let shape = serde_json::json!({"head_dim": 512, "num_key_value_heads": 1});
                (layer.to_string(), shape)
            })
            .into_iter()
            .collect();
        serde_json::json!({
            "vocab_size": 262_144, "hidden_size": 512, "intermediate_size": ff,
            "num_hidden_layers": LAYERS, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 256, "hidden_size_per_layer_input": 512, "embedding_dim": 768,
            "rms_norm_eps": 1e-6, "sliding_window": 512, "layer_types": layers,
            "hidden_activation": "gelu_pytorch_tanh", "per_layer_config": wide,
            "rope_parameters": {
                "full_attention": {"rope_theta": theta, "rope_type": "default"},
                "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"}
            }
        })
        .to_string()
    };
    let check = |json: String| {
        check_shape(&EmbeddingGemma2Config::from_config_json_str(&json).expect("valid config"))
    };
    check(json(2048, 1e6)).expect("the published shape");
    for other in [json(1024, 1e6), json(2048, 1e5)] {
        assert!(matches!(
            check(other),
            Err(InferenceError::UnsupportedModel(_))
        ));
    }
}
