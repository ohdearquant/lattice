//! Loading of the BERT family: BGE, multilingual E5 and MiniLM.

use super::identity::{self, EmbeddingSpaceIdentity, IdentityMode};
use super::{LoadPolicy, LoadedModel};
use crate::model::{EmbeddingModel, ModelConfig};
use lattice_inference_core::info;
use lattice_model_bert::BertModel;
use std::sync::Arc;

pub(super) fn load(
    model_config: ModelConfig,
    policy: LoadPolicy,
    directory: Option<&std::path::Path>,
) -> std::result::Result<LoadedModel, String> {
    let mode = policy.mode;
    load_with_acquisition(
        model_config,
        policy,
        |model_name| {
            if identity::identity_family(model_config.model) == identity::IdentityFamily::BertSmall
            {
                let mode = identity::weight_mode(mode);
                match directory {
                    Some(dir) => BertModel::from_directory_with_digest_mode(dir, mode, &mut |_| {}),
                    None => BertModel::from_pretrained_with_digest_mode(model_name, mode),
                }
                .map_err(|e| e.to_string())
            } else if identity::identity_family(model_config.model)
                == identity::IdentityFamily::BertFull
            {
                match (mode, directory) {
                    (IdentityMode::Full, Some(dir)) => BertModel::from_directory_with_digest_mode(
                        dir,
                        identity::weight_mode(mode),
                        &mut |_| {},
                    ),
                    (IdentityMode::Full, None) => BertModel::from_pretrained_with_digest_mode(
                        model_name,
                        identity::weight_mode(mode),
                    ),
                    (IdentityMode::Header, Some(dir)) => BertModel::from_directory(dir),
                    (IdentityMode::Header, None) => BertModel::from_pretrained(model_name),
                }
                .map_err(|e| e.to_string())
            } else {
                BertModel::from_pretrained(model_name).map_err(|e| e.to_string())
            }
        },
        identity::identify,
    )
}

/// `max_seq_length` of the paraphrase-multilingual-MiniLM-L12-v2 sentence-transformers
/// configuration. Its native identity names vectors of inputs truncated at this length, so
/// a change here changes the vectors and needs a new identity version.
const PARAPHRASE_MULTILINGUAL_REFERENCE_INPUT_LIMIT: usize = 128;

/// `max_seq_length` of the all-MiniLM-L6-v2 sentence-transformers configuration, below the
/// model's 512 positions. Its native identity names vectors of inputs truncated at this
/// length, so a change here changes the vectors and needs a new identity version.
const ALL_MINILM_L6_V2_REFERENCE_INPUT_LIMIT: usize = 256;

/// Input length limit of the model's reference implementation where it is below the
/// limit the native tokenizer loads with. A longer input is truncated to it.
pub(super) fn reference_input_limit(model: EmbeddingModel) -> Option<usize> {
    match model {
        EmbeddingModel::ParaphraseMultilingualMiniLmL12V2 => {
            Some(PARAPHRASE_MULTILINGUAL_REFERENCE_INPUT_LIMIT)
        }
        EmbeddingModel::AllMiniLmL6V2 => Some(ALL_MINILM_L6_V2_REFERENCE_INPUT_LIMIT),
        _ => None,
    }
}

pub(super) fn load_with_acquisition(
    model_config: ModelConfig,
    policy: impl Into<LoadPolicy>,
    acquire_bert: impl FnOnce(&str) -> std::result::Result<BertModel, String>,
    identify: impl FnOnce(
        &BertModel,
        IdentityMode,
    ) -> std::result::Result<EmbeddingSpaceIdentity, String>,
) -> std::result::Result<LoadedModel, String> {
    let policy = policy.into();
    let mode = policy.mode;
    match model_config.model {
        EmbeddingModel::BgeSmallEnV15
        | EmbeddingModel::BgeBaseEnV15
        | EmbeddingModel::BgeLargeEnV15
        | EmbeddingModel::MultilingualE5Small
        | EmbeddingModel::MultilingualE5Base
        | EmbeddingModel::AllMiniLmL6V2
        | EmbeddingModel::ParaphraseMultilingualMiniLmL12V2 => {
            let model_name = model_config.model.to_string();
            info!(model = %model_name, "loading native BERT embedding model");
            let mut bert = acquire_bert(&model_name)?;
            if policy.ordered_l2 {
                bert = bert.with_ordered_l2();
            }
            // Route each model family through its correct pooling strategy.
            // BGE uses CLS pooling; E5 and MiniLM use mean pooling.
            if let Some(pooling) = model_config.model.bert_pooling() {
                bert.set_pooling(pooling);
            }
            if let Some(limit) = reference_input_limit(model_config.model) {
                bert.limit_input_tokens(limit).map_err(|e| e.to_string())?;
            }
            let identity = match model_config.model {
                EmbeddingModel::BgeSmallEnV15 => identify(&bert, mode),
                EmbeddingModel::BgeBaseEnV15 | EmbeddingModel::BgeLargeEnV15 => {
                    identity::identify_bge_variant(&bert, mode, model_config.model)
                }
                EmbeddingModel::MultilingualE5Small | EmbeddingModel::MultilingualE5Base => {
                    identity::identify_e5(&bert, mode, model_config.model)
                }
                EmbeddingModel::AllMiniLmL6V2
                | EmbeddingModel::ParaphraseMultilingualMiniLmL12V2 => {
                    identity::identify_minilm(&bert, mode, model_config.model)
                }
                _ => Ok(EmbeddingSpaceIdentity::Unavailable),
            };
            Ok(LoadedModel::Bert {
                model: Arc::new(bert),
                identity,
            })
        }
        other => Err(format!("unsupported model: {other:?}")),
    }
}
