use super::{
    EmbeddingModel, EmbeddingSpaceDescriptor, EmbeddingSpaceIdentity, IdentityMode,
    digest_descriptor, identity_from_descriptor,
};
use lattice_arch::embedding_space::PolicyValue;
use lattice_model_bert::BertModel;
use lattice_weights::consumed::WeightDigestMode;

pub(in crate::service::native) const fn weight_mode(mode: IdentityMode) -> WeightDigestMode {
    match mode {
        IdentityMode::Full => WeightDigestMode::Full,
        IdentityMode::Header => WeightDigestMode::Header,
    }
}

const _: () = {
    assert!(IdentityMode::Header.tag() == 0);
    assert!(IdentityMode::Full.tag() == 1);
    assert!(matches!(
        weight_mode(IdentityMode::Full),
        WeightDigestMode::Full
    ));
    assert!(matches!(
        weight_mode(IdentityMode::Header),
        WeightDigestMode::Header
    ));
};

pub(super) fn descriptor(
    model: &BertModel,
    mode: IdentityMode,
) -> Option<EmbeddingSpaceDescriptor> {
    let family = EmbeddingModel::BgeSmallEnV15;
    model.embedding_space_descriptor(
        mode,
        "bge-small-native-v1",
        Some((
            family.query_instruction().unwrap_or_default(),
            family.document_instruction().unwrap_or_default(),
        )),
    )
}

pub(in crate::service::native) fn identify(
    model: &BertModel,
    mode: IdentityMode,
) -> std::result::Result<EmbeddingSpaceIdentity, String> {
    digest_descriptor(descriptor(model, mode))
}

#[cfg(any(test, all(feature = "wasm", target_arch = "wasm32")))]
pub(crate) fn identify_bytes(
    model: &BertModel,
) -> std::result::Result<EmbeddingSpaceIdentity, String> {
    digest_descriptor(model.embedding_space_descriptor(
        IdentityMode::Full,
        "bert-bytes-generic-v1",
        None,
    ))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BertFamilyGroup {
    Bge,
    E5,
    MiniLm,
}

pub(super) fn bert_family_recipe(
    family: EmbeddingModel,
) -> Option<(BertFamilyGroup, &'static str, bool)> {
    match family {
        EmbeddingModel::BgeBaseEnV15 => Some((BertFamilyGroup::Bge, "bge-base-native-v1", false)),
        EmbeddingModel::BgeLargeEnV15 => Some((BertFamilyGroup::Bge, "bge-large-native-v1", false)),
        EmbeddingModel::MultilingualE5Small => {
            Some((BertFamilyGroup::E5, "multilingual-e5-small-native-v1", true))
        }
        EmbeddingModel::MultilingualE5Base => {
            Some((BertFamilyGroup::E5, "multilingual-e5-base-native-v2", true))
        }
        EmbeddingModel::AllMiniLmL6V2 => {
            Some((BertFamilyGroup::MiniLm, "all-minilm-l6-v2-native-v2", true))
        }
        EmbeddingModel::ParaphraseMultilingualMiniLmL12V2 => Some((
            BertFamilyGroup::MiniLm,
            "paraphrase-multilingual-minilm-l12-v2-native-v2",
            true,
        )),
        _ => None,
    }
}

pub(in crate::service::native) fn identify_bge_variant(
    model: &BertModel,
    mode: IdentityMode,
    family: EmbeddingModel,
) -> std::result::Result<EmbeddingSpaceIdentity, String> {
    identity_from_descriptor(mode, || Ok(bge_variant_descriptor(model, mode, family)))
}

pub(super) fn bge_variant_descriptor(
    model: &BertModel,
    mode: IdentityMode,
    family: EmbeddingModel,
) -> Option<EmbeddingSpaceDescriptor> {
    let (group, domain, role_policy) = bert_family_recipe(family)?;
    if group != BertFamilyGroup::Bge {
        return None;
    }
    debug_assert!(!role_policy);
    let mut descriptor = descriptor(model, mode)?;
    descriptor.producer_family = domain.into();
    Some(descriptor)
}

pub(in crate::service::native) fn identify_e5(
    model: &BertModel,
    mode: IdentityMode,
    family: EmbeddingModel,
) -> std::result::Result<EmbeddingSpaceIdentity, String> {
    identity_from_descriptor(mode, || e5_descriptor(model, mode, family))
}

pub(super) fn e5_descriptor(
    model: &BertModel,
    mode: IdentityMode,
    family: EmbeddingModel,
) -> std::result::Result<Option<EmbeddingSpaceDescriptor>, String> {
    bert_family_descriptor(model, mode, family, BertFamilyGroup::E5)
}

pub(in crate::service::native) fn identify_minilm(
    model: &BertModel,
    mode: IdentityMode,
    family: EmbeddingModel,
) -> std::result::Result<EmbeddingSpaceIdentity, String> {
    identity_from_descriptor(mode, || minilm_descriptor(model, mode, family))
}

pub(super) fn minilm_descriptor(
    model: &BertModel,
    mode: IdentityMode,
    family: EmbeddingModel,
) -> std::result::Result<Option<EmbeddingSpaceDescriptor>, String> {
    bert_family_descriptor(model, mode, family, BertFamilyGroup::MiniLm)
}

pub(super) fn bert_family_descriptor(
    model: &BertModel,
    mode: IdentityMode,
    family: EmbeddingModel,
    expected: BertFamilyGroup,
) -> std::result::Result<Option<EmbeddingSpaceDescriptor>, String> {
    let Some((group, domain, role_policy)) = bert_family_recipe(family) else {
        return Ok(None);
    };
    if group != expected {
        return Ok(None);
    }
    let Some(mut descriptor) = descriptor(model, mode) else {
        return Ok(None);
    };
    descriptor.producer_family = domain.into();
    if role_policy {
        set_role_policy(&mut descriptor, family)?;
    }
    Ok(Some(descriptor))
}

pub(super) fn set_role_policy(
    descriptor: &mut EmbeddingSpaceDescriptor,
    family: EmbeddingModel,
) -> std::result::Result<(), String> {
    for (key, value) in [
        ("role.query", family.query_instruction().unwrap_or("")),
        ("role.passage", family.document_instruction().unwrap_or("")),
    ] {
        let entry = descriptor
            .policy
            .iter_mut()
            .find(|entry| entry.key == key)
            .ok_or_else(|| format!("embedding identity missing {key} policy"))?;
        entry.value = PolicyValue::String(value.into());
    }
    Ok(())
}
