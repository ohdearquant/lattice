use super::super::EmbeddingService;
use super::super::bert::{load_with_acquisition, reference_input_limit};
use super::bert::{
    bert_family_recipe, bge_variant_descriptor, descriptor, e5_descriptor, identify_bytes,
    minilm_descriptor, set_role_policy,
};
use super::*;
use lattice_arch::embedding_space::{Artifact, ArtifactRole, PolicyEntry, PolicyValue};
use lattice_model_bert::BertModel;
use lattice_weights::consumed::{DigestKind, DigestRequest, WeightDigestMode};
use std::path::Path;

mod codec;
mod families;
mod load;
mod tokenizer;

#[test]
fn every_embedding_model_has_the_expected_identity_family() {
    use EmbeddingModel::*;
    use IdentityFamily::*;
    for (model, expected) in [
        (BgeSmallEnV15, BertSmall),
        (BgeBaseEnV15, BertFull),
        (BgeLargeEnV15, BertFull),
        (MultilingualE5Small, BertFull),
        (MultilingualE5Base, BertFull),
        (AllMiniLmL6V2, BertFull),
        (ParaphraseMultilingualMiniLmL12V2, BertFull),
        (Qwen3Embedding0_6B, Qwen),
        (Qwen3Embedding4B, Qwen),
        (EmbeddingGemma2, Gemma),
        (TextEmbedding3Small, Unavailable),
    ] {
        assert_eq!(identity_family(model), expected, "{model:?}");
    }
}

#[test]
fn every_bert_pooling_variant_has_a_distinct_identity_name() {
    use lattice_compute::pool::BertPooling;
    for (i, pooling) in BertPooling::ALL.iter().enumerate() {
        assert!(
            BertPooling::ALL[..i]
                .iter()
                .all(|other| other.name() != pooling.name()),
            "{pooling:?} shares its identity name with an earlier variant"
        );
    }
    assert_eq!(BertPooling::Mean.name(), "mean");
    assert_eq!(BertPooling::CLS.name(), "cls");
}

fn hash(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
fn expected_id(mode: IdentityMode, bytes: &[u8]) -> String {
    let prefix = match mode {
        IdentityMode::Full => "lattice-embedding-space:v1:full:sha256:",
        IdentityMode::Header => "lattice-embedding-space:v1:header:sha256:",
    };
    format!("{prefix}{}", hex(&hash(bytes)))
}
fn actual_id(descriptor: &EmbeddingSpaceDescriptor) -> String {
    KnownEmbeddingSpaceId::from_digest(
        descriptor.mode,
        hash(&descriptor.canonical_bytes().unwrap()),
    )
    .to_string()
}
fn known(identity: &EmbeddingSpaceIdentity) -> String {
    match identity {
        EmbeddingSpaceIdentity::Known(id) => id.to_string(),
        EmbeddingSpaceIdentity::Unavailable => panic!("expected a known successful-load recipe"),
    }
}

// Test-only oracle receives frozen input bytes and independently typed value bytes.
fn frame(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}
fn oracle(
    mode: IdentityMode,
    revision: &str,
    family: &str,
    mut artifacts: Vec<(u8, String, u64, [u8; 32])>,
    mut policy: Vec<(String, Vec<u8>)>,
) -> Vec<u8> {
    let mut out = b"LATTICE_EMBED_SPACE\0\x01\0".to_vec();
    out.push(match mode {
        IdentityMode::Header => 0,
        IdentityMode::Full => 1,
    });
    frame(&mut out, revision.as_bytes());
    frame(&mut out, family.as_bytes());
    artifacts.sort_by(|a, b| (a.0, a.1.as_bytes()).cmp(&(b.0, b.1.as_bytes())));
    out.extend_from_slice(&(artifacts.len() as u32).to_le_bytes());
    for (role, name, size, digest) in artifacts {
        out.push(role);
        frame(&mut out, name.as_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&digest);
    }
    policy.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    out.extend_from_slice(&(policy.len() as u32).to_le_bytes());
    for (name, value) in policy {
        frame(&mut out, name.as_bytes());
        out.extend_from_slice(&value);
    }
    out
}
fn string(value: &str) -> Vec<u8> {
    let mut bytes = vec![3];
    frame(&mut bytes, value.as_bytes());
    bytes
}
fn unsigned(value: u64) -> Vec<u8> {
    let mut bytes = vec![1];
    bytes.extend_from_slice(&value.to_le_bytes());
    bytes
}
fn boolean(value: bool) -> Vec<u8> {
    vec![0, u8::from(value)]
}
fn float32(value: f32) -> Vec<u8> {
    let mut bytes = vec![5];
    bytes.extend_from_slice(&value.to_le_bytes());
    bytes
}

enum ExpectedFamily<'a> {
    Bge(&'a str),
    E5(&'a str),
    MiniLm(&'a str),
    Bytes,
}

#[derive(Clone)]
struct Inputs {
    config: Vec<u8>,
    tokenizer: Vec<u8>,
    cap: Vec<u8>,
    weights: Vec<u8>,
    header: Vec<u8>,
}
impl Inputs {
    fn new(changed_data: bool, header_padding: usize) -> Self {
        let config = br#"{"vocab_size":6,"hidden_size":4,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":6,"max_position_embeddings":8,"type_vocab_size":2,"layer_norm_eps":0.00001}"#.to_vec();
        let tokenizer=br#"{"model":{"type":"WordPiece","vocab":{"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"[MASK]":4,"hello":5}}}"#.to_vec();
        let cap = br#"{"model_max_length":8}"#.to_vec();
        let mut tensors: Vec<(String, Vec<usize>)> = vec![
            ("embeddings.word_embeddings.weight".into(), vec![6, 4]),
            ("embeddings.position_embeddings.weight".into(), vec![8, 4]),
            ("embeddings.token_type_embeddings.weight".into(), vec![2, 4]),
            ("embeddings.LayerNorm.weight".into(), vec![4]),
            ("embeddings.LayerNorm.bias".into(), vec![4]),
        ];
        for name in [
            "attention.self.query",
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
        ] {
            tensors.push((format!("encoder.layer.0.{name}.weight"), vec![4, 4]));
            tensors.push((format!("encoder.layer.0.{name}.bias"), vec![4]));
        }
        for name in ["attention.output.LayerNorm", "output.LayerNorm"] {
            tensors.push((format!("encoder.layer.0.{name}.weight"), vec![4]));
            tensors.push((format!("encoder.layer.0.{name}.bias"), vec![4]));
        }
        tensors.extend([
            (
                "encoder.layer.0.intermediate.dense.weight".into(),
                vec![6, 4],
            ),
            ("encoder.layer.0.intermediate.dense.bias".into(), vec![6]),
            ("encoder.layer.0.output.dense.weight".into(), vec![4, 6]),
            ("encoder.layer.0.output.dense.bias".into(), vec![4]),
        ]);
        let mut metadata = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape) in tensors {
            let start = payload.len();
            for index in 0..shape.iter().product::<usize>() {
                let mut value = if name.ends_with("LayerNorm.weight") {
                    1.0
                } else if name.ends_with(".bias") {
                    0.0
                } else {
                    ((index * 7 + 3) % 17) as f32 / 20.0 - 0.4
                };
                if changed_data && name == "embeddings.word_embeddings.weight" && index == 8 {
                    value += 5.0;
                }
                payload.extend_from_slice(&value.to_le_bytes());
            }
            metadata.insert(name,serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,payload.len()]}));
        }
        let mut header = serde_json::to_vec(&metadata).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        header.extend(std::iter::repeat_n(b' ', (header_padding + 1) * 8));
        let mut weights = (header.len() as u64).to_le_bytes().to_vec();
        weights.extend_from_slice(&header);
        weights.extend(payload);
        Self {
            config,
            tokenizer,
            cap,
            weights,
            header,
        }
    }
    fn write(&self, dir: &Path) {
        std::fs::write(dir.join("config.json"), &self.config).unwrap();
        std::fs::write(dir.join("tokenizer.json"), &self.tokenizer).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), &self.cap).unwrap();
        std::fs::write(dir.join("model.safetensors"), &self.weights).unwrap();
    }
    fn expected(
        &self,
        mode: IdentityMode,
        format: &str,
        tokenizer_reads: &[(String, Vec<u8>)],
    ) -> String {
        self.expected_with_settings(
            mode,
            format,
            tokenizer_reads,
            expected_tokenizer_policy(format),
        )
    }
    fn expected_with_settings(
        &self,
        mode: IdentityMode,
        format: &str,
        tokenizer_reads: &[(String, Vec<u8>)],
        settings: Vec<(String, Vec<u8>)>,
    ) -> String {
        self.expected_for_family(
            mode,
            format,
            tokenizer_reads,
            settings,
            ExpectedFamily::Bge("bge-small-native-v1"),
        )
    }
    fn expected_for_family(
        &self,
        mode: IdentityMode,
        format: &str,
        tokenizer_reads: &[(String, Vec<u8>)],
        settings: Vec<(String, Vec<u8>)>,
        family: ExpectedFamily<'_>,
    ) -> String {
        let compatibility = if matches!(family, ExpectedFamily::Bytes) {
            "generic-unprefixed;text-only"
        } else {
            "paired-query-passage;generic-unprefixed;text-only"
        };
        let (family, pooling, query, passage) = match family {
            ExpectedFamily::Bytes => ("bert-bytes-generic-v1", "mean", "", ""),
            ExpectedFamily::Bge(name) => (
                name,
                "cls",
                "Represent this sentence for searching relevant passages: ",
                "",
            ),
            ExpectedFamily::E5(name) => (name, "mean", "query: ", "passage: "),
            ExpectedFamily::MiniLm(name) => (name, "mean", "", ""),
        };
        let mut recipe = (self.header.len() as u64).to_le_bytes().to_vec();
        recipe.extend_from_slice(&self.header);
        if mode == IdentityMode::Full {
            recipe.extend_from_slice(&hash(&self.weights));
        }
        let mut artifacts = vec![
            (
                0,
                "config.json".into(),
                self.config.len() as u64,
                hash(&self.config),
            ),
            (
                2,
                "model.safetensors".into(),
                self.weights.len() as u64,
                hash(&recipe),
            ),
        ];
        artifacts.extend(
            tokenizer_reads
                .iter()
                .enumerate()
                .map(|(index, (name, bytes))| {
                    (
                        1,
                        format!("read.{index}/{name}"),
                        bytes.len() as u64,
                        hash(bytes),
                    )
                }),
        );
        let mut policy = Vec::new();
        for (key, value) in [
            ("config.vocab_size", 6),
            ("config.hidden_size", 4),
            ("config.num_hidden_layers", 1),
            ("config.num_attention_heads", 2),
            ("config.intermediate_size", 6),
            ("config.max_position_embeddings", 8),
            ("config.type_vocab_size", 2),
            ("input.max_tokens", 8),
            ("output.dimension", 4),
        ] {
            policy.push((key.into(), unsigned(value)));
        }
        policy.push(("config.layer_norm_eps".into(), float32(1e-5)));
        for (key, value) in [
            ("pooling", pooling),
            ("normalization", "l2"),
            ("tokenizer.format", format),
            ("tokenizer.program", "lattice-tokenizer-v2"),
            ("input.truncation_side", "right"),
            ("input.program", "single-sequence-special-tokens-v1"),
            ("role.generic", ""),
            ("role.query", query),
            ("role.passage", passage),
            ("role.compatibility", compatibility),
            ("precision", "f32"),
            ("adapter", "none"),
            ("vision", "unsupported"),
        ] {
            policy.push((key.into(), string(value)));
        }
        policy.extend(settings);
        expected_id(
            mode,
            &oracle(mode, "bert-native-output-v3", family, artifacts, policy),
        )
    }
    fn reads(&self) -> Vec<(String, Vec<u8>)> {
        vec![
            ("tokenizer.json".into(), self.tokenizer.clone()),
            ("tokenizer_config.json".into(), self.cap.clone()),
        ]
    }
}

#[tokio::test]
async fn native_identity_survives_nested_hits_after_file_replacement() {
    use crate::service::{
        BatchIdentity, CachedEmbeddingService, reset_validate_texts_calls, validate_texts_calls,
    };
    use std::sync::Arc;
    let dir = tempfile::tempdir().unwrap();
    let missing = NativeEmbeddingService::with_bge_small_directory(dir.path());
    let failed: &dyn EmbeddingService = &missing;
    assert!(matches!(
        failed
            .embed_with_identity(
                &["raw".into()],
                EmbeddingModel::BgeSmallEnV15,
                EmbeddingRole::Generic
            )
            .await,
        Err(EmbedError::ModelInitialization(_))
    ));
    let original = Inputs::new(false, 0);
    original.write(dir.path());
    let model = EmbeddingModel::BgeSmallEnV15;
    let role = EmbeddingRole::Query;
    let texts = ["hello".into()];
    for mode in [IdentityMode::Full, IdentityMode::Header] {
        let native = Arc::new(
            NativeEmbeddingService::with_bge_small_directory(dir.path())
                .with_identity_mode(mode)
                .unwrap(),
        );
        let direct = result(&native, role).await;
        let inner = Arc::new(CachedEmbeddingService::new(native.clone(), 64));
        let outer = CachedEmbeddingService::new(inner, 64);
        let file = dir.path().join("model.safetensors");
        let replace = |bytes: &[u8]| {
            let replacement = dir.path().join("new");
            std::fs::write(&replacement, bytes).unwrap();
            std::fs::rename(replacement, &file).unwrap();
        };
        let service: &dyn EmbeddingService = &outer;
        for hit in 0..=1 {
            if hit == 1 {
                replace(&Inputs::new(true, 0).weights);
            }
            reset_validate_texts_calls();
            let batch = service
                .embed_with_identity(&texts, model, role)
                .await
                .unwrap();
            assert_eq!(validate_texts_calls(), 1);
            assert_eq!(batch.embeddings, direct.embeddings);
            let BatchIdentity::Known(id) = batch.identity else {
                panic!("missing evidence")
            };
            assert_eq!(id.as_str(), known(&direct.identity));
            assert!(!service.confirms_identity(EmbeddingModel::BgeBaseEnV15, role, &id));
            assert_eq!(outer.cache_stats().hits, hit);
        }
        replace(&original.weights);
    }
}

async fn result(service: &NativeEmbeddingService, role: EmbeddingRole) -> IdentifiedEmbeddings {
    service
        .embed_identified(&["hello".into()], EmbeddingModel::BgeSmallEnV15, role)
        .await
        .unwrap()
}
fn assert_report(
    model: &BertModel,
    inputs: &Inputs,
    mode: IdentityMode,
    reads: &[(String, Vec<u8>)],
) {
    let report = model.load_report().unwrap();
    assert_eq!(report.config().digest(), hash(&inputs.config));
    assert_eq!(report.config().size(), inputs.config.len() as u64);
    assert_eq!(report.weights().header_bytes(), inputs.header);
    assert_eq!(report.weights().header_len(), inputs.header.len() as u64);
    assert_eq!(report.weights().file_size(), inputs.weights.len() as u64);
    assert_eq!(
        report.weights().content_digest(),
        (mode == IdentityMode::Full).then(|| hash(&inputs.weights))
    );
    assert_eq!(report.tokenizer().len(), reads.len());
    for (index, ((name, actual), (expected_name, bytes))) in
        report.tokenizer().iter().zip(reads).enumerate()
    {
        assert_eq!(name, &format!("read.{index}/{expected_name}"));
        assert_eq!(actual.digest(), hash(bytes));
        assert_eq!(actual.size(), bytes.len() as u64);
    }
}

fn expected_tokenizer_policy(format: &str) -> Vec<(String, Vec<u8>)> {
    let mut settings = vec![("max_seq_len".into(), unsigned(8))];
    let id = |key: &str, value: Option<u64>| {
        let mut entries = vec![(format!("{key}.present"), boolean(value.is_some()))];
        if let Some(value) = value {
            entries.push((format!("{key}.value"), unsigned(value)));
        }
        entries
    };
    if format.starts_with("wordpiece") {
        settings.push(("vocab_size".into(), unsigned(6)));
        settings.push(("program".into(), string("wordpiece-single-v4")));
        settings.push(("max_input_chars_per_word".into(), unsigned(100)));
        for (key, value) in [("cls", 2), ("sep", 3), ("pad", 0), ("unk", 1), ("mask", 4)] {
            settings.extend(id(key, Some(value)));
        }
        settings.push(("added.count".into(), unsigned(0)));
    } else if format.starts_with("bpe") {
        settings.push((
            "vocab_size".into(),
            unsigned(if format == "bpe-vocab-txt" { 6 } else { 5 }),
        ));
        settings.push(("program".into(), string("bpe-single-v3")));
        settings.push(("ignore_merges".into(), boolean(false)));
        for key in ["add_bos", "add_eos"] {
            settings.push((key.into(), boolean(false)));
        }
        for (key, value) in [
            ("pad", Some(0)),
            ("unk", Some(1)),
            ("bos", None),
            ("eos", None),
        ] {
            settings.extend(id(key, value));
        }
        settings.push(("pretokenizer".into(), string("gpt4-regex")));
        settings.push(("special.count".into(), unsigned(0)));
    } else {
        settings.push(("vocab_size".into(), unsigned(5)));
        settings.push(("program".into(), string("sentencepiece-single-v2")));
        settings.push(("min_score".into(), float32(0.0)));
        for (key, value) in [
            ("add_bos", false),
            ("add_eos", false),
            ("dummy_prefix", true),
            ("remove_extra_whitespaces", true),
            ("escape_whitespaces", true),
        ] {
            settings.push((key.into(), boolean(value)));
        }
        let native = format == "sentencepiece-model";
        for (key, value) in [
            ("pad", Some(if native { 1 } else { 0 })),
            ("unk", Some(1)),
            ("bos", if native { None } else { Some(2) }),
            ("eos", if native { None } else { Some(3) }),
        ] {
            settings.extend(id(key, value));
        }
        settings.push(("byte_fallback.count".into(), unsigned(0)));
        settings.push(("added.count".into(), unsigned(0)));
    }
    settings
        .into_iter()
        .map(|(key, value)| (format!("tokenizer.effective.{key}"), value))
        .collect()
}

fn e5_inputs(changed_weights: bool) -> Inputs {
    let mut inputs = Inputs::new(changed_weights, 0);
    inputs.tokenizer = r#"{"model":{"type":"Unigram","unk_id":1,"vocab":[["<pad>",0],["<unk>",0],["▁query:",0],["▁passage:",0],["▁hello",0],["▁",0]]}}"#.as_bytes().to_vec();
    inputs
}

#[test]
fn paraphrase_truncation_limit_is_pinned_to_its_identity_version() {
    let model = EmbeddingModel::ParaphraseMultilingualMiniLmL12V2;
    let (_, identity_version, _) = bert_family_recipe(model).unwrap();
    // Truncating at another length produces other vectors: change the limit and the
    // identity version together, then update both values here.
    assert_eq!(
        (reference_input_limit(model), identity_version),
        (Some(128), "paraphrase-multilingual-minilm-l12-v2-native-v2")
    );
    // Chunks longer than the truncation limit would lose their tail without notice.
    let limit = reference_input_limit(model).unwrap();
    assert!(model.max_input_tokens() <= limit);
}

#[test]
fn all_minilm_truncation_limit_is_pinned_to_its_identity_version() {
    let model = EmbeddingModel::AllMiniLmL6V2;
    let (_, identity_version, _) = bert_family_recipe(model).unwrap();
    // Truncating at another length produces other vectors: change the limit and the
    // identity version together, then update both values here.
    assert_eq!(
        (reference_input_limit(model), identity_version),
        (Some(256), "all-minilm-l6-v2-native-v2")
    );
    // Chunks longer than the truncation limit would lose their tail without notice.
    let limit = reference_input_limit(model).unwrap();
    assert!(model.max_input_tokens() <= limit);
}

fn byte_model(input: &Inputs, requests: &mut Vec<DigestRequest>) -> BertModel {
    BertModel::from_bytes_with_report(
        input.weights.clone(),
        std::str::from_utf8(&input.config).unwrap(),
        std::str::from_utf8(&input.tokenizer).unwrap(),
        &mut |request| requests.push(request),
    )
    .unwrap()
}

#[test]
fn bytes_bind_the_consumed_inputs_and_current_policy() {
    use lattice_compute::pool::BertPooling;
    let input = Inputs::new(false, 0);
    let ordinary = BertModel::from_bytes(
        input.weights.clone(),
        std::str::from_utf8(&input.config).unwrap(),
        std::str::from_utf8(&input.tokenizer).unwrap(),
    )
    .unwrap();
    assert!(ordinary.load_report().is_none());
    assert!(matches!(
        identify_bytes(&ordinary).unwrap(),
        EmbeddingSpaceIdentity::Unavailable
    ));
    let mut requests = Vec::new();
    let mut model = byte_model(&input, &mut requests);
    assert_report(
        &model,
        &input,
        IdentityMode::Full,
        &[("tokenizer.json".into(), input.tokenizer.clone())],
    );
    assert_eq!(requests.len(), 4);
    for (id, kind, bytes) in [
        ("config.json", DigestKind::ExactBytes, input.config.len()),
        (
            "read.0/tokenizer.json",
            DigestKind::ExactBytes,
            input.tokenizer.len(),
        ),
        (
            "model.safetensors",
            DigestKind::SafetensorsContent,
            input.weights.len(),
        ),
        (
            "model.safetensors",
            DigestKind::SafetensorsRecipe,
            8 + input.header.len() + 32,
        ),
    ] {
        assert!(requests.contains(&DigestRequest {
            logical_identifier: id.into(),
            kind,
            bytes: bytes as u64
        }));
    }
    let id = |m: &BertModel| known(&identify_bytes(m).unwrap());
    let golden = |hex: &str| format!("lattice-embedding-space:v1:full:sha256:{hex}");
    let mean = id(&model);
    assert_eq!(
        mean,
        golden("9b63fa503a0d04453a8434370f252355f5ce95e2efe7bef3a8a0062b4124fd75")
    );
    assert_eq!(
        model.encode("hello").unwrap(),
        ordinary.encode("hello").unwrap()
    );
    assert_eq!(id(&model), mean);
    assert!(model.limit_input_tokens(1).is_err());
    model.limit_input_tokens(99).unwrap();
    assert_eq!(id(&model), mean);
    model.set_pooling(BertPooling::CLS);
    let cls = id(&model);
    assert_ne!(cls, mean);
    assert_eq!(
        cls,
        golden("dcf4d103e035ca6d44903fbdc5ab01098ec9f78a0999c69b9cfb9f39f33b3111")
    );
    model.set_pooling(BertPooling::CLS);
    assert_eq!(id(&model), cls);
    model.limit_input_tokens(4).unwrap();
    let capped = id(&model);
    assert_ne!(capped, cls);
    assert_eq!(
        capped,
        golden("d8800d92b70ee118bb1d4b6263b5125046656d59847a75b88bdc3c881ed203b3")
    );
    model.limit_input_tokens(8).unwrap();
    assert_eq!(id(&model), capped);
    model.set_pooling(BertPooling::Mean);
    assert_eq!(
        id(&model),
        golden("506b72ab81a122ec9641734af73484eb69c97bf0505ddc7d2ede18909b924ddf")
    );
}

#[test]
fn bytes_identify_valid_changes_and_reject_bad_inputs_before_hashing() {
    let base = Inputs::new(false, 0);
    let identity = |i: &Inputs| known(&identify_bytes(&byte_model(i, &mut Vec::new())).unwrap());
    let mut config = base.clone();
    config.config.push(b' ');
    let mut tokenizer = base.clone();
    tokenizer.tokenizer.push(b' ');
    let different_data = Inputs::new(true, 0);
    assert_eq!(different_data.header, base.header);
    let ids = [
        base,
        config,
        tokenizer,
        different_data,
        Inputs::new(false, 1),
    ]
    .each_ref()
    .map(identity);
    assert_eq!(
        ids.iter().collect::<std::collections::HashSet<_>>().len(),
        ids.len()
    );
    let mut requests = Vec::new();
    let good = Inputs::new(false, 0);
    assert!(
        BertModel::from_bytes_with_report(
            good.weights,
            std::str::from_utf8(&good.config).unwrap(),
            "{}",
            &mut |request| requests.push(request)
        )
        .is_err()
    );
    assert!(requests.is_empty());
}
