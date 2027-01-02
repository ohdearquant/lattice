//! A shared embedding service must preserve counts and caller order across threads.

#![cfg(feature = "bert")]

use lattice_embed::service::block_on;
use lattice_embed::{EmbeddingModel, EmbeddingRole, EmbeddingService, NativeEmbeddingService};
use lattice_inference::bert_pooling_fixture::{
    DIMENSIONS, INPUTS, MAX_POSITIONS, write_checkpoint,
};
use lattice_inference::{BertModel, BertPooling};

#[test]
fn one_service_matches_the_bert_model_on_every_thread() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("checkpoint");
    write_checkpoint(&path).unwrap();
    let mut model = BertModel::from_directory(&path).unwrap();
    model.set_pooling(BertPooling::CLS);
    let service = NativeEmbeddingService::with_bge_small_directory(path);
    let shared: &dyn EmbeddingService = &service;
    let mut inputs: Vec<_> = INPUTS.into_iter().map(str::to_owned).collect();
    inputs.push("hello world ".repeat(20));
    let mut reversed = inputs.clone();
    reversed.reverse();
    let reference = &model;
    std::thread::scope(|scope| {
        for texts in [&inputs, &reversed, &inputs, &reversed] {
            scope.spawn(move || {
                let got = block_on(shared.embed_with_report(
                    texts,
                    EmbeddingModel::BgeSmallEnV15,
                    EmbeddingRole::Generic,
                ))
                .unwrap();
                let views: Vec<_> = texts.iter().map(String::as_str).collect();
                let expected = reference.encode_batch(&views).unwrap();
                assert_eq!(got.embeddings, expected);
                assert_eq!(got.token_counts.len(), texts.len());
                for ((text, count), vector) in
                    texts.iter().zip(&got.token_counts).zip(&got.embeddings)
                {
                    assert_eq!(vector.len(), DIMENSIONS);
                    let want = reference.embedding_token_counts(text);
                    assert_eq!(count.before_truncation, want.before_truncation);
                    assert_eq!(count.embedded, want.embedded);
                    assert_eq!(count.truncated(), want.before_truncation > MAX_POSITIONS);
                }
            });
        }
    });
}
