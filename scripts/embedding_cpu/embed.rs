mod common;
use common::Result;
use lattice_embed::service::block_on;
use lattice_embed::{EmbeddingModel, EmbeddingRole, EmbeddingService, NativeEmbeddingService};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = EmbeddingModel::MultilingualE5Small;
    let opening = std::time::Instant::now();
    let service = NativeEmbeddingService::with_model_directory(model, args.next().ok_or("model")?)
        .without_saved_embeddings()?;
    let (role, instruction) = match args.next().as_deref() {
        Some("query") => (EmbeddingRole::Query, model.query_instruction()),
        Some("passage") => (EmbeddingRole::Passage, model.document_instruction()),
        _ => return Err("role".into()),
    };
    let prefix = instruction.ok_or("missing role prefix")?;
    let bert = block_on(service.benchmark_bert())?;
    eprintln!("open_ns={}", opening.elapsed().as_nanos());
    common::jobs(|job| {
        let batch: Vec<_> = job.raw.iter().map(|s| format!("{prefix}{s}")).collect();
        let texts: Vec<_> = batch.iter().map(String::as_str).collect();
        let tokenizer = bert.tokenizer();
        let inputs = match texts.as_slice() {
            [text] => vec![tokenizer.tokenize(text)],
            _ => tokenizer.tokenize_batch(&texts),
        };
        if inputs.len() != job.ids.len()
            || inputs.iter().zip(&job.ids).any(|(row, ids)| {
                row.real_length != ids.len()
                    || row.pre_truncation_len != ids.len()
                    || !row.input_ids.starts_with(ids)
                    || row.attention_mask[..ids.len()].iter().any(|&x| x != 1)
                    || row.token_type_ids[..ids.len()].iter().any(|&x| x != 0)
            })
        {
            return Err("token mismatch".into());
        }
        job.measure(|| {
            if job.text {
                Ok(block_on(service.embed_with_role(&job.raw, model, role))?)
            } else {
                Ok(bert.benchmark_ids(&inputs)?)
            }
        })
    })
}
