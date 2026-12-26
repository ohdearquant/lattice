//! Time one CPU rerank of 50 candidates, with five copies of each document to exercise ties.
//! Run with `--model-dir PATH` pointing at a local Qwen3.5 checkpoint.
use std::error::Error;
use std::path::Path;
use std::time::Instant;

use lattice_model_qwen35::model::qwen35::Qwen35Model;
use lattice_tokenizer::common::Tokenizer;

const QUERY: &str = "What is the boiling point of water at sea level?";
const DOCUMENTS: [&str; 10] = [
    "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
    "The stock market closed higher today after a volatile trading session.",
    "Photosynthesis converts sunlight into chemical energy in plants.",
    "At sea level, water reaches its boiling point at 212 degrees Fahrenheit.",
    "The Great Wall of China being visible from orbit is a popular myth.",
    "A good sourdough bread recipe requires a live starter culture.",
    "Water's boiling point drops at higher altitudes due to lower air pressure.",
    "The mitochondria is the powerhouse of the cell.",
    "Basketball games consist of four quarters of play.",
    "Ice melts into liquid water at zero degrees Celsius.",
];
const COUNT: usize = 5 * DOCUMENTS.len();

fn validate(ranked: &[(usize, f32)]) -> Result<(), &'static str> {
    let mut bits = [None; COUNT];
    for &(i, score) in ranked {
        if !score.is_finite()
            || score > 0.0
            || i >= COUNT
            || bits[i].replace(score.to_bits()).is_some()
        {
            return Err("invalid score or candidate index");
        }
    }
    if ranked.len() != COUNT || !ranked.is_sorted_by(|&(i, a), &(j, b)| a > b || (a == b && i < j))
    {
        return Err("incomplete or incorrectly ordered ranking");
    }
    if !bits
        .chunks_exact(DOCUMENTS.len())
        .all(|copy| copy == &bits[..DOCUMENTS.len()])
    {
        return Err("identical documents received different scores");
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 || args[0] != "--model-dir" {
        return Err("usage: bench_rerank --model-dir PATH".into());
    }
    let model = Qwen35Model::from_safetensors(Path::new(&args[1]))?;
    let candidates: [usize; COUNT] = std::array::from_fn(|i| i % DOCUMENTS.len());
    let texts = candidates.map(|i| DOCUMENTS[i]);

    let start = Instant::now();
    let ranked = model.rerank(QUERY, &texts)?;
    let elapsed_ns = start.elapsed().as_nanos();
    validate(&ranked)?;

    // Record token IDs afterwards to avoid warming the tokenizer before timing.
    let ids = |text: &str| {
        let mut input = model.tokenizer().tokenize(text);
        if input.real_length == 0 || input.real_length != input.pre_truncation_len {
            return Err("empty or truncated input");
        }
        input.input_ids.truncate(input.real_length);
        Ok(input.input_ids)
    };
    let query_ids = ids(QUERY)?;
    let document_ids = DOCUMENTS
        .into_iter()
        .map(ids)
        .collect::<Result<Vec<_>, _>>()?;
    if document_ids
        .iter()
        .any(|doc| doc.len() + query_ids.len() > model.max_context())
    {
        return Err("rerank would truncate a document".into());
    }
    let ranking: Vec<_> = ranked.into_iter().map(|(i, s)| (i, s.to_bits())).collect();
    let row = serde_json::json!({
        "elapsed_ns": elapsed_ns,
        "query_ids": query_ids,
        "document_ids": document_ids,
        "candidates": &candidates[..],
        "ranking": ranking,
    });
    println!("@@rerank {row}");
    Ok(())
}

#[test]
fn checks_every_copy_and_the_order_of_ties() {
    let ranked: Vec<_> = (0..COUNT).map(|i| (i, -1.0)).collect();
    assert!(validate(&ranked).is_ok());
    assert!(validate(&ranked[1..]).is_err());
    for last in [
        (COUNT, -1.0),
        (0, -1.0),
        (COUNT - 1, f32::NAN),
        (COUNT - 1, -2.0),
    ] {
        let mut invalid = ranked.clone();
        invalid[COUNT - 1] = last;
        assert!(validate(&invalid).is_err());
    }
    let mut reversed = ranked;
    reversed.swap(0, 1);
    assert!(validate(&reversed).is_err());
}
