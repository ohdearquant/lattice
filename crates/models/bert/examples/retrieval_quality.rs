//! Retrieval quality of the 8-bit feed-forward products next to the 32-bit ones (ADR-127, section 6).
//!
//! `DATA` is a folder in the layout of BEIR: `corpus.jsonl`, `queries.jsonl` and `qrels/test.tsv`.
//!
//! ```text
//! retrieval_quality embed DATA MODEL (cls|mean) MAX_TOKENS [QUERY_PREFIX]
//! retrieval_quality rerank DATA RERANKER MODEL (cls|mean) MAX_TOKENS [QUERY_PREFIX]
//! ```
//!
//! `rerank` scores the first 50 passages that `MODEL` finds in 32 bits.

use lattice_compute::pool::BertPooling;
use lattice_model_bert::bert::BertModel;
use lattice_model_bert::cross_encoder::CrossEncoderModel;
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Results that a query is judged by.
const CUT: usize = 10;
const RERANKED: usize = 50;
const BATCH: usize = 32;
const RESAMPLES: usize = 10_000;
const LARGEST_NDCG_LOSS: f64 = 0.005;
const LARGEST_RECALL_LOSS: f64 = 0.01;

struct Data {
    passage_ids: Vec<String>,
    passages: Vec<String>,
    /// The queries with at least one relevant passage.
    query_ids: Vec<String>,
    queries: Vec<String>,
    /// For each query, passages and their grades above zero.
    relevant: Vec<HashMap<usize, u32>>,
}

fn lines(path: &Path) -> Result<Vec<(String, String)>> {
    let text = std::fs::read_to_string(path).map_err(|error| format!("{path:?}: {error}"))?;
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let row: Value = serde_json::from_str(line)?;
            let field = |name: &str| row[name].as_str().unwrap_or_default().to_owned();
            let id = field("_id");
            if id.is_empty() {
                return Err(format!("{path:?}: a line without an id").into());
            }
            // BEIR joins the title and the text with one blank.
            let text = format!("{} {}", field("title"), field("text"));
            Ok((id, text.trim().to_owned()))
        })
        .collect()
}

impl Data {
    fn load(root: &Path) -> Result<Self> {
        let (passage_ids, passages): (Vec<_>, Vec<_>) =
            lines(&root.join("corpus.jsonl"))?.into_iter().unzip();
        let places: HashMap<_, _> = (passage_ids.iter().enumerate())
            .map(|(at, id)| (id.as_str(), at))
            .collect();
        let mut grades: HashMap<String, HashMap<usize, u32>> = HashMap::new();
        // ArguAna judges five passages that its corpus does not have. Each keeps a place that no
        // search returns, so its query counts as not found.
        let mut missing = 0;
        for line in std::fs::read_to_string(root.join("qrels/test.tsv"))?
            .lines()
            .skip(1)
        {
            let mut fields = line.split('\t');
            let (Some(query), Some(passage), Some(grade)) =
                (fields.next(), fields.next(), fields.next())
            else {
                return Err(format!("qrels: {line:?}").into());
            };
            let grade: u32 = grade.trim().parse()?;
            if grade > 0 {
                let place = places.get(passage).copied().unwrap_or_else(|| {
                    missing += 1;
                    passages.len() + missing
                });
                grades
                    .entry(query.to_owned())
                    .or_default()
                    .insert(place, grade);
            }
        }
        let mut data = Self {
            passage_ids: Vec::new(),
            passages,
            query_ids: Vec::new(),
            queries: Vec::new(),
            relevant: Vec::new(),
        };
        for (id, text) in lines(&root.join("queries.jsonl"))? {
            if let Some(relevant) = grades.remove(&id) {
                data.query_ids.push(id);
                data.queries.push(text);
                data.relevant.push(relevant);
            }
        }
        if !grades.is_empty() || data.queries.is_empty() {
            return Err(format!("{} judged queries have no text", grades.len()).into());
        }
        drop(places);
        data.passage_ids = passage_ids;
        println!(
            "{} passages, {} queries, {missing} relevant passages not in the corpus",
            data.passages.len(),
            data.queries.len()
        );
        Ok(data)
    }
}

/// One vector for each text, in the order of the texts. Texts of similar length run together.
fn embed(model: &BertModel, texts: &[String]) -> Result<Vec<Vec<f32>>> {
    let mut order: Vec<usize> = (0..texts.len()).collect();
    order.sort_by_key(|&at| texts[at].len());
    let batches = order
        .par_chunks(BATCH)
        .map(|some| {
            let texts: Vec<&str> = some.iter().map(|&at| texts[at].as_str()).collect();
            Ok(model.encode_batch(&texts)?)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut vectors = vec![Vec::new(); texts.len()];
    for (at, vector) in order.into_iter().zip(batches.into_iter().flatten()) {
        vectors[at] = vector;
    }
    Ok(vectors)
}

/// The best passages, highest score first. A tie goes to the earlier passage.
fn best(mut scored: Vec<(f32, usize)>, count: usize) -> Vec<usize> {
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().take(count).map(|(_, at)| at).collect()
}

/// The first `count` passages of every query by exact search.
///
/// A passage with the id of the query is the query itself, as in ArguAna, and is left out.
fn search(
    data: &Data,
    queries: &[Vec<f32>],
    passages: &[Vec<f32>],
    count: usize,
) -> Vec<Vec<usize>> {
    (queries.par_iter().zip(&data.query_ids))
        .map(|(query, id)| {
            let scored = (passages.iter().zip(&data.passage_ids).enumerate())
                .filter(|(_, (_, passage))| *passage != id)
                .map(|(at, (passage, _))| (query.iter().zip(passage).map(|(a, b)| a * b).sum(), at))
                .collect();
            best(scored, count)
        })
        .collect()
}

/// nDCG@10 with the grade as the gain, and Recall@10.
fn judge(found: &[usize], relevant: &HashMap<usize, u32>) -> [f64; 2] {
    let gain = |grades: &[u32]| -> f64 {
        (grades.iter().take(CUT).enumerate())
            .map(|(at, &grade)| f64::from(grade) / (at as f64 + 2.0).log2())
            .sum()
    };
    let grades: Vec<u32> = (found.iter().take(CUT))
        .map(|passage| relevant.get(passage).copied().unwrap_or(0))
        .collect();
    let mut ideal: Vec<u32> = relevant.values().copied().collect();
    ideal.sort_unstable_by(|a, b| b.cmp(a));
    let hits = grades.iter().filter(|&&grade| grade > 0).count();
    [
        gain(&grades) / gain(&ideal),
        hits as f64 / relevant.len() as f64,
    ]
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The middle 95% of the means of resampled values.
fn interval(values: &[f64]) -> [f64; 2] {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut means: Vec<f64> = (0..RESAMPLES)
        .map(|_| {
            let sum: f64 = (0..values.len())
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    values[(state % values.len() as u64) as usize]
                })
                .sum();
            sum / values.len() as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    [means[RESAMPLES / 40], means[RESAMPLES - 1 - RESAMPLES / 40]]
}

/// Print the quality of `runs[1..]` next to `runs[0]`.
fn compare(data: &Data, runs: &[(&str, Vec<Vec<usize>>)], limits: &[(&str, f64)]) {
    let judged: Vec<Vec<[f64; 2]>> = runs
        .iter()
        .map(|(_, found)| {
            (found.iter().zip(&data.relevant))
                .map(|(found, relevant)| judge(found, relevant))
                .collect()
        })
        .collect();
    for (index, (name, found)) in runs.iter().enumerate() {
        for (metric, &(label, limit)) in limits.iter().enumerate() {
            let value: Vec<f64> = judged[index].iter().map(|scores| scores[metric]).collect();
            print!("{name}: {label} {:.5}", mean(&value));
            if index > 0 {
                let change: Vec<f64> = (judged[index].iter().zip(&judged[0]))
                    .map(|(new, old)| new[metric] - old[metric])
                    .collect();
                let [low, high] = interval(&change);
                let met = if mean(&change) >= -limit {
                    "met"
                } else {
                    "MISSED"
                };
                print!(
                    ", change {:+.5}, 95% interval {low:+.5} to {high:+.5}, limit -{limit} {met}",
                    mean(&change)
                );
            }
            println!();
        }
        if index > 0 {
            let changed = (found.iter().zip(&runs[0].1))
                .filter(|(new, old)| new.iter().take(CUT).ne(old.iter().take(CUT)))
                .count();
            println!(
                "{name}: the first {CUT} change for {changed} of {} queries",
                found.len()
            );
        }
    }
}

struct Encoder {
    model: BertModel,
    prefix: String,
}

impl Encoder {
    fn load(arguments: &[String]) -> Result<Self> {
        let [path, pooling, max_tokens, rest @ ..] = arguments else {
            return Err("missing MODEL, (cls|mean) or MAX_TOKENS".into());
        };
        let mut model = BertModel::from_directory(Path::new(path))?;
        model.set_pooling(match pooling.as_str() {
            "cls" => BertPooling::CLS,
            "mean" => BertPooling::Mean,
            other => return Err(format!("unknown pooling {other}").into()),
        });
        model.limit_input_tokens(max_tokens.parse()?)?;
        Ok(Self {
            model,
            prefix: rest.concat(),
        })
    }

    fn rounded(self) -> Result<Self> {
        Ok(Self {
            model: self.model.with_q8_feed_forward()?,
            ..self
        })
    }

    /// Vectors of the queries and of the passages.
    fn run(&self, data: &Data) -> Result<[Vec<Vec<f32>>; 2]> {
        let queries: Vec<String> = (data.queries.iter())
            .map(|query| format!("{}{query}", self.prefix))
            .collect();
        Ok([
            embed(&self.model, &queries)?,
            embed(&self.model, &data.passages)?,
        ])
    }
}

fn rerank(model: &CrossEncoderModel, data: &Data, candidates: &[Vec<usize>]) -> Vec<Vec<usize>> {
    (candidates.par_iter().zip(&data.queries))
        .map(|(candidates, query)| {
            let texts: Vec<&str> = (candidates.iter())
                .map(|&at| data.passages[at].as_str())
                .collect();
            let scores = model.score_batch(query, &texts);
            // The candidates come in the order of the search, so a tie keeps that order.
            let scored = scores.into_iter().zip(0..).collect();
            (best(scored, CUT).into_iter())
                .map(|place| candidates[place])
                .collect()
        })
        .collect()
}

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [task, root, rest @ ..] = arguments.as_slice() else {
        return Err("usage: retrieval_quality (embed|rerank) DATA ...".into());
    };
    let data = Data::load(Path::new(root))?;
    let limits = [
        ("nDCG@10", LARGEST_NDCG_LOSS),
        ("Recall@10", LARGEST_RECALL_LOSS),
    ];
    match (task.as_str(), rest) {
        ("embed", rest) => {
            let encoder = Encoder::load(rest)?;
            let [queries, passages] = encoder.run(&data)?;
            let [rounded_queries, rounded_passages] = encoder.rounded()?.run(&data)?;
            let runs = [
                ("32 bits", search(&data, &queries, &passages, CUT)),
                (
                    "8 bits",
                    search(&data, &rounded_queries, &rounded_passages, CUT),
                ),
                (
                    "8-bit queries, 32-bit passages (decides nothing)",
                    search(&data, &rounded_queries, &passages, CUT),
                ),
            ];
            compare(&data, &runs, &limits);
        }
        ("rerank", [reranker, rest @ ..]) => {
            let [queries, passages] = Encoder::load(rest)?.run(&data)?;
            let candidates = search(&data, &queries, &passages, RERANKED);
            let model = CrossEncoderModel::from_directory(Path::new(reranker))?;
            let first = rerank(&model, &data, &candidates);
            let model = model.with_q8_feed_forward()?;
            let runs = [
                ("32 bits", first),
                ("8 bits", rerank(&model, &data, &candidates)),
            ];
            compare(&data, &runs, &limits[..1]);
        }
        _ => return Err(format!("unknown task {task}").into()),
    }
    Ok(())
}
