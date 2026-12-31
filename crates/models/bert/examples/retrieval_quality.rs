//! Retrieval quality of the 8-bit feed-forward products next to the 32-bit ones (ADR-127, section 6).
//!
//! `DATA` is a folder in the layout of BEIR: `corpus.jsonl`, `queries.jsonl` and `qrels/test.tsv`.
//!
//! ```text
//! retrieval_quality [--per-query PATH] embed DATA MODEL (cls|mean) MAX_TOKENS [QUERY_PREFIX]
//! retrieval_quality [--per-query PATH] rerank DATA RERANKER MODEL (cls|mean) MAX_TOKENS [QUERY_PREFIX]
//! ```
//!
//! `rerank` scores the first 50 passages that `MODEL` finds in 32 bits.
//!
//! For binary judgments, `--per-query` creates a new headerless TSV. An existing file is an error.
//! Rows give the one-based source line in `queries.jsonl`, positive count (including missing),
//! missing count, then one decimal mask per run in display order. Bit zero means rank one.

use lattice_compute::pool::BertPooling;
use lattice_model_bert::bert::BertModel;
use lattice_model_bert::cross_encoder::CrossEncoderModel;
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Results that a query is judged by.
const CUT: usize = 10;
const RERANKED: usize = 50;
const BATCH: usize = 32;
const RESAMPLES: usize = 10_000;
const LARGEST_NDCG_LOSS: f64 = 0.005;
const LARGEST_RECALL_LOSS: f64 = 0.01;

struct Judgment {
    line: usize,
    query_id: String,
    relevant: HashMap<usize, u32>,
}

#[derive(Default)]
struct Data {
    passage_ids: Vec<String>,
    passages: Vec<String>,
    queries: Vec<String>,
    judgments: Vec<Judgment>,
}

fn read_texts(path: &Path, mut add: impl FnMut(usize, String, String)) -> Result<()> {
    let file = File::open(path).map_err(|error| format!("{path:?}: {error}"))?;
    for (index, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(&line)?;
        let field = |name: &str| row[name].as_str().unwrap_or_default();
        let id = field("_id");
        if id.is_empty() {
            return Err(format!("{path:?}: a line without an id").into());
        }
        // BEIR joins the title and the text with one blank.
        let text = format!("{} {}", field("title"), field("text"));
        add(index + 1, id.to_owned(), text.trim().to_owned());
    }
    Ok(())
}

impl Data {
    fn load(root: &Path, binary_only: bool) -> Result<Self> {
        let mut data = Self::default();
        read_texts(&root.join("corpus.jsonl"), |_, id, text| {
            data.passage_ids.push(id);
            data.passages.push(text);
        })?;
        let places: HashMap<_, _> = (data.passage_ids.iter().enumerate())
            .map(|(at, id)| (id.as_str(), at))
            .collect();
        let mut grades: HashMap<String, HashMap<usize, u32>> = HashMap::new();
        // A judgment for an absent passage still counts in recall. Give each one an
        // index no search can return, even when two queries cite the same passage.
        let mut missing = 0;
        let file = File::open(root.join("qrels/test.tsv"))?;
        let mut lines = BufReader::new(file).lines();
        let _header = lines.next().transpose()?;
        for line in lines {
            let line = line?;
            let mut fields = line.split('\t');
            let (Some(query), Some(passage), Some(grade)) =
                (fields.next(), fields.next(), fields.next())
            else {
                return Err(format!("qrels: {line:?}").into());
            };
            let grade: u32 = grade.trim().parse()?;
            if binary_only && grade > 1 {
                return Err("--per-query requires binary judgments".into());
            }
            if grade > 0 {
                let place = places.get(passage).copied().unwrap_or_else(|| {
                    missing += 1;
                    data.passages.len() + missing
                });
                grades
                    .entry(query.to_owned())
                    .or_default()
                    .insert(place, grade);
            }
        }
        drop(places);
        read_texts(&root.join("queries.jsonl"), |line, query_id, text| {
            if let Some(relevant) = grades.remove(&query_id) {
                data.queries.push(text);
                data.judgments.push(Judgment {
                    line,
                    query_id,
                    relevant,
                });
            }
        })?;
        if !grades.is_empty() || data.queries.is_empty() {
            return Err(format!("{} judged queries have no text", grades.len()).into());
        }
        println!(
            "{} passages, {} queries, {missing} positive judgments for passages not in the corpus",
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
    let order = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    let top = if count < scored.len() {
        scored.select_nth_unstable_by(count, order).0
    } else {
        scored.as_mut_slice()
    };
    top.sort_unstable_by(order);
    // Collecting the owning iterator can retain the whole score buffer for each query.
    top.iter().map(|&(_, at)| at).collect()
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
    (queries.par_iter().zip(&data.judgments))
        .map(|(query, judgment)| {
            let id = &judgment.query_id;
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

type Run = (&'static str, Vec<Vec<usize>>);

/// Refuse a path that `write_rows` could not create, before the models run.
fn check_output(path: &Path) -> Result<()> {
    if path.symlink_metadata().is_ok() {
        return Err(format!("{} already exists", path.display()).into());
    }
    if path.file_name().is_none() || !path.with_file_name(".").is_dir() {
        return Err(format!("{} is not in an existing folder", path.display()).into());
    }
    Ok(())
}

fn write_rows(path: &Path, data: &Data, runs: &[Run]) -> Result<()> {
    if runs
        .iter()
        .any(|(_, rows)| rows.len() != data.judgments.len())
    {
        return Err("incomplete query results".into());
    }
    let mut file = BufWriter::new(File::create_new(path)?);
    for (i, judgment) in data.judgments.iter().enumerate() {
        let relevant = &judgment.relevant;
        let missing = relevant
            .keys()
            .filter(|&&at| at >= data.passages.len())
            .count();
        write!(file, "{}\t{}\t{missing}", judgment.line, relevant.len())?;
        for (_, rows) in runs {
            let mut mask = 0u16;
            for (rank, at) in rows[i].iter().take(CUT).enumerate() {
                if relevant.contains_key(at) {
                    mask |= 1 << rank;
                }
            }
            write!(file, "\t{mask}")?;
        }
        writeln!(file)?;
    }
    file.flush()?;
    Ok(())
}

/// Print the quality of `runs[1..]` next to `runs[0]`.
fn compare(data: &Data, runs: &[Run], limits: &[(&str, f64)], output: Option<&Path>) -> Result<()> {
    if let Some(path) = output {
        write_rows(path, data, runs)?;
    }
    let judged: Vec<Vec<[f64; 2]>> = runs
        .iter()
        .map(|(_, found)| {
            (found.iter().zip(&data.judgments))
                .map(|(found, judgment)| judge(found, &judgment.relevant))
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
    Ok(())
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

    fn queries(&self, data: &Data) -> Result<Vec<Vec<f32>>> {
        let queries: Vec<String> = (data.queries.iter())
            .map(|query| format!("{}{query}", self.prefix))
            .collect();
        embed(&self.model, &queries)
    }

    fn run(&self, data: &Data) -> Result<[Vec<Vec<f32>>; 2]> {
        Ok([self.queries(data)?, embed(&self.model, &data.passages)?])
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
    let (output, args) = match arguments.as_slice() {
        [flag, path, rest @ ..] if flag == "--per-query" => (Some(Path::new(path)), rest),
        rest => (None, rest),
    };
    let [task, root, rest @ ..] = args else {
        return Err("usage: retrieval_quality [--per-query PATH] (embed|rerank) DATA ...".into());
    };
    if let Some(path) = output {
        check_output(path)?;
    }
    let data = Data::load(Path::new(root), output.is_some())?;
    let limits = [
        ("nDCG@10", LARGEST_NDCG_LOSS),
        ("Recall@10", LARGEST_RECALL_LOSS),
    ];
    match (task.as_str(), rest) {
        ("embed", rest) => {
            let encoder = Encoder::load(rest)?;
            let [queries, passages] = encoder.run(&data)?;
            let first = search(&data, &queries, &passages, CUT);
            drop(queries);
            let rounded = encoder.rounded()?;
            let queries = rounded.queries(&data)?;
            let mixed = search(&data, &queries, &passages, CUT);
            drop(passages);
            let passages = embed(&rounded.model, &data.passages)?;
            drop(rounded);
            let runs = [
                ("32 bits", first),
                ("8 bits", search(&data, &queries, &passages, CUT)),
                ("8-bit queries, 32-bit passages (decides nothing)", mixed),
            ];
            compare(&data, &runs, &limits, output)?;
        }
        ("rerank", [reranker, rest @ ..]) => {
            let candidates = {
                let [queries, passages] = Encoder::load(rest)?.run(&data)?;
                search(&data, &queries, &passages, RERANKED)
            };
            let model = CrossEncoderModel::from_directory(Path::new(reranker))?;
            let first = rerank(&model, &data, &candidates);
            let model = model.with_q8_feed_forward()?;
            let runs = [
                ("32 bits", first),
                ("8 bits", rerank(&model, &data, &candidates)),
            ];
            compare(&data, &runs, &limits[..1], output)?;
        }
        _ => return Err(format!("unknown task {task}").into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;
    use std::fs;

    #[test]
    fn a_short_result_does_not_keep_the_scores_of_the_whole_corpus() {
        let scores = (0..4096).rev().map(|at| (1.0, at)).collect();
        let found = best(scores, CUT);
        assert!(found.iter().copied().eq(0..CUT));
        assert!(found.capacity() <= 2 * CUT, "capacity {}", found.capacity());
    }

    #[test]
    fn selection_matches_a_full_sort_including_boundary_ties() {
        let values = [
            0.0,
            -0.0,
            f32::INFINITY,
            -1.5,
            f32::NAN,
            1.5,
            f32::NEG_INFINITY,
            -f32::NAN,
        ];
        for len in [0, 1, CUT, RERANKED, RERANKED + 1, 513] {
            let scores: Vec<_> = (0..len)
                .rev()
                .map(|i| (values[i % values.len()], i))
                .collect();
            let mut sorted = scores.clone();
            sorted.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for k in [0, 1, CUT, RERANKED, len, len + 1] {
                let expected = sorted.iter().take(k).map(|&(_, i)| i);
                assert!(
                    best(scores.clone(), k).into_iter().eq(expected),
                    "len {len}, k {k}"
                );
            }
        }
    }

    #[test]
    fn search_excludes_a_passage_with_the_query_id_before_selection() {
        let data = Data {
            passage_ids: vec!["a".into(), "b".into(), "c".into()],
            judgments: vec![Judgment {
                line: 1,
                query_id: "a".into(),
                relevant: HashMap::from([(2, 1)]),
            }],
            ..Data::default()
        };
        let passages = [vec![2.0], vec![1.0], vec![1.0]];
        assert_eq!(search(&data, &[vec![1.0]], &passages, 1), [vec![1]]);
    }

    #[test]
    fn rows_recover_both_metrics_with_missing_passages_and_gaps() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        fs::create_dir(root.join("qrels"))?;
        fs::write(
            root.join("queries.jsonl"),
            concat!(
                "{\"_id\":\"ignored\"}\n\n{\"_id\":\"a\",\"text\":\"private\"}\n",
                "\n{\"_id\":\"b\"}\n{\"_id\":\"c\"}\n"
            ),
        )?;
        let mut grades = String::from(
            "query-id\tcorpus-id\tscore\na\tp0\t1\na\tp9\t1\na\tp10\t1\na\tgone\t1\nb\tgone\t1\n",
        );
        let mut corpus = String::new();
        for i in 0..11 {
            writeln!(corpus, "{{\"_id\":\"p{i}\"}}")?;
            writeln!(grades, "c\tp{i}\t1")?;
        }
        fs::write(root.join("corpus.jsonl"), corpus)?;
        let qrels = root.join("qrels/test.tsv");
        fs::write(&qrels, &grades)?;
        let data = Data::load(root, true)?;
        let runs: [Run; 3] = [
            ("base", vec![(0..11).collect(); 3]),
            ("other", vec![(0..11).rev().collect(); 3]),
            ("mixed", vec![vec![1, 0]; 3]),
        ];
        let path = root.join("rows.tsv");
        check_output(&path)?;
        write_rows(&path, &data, &runs)?;
        assert!(check_output(&path).is_err());
        assert!(check_output(&root.join("absent/rows.tsv")).is_err());
        assert!(check_output(&root.join("rows.tsv/rows.tsv")).is_err());
        assert!(check_output(root).is_err());
        check_output(Path::new("rows-of-a-new-run.tsv"))?;
        assert!(write_rows(&path, &data, &runs[..2]).is_err());
        let short = root.join("two.tsv");
        assert!(write_rows(&short, &data, &[("incomplete", vec![])]).is_err());
        write_rows(&short, &data, &runs[..2])?;
        assert_eq!(
            fs::read_to_string(short)?,
            "3\t4\t1\t513\t3\n5\t1\t1\t0\t0\n6\t11\t0\t1023\t1023\n"
        );
        let rows = fs::read_to_string(&path)?;
        assert_eq!(
            rows,
            "3\t4\t1\t513\t3\t2\n5\t1\t1\t0\t0\t0\n6\t11\t0\t1023\t1023\t3\n"
        );
        for (i, row) in rows.lines().enumerate() {
            let fields: Vec<_> = row
                .split('\t')
                .map(|s| s.parse::<usize>().unwrap())
                .collect();
            let total = fields[1];
            let discount = |r: usize| 1.0 / (r as f64 + 2.0).log2();
            let ideal: f64 = (0..total.min(CUT)).map(discount).sum();
            for (&mask, (_, found)) in fields[3..].iter().zip(&runs) {
                let dcg: f64 = (0..CUT)
                    .filter(|&r| mask & (1 << r) != 0)
                    .map(discount)
                    .sum();
                let recovered = [dcg / ideal, f64::from(mask.count_ones()) / total as f64];
                let direct = judge(&found[i], &data.judgments[i].relevant);
                assert_eq!(recovered, direct);
            }
        }
        fs::write(&qrels, format!("{grades}a\tp0\t2\na\tp0\t1\n"))?;
        assert!(Data::load(root, true).is_err());
        Data::load(root, false)?;
        Ok(())
    }
}
