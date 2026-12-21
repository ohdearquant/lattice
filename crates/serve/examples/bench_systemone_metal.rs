//! `/v1/systemone` Metal scoring cost per request at a chosen row count: one
//! request of N rows, which the worker scores after one prefill of the rows'
//! common prefix, against N one-row requests, each prefilled whole.
//!
//! Each request is prepared with the functions the route calls
//! (`serve::systemone::prepare_request` against the checkpoint's own
//! `decider_config.json`, tokenizer and label table) and submitted to the
//! Metal serving worker the route uses (`ServingFactory::qwen_metal`,
//! `WorkerClient::submit_score`). For a row count N, a request line's
//! questions are repeated in order, each repeat under an id of its own
//! (`<id>#<pass>`), until the prepared prompt has at least N rows, and its
//! first N rows are kept. Three arms per request, back to back:
//!
//!   shared   one score request carrying all N rows: the worker prefills
//!            their common prefix once and scores each row's tail after it.
//!   perrow   N score requests of one row each: every row is prefilled
//!            whole, the cost before the shared prefix.
//!   perrow2  the same as `perrow`, run again: the control for the spread two
//!            identical arms show on this machine.
//!
//! The three arms of one request run adjacent in time and their order
//! rotates with the round, so slow drift lands on every arm. Each row's
//! logits are compared across rounds bit for bit and between `shared` and
//! `perrow`.
//!
//! The checkpoint (safetensors or Q4) is loaded at the window `lattice serve`
//! serves by default (`DEFAULT_SERVE_MAX_CONTEXT`, or the checkpoint's own
//! window when smaller). The worker thread holds the machine-wide GPU lock
//! from model construction until it exits. The route's time limit and its
//! HTTP layer are not exercised.
//!
//! Env:
//!   LATTICE_MODEL_DIR   decider checkpoint directory (required)
//!   BENCH_REQUESTS      JSON Lines file, one request per line with `state`
//!                       and `questions`, an object keyed by question id as
//!                       the route takes it (required)
//!   BENCH_ROW_COUNTS    comma-separated row counts (default `2,8,32`)
//!   BENCH_LIMIT         request lines measured per row count, taken in file
//!                       order (default 2)
//!   BENCH_ROUNDS        measured rounds after one untimed warmup round
//!                       (default 3); each arm takes each position in a
//!                       request's order equally often only when this is a
//!                       multiple of 3
//!
//! Output:
//!   LOAD load_ms=<f> max_context=<n>
//!   SKIP line=<n> rows=<N> reason=<...>
//!   REQ req=<i> line=<n> rows=<N> shared_prefix=<n> row_tokens=<n>
//!   RESULT round=<r> req=<i> rows=<N> arm=<shared|perrow|perrow2> order=<k>
//!     ms=<f> start_unix_ms=<n>
//!   CHECK req=<i> rows=<N> shared_identical=<0|1> perrow_identical=<0|1>
//!     perrow2_identical=<0|1> perrow_vs_perrow2_identical=<0|1>
//!     shared_vs_perrow_max_abs=<f, NaN when either arm gave a NaN logit>
//!     argmax_disagree=<rows that pick a different option under `shared` than
//!     under `perrow`>/<N>
//!   END requests=<n> rounds=<n>
//!   SKIP reason=<...>   (exit status 2: built without the Metal features)

fn main() {
    if let Err(error) = run_metal() {
        eprintln!("bench_systemone_metal: {error}");
        std::process::exit(1);
    }
}

#[cfg(not(all(
    target_os = "macos",
    feature = "metal-gpu",
    feature = "bench-internals"
)))]
fn run_metal() -> Result<(), String> {
    println!("SKIP reason=feature_absent need=macos,f16,metal-gpu,bench-internals");
    std::process::exit(2);
}

#[cfg(all(
    target_os = "macos",
    feature = "metal-gpu",
    feature = "bench-internals"
))]
fn run_metal() -> Result<(), String> {
    use lattice_inference::forward::metal_qwen35::MetalQwen35State;
    use lattice_inference::model::qwen35::{Qwen35Model, shared_scoring_prefix_len};
    use lattice_inference::model::qwen35_config::Qwen35Config;
    use lattice_inference::model_format::{ModelFormat, detect_format};
    use lattice_inference::tokenizer::bpe::BpeTokenizer;
    use lattice_serve::serve::lora::ResidencyLimits;
    use lattice_serve::serve::metal_worker::{ContextWindowPolicy, VisionRuntime, WorkerMetadata};
    use lattice_serve::serve::systemone::{load_decider_config, prepare_request, resolve_labels};
    use lattice_serve::serving_factory::ServingFactory;
    use lattice_serve::serving_provider::{DEFAULT_SERVE_MAX_CONTEXT, model_context_from_config};
    use lattice_serve::serving_worker::ScoreRow;
    use std::path::PathBuf;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    type Logits = Vec<Vec<f32>>;

    fn env_usize(name: &str, default: usize) -> Result<usize, String> {
        match std::env::var(name) {
            Ok(value) => value
                .parse()
                .map_err(|error| format!("{name}={value:?}: {error}")),
            Err(_) => Ok(default),
        }
    }

    fn bits(logits: &Logits) -> Vec<Vec<u32>> {
        logits
            .iter()
            .map(|row| row.iter().map(|value| value.to_bits()).collect())
            .collect()
    }

    fn max_abs(a: &Logits, b: &Logits) -> Result<f32, String> {
        if a.len() != b.len() {
            return Err(format!("arms returned {} and {} rows", a.len(), b.len()));
        }
        if let Some((row, (x, y))) = a
            .iter()
            .zip(b)
            .enumerate()
            .find(|(_, (x, y))| x.len() != y.len())
        {
            return Err(format!(
                "row {row}: arms returned {} and {} logits",
                x.len(),
                y.len()
            ));
        }
        Ok(a.iter()
            .zip(b)
            .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
            .fold(0.0, |largest, difference| {
                if largest.is_nan() || difference.is_nan() {
                    f32::NAN
                } else {
                    largest.max(difference)
                }
            }))
    }

    fn argmax(row: &[f32]) -> Option<usize> {
        row.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(index, _)| index)
    }

    let model_dir = PathBuf::from(
        std::env::var("LATTICE_MODEL_DIR").map_err(|_| "LATTICE_MODEL_DIR is required")?,
    );
    let requests_path =
        PathBuf::from(std::env::var("BENCH_REQUESTS").map_err(|_| "BENCH_REQUESTS is required")?);
    let row_counts: Vec<usize> = std::env::var("BENCH_ROW_COUNTS")
        .unwrap_or_else(|_| "2,8,32".to_string())
        .split(',')
        .map(|count| {
            count
                .trim()
                .parse()
                .map_err(|error| format!("BENCH_ROW_COUNTS {count:?}: {error}"))
        })
        .collect::<Result<_, _>>()?;
    let limit = env_usize("BENCH_LIMIT", 2)?;
    let rounds = env_usize("BENCH_ROUNDS", 3)?;
    if limit == 0 || rounds == 0 || row_counts.contains(&0) {
        return Err("BENCH_LIMIT, BENCH_ROUNDS and every row count must be at least 1".into());
    }

    let tokenizer_path = model_dir.join("tokenizer.json");
    let tokenizer = BpeTokenizer::from_tokenizer_json(&tokenizer_path)
        .map_err(|error| format!("could not load {}: {error}", tokenizer_path.display()))?;
    let worker_tokenizer = tokenizer.clone();
    let tokenizer = tokenizer.with_max_seq_len(usize::MAX);
    let config = load_decider_config(&model_dir).map_err(|error| error.to_string())?;
    let labels =
        resolve_labels(&tokenizer, config.max_options).map_err(|error| error.to_string())?;
    let format = detect_format(&model_dir);
    if !matches!(format, ModelFormat::Safetensors | ModelFormat::Q4) {
        return Err(format!("unsupported checkpoint format {format:?}"));
    }

    let text = std::fs::read_to_string(&requests_path)
        .map_err(|error| format!("could not read {}: {error}", requests_path.display()))?;
    let lines: Vec<(usize, serde_json::Value)> = text
        .lines()
        .enumerate()
        .filter(|(_, raw)| !raw.trim().is_empty())
        .map(|(line, raw)| {
            serde_json::from_str(raw)
                .map(|value| (line, value))
                .map_err(|error| format!("line {line}: {error}"))
        })
        .collect::<Result<_, _>>()?;

    // (line, row count, rows)
    let mut requests: Vec<(usize, usize, Vec<ScoreRow>)> = Vec::new();
    for &count in &row_counts {
        let mut taken = 0;
        for (line, value) in &lines {
            if taken == limit {
                break;
            }
            let Some(questions) = value["questions"].as_object().filter(|q| !q.is_empty()) else {
                println!("SKIP line={line} rows={count} reason=no_questions");
                continue;
            };
            // The route keys questions by id, so a repeat needs an id of its own.
            let repeated: serde_json::Map<String, serde_json::Value> = questions
                .iter()
                .cycle()
                .take(count)
                .enumerate()
                .map(|(index, (id, spec))| {
                    let pass = index / questions.len();
                    let id = if pass == 0 {
                        id.clone()
                    } else {
                        format!("{id}#{pass}")
                    };
                    (id, spec.clone())
                })
                .collect();
            if repeated.len() < count {
                println!(
                    "SKIP line={line} rows={count} reason=repeat_id_collision:{}",
                    repeated.len()
                );
                continue;
            }
            let body = serde_json::json!({
                "model": "default",
                "state": value["state"],
                "questions": repeated,
            })
            .to_string();
            let prepared = match prepare_request(&tokenizer, &labels, &config, &body) {
                Ok(prepared) => prepared,
                Err(error) => {
                    println!("SKIP line={line} rows={count} reason=refused:{error}");
                    continue;
                }
            };
            if prepared.prompt.rows.len() < count {
                println!(
                    "SKIP line={line} rows={count} reason=prepared_rows:{}",
                    prepared.prompt.rows.len()
                );
                continue;
            }
            let mut rows = Vec::with_capacity(count);
            for row in &prepared.prompt.rows[..count] {
                let Some(row_labels) = prepared.label_ids.get(..row.nopts) else {
                    return Err(format!("line {line}: a row has more options than labels"));
                };
                rows.push(ScoreRow {
                    ids: row.ids.clone(),
                    labels: row_labels.to_vec(),
                });
            }
            requests.push((*line, count, rows));
            taken += 1;
        }
    }
    if requests.is_empty() {
        return Err("no request was admitted".into());
    }

    let loader_dir = model_dir.clone();
    let loader_tokenizer_path = tokenizer_path.clone();
    let (owner, client, meta, _preparation, load) =
        lattice_serve::serve::metal_worker::bench_support::spawn_with_measurement_lock(
            ServingFactory::qwen_metal(
                move || {
                    let cfg = Qwen35Config::from_model_dir(&loader_dir)
                        .map_err(|e| format!("config.json load failed: {e}"))?;
                    let context =
                        model_context_from_config(Some(&cfg)).min(DEFAULT_SERVE_MAX_CONTEXT);
                    let (state, format_name) = match format {
                        ModelFormat::Safetensors => {
                            let model = Qwen35Model::from_safetensors_with_max_context(
                                &loader_dir,
                                context,
                            )
                            .map_err(|e| format!("safetensors load failed: {e}"))?;
                            let state =
                                MetalQwen35State::new(model.weights(), model.config(), context)
                                    .map_err(|e| format!("Metal init failed: {e}"))?;
                            (state, "bf16")
                        }
                        _ => {
                            let state = MetalQwen35State::from_q4_dir(
                                &loader_dir,
                                &loader_tokenizer_path,
                                &cfg,
                                context,
                            )
                            .map_err(|e| format!("Q4 model load failed: {e}"))?;
                            (state, "q4")
                        }
                    };
                    let model_max_context = state.max_context();
                    Ok((
                        state,
                        worker_tokenizer,
                        WorkerMetadata {
                            format: format_name.to_string(),
                            model_max_context,
                            context_window_policy:
                                ContextWindowPolicy::PromptAndDecodeWithDelimiter,
                        },
                    ))
                },
                VisionRuntime::unsupported(),
            ),
            1,
            ResidencyLimits::default(),
        )
        .map_err(|e| format!("worker start: {e}"))?;
    println!(
        "LOAD load_ms={:.3} max_context={}",
        load.as_secs_f64() * 1e3,
        meta.model_max_context
    );

    for (index, (line, count, rows)) in requests.iter().enumerate() {
        let pairs: Vec<(&[u32], &[u32])> = rows
            .iter()
            .map(|row| (row.ids.as_slice(), row.labels.as_slice()))
            .collect();
        let shared_prefix = if rows.len() > 1 {
            shared_scoring_prefix_len(&pairs)
        } else {
            0
        };
        println!(
            "REQ req={index} line={line} rows={count} shared_prefix={shared_prefix} row_tokens={}",
            rows.iter().map(|row| row.ids.len()).sum::<usize>(),
        );
    }

    let score = |rows: Vec<ScoreRow>| -> Result<Logits, String> {
        client
            .submit_score(rows, None)
            .map_err(|error| format!("admission: {error:?}"))?
            .blocking_recv()
            .map_err(|_| "the worker stopped before replying".to_string())?
            .map_err(|error| format!("scoring: {error:?}"))
    };
    let arm_names = ["shared", "perrow", "perrow2"];
    let mut first: Vec<[Option<Logits>; 3]> = requests.iter().map(|_| [None, None, None]).collect();
    let mut identical: Vec<[bool; 3]> = requests.iter().map(|_| [true; 3]).collect();
    for round in 0..=rounds {
        for (index, (_, count, rows)) in requests.iter().enumerate() {
            for order in 0..arm_names.len() {
                let slot = (order + round + index) % arm_names.len();
                let start_unix_ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |elapsed| elapsed.as_millis());
                let started = Instant::now();
                let logits = if slot == 0 {
                    score(rows.clone())
                } else {
                    rows.iter()
                        .map(|row| {
                            score(vec![row.clone()])?
                                .pop()
                                .ok_or_else(|| "a one-row request returned no row".to_string())
                        })
                        .collect()
                }
                .map_err(|error| format!("req {index} {}: {error}", arm_names[slot]))?;
                let ms = started.elapsed().as_secs_f64() * 1e3;
                if logits.len() != rows.len() {
                    return Err(format!(
                        "req {index} {}: {} rows returned for {}",
                        arm_names[slot],
                        logits.len(),
                        rows.len()
                    ));
                }
                if round > 0 {
                    println!(
                        "RESULT round={round} req={index} rows={count} arm={} order={order} \
                         ms={ms:.3} start_unix_ms={start_unix_ms}",
                        arm_names[slot]
                    );
                }
                match &first[index][slot] {
                    Some(earlier) => identical[index][slot] &= bits(earlier) == bits(&logits),
                    None => first[index][slot] = Some(logits),
                }
            }
        }
    }
    for (index, kept) in first.iter().enumerate() {
        let [Some(shared), Some(perrow), Some(perrow2)] = kept else {
            return Err(format!("req {index}: an arm kept no logits"));
        };
        let shared_vs_perrow =
            max_abs(shared, perrow).map_err(|error| format!("req {index}: {error}"))?;
        let disagree = shared
            .iter()
            .zip(perrow)
            .filter(|(a, b)| argmax(a) != argmax(b))
            .count();
        println!(
            "CHECK req={index} rows={} shared_identical={} perrow_identical={} \
             perrow2_identical={} perrow_vs_perrow2_identical={} \
             shared_vs_perrow_max_abs={:e} argmax_disagree={disagree}/{}",
            requests[index].1,
            u8::from(identical[index][0]),
            u8::from(identical[index][1]),
            u8::from(identical[index][2]),
            u8::from(bits(perrow) == bits(perrow2)),
            shared_vs_perrow,
            perrow.len(),
        );
    }
    println!("END requests={} rounds={rounds}", requests.len());
    drop(client);
    drop(owner);
    Ok(())
}
