//! Preparation capacity of the System One HTTP route on controlled choice requests.
//!
//! The real tokenizer reads only the two pinned files in LATTICE_MODEL_DIR.
//! Each arm uses a fresh process with the same route and zero-logit scorer.
//! --dry-run checks the byte fixtures and child supervision without collecting time.
//! --preflight validates the native fixtures without starting the paired run.

use std::env;
use std::error::Error;
use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use lattice_inference::option_scoring::DecisionLabelTable;
use lattice_inference::tokenizer::bpe::BpeTokenizer;
use lattice_serve::serve::systemone::http::{
    DeciderServing, MAX_CONCURRENT_PREPARATIONS, preparation_probe,
};
use lattice_serve::serve::systemone::{
    DeciderConfig, load_decider_config, prepare_request, resolve_labels, score_prepared,
};
use lattice_serve::serving_worker::ScoreRow;
use lattice_tokenizer::{TokenizedInput, Tokenizer};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::{Barrier, Semaphore};
use tokio::task::JoinSet;
use tower::ServiceExt as _;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Tokens = Arc<dyn Tokenizer + Send + Sync>;
const INPUTS: &str = r#"{"model":"default","questions":{"q01":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at River?","type":"choice"},"q02":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Forest?","type":"choice"}},"state":"The list below shows the van assigned to each station for the early morning shift. Use it to answer each question about the color of the van.\nRiver has a red van\nForest has a green van\nLake has a blue van\nTower has a white van\nPark has a white van\nBridge has a blue van\nStone has a red van\nRock has a green van\nSpring has a red van\nSummer has a green van\nWinter has a white van\nMill has a blue van\nNorth has a blue van\nWest has a green van\nSouth has a white van\nEast has a red van\nCenter has a blue van\nBay has a white van\nMarket has a green van\nField has a red van\nMountain has a red van\nWood has a white van\nUnion has a blue van\nCentral has a green van\nSchool has a green van\nPort has a red van\nGate has a blue van\nCollege has a white van\nBank has a white van\nCastle has a green van\nTown has a blue van\nSquare has a red van"}
{"model":"default","questions":{"q01":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at River?","type":"choice"},"q02":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Forest?","type":"choice"},"q03":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Lake?","type":"choice"},"q04":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Tower?","type":"choice"},"q05":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Park?","type":"choice"},"q06":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Bridge?","type":"choice"},"q07":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Stone?","type":"choice"},"q08":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Rock?","type":"choice"}},"state":"The list below shows the van assigned to each station for the early morning shift. Use it to answer each question about the color of the van.\nRiver has a red van\nForest has a green van\nLake has a blue van\nTower has a white van\nPark has a white van\nBridge has a blue van\nStone has a red van\nRock has a green van\nSpring has a red van\nSummer has a green van\nWinter has a white van\nMill has a blue van\nNorth has a blue van\nWest has a green van\nSouth has a white van\nEast has a red van\nCenter has a blue van\nBay has a white van\nMarket has a green van\nField has a red van\nMountain has a red van\nWood has a white van\nUnion has a blue van\nCentral has a green van\nSchool has a green van\nPort has a red van\nGate has a blue van\nCollege has a white van\nBank has a white van\nCastle has a green van\nTown has a blue van\nSquare has a red van"}
{"model":"default","questions":{"q01":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at River?","type":"choice"},"q02":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Forest?","type":"choice"},"q03":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Lake?","type":"choice"},"q04":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Tower?","type":"choice"},"q05":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Park?","type":"choice"},"q06":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Bridge?","type":"choice"},"q07":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Stone?","type":"choice"},"q08":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Rock?","type":"choice"},"q09":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Spring?","type":"choice"},"q10":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Summer?","type":"choice"},"q11":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Winter?","type":"choice"},"q12":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Mill?","type":"choice"},"q13":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at North?","type":"choice"},"q14":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at West?","type":"choice"},"q15":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at South?","type":"choice"},"q16":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at East?","type":"choice"},"q17":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Center?","type":"choice"},"q18":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Bay?","type":"choice"},"q19":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Market?","type":"choice"},"q20":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Field?","type":"choice"},"q21":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Mountain?","type":"choice"},"q22":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Wood?","type":"choice"},"q23":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Union?","type":"choice"},"q24":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Central?","type":"choice"},"q25":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at School?","type":"choice"},"q26":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Port?","type":"choice"},"q27":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Gate?","type":"choice"},"q28":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at College?","type":"choice"},"q29":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Bank?","type":"choice"},"q30":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Castle?","type":"choice"},"q31":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Town?","type":"choice"},"q32":{"criteria":["red","blue","green","white"],"instructions":"What color is the van at Square?","type":"choice"}},"state":"The list below shows the van assigned to each station for the early morning shift. Use it to answer each question about the color of the van.\nRiver has a red van\nForest has a green van\nLake has a blue van\nTower has a white van\nPark has a white van\nBridge has a blue van\nStone has a red van\nRock has a green van\nSpring has a red van\nSummer has a green van\nWinter has a white van\nMill has a blue van\nNorth has a blue van\nWest has a green van\nSouth has a white van\nEast has a red van\nCenter has a blue van\nBay has a white van\nMarket has a green van\nField has a red van\nMountain has a red van\nWood has a white van\nUnion has a blue van\nCentral has a green van\nSchool has a green van\nPort has a red van\nGate has a blue van\nCollege has a white van\nBank has a white van\nCastle has a green van\nTown has a blue van\nSquare has a red van"}
"#;
const INPUT_HASH: &str = "41f4d5300d13eb832f0b8bfac735f835a48aa90b9e768e4f01076b2f9af30a94";
const PINS: [(&str, u64, &str); 2] = [
    (
        "decider_config.json",
        341,
        "a817fa20524b2c062753f59fd5fae02207f1eff4808b729db6e0aa8d1bc3cce2",
    ),
    (
        "tokenizer.json",
        19989325,
        "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    ),
];
const SHAPES: [(usize, usize, usize, &str, &str); 3] = [
    (
        2,
        283,
        996,
        "bc5a524279f13709618a3782baa66968fabe4f5d9be820847f8344d71ac181e3",
        "4fb0dd362b1c375a2a53cd0436d4dcd0c0f04ca0301cb4a95e270d7b347b1686",
    ),
    (
        8,
        433,
        1366,
        "d0f21dcd1ce875e885dc5647b8d31723cdb17f528eda4e44890315688b8c58c5",
        "2262229818e9922b6b63ac206fb5e254e659c927f9446da047d897316f918902",
    ),
    (
        32,
        1033,
        2859,
        "5d0fd51cd57553fd9a9e413b817d76e447ded019b3d02cc45e5bf8562c95b2f0",
        "e8b5f7a46aba9ca0c2cbbab03138a8eb60e04198f5a9a3c48c96ecd6ef9b6984",
    ),
];
const ADMISSIONS: usize = 16;
const BLOCKING: usize = 16;
const WORKERS: usize = 8;

struct Bytes;

impl Tokenizer for Bytes {
    fn tokenize(&self, text: &str) -> TokenizedInput {
        let n = text.len();
        TokenizedInput {
            input_ids: text.bytes().map(u32::from).collect(),
            attention_mask: vec![1; n],
            token_type_ids: vec![0; n],
            real_length: n,
            pre_truncation_len: n,
        }
    }

    fn tokenize_batch(&self, texts: &[&str]) -> Vec<TokenizedInput> {
        texts.iter().map(|t| self.tokenize(t)).collect()
    }

    fn vocab_size(&self) -> usize {
        4096
    }
    fn max_seq_len(&self) -> usize {
        usize::MAX
    }
}

fn source(dry: bool) -> Result<(Tokens, DecisionLabelTable, DeciderConfig)> {
    if dry {
        let config = DeciderConfig {
            version: "0.8b-v1".into(),
            temperature: 1.03,
            max_options: 255,
            max_state_tokens: 32768,
            isolated_levels: true,
        };
        let labels = DecisionLabelTable {
            labels: (0..255).map(|i| format!("L{i}")).collect(),
            ids: (1000..1255).collect(),
            open_ids: vec![10, 40],
        };
        return Ok((Arc::new(Bytes), labels, config));
    }
    let dir = PathBuf::from(env::var_os("LATTICE_MODEL_DIR").ok_or("missing LATTICE_MODEL_DIR")?);
    for (name, len, hash) in PINS {
        let mut file = File::open(dir.join(name))?;
        if file.metadata()?.len() != len {
            return Err(format!("wrong length for {name}").into());
        }
        let mut digest = Sha256::new();
        let mut buf = [0; 16384];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            digest.update(&buf[..n]);
        }
        if format!("{:x}", digest.finalize()) != hash {
            return Err(format!("wrong digest for {name}").into());
        }
    }
    let cfg = load_decider_config(&dir)?;
    let t = BpeTokenizer::from_tokenizer_json(&dir.join("tokenizer.json"))?
        .with_max_seq_len(usize::MAX);
    let labels = resolve_labels(&t, cfg.max_options)?;
    Ok((Arc::new(t), labels, cfg))
}

struct Fixture {
    body: &'static str,
    rows: Vec<ScoreRow>,
    response: Value,
}

fn fixtures(
    t: &dyn Tokenizer,
    labels: &DecisionLabelTable,
    config: &DeciderConfig,
    dry: bool,
) -> Result<Arc<[Fixture]>> {
    if format!("{:x}", Sha256::digest(INPUTS.as_bytes())) != INPUT_HASH
        || INPUTS.lines().count() != SHAPES.len()
        || MAX_CONCURRENT_PREPARATIONS != 4
        || config.version != "0.8b-v1"
        || config.max_options != 255
        || !config.isolated_levels
        || config.max_state_tokens != 32768
        || config.temperature.to_bits() != 1.03_f64.to_bits()
    {
        return Err("input, configuration or default changed".into());
    }
    let mut cases = Vec::new();
    for (body, (n, usage, byte_usage, hash, byte_hash)) in INPUTS.lines().zip(SHAPES) {
        let (state, common, expected, pinned, options) = if dry {
            (834, 871, byte_usage, byte_hash, [1000, 1001, 1002, 1003])
        } else {
            (224, 233, usage, hash, [32, 33, 34, 35])
        };
        let request = prepare_request(t, labels, config, body)?;
        let prompt = &request.prompt;
        if prompt.rows.len() != n
            || prompt.state_tokens != state
            || prompt.truncated
            || request.input_tokens != expected
            || request.index.len() != n
            || !request.label_ids.starts_with(&options)
        {
            return Err(format!("invalid {n}-row plan").into());
        }
        let mut rows = Vec::new();
        let mut digest = Sha256::new();
        let mut answers = serde_json::Map::new();
        for (i, row) in prompt.rows.iter().enumerate() {
            let key = format!("q{:02}", i + 1);
            let ix = &request.index[i];
            if ix.id != key
                || ix.first != i
                || ix.count != 1
                || row.nopts != 4
                || row.slot + 1 != row.ids.len()
                || (!dry && row.ids.len() != 258)
            {
                return Err(format!("invalid {key} row or index").into());
            }
            for id in &row.ids {
                digest.update(id.to_le_bytes());
            }
            rows.push(ScoreRow {
                ids: row.ids.clone(),
                labels: options.to_vec(),
            });
            answers.insert(
                key,
                json!({"type":"choice","choice":"red","confidence":0.25,"certainty":0.0,
                "probabilities":{"red":0.25,"blue":0.25,"green":0.25,"white":0.25}}),
            );
        }
        let prefix = rows[0]
            .ids
            .iter()
            .enumerate()
            .take_while(|(i, x)| rows.iter().all(|row| row.ids.get(*i) == Some(*x)))
            .count();
        if prefix != common || format!("{:x}", digest.finalize()) != pinned {
            return Err(format!("prefix or ordered prompt IDs differ for {n} rows").into());
        }
        let response = json!({"model":"decider-0.8b-v1","answers":answers,
                           "usage":{"input_tokens":expected,"output_tokens":0}});
        let serial = score_prepared(&request, |_, labels| {
            Ok::<_, String>(vec![0.; labels.len()])
        })
        .map_err(|e| format!("serial score: {e:?}"))?;
        if serial.to_serde_json() != response {
            return Err(format!("serial response differs for {n} rows").into());
        }
        cases.push(Fixture {
            body,
            rows,
            response,
        });
    }
    Ok(cases.into())
}

struct Stage {
    limit: usize,
    permits: Arc<Semaphore>,
    calls: AtomicUsize,
    peak: AtomicUsize,
}

impl Stage {
    fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            permits: Arc::new(Semaphore::new(limit)),
            calls: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        })
    }

    fn observe(&self) {
        let busy = self.limit - self.permits.available_permits();
        self.peak.fetch_max(busy, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
    }

    fn finish(&self, successes: usize) -> Result<usize> {
        let peak = self.peak.swap(0, Ordering::Relaxed);
        if self.permits.available_permits() != self.limit
            || self.calls.swap(0, Ordering::Relaxed) != successes
            || peak > self.limit
            || (peak == 0) != (successes == 0)
        {
            return Err("permit or submission count mismatch".into());
        }
        Ok(peak)
    }
}

// A sample at context entry is a lower bound on concurrent preparation.
struct Sampled {
    source: Tokens,
    stage: Arc<Stage>,
}

impl Tokenizer for Sampled {
    fn tokenize(&self, text: &str) -> TokenizedInput {
        if text.starts_with("Context:\n") {
            self.stage.observe();
        }
        self.source.tokenize(text)
    }

    fn tokenize_batch(&self, texts: &[&str]) -> Vec<TokenizedInput> {
        if texts
            .first()
            .is_some_and(|text| text.starts_with("Context:\n"))
        {
            self.stage.observe();
        }
        self.source.tokenize_batch(texts)
    }

    fn vocab_size(&self) -> usize {
        self.source.vocab_size()
    }
    fn max_seq_len(&self) -> usize {
        self.source.max_seq_len()
    }
}

async fn prime() -> Result<()> {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let mut pool = JoinSet::new();
    for _ in 0..BLOCKING {
        let tx = tx.clone();
        pool.spawn_blocking(move || {
            let (release, wait) = tokio::sync::oneshot::channel();
            let _ = tx.send(release);
            let _ = wait.blocking_recv();
        });
    }
    drop(tx);
    let mut ready = Vec::new();
    for _ in 0..BLOCKING {
        ready.push(rx.recv().await.ok_or("blocking pool not ready")?);
    }
    for release in ready {
        release.send(()).map_err(|_| "blocking pool stopped")?;
    }
    while let Some(done) = pool.join_next().await {
        done?;
    }
    Ok(())
}

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
struct Sample {
    ok: bool,
    nanoseconds: u64,
}

fn classify(status: StatusCode, bytes: &[u8], expected: &Value) -> Result<bool> {
    let value: Value = serde_json::from_slice(bytes)?;
    if status == StatusCode::OK && value == *expected {
        Ok(true)
    } else if status == StatusCode::SERVICE_UNAVAILABLE
        && value["error"]["code"] == "server_busy"
        && value["error"]["message"]
            == "too many /v1/systemone requests are being prepared; retry shortly"
    {
        Ok(false)
    } else {
        Err(format!("wrong response or unexpected outcome {status}").into())
    }
}

async fn wave(
    app: &Router,
    case: &Fixture,
    clients: usize,
    timed: bool,
    records: &mut Vec<Sample>,
) -> Result<()> {
    let ready = Arc::new(Barrier::new(clients + 1));
    let release = Arc::new(Semaphore::new(0));
    let mut jobs = JoinSet::new();
    for id in 0..clients {
        let app = app.clone();
        let ready = ready.clone();
        let release = release.clone();
        let request = Request::post("/v1/systemone")
            .header("content-type", "application/json")
            .body(Body::from(case.body))?;
        jobs.spawn(async move {
            ready.wait().await;
            release.acquire().await?.forget();
            let response = app.oneshot(request).await?;
            let status = response.status();
            let bytes = to_bytes(response.into_body(), 1 << 20).await?;
            Ok::<_, Box<dyn Error + Send + Sync>>((id, status, bytes, timed.then(Instant::now)))
        });
    }
    ready.wait().await;
    let start = timed.then(Instant::now);
    release.add_permits(clients);
    let mut replies = Vec::with_capacity(clients);
    while let Some(done) = jobs.join_next().await {
        replies.push(done??);
    }
    if replies.len() != clients {
        return Err("offer missing".into());
    }
    replies.sort_unstable_by_key(|r| r.0);
    for (index, (id, status, body, finished)) in replies.into_iter().enumerate() {
        if id != index {
            return Err("offer order mismatch".into());
        }
        let nanoseconds = match (start, finished) {
            (Some(a), Some(b)) => u64::try_from(
                b.checked_duration_since(a)
                    .ok_or("clock went backwards")?
                    .as_nanos(),
            )?,
            (None, None) => 0,
            _ => return Err("clock mode mismatch".into()),
        };
        records.push(Sample {
            ok: classify(status, &body, &case.response)?,
            nanoseconds,
        });
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Arm {
    id: usize,
    round: usize,
    opponent: usize,
    reference: bool,
    cap: usize,
}

fn arm(id: usize) -> Result<Arm> {
    if !(1..=48).contains(&id) {
        return Err("unknown arm".into());
    }
    let round = (id - 1) / 8;
    let pair = (id - 1) % 8 / 2;
    let opponent = if pair == 0 {
        4
    } else {
        [1, 2, 8][(pair - 1 + round) % 3]
    };
    let reference = (id - 1) % 2 == round % 2;
    Ok(Arm {
        id,
        round: round + 1,
        opponent,
        reference,
        cap: if reference { 4 } else { opponent },
    })
}

fn rank95(sorted: &[u64], offers: usize) -> Option<u64> {
    let rank = (19 * offers).div_ceil(20);
    sorted.get(rank.checked_sub(1)?).copied()
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Run {
    id: usize,
    warm_rss: u64,
    peaks: Vec<[usize; 2]>,
    records: Vec<Sample>,
}

fn resident() -> Result<u64> {
    let out = Command::new("/bin/ps")
        .args(["-o", "rss=", "-p"])
        .arg(std::process::id().to_string())
        .env("LC_ALL", "C")
        .output()?;
    if !out.status.success() {
        return Err("resident sample failed".into());
    }
    let kib = std::str::from_utf8(&out.stdout)?.trim().parse::<u64>()?;
    Ok(kib
        .checked_mul(1024)
        .filter(|n| *n > 0)
        .ok_or("invalid warm RSS")?)
}

fn cells(a: Arm) -> impl Iterator<Item = (usize, usize)> {
    (0..9).map(move |i| {
        let j = (a.round - 1 + i) % 9;
        (j / 3, [1, 4, 8][j % 3])
    })
}

fn waves(dry: bool) -> (usize, usize) {
    if dry { (0, 1) } else { (8, 128) }
}

async fn run(a: Arm, dry: bool) -> Result<Run> {
    let (t, labels, config) = source(dry)?;
    let cases = fixtures(t.as_ref(), &labels, &config, dry)?;
    let prep = Stage::new(a.cap);
    let scoring = Stage::new(ADMISSIONS);
    let observed = Arc::new(Sampled {
        source: t,
        stage: prep.clone(),
    });
    let decider = Arc::new(DeciderServing::from_parts(observed, labels, config));
    let admitted = scoring.clone();
    let verify = cases.clone();
    let (app, worker) = preparation_probe(
        decider,
        prep.permits.clone(),
        scoring.permits.clone(),
        move |rows| {
            admitted.observe();
            if !verify.iter().any(|f| f.rows.as_slice() == rows) {
                return Err("worker row IDs or labels changed".into());
            }
            Ok(rows.iter().map(|r| vec![0.; r.labels.len()]).collect())
        },
    );
    prime().await?;
    let (warm, measured) = waves(dry);
    let mut run = Run {
        id: a.id,
        warm_rss: 0,
        peaks: Vec::with_capacity(9),
        records: Vec::with_capacity(39 * (warm + measured)),
    };
    for (shape, clients) in cells(a) {
        let first = run.records.len();
        let case = &cases[shape];
        for i in 0..warm + measured {
            wave(&app, case, clients, !dry && i >= warm, &mut run.records).await?;
            // The last reply can wake its receiver before the worker drops admission.
            drop(scoring.permits.acquire_many(ADMISSIONS as u32).await?);
            if !dry && first == 0 && i + 1 == warm {
                run.warm_rss = resident()?;
            }
        }
        let served = run.records[first..].iter().filter(|s| s.ok).count();
        run.peaks
            .push([prep.finish(served)?, scoring.finish(served)?]);
    }
    drop(app);
    tokio::task::spawn_blocking(move || worker.join().map_err(|_| "scoring worker panicked"))
        .await??;
    Ok(run)
}

fn parse_rss(stderr: &[u8]) -> Result<u64> {
    let text = std::str::from_utf8(stderr)?;
    let mut values = text
        .lines()
        .filter_map(|line| line.trim().strip_suffix("maximum resident set size"));
    let bytes = values
        .next()
        .ok_or("missing child RSS")?
        .trim()
        .parse::<u64>()?;
    if bytes == 0 || values.next().is_some() {
        return Err("invalid child RSS".into());
    }
    Ok(bytes)
}

fn collect(a: Arm, dry: bool) -> Result<(Run, u64)> {
    let exe = env::current_exe()?;
    let mut cmd = if dry {
        Command::new(exe)
    } else {
        let mut time = Command::new("/usr/bin/time");
        time.arg("-l").arg(exe);
        time
    };
    let out = cmd
        .env("LC_ALL", "C")
        .arg(if dry { "--byte-arm" } else { "--arm" })
        .arg(a.id.to_string())
        .output()?;
    if !out.status.success() {
        return Err(format!("arm {} failed with {}", a.id, out.status).into());
    }
    let peak = if dry { 0 } else { parse_rss(&out.stderr)? };
    let run: Run = serde_json::from_slice(&out.stdout)?;
    let (w, m) = waves(dry);
    if run.id != a.id
        || run.peaks.len() != 9
        || run.records.len() != (w + m) * 39
        || (run.warm_rss == 0) != dry
    {
        return Err(format!("incomplete arm {}", a.id).into());
    }
    Ok((run, peak))
}

fn summaries(run: &Run, peak: u64, dry: bool) -> Result<(Vec<String>, String)> {
    let a = arm(run.id)?;
    let mut lines = Vec::with_capacity(10);
    let (warm, measured) = waves(dry);
    let mut rest = run.records.as_slice();
    let mut successes = Vec::new();
    let mut floor = true;
    let mut serial = true;
    let show = |t: Option<u64>| {
        t.filter(|_| !dry)
            .map_or_else(|| "-".into(), |t| t.to_string())
    };
    for (i, (shape, clients)) in cells(a).enumerate() {
        let (all, remaining) = rest.split_at(clients * (warm + measured));
        rest = remaining;
        let (initial, samples) = all.split_at(clients * warm);
        let warm_ok = initial.iter().filter(|s| s.ok).count();
        let mut times = Vec::new();
        let mut digest = Sha256::new();
        for (idx, s) in all.iter().enumerate() {
            if (s.nanoseconds == 0) != (dry || idx < initial.len()) {
                return Err("invalid timing mode".into());
            }
            digest.update([u8::from(s.ok)]);
            digest.update(s.nanoseconds.to_le_bytes());
        }
        let mut elapsed = 0u64;
        for wave in samples.chunks_exact(clients) {
            let mut max = 0;
            for s in wave {
                if s.ok {
                    times.push(s.nanoseconds);
                }
                max = max.max(s.nanoseconds);
            }
            elapsed = elapsed.checked_add(max).ok_or("duration overflow")?;
        }
        times.sort_unstable();
        let n = times.len();
        successes.extend_from_slice(&times);
        floor &= n >= 128;
        serial &= clients != 1 || n == samples.len();
        let [p, q] = run.peaks[i];
        lines.push(format!(
            "CAP_ROW C {} {} {} {clients} {warm_ok} {n} {} {} {} {} {p} {q} {:x}",
            a.id,
            i + 1,
            SHAPES[shape].0,
            samples.len() - n,
            show(Some(elapsed)),
            show(rank95(&times, n)),
            show(rank95(&times, samples.len())),
            digest.finalize()
        ));
    }
    let side = if a.reference { "ref" } else { "trial" };
    let mode = if dry { "byte" } else { "native" };
    lines.push(format!(
        "CAP_ROW A {} {} {} {side} {} {mode} {peak} {} {WORKERS} {BLOCKING} {INPUT_HASH}",
        a.id, a.round, a.opponent, a.cap, run.warm_rss
    ));
    if !rest.is_empty() || lines.iter().any(|line| line.len() >= 200) {
        return Err("report framing error".into());
    }
    successes.sort_unstable();
    let n = successes.len();
    let p50 = show(successes.get(n.saturating_sub(1) / 2).copied());
    let p95 = show(rank95(&successes, n));
    let validity = if dry {
        "dry"
    } else if !serial {
        "serial_refusal"
    } else if !floor {
        "short"
    } else {
        "complete"
    };
    let summary = format!(
        "CAP_SUM ARM id={} round={} pair=4v{} side={side} cap={} offers={} ok={n} valid={validity} p50_ns={p50} p95_ns={p95} rss_bytes={peak}",
        a.id,
        a.round,
        a.opponent,
        a.cap,
        39 * measured
    );
    Ok((lines, summary))
}

fn report(results: &[(Run, u64)], dry: bool) -> Result<String> {
    let mut records = String::new();
    let mut brief = String::new();
    for (i, (run, peak)) in results.iter().enumerate() {
        if run.id != i + 1 {
            return Err("arm order mismatch".into());
        }
        let (lines, summary) = summaries(run, *peak, dry)?;
        for line in lines {
            records.push_str(&line);
            records.push('\n');
        }
        brief.push_str(&summary);
        brief.push('\n');
    }
    let count = records.lines().count();
    if count != 480 || brief.lines().count() != 48 {
        return Err("incomplete comparison".into());
    }
    let digest = Sha256::digest(records.as_bytes());
    brief.push_str(&format!("CAP_SUM END records={count} sha256={digest:x}\n"));
    if brief.len() + 49 * 32 >= 30000 {
        return Err("summary too long".into());
    }
    brief.push_str(&records);
    Ok(brief)
}

fn preflight(dry: bool) -> Result<()> {
    let (t, labels, config) = source(dry)?;
    fixtures(t.as_ref(), &labels, &config, dry)?;
    Ok(())
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [mode, id] if matches!(mode.as_str(), "--arm" | "--byte-arm") => {
            let dry = mode == "--byte-arm";
            let a = arm(id.parse()?)?;
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(WORKERS)
                .max_blocking_threads(BLOCKING)
                .enable_time()
                .build()?;
            let result = runtime.block_on(async {
                tokio::time::timeout(Duration::from_secs(240), run(a, dry)).await
            });
            runtime.shutdown_timeout(Duration::from_secs(5));
            serde_json::to_writer(std::io::stdout().lock(), &result??)?;
            return Ok(());
        }
        [mode] if matches!(mode.as_str(), "--preflight" | "--byte-preflight") => {
            preflight(mode == "--byte-preflight")?;
            println!("CAP_ROW PREFLIGHT {mode} {INPUT_HASH}");
            return Ok(());
        }
        [] => (),
        [mode] if mode == "--dry-run" => (),
        _ => return Err("use --preflight, --byte-preflight, --dry-run, or no arguments".into()),
    }
    let dry = !args.is_empty();
    preflight(dry)?;
    let mut results = Vec::with_capacity(48);
    for id in 1..=48 {
        results.push(collect(arm(id)?, dry)?);
    }
    std::io::stdout()
        .lock()
        .write_all(report(&results, dry)?.as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_preflight_checks_all_three_shapes() {
        preflight(true).unwrap();
        let (tokens, mut table, config) = source(true).unwrap();
        table.ids.swap(0, 1);
        assert!(fixtures(tokens.as_ref(), &table, &config, true).is_err());
    }

    #[test]
    fn full_order_matches_the_registered_pairs_and_cells() {
        let mut hash = Sha256::new();
        let mut counts = [0; 2];
        for id in 1..=48 {
            let a = arm(id).unwrap();
            for (i, (shape, n)) in cells(a).enumerate() {
                let (w, m) = waves(false);
                counts[0] += n * w;
                counts[1] += n * m;
                for x in [
                    id,
                    a.round,
                    a.opponent,
                    usize::from(a.reference),
                    a.cap,
                    i + 1,
                    SHAPES[shape].0,
                    n,
                    w,
                    m,
                ] {
                    hash.update([u8::try_from(x).unwrap()]);
                }
            }
        }
        assert_eq!(counts, [14976, 239616]);
        assert_eq!(
            format!("{:x}", hash.finalize()),
            "2a73ec325d6aa9f5a0a29343435e1be2a5cf2eb767545e36168088442848df5f"
        );
        assert!(arm(0).is_err() && arm(49).is_err());
    }

    #[test]
    fn only_preparation_refusals_are_eligible() {
        let status = StatusCode::SERVICE_UNAVAILABLE;
        let body=br#"{"error":{"code":"server_busy","message":"too many /v1/systemone requests are being prepared; retry shortly"}}"#;
        assert!(!classify(status, body, &Value::Null).unwrap());
        for message in [
            "pending-job queue is full",
            "--systemone-time-limit-secs",
            "--max-cpu-requests",
        ] {
            let v = json!({"error":{"code":"server_busy","message":message}});
            assert!(classify(status, &serde_json::to_vec(&v).unwrap(), &Value::Null).is_err());
        }
        assert!(classify(StatusCode::OK, b"{}", &Value::Null).is_err());
    }

    #[test]
    fn complete_report_commits_to_each_record_and_newline() {
        let mut runs = (1..=48)
            .map(|id| {
                (
                    Run {
                        id,
                        warm_rss: 0,
                        peaks: vec![[1, 1]; 9],
                        records: vec![
                            Sample {
                                ok: true,
                                nanoseconds: 0
                            };
                            39
                        ],
                    },
                    0,
                )
            })
            .collect::<Vec<_>>();
        let text = report(&runs, true).unwrap();
        let (summary, full) = text.split_at(text.find("CAP_ROW ").unwrap());
        assert!(summary.lines().all(|line| line.starts_with("CAP_SUM ")));
        assert!(full.lines().all(|line| line.starts_with("CAP_ROW ")));
        assert_eq!(full.lines().count(), 480);
        assert!(summary.len() + 49 * 32 < 30000);
        assert_eq!(full.matches("CAP_ROW C ").count(), 432);
        assert_eq!(full.matches("CAP_ROW A ").count(), 48);
        assert_eq!(summary.lines().count(), 49);
        assert!(summary.ends_with("CAP_SUM END records=480 sha256=532272f4869e3d4007d2bbeeb603a21b845967925dc438cd96442c0273962e83\n"));
        assert!(report(&runs[..47], true).is_err());
        runs.swap(0, 1);
        assert!(report(&runs, true).is_err());
    }

    #[test]
    fn all_offer_rank_includes_rejections() {
        let sorted = (1..=380).collect::<Vec<_>>();
        assert_eq!(rank95(&sorted, 380), Some(361));
        assert_eq!(rank95(&sorted, 400), Some(380));
        assert_eq!(rank95(&sorted[..379], 400), None);
        assert_eq!(rank95(&[], 0), None);
    }

    #[test]
    fn resident_size_needs_one_label_and_positive_bytes() {
        let line = "   4259840  maximum resident set size\n";
        assert_eq!(
            parse_rss(format!("noise\n{line}42 page faults\n").as_bytes()).unwrap(),
            4259840
        );
        assert!(parse_rss(line.repeat(2).as_bytes()).is_err());
        assert!(parse_rss(b"0 maximum resident set size").is_err());
        assert!(parse_rss(b"42 page faults").is_err());
        assert!(parse_rss(b"x maximum resident set size").is_err());
    }
}
