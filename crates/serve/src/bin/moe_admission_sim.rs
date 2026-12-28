//! Offline replay of expert caches and sparse attention history.
//!
//! Use one trace with the original per-token cache simulation or add a read cost
//! and one trace per session to replay coalesced, concurrent reads.
//!
//! ```text
//! moe_admission_sim --trace a.jsonl --num-slots 32 --top-k 8 [--window 8]
//! moe_admission_sim --trace a.jsonl --trace b.jsonl --num-slots 16 --top-k 8 \
//!   --bytes-per-expert 1966080 --json-out report.json
//! moe_admission_sim --history-trace groups.jsonl --history-start 32768 --json-out reads.json
//! ```

#[path = "moe_admission_sim/history.rs"]
mod history;

use lattice_model_qwen35::moe_admission::{
    PolicySpec, SimConfig, format_table, group_by_layer, read_trace, replay::replay_reads,
    run_simulation,
};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::PathBuf;

const USAGE: &str = "moe_admission_sim --trace <path.jsonl> --num-slots <N> --top-k <K>
    [--window <W> | --bytes-per-expert <B> [--trace <path.jsonl> ...]] [--json-out <path>]

moe_admission_sim --history-trace <path.jsonl> [--history-start <token>] [--json-out <path>]

History mode takes one sequence with layer_idx, token_idx and group_ids per JSON line.
Use up to 512 distinct whole groups of four positions in ascending order, excluding the
tail. Token indices must be consecutive in each layer and span the same range.
Earlier rows warm the history before the first measured token (default first in file).
Score all groups before updating each layer in list order. Retain the most recent
512, 1024, 2048 or 4096 distinct groups. Charge 8192 bytes per miss.
JSON includes individual tokens and nearest-rank percentiles.

Expert modes take one JSON object per layer_idx and token_idx with selected_ids.
Default mode replays LRU, ARC and frequency admission (window 8, N >= K).
Read mode requires B > 0, the combined gate/up and down bytes charged per expert miss.
Provide 1 to 8 files in session order, with aligned token_idx steps and matching layers.
N counts persistent slots per layer, excluding transient reads. N can be zero here.
Train on the first half of distinct steps, then score LRU, fixed hot, bypass and the
offline bound. Simultaneous requesters share a miss. No engine timings are inferred.";

enum Mode {
    Experts(SimConfig),
    History(Option<usize>),
}

struct Args {
    traces: Vec<PathBuf>,
    mode: Mode,
    window: Option<usize>,
    bytes: Option<u64>,
    json_out: Option<PathBuf>,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut traces = Vec::new();
    let mut history = false;
    let mut start = None;
    let mut num_slots = None;
    let mut top_k = None;
    let mut window = None;
    let mut bytes = None;
    let mut json_out = None;
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("{flag} requires an argument"))?;
        let number = || {
            value
                .parse::<usize>()
                .map_err(|_| format!("invalid {flag} value {value:?}"))
        };
        match flag.as_str() {
            "--trace" => traces.push(PathBuf::from(value)),
            "--history-trace" => {
                history = true;
                traces.push(PathBuf::from(value));
            }
            "--history-start" if start.is_none() => start = Some(number()?),
            "--num-slots" => num_slots = Some(number()?),
            "--top-k" => top_k = Some(number()?),
            "--window" => window = Some(number()?),
            "--bytes-per-expert" => bytes = Some(number()? as u64),
            "--json-out" => json_out = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    if history {
        if traces.len() != 1
            || num_slots.is_some()
            || top_k.is_some()
            || window.is_some()
            || bytes.is_some()
        {
            return Err("history mode requires one trace and no expert options".into());
        }
        return Ok(Args {
            traces,
            mode: Mode::History(start),
            window,
            bytes,
            json_out,
        });
    }
    if start.is_some() {
        return Err("--history-start requires --history-trace".into());
    }
    if !(1..=8).contains(&traces.len()) || (traces.len() > 1 && bytes.is_none()) {
        return Err("supply one trace, or 1 to 8 traces with --bytes-per-expert".into());
    }
    if bytes.is_some() && window.is_some() {
        return Err("--window applies only to frequency admission".into());
    }
    Ok(Args {
        traces,
        window,
        bytes,
        json_out,
        mode: Mode::Experts(SimConfig {
            num_slots: num_slots.ok_or("--num-slots is required")?,
            top_k: top_k.ok_or("--top-k is required")?,
        }),
    })
}

fn write_json(path: Option<PathBuf>, reports: &impl serde::Serialize) -> Result<(), String> {
    if let Some(path) = path {
        // The history report contains one row per layer and measured token.
        let write = || -> std::io::Result<()> {
            let mut out = BufWriter::new(File::create(&path)?);
            serde_json::to_writer_pretty(&mut out, reports)?;
            out.flush()
        };
        write().map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        eprintln!(
            "[moe_admission_sim] wrote JSON report to {}",
            path.display()
        );
    }
    Ok(())
}

fn run(args: Args) -> Result<(), String> {
    let open = |path: &PathBuf| {
        File::open(path)
            .map(BufReader::new)
            .map_err(|e| format!("failed to open trace {}: {e}", path.display()))
    };
    let config = match args.mode {
        Mode::History(start) => {
            let report = history::replay(open(&args.traces[0])?, start)?;
            println!("{report}");
            return write_json(args.json_out, &report);
        }
        Mode::Experts(config) => config,
    };
    if let Some(bytes) = args.bytes {
        let readers = args
            .traces
            .iter()
            .map(open)
            .collect::<Result<Vec<_>, _>>()?;
        let reports = replay_reads(readers, config, bytes)?;
        for report in &reports {
            println!("{report}");
        }
        return write_json(args.json_out, &reports);
    }
    let path = &args.traces[0];
    let records = read_trace(open(path)?)
        .map_err(|e| format!("failed to parse trace {}: {e}", path.display()))?;
    if records.is_empty() {
        return Err(format!("trace {} contains zero records", path.display()));
    }
    let num_records = records.len();
    let layers = group_by_layer(records);
    eprintln!(
        "[moe_admission_sim] loaded {num_records} records across {} layers from {}",
        layers.len(),
        path.display()
    );
    let policies = [
        PolicySpec::Lru,
        PolicySpec::Arc,
        PolicySpec::FreqAdmission {
            window: args.window.unwrap_or(8),
        },
    ];
    let reports = run_simulation(&layers, &config, &policies)?;
    println!("{}", format_table(&reports));
    write_json(args.json_out, &reports)
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.iter().any(|s| s == "-h" || s == "--help") {
        println!("{USAGE}");
        return;
    }
    let args = parse_args(args.into_iter()).unwrap_or_else(|e| {
        eprintln!("{e}\n{USAGE}");
        std::process::exit(1);
    });
    if let Err(e) = run(args) {
        eprintln!("simulation failed: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_cost_selects_the_new_mode_only() {
        let parse = |tail: &str| {
            let text = format!("--num-slots 2 --top-k 1 --trace a {tail}");
            parse_args(text.split_whitespace().map(str::to_owned))
        };
        assert!(parse("--window 4").unwrap().bytes.is_none());
        assert!(parse("--trace b").is_err());
        assert!(parse("--bytes-per-expert 8 --window 4").is_err());
        let args = parse("--trace b --bytes-per-expert 32").unwrap();
        assert_eq!(args.traces, [PathBuf::from("a"), PathBuf::from("b")]);
        assert_eq!(args.bytes, Some(32));
        let Mode::Experts(config) = args.mode else {
            panic!("expected expert mode")
        };
        assert_eq!((config.num_slots, config.top_k), (2, 1));
    }

    #[test]
    fn history_cli_writes_only_a_complete_replay() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ids");
        let out = dir.path().join("report");
        let run_file = || {
            let args = [
                "--history-trace",
                path.to_str().unwrap(),
                "--history-start",
                "1",
                "--json-out",
                out.to_str().unwrap(),
            ];
            run(parse_args(args.into_iter().map(str::to_owned))?)
        };
        let input = concat!(
            "{\"token_idx\":0,\"layer_idx\":3,\"group_ids\":[7]}\n",
            "{\"token_idx\":1,\"layer_idx\":3,\"group_ids\":[7,9]}\n"
        );
        std::fs::write(&path, input).unwrap();
        run_file().unwrap();
        let saved = std::fs::read(&out).unwrap();
        let expected = history::replay(input.as_bytes(), Some(1)).unwrap();
        assert_eq!(saved, serde_json::to_vec_pretty(&expected).unwrap());
        std::fs::write(&path, format!("{input}bad")).unwrap();
        assert!(run_file().is_err());
        assert_eq!(saved, std::fs::read(&out).unwrap());
        assert!(write_json(Some(dir.path().to_owned()), &expected).is_err());
    }

    #[test]
    fn history_has_one_trace_and_no_expert_parameters() {
        let parse = |text: &str| parse_args(text.split_whitespace().map(str::to_owned));
        let args = parse("--history-start 10000 --history-trace a --json-out report").unwrap();
        assert!(matches!(args.mode, Mode::History(Some(10000))));
        assert_eq!(args.traces, [PathBuf::from("a")]);
        assert_eq!(args.json_out, Some(PathBuf::from("report")));
        assert!(matches!(
            parse("--history-trace a").unwrap().mode,
            Mode::History(None)
        ));
        assert!(parse("--trace a --num-slots 2 --top-k 1 --history-start 1").is_err());
        for extra in [
            "--trace b",
            "--history-trace b",
            "--num-slots 1",
            "--top-k 8",
            "--window 2",
            "--bytes-per-expert 8",
            "--history-start -1",
            "--history-start 0 --history-start 1",
        ] {
            assert!(
                parse(&format!("--history-trace a {extra}")).is_err(),
                "{extra}"
            );
        }
    }
}
