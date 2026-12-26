//! Offline MoE expert-cache admission-policy simulator (issue #682 Stage 3).
//!
//! Use one trace with the original per-token cache simulation or add a read cost
//! and one trace per session to replay coalesced, concurrent reads.
//!
//! ```text
//! moe_admission_sim --trace a.jsonl --num-slots 32 --top-k 8 [--window 8]
//! moe_admission_sim --trace a.jsonl --trace b.jsonl --num-slots 16 --top-k 8 \
//!   --bytes-per-expert 1966080 --json-out report.json
//! ```

use lattice_model_qwen35::moe_admission::{
    PolicySpec, SimConfig, format_table, group_by_layer, read_trace, replay::replay_reads,
    run_simulation,
};
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;

const USAGE: &str = "moe_admission_sim --trace <path.jsonl> --num-slots <N> --top-k <K>
    [--window <W> | --bytes-per-expert <B> [--trace <path.jsonl> ...]] [--json-out <path>]

One JSON object per layer_idx and token_idx with selected_ids.
Default mode replays LRU, ARC and frequency admission (window 8, N >= K).
Read mode requires B > 0, the combined gate/up and down bytes charged per expert miss.
Provide 1 to 8 files in session order, with aligned token_idx steps and matching layers.
N counts persistent slots per layer, excluding transient reads. N can be zero here.
Train on the first half of distinct steps, then score LRU, fixed hot, bypass and the
offline bound. Simultaneous requesters share a miss. No engine timings are inferred.";

struct Args {
    traces: Vec<PathBuf>,
    config: SimConfig,
    window: Option<usize>,
    bytes: Option<u64>,
    json_out: Option<PathBuf>,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut traces = Vec::new();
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
            "--num-slots" => num_slots = Some(number()?),
            "--top-k" => top_k = Some(number()?),
            "--window" => window = Some(number()?),
            "--bytes-per-expert" => bytes = Some(number()? as u64),
            "--json-out" => json_out = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown argument {flag}")),
        }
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
        config: SimConfig {
            num_slots: num_slots.ok_or("--num-slots is required")?,
            top_k: top_k.ok_or("--top-k is required")?,
        },
    })
}

fn write_json(path: Option<PathBuf>, reports: &impl serde::Serialize) -> Result<(), String> {
    if let Some(path) = path {
        let json = serde_json::to_string_pretty(reports).map_err(|e| e.to_string())?;
        std::fs::write(&path, json)
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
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
    if let Some(bytes) = args.bytes {
        let readers = args
            .traces
            .iter()
            .map(open)
            .collect::<Result<Vec<_>, _>>()?;
        let reports = replay_reads(readers, args.config, bytes)?;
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
    let reports = run_simulation(&layers, &args.config, &policies)?;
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
    }
}
