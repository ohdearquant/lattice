//! Offline Qwen4 sparse history demand. A query sees one snapshot of its own layer.

use std::collections::BTreeMap;
use std::fmt;
use std::io::BufRead;

use serde::{Deserialize, Serialize};

const WINDOWS: [usize; 4] = [512, 1024, 2048, 4096];
const GROUP_BYTES: u32 = 8192;
const GROUP_SIZE: u32 = 4;
// The Metal selector checks twice the number of positions as a u32.
const MAX_GROUPS: u32 = (u32::MAX / 2) / GROUP_SIZE;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    token_idx: usize,
    layer_idx: u32,
    group_ids: Vec<u32>,
}

#[derive(Serialize)]
struct Demand {
    token_idx: usize,
    selected_groups: u32,
    missing_groups: [u32; 4],
    missing_bytes: [u32; 4],
}

impl Demand {
    fn new(token_idx: usize, selected_groups: u32, missing_groups: [u32; 4]) -> Self {
        Self {
            token_idx,
            selected_groups,
            missing_groups,
            missing_bytes: missing_groups.map(|n| n * GROUP_BYTES),
        }
    }
}

#[derive(Default)]
struct Layer {
    last: Option<usize>,
    recent: Vec<u32>,
    measured: Vec<Demand>,
}

impl Layer {
    fn record(&mut self, row: Row, first: usize, start: usize) -> Result<(), &'static str> {
        if self.last.map_or(Some(first), |n| n.checked_add(1)) != Some(row.token_idx) {
            return Err("expected consecutive tokens in each layer with a common start");
        }
        let ids = row.group_ids;
        if ids.len() > 512
            || ids.windows(2).any(|w| w[0] >= w[1])
            || ids.last().is_some_and(|&id| id >= MAX_GROUPS)
        {
            return Err("expected at most 512 strictly increasing whole-group ids in range");
        }

        // Oldest first. Rank counts newer groups in the original snapshot, even if
        // one of those groups is about to move. Insert this token only after scoring.
        let mut rank = self.recent.len();
        let mut misses = [ids.len() as u32; 4];
        self.recent.retain(|id| {
            rank -= 1;
            if ids.binary_search(id).is_err() {
                return true;
            }
            for (miss, window) in misses.iter_mut().zip(WINDOWS) {
                *miss -= u32::from(rank < window);
            }
            false
        });
        let excess = (self.recent.len() + ids.len()).saturating_sub(WINDOWS[3]);
        self.recent.drain(..excess);
        self.recent.extend_from_slice(&ids);
        self.last = Some(row.token_idx);
        if row.token_idx >= start {
            self.measured
                .push(Demand::new(row.token_idx, ids.len() as u32, misses));
        }
        Ok(())
    }
}

#[derive(Serialize)]
struct Summary {
    capacity_groups: usize,
    mean_groups: f64,
    p50_groups: u32,
    p99_groups: u32,
    mean_bytes: f64,
    p50_bytes: u32,
    p99_bytes: u32,
}

#[derive(Serialize)]
struct Series {
    summary: [Summary; 4],
    per_token: Vec<Demand>,
}

impl Series {
    fn new(per_token: Vec<Demand>) -> Self {
        let n = per_token.len();
        let summary = std::array::from_fn(|i| {
            let mut values: Vec<_> = per_token.iter().map(|row| row.missing_groups[i]).collect();
            values.sort_unstable();
            let mean = values.iter().map(|&v| u64::from(v)).sum::<u64>() as f64 / n as f64;
            // Nearest rank, written from the top so n * 99 cannot overflow.
            let p50 = values[(n - 1) / 2];
            let p99 = values[n - 1 - n / 100];
            Summary {
                capacity_groups: WINDOWS[i],
                mean_groups: mean,
                p50_groups: p50,
                p99_groups: p99,
                mean_bytes: mean * f64::from(GROUP_BYTES),
                p50_bytes: p50 * GROUP_BYTES,
                p99_bytes: p99 * GROUP_BYTES,
            }
        });
        Self { summary, per_token }
    }
}

#[derive(Serialize)]
pub(super) struct Report {
    trace_start: usize,
    measured_start: usize,
    positions_per_group: u32,
    bytes_per_group: u32,
    capacities: [usize; 4],
    per_layer: BTreeMap<u32, Series>,
    all_layers: Series,
}

pub(super) fn replay(reader: impl BufRead, start: Option<usize>) -> Result<Report, String> {
    let mut layers = BTreeMap::<u32, Layer>::new();
    let mut first = None;
    for (i, line) in reader.lines().enumerate() {
        let no = i + 1;
        let line = line.map_err(|e| format!("line {no}: {e}"))?;
        let line = line.trim_start_matches([' ', '\t', '\r']);
        if line.is_empty() {
            continue;
        }
        if !line.starts_with('{') {
            return Err(format!("line {no}: expected a JSON object"));
        }
        let row: Row = serde_json::from_str(line).map_err(|e| format!("line {no}: {e}"))?;
        let initial = *first.get_or_insert(row.token_idx);
        layers
            .entry(row.layer_idx)
            .or_default()
            .record(row, initial, start.unwrap_or(initial))
            .map_err(|e| format!("line {no}: {e}"))?;
        if layers.len() > 10 {
            return Err(format!("line {no}: Qwen4 has only ten sparse layers"));
        }
    }
    let trace_start = first.ok_or("empty history trace")?;
    let measured_start = start.unwrap_or(trace_start);
    let count = layers
        .values()
        .next()
        .map_or(0, |layer| layer.measured.len());
    if measured_start < trace_start
        || count == 0
        || layers.values().any(|l| l.measured.len() != count)
    {
        return Err(
            "expected the same token range in every layer, including the first measured token"
                .into(),
        );
    }
    // Percentiles of per-token totals cannot be recovered from layer percentiles.
    let totals = (0..count)
        .map(|i| {
            let mut selected = 0;
            let mut missing = [0; 4];
            for layer in layers.values() {
                let row = &layer.measured[i];
                selected += row.selected_groups;
                for (total, n) in missing.iter_mut().zip(row.missing_groups) {
                    *total += n;
                }
            }
            Demand::new(measured_start + i, selected, missing)
        })
        .collect();
    Ok(Report {
        trace_start,
        measured_start,
        positions_per_group: GROUP_SIZE,
        bytes_per_group: GROUP_BYTES,
        capacities: WINDOWS,
        per_layer: layers
            .into_iter()
            .map(|(id, l)| (id, Series::new(l.measured)))
            .collect(),
        all_layers: Series::new(totals),
    })
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "history  {} measured tokens from {}  {GROUP_BYTES} bytes/group",
            self.all_layers.per_token.len(),
            self.measured_start
        )?;
        writeln!(
            f,
            "layer  groups kept  mean/p50/p99 missing groups  mean/p50/p99 bytes"
        )?;
        for (label, series) in self
            .per_layer
            .iter()
            .map(|(id, s)| (id.to_string(), s))
            .chain([("all".to_owned(), &self.all_layers)])
        {
            for s in &series.summary {
                writeln!(
                    f,
                    "{label}  {}  {:.3} {} {}  {:.2} {} {}",
                    s.capacity_groups,
                    s.mean_groups,
                    s.p50_groups,
                    s.p99_groups,
                    s.mean_bytes,
                    s.p50_bytes,
                    s.p99_bytes
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "history/tests.rs"]
mod tests;
