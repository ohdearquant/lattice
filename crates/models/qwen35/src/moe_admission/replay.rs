//! Shared reads from a tier of equal-size experts. Each input file is one session and
//! token indices are global steps. Persistent slots exclude transient work space.
//! Decisions take effect after the whole layer step, so even zero slots is meaningful.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::io::BufRead;

use serde::Serialize;

use super::{SimConfig, trace_rows};

const SESSIONS: usize = 8;
// LCM(1..=8) keeps each token's share of a coalesced read exact through percentile selection.
const UNITS: u64 = 840;

#[derive(Default)]
struct Batch {
    active: u8,
    picks: Vec<(usize, u8)>,
}

type Layers = BTreeMap<usize, BTreeMap<usize, Batch>>;

fn schedule(readers: Vec<impl BufRead>, top_k: usize) -> Result<Layers, String> {
    if !(1..=SESSIONS).contains(&readers.len()) || top_k == 0 {
        return Err("expected one to eight traces and positive top_k".into());
    }
    let mut layers = Layers::new();
    let mut steps = BTreeMap::<usize, u8>::new();
    for (session, reader) in readers.into_iter().enumerate() {
        let bit = 1u8 << session;
        let mut empty = true;
        for result in trace_rows(reader) {
            let row = result.map_err(|e| format!("session {session}: {e}"))?;
            empty = false;
            let layer = row.layer_idx;
            let step = row.token_idx;
            let batch = layers.entry(layer).or_default().entry(step).or_default();
            if batch.active & bit != 0 {
                return Err(format!(
                    "duplicate session {session} layer {layer} step {step}"
                ));
            }
            let mut ids = row.selected_ids;
            ids.sort_unstable();
            if ids.is_empty() || ids.len() > top_k || ids.windows(2).any(|w| w[0] == w[1]) {
                return Err(format!(
                    "session {session} layer {layer} step {step}: expected 1..={top_k} distinct experts"
                ));
            }
            *steps.entry(step).or_default() |= bit;
            batch.active |= bit;
            batch.picks.extend(ids.into_iter().map(|id| (id, bit)));
        }
        if empty {
            return Err(format!("empty trace for session {session}"));
        }
    }
    if steps.len() < 2 {
        return Err("need at least two distinct steps for training and measurement".into());
    }
    for (layer, batches) in &mut layers {
        for (&step, &active) in &steps {
            let Some(batch) = batches.get_mut(&step).filter(|b| b.active == active) else {
                return Err(format!("incomplete layer {layer} at step {step}"));
            };
            batch.picks.sort_unstable_by_key(|&(id, _)| id);
            batch.picks.dedup_by(|later, first| {
                if later.0 != first.0 {
                    return false;
                }
                first.1 |= later.1;
                true
            });
        }
    }
    Ok(layers)
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Policy {
    #[serde(rename = "step-lru")]
    Lru,
    FixedHot,
    Bypass,
    Offline,
}

// Lower scores win. An incoming expert can itself be the worst choice, so evict
// after considering it, never before. Equal scores favour smaller expert IDs.
#[derive(Default)]
struct Cache {
    score: HashMap<usize, usize>,
    order: BTreeSet<(usize, usize)>,
}

impl Cache {
    fn expire(&mut self, step: usize) {
        // Expire every interval ending now before competing for the next step.
        // Otherwise a hit processed late can displace an earlier, nearer reuse.
        while self.order.first().is_some_and(|&(end, _)| end == step) {
            if let Some((_, id)) = self.order.pop_first() {
                self.score.remove(&id);
            }
        }
    }

    fn offer(&mut self, id: usize, score: usize, slots: usize) {
        if let Some(old) = self.score.insert(id, score) {
            self.order.remove(&(old, id));
        }
        self.order.insert((score, id));
        if self.order.len() > slots
            && let Some((_, victim)) = self.order.pop_last()
        {
            self.score.remove(&victim);
        }
    }
}

#[derive(Default, Clone, Serialize)]
struct Counts {
    hits: u64,
    misses: u64,
    hit_rate: f64,
}

impl Counts {
    fn add(&mut self, hit: bool) {
        if hit {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
    }

    fn finish(&mut self) {
        self.hit_rate = self.hits as f64 / (self.hits + self.misses).max(1) as f64;
    }
}

#[derive(Default, Clone, Serialize)]
struct Session {
    session: usize,
    #[serde(flatten)]
    logical: Counts,
    bytes: f64,
    #[serde(skip)]
    units: u64,
}

#[derive(Serialize)]
struct Layer {
    layer: usize,
    #[serde(flatten)]
    distinct: Counts,
    per_session: Vec<Session>,
}

/// Per-policy statistics on the same held-out steps. Layer hits count distinct requests.
/// Session hits count selections, and byte charges are shared only by their requesters.
#[derive(Serialize)]
pub struct ReadReport {
    policy: Policy,
    slots_per_layer: usize,
    bytes_per_expert: u64,
    training_steps: usize,
    measured_steps: usize,
    measured_tokens: usize,
    total_bytes: u64,
    mean_bytes_per_step: f64,
    p99_bytes_per_step: u64,
    mean_bytes_per_token: f64,
    p99_bytes_per_token: f64,
    per_layer: Vec<Layer>,
    per_session: Vec<Session>,
}

#[derive(Default)]
struct Cost {
    reads: u64,
    shares: [u64; SESSIONS],
}

fn members(mask: u8) -> impl Iterator<Item = usize> {
    (0..SESSIONS).filter(move |&i| mask & (1 << i) != 0)
}

fn sessions(n: usize) -> Vec<Session> {
    (0..n)
        .map(|session| Session {
            session,
            ..Session::default()
        })
        .collect()
}

fn replay_layer(
    policy: Policy,
    batches: &BTreeMap<usize, Batch>,
    slots: usize,
    costs: &mut [Cost],
    row: &mut Layer,
) {
    let split = batches.len() / 2;
    let mut cache = Cache::default();
    let mut frequency = HashMap::<usize, usize>::new();
    let mut future = HashMap::<usize, Vec<usize>>::new();
    if matches!(policy, Policy::Offline) {
        for (i, batch) in batches.values().enumerate().skip(split).rev() {
            for &(id, _) in &batch.picks {
                future.entry(id).or_default().push(i);
            }
        }
    }
    for (i, batch) in batches.values().enumerate() {
        if let Some(index) = i.checked_sub(split) {
            let cost = &mut costs[index];
            for &(id, mask) in &batch.picks {
                let hit = cache.score.contains_key(&id);
                row.distinct.add(hit);
                cost.reads += u64::from(!hit);
                let units = if hit {
                    0
                } else {
                    UNITS / u64::from(mask.count_ones())
                };
                for s in members(mask) {
                    let session = &mut row.per_session[s];
                    session.logical.add(hit);
                    session.units += units;
                    cost.shares[s] += units;
                }
            }
        }
        if matches!(policy, Policy::Offline) && i >= split {
            cache.expire(i);
        }
        for &(id, _) in &batch.picks {
            match policy {
                Policy::Lru => cache.offer(id, usize::MAX - i, slots),
                Policy::FixedHot if i < split => {
                    let count = frequency.entry(id).or_default();
                    *count += 1;
                    cache.offer(id, usize::MAX - *count, slots);
                }
                Policy::Bypass if cache.order.len() < slots => cache.offer(id, i, slots),
                Policy::Offline => {
                    // A saved read occupies one slot until the next use. On overflow,
                    // discarding the latest end leaves the most room for other intervals.
                    // Training only establishes eligibility. Charging starts at the split.
                    if let Some(uses) = future.get_mut(&id) {
                        if i >= split {
                            uses.pop();
                        }
                        cache.offer(id, uses.last().copied().unwrap_or(usize::MAX), slots);
                    }
                }
                _ => {}
            }
        }
    }
}

fn p99(mut values: Vec<u64>) -> u64 {
    let n = values.len();
    *values.select_nth_unstable(n - 1 - n / 100).1
}

fn measure(
    layers: &Layers,
    n: usize,
    policy: Policy,
    slots: usize,
    bytes: u64,
) -> Result<ReadReport, String> {
    let steps = layers.values().next().ok_or("no layers")?;
    let split = steps.len() / 2;
    let mut costs: Vec<_> = (split..steps.len()).map(|_| Cost::default()).collect();
    let mut per_session = sessions(n);
    let mut per_layer = Vec::with_capacity(layers.len());
    let charge = |units: u64| units as f64 * bytes as f64 / UNITS as f64;
    for (&layer, batches) in layers {
        let mut row = Layer {
            layer,
            distinct: Counts::default(),
            per_session: sessions(n),
        };
        replay_layer(policy, batches, slots, &mut costs, &mut row);
        row.distinct.finish();
        for (total, part) in per_session.iter_mut().zip(&mut row.per_session) {
            part.logical.finish();
            part.bytes = charge(part.units);
            total.logical.hits += part.logical.hits;
            total.logical.misses += part.logical.misses;
            total.units += part.units;
        }
        per_layer.push(row);
    }
    for session in &mut per_session {
        session.logical.finish();
        session.bytes = charge(session.units);
    }
    let mut total = 0u64;
    let mut per_step = Vec::with_capacity(costs.len());
    let mut per_token = Vec::new();
    for (cost, batch) in costs.iter().zip(steps.values().skip(split)) {
        let read = cost
            .reads
            .checked_mul(bytes)
            .ok_or("step byte count overflow")?;
        total = total.checked_add(read).ok_or("total byte count overflow")?;
        per_step.push(read);
        per_token.extend(members(batch.active).map(|s| cost.shares[s]));
    }
    Ok(ReadReport {
        policy,
        slots_per_layer: slots,
        bytes_per_expert: bytes,
        training_steps: split,
        measured_steps: per_step.len(),
        measured_tokens: per_token.len(),
        total_bytes: total,
        mean_bytes_per_step: total as f64 / per_step.len() as f64,
        p99_bytes_per_step: p99(per_step),
        mean_bytes_per_token: total as f64 / per_token.len() as f64,
        p99_bytes_per_token: charge(p99(per_token)),
        per_layer,
        per_session,
    })
}

/// Replay one to eight JSONL sessions. The first half of distinct steps trains all policies.
/// A hit is determined before the step. Missing experts can be served without admission.
/// The offline bound minimises total reads, not tail latency or per-session miss counts.
///
/// # Errors
///
/// Rejects invalid, incomplete or empty traces, zero read size and byte count overflow.
pub fn replay_reads(
    readers: Vec<impl BufRead>,
    config: SimConfig,
    bytes_per_expert: u64,
) -> Result<Vec<ReadReport>, String> {
    if bytes_per_expert == 0 {
        return Err("bytes_per_expert must be positive".into());
    }
    let n = readers.len();
    let layers = schedule(readers, config.top_k)?;
    [
        Policy::Lru,
        Policy::FixedHot,
        Policy::Bypass,
        Policy::Offline,
    ]
    .into_iter()
    .map(|policy| measure(&layers, n, policy, config.num_slots, bytes_per_expert))
    .collect()
}

impl fmt::Display for ReadReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self.policy {
            Policy::Lru => "step-lru",
            Policy::FixedHot => "fixed-hot",
            Policy::Bypass => "bypass",
            Policy::Offline => "offline",
        };
        writeln!(
            f,
            "{label}  {} sessions  {} steps  {} tokens  {} bytes",
            self.per_session.len(),
            self.measured_steps,
            self.measured_tokens,
            self.total_bytes
        )?;
        writeln!(
            f,
            "  bytes/token  mean {:.2}  p99 {:.2}    bytes/step  mean {:.2}  p99 {}",
            self.mean_bytes_per_token,
            self.p99_bytes_per_token,
            self.mean_bytes_per_step,
            self.p99_bytes_per_step
        )?;
        for row in &self.per_layer {
            writeln!(
                f,
                "  layer {}  hit {:.2}%  {} hits  {} reads",
                row.layer,
                100.0 * row.distinct.hit_rate,
                row.distinct.hits,
                row.distinct.misses
            )?;
        }
        for session in &self.per_session {
            writeln!(
                f,
                "  session {}  hit {:.2}%  {:.2} bytes",
                session.session,
                100.0 * session.logical.hit_rate,
                session.bytes
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
