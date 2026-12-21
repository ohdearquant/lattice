use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

pub(crate) type Ranks = HashMap<String, HashMap<String, usize>>;

pub(crate) fn build_ranks(merges: Vec<(String, String)>) -> Ranks {
    let mut ranks = Ranks::new();
    for (rank, (left, right)) in merges.into_iter().enumerate() {
        // A duplicate pair must keep its first (highest-priority) rank.
        ranks.entry(left).or_default().entry(right).or_insert(rank);
    }
    ranks
}

#[derive(Debug, Clone)]
struct Node {
    token: String,
    prev: Option<usize>,
    next: Option<usize>,
    alive: bool,
    version: u64,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct Candidate {
    rank: usize,
    left: usize,
    right: usize,
    left_version: u64,
    right_version: u64,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.right.cmp(&self.right))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn push_candidate(ranks: &Ranks, nodes: &[Node], heap: &mut BinaryHeap<Candidate>, left: usize) {
    let Some(right) = nodes[left].next else {
        return;
    };
    if !nodes[left].alive || !nodes[right].alive {
        return;
    }
    let Some(rank) = ranks
        .get(nodes[left].token.as_str())
        .and_then(|inner| inner.get(nodes[right].token.as_str()))
        .copied()
    else {
        return;
    };
    heap.push(Candidate {
        rank,
        left,
        right,
        left_version: nodes[left].version,
        right_version: nodes[right].version,
    });
}

pub(crate) fn apply(ranks: &Ranks, symbols: impl IntoIterator<Item = String>) -> Vec<String> {
    let nodes = symbols
        .into_iter()
        .enumerate()
        .map(|(idx, token)| Node {
            token,
            prev: idx.checked_sub(1),
            next: None,
            alive: true,
            version: 0,
        })
        .collect();
    merge_nodes(ranks, nodes)
}

fn merge_nodes(ranks: &Ranks, mut nodes: Vec<Node>) -> Vec<String> {
    if nodes.is_empty() {
        return Vec::new();
    }
    for idx in 0..nodes.len().saturating_sub(1) {
        nodes[idx].next = Some(idx + 1);
    }

    let mut heap = BinaryHeap::new();
    for idx in 0..nodes.len().saturating_sub(1) {
        push_candidate(ranks, &nodes, &mut heap, idx);
    }

    while let Some(candidate) = heap.pop() {
        if candidate.left >= nodes.len() || candidate.right >= nodes.len() {
            continue;
        }
        let left = &nodes[candidate.left];
        let right = &nodes[candidate.right];
        if !left.alive
            || !right.alive
            || left.next != Some(candidate.right)
            || left.version != candidate.left_version
            || right.version != candidate.right_version
        {
            continue;
        }

        let right_next = nodes[candidate.right].next;
        let right_token = nodes[candidate.right].token.clone();
        nodes[candidate.left].token.push_str(right_token.as_str());
        nodes[candidate.left].version = nodes[candidate.left].version.wrapping_add(1);
        nodes[candidate.left].next = right_next;

        if let Some(next) = right_next {
            nodes[next].prev = Some(candidate.left);
            // Changing only prev leaves the queued (next, next.next) pair valid.
        }

        nodes[candidate.right].alive = false;
        nodes[candidate.right].version = nodes[candidate.right].version.wrapping_add(1);

        if let Some(prev) = nodes[candidate.left].prev {
            push_candidate(ranks, &nodes, &mut heap, prev);
        }
        push_candidate(ranks, &nodes, &mut heap, candidate.left);
    }

    let mut first = 0usize;
    while first < nodes.len() && !nodes[first].alive {
        first += 1;
    }
    if first >= nodes.len() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut current = Some(first);
    while let Some(idx) = current {
        if nodes[idx].alive {
            out.push(nodes[idx].token.clone());
        }
        current = nodes[idx].next;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_keeps_leftmost_ties_and_rechecks_only_changed_neighbors() {
        let run = |symbols: &str, pairs: &[(&str, &str)]| {
            let ranks = build_ranks(
                pairs
                    .iter()
                    .map(|&(a, b)| (a.to_owned(), b.to_owned()))
                    .collect(),
            );
            apply(&ranks, symbols.split_ascii_whitespace().map(str::to_owned))
        };
        assert_eq!(run("a a a", &[("a", "a")]), ["aa", "a"]);
        assert_eq!(run("a a b b", &[("a", "a"), ("b", "b")]), ["aa", "bb"]);
        assert_eq!(run("a b a", &[("b", "a"), ("a", "b")]), ["a", "ba"]);
        assert_eq!(run("a b a", &[("b", "a"), ("a", "ba")]), ["aba"]);
        assert_eq!(run("a b a", &[("a", "b"), ("ab", "a")]), ["aba"]);
        assert_eq!(
            run("▁ <0xC3> <0xA9>", &[("<0xC3>", "<0xA9>")]),
            ["▁", "<0xC3><0xA9>"]
        );
    }
}
