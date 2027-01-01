use crate::piece_table::{RowIndex, hash_of};
use lattice_inference_core::InferenceError;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Merge pairs in rank order, both halves of every pair back to back in one string.
#[derive(Debug, Clone, Default)]
pub(crate) struct MergeRows {
    text: String,
    /// Where each pair starts in `text`, and how long its left half is.
    rows: Vec<(u32, u32)>,
}

impl MergeRows {
    /// `None` when the pairs no longer fit `u32` positions.
    pub(crate) fn push(&mut self, left: &str, right: &str) -> Option<()> {
        let start = u32::try_from(self.text.len()).ok()?;
        self.rows.push((start, u32::try_from(left.len()).ok()?));
        self.text.push_str(left);
        self.text.push_str(right);
        (u32::try_from(self.text.len()).is_ok() && self.rows.len() < u32::MAX as usize)
            .then_some(())
    }

    pub(crate) fn into_ranks(mut self) -> Ranks {
        self.text.shrink_to_fit();
        self.rows.shrink_to_fit();
        let mut index = RowIndex::for_rows(self.rows.len());
        for rank in 0..self.rows.len() {
            let pair = self.pair(rank);
            // A duplicate pair must keep its first (highest-priority) rank.
            index.insert(hash_of(pair), rank as u32, |row| {
                self.pair(row as usize) == pair
            });
        }
        Ranks { rows: self, index }
    }

    /// The merged token, and where its right half starts.
    fn pair(&self, rank: usize) -> (&str, usize) {
        let (start, split) = self.rows[rank];
        let end = self
            .rows
            .get(rank + 1)
            .map_or(self.text.len(), |&(next, _)| next as usize);
        (&self.text[start as usize..end], split as usize)
    }
}

/// The rank of every merge pair.
#[derive(Debug, Clone)]
pub(crate) struct Ranks {
    rows: MergeRows,
    index: RowIndex,
}

pub(crate) fn build_ranks(merges: &[(String, String)]) -> Result<Ranks, InferenceError> {
    let mut rows = MergeRows::default();
    for (left, right) in merges {
        rows.push(left, right)
            .ok_or_else(|| InferenceError::Tokenizer("merges exceed u32 range".into()))?;
    }
    Ok(rows.into_ranks())
}

struct Node {
    start: usize,
    prev: usize,
    next: usize,
}

impl Node {
    fn at(start: usize, index: usize) -> Self {
        Self {
            start,
            prev: index.saturating_sub(1),
            next: index + 1,
        }
    }
}

fn pair_rank(ranks: &Ranks, combined: &str, split: usize) -> Option<usize> {
    let pair = (combined, split);
    let is_pair = |row| ranks.rows.pair(row as usize) == pair;
    ranks
        .index
        .get(hash_of(pair), is_pair)
        .map(|rank| rank as usize)
}

pub(crate) fn apply(ranks: &Ranks, symbols: impl IntoIterator<Item = String>) -> Vec<String> {
    // Gemma byte fallbacks such as <0xA9> are indivisible symbols.
    let symbols = symbols.into_iter();
    let count = symbols.size_hint().0;
    let mut text = String::with_capacity(count);
    let mut nodes = Vec::with_capacity(count + 1);
    for symbol in symbols {
        nodes.push(Node::at(text.len(), nodes.len()));
        text.push_str(&symbol);
    }
    merge_nodes(&text, nodes, |s, at| pair_rank(ranks, s, at))
        .map(str::to_owned)
        .collect()
}

pub(super) fn encoded<'a>(
    text: &'a str,
    pairs: Option<&'a Ranks>,
    vocab: &'a HashMap<String, u32>,
) -> impl Iterator<Item = &'a str> {
    // Each scalar in the byte alphabet stands for one input byte.
    let mut nodes = Vec::with_capacity(text.len() + 1);
    for (start, _) in text.char_indices() {
        nodes.push(Node::at(start, nodes.len()));
    }
    merge_nodes(text, nodes, move |s, at| match pairs {
        Some(ranks) => pair_rank(ranks, s, at),
        None => vocab.get(s).map(|&id| id as usize),
    })
}

fn merge_nodes(
    text: &str,
    mut nodes: Vec<Node>,
    rank: impl Fn(&str, usize) -> Option<usize>,
) -> impl Iterator<Item = &str> {
    let end = nodes.len();
    nodes.push(Node::at(text.len(), end));
    let queue = |heap: &mut BinaryHeap<_>, nodes: &[Node], left: usize| {
        let right = nodes[left].next;
        if right == end {
            return;
        }
        let after = nodes[right].next;
        let start = nodes[left].start;
        let token = &text[start..nodes[after].start];
        if let Some(r) = rank(token, nodes[right].start - start) {
            heap.push(Reverse((r, left, right, after)));
        }
    };
    let mut heap = BinaryHeap::new();
    for left in 0..end {
        queue(&mut heap, &nodes, left);
    }
    while let Some(Reverse((_, left, right, after))) = heap.pop() {
        // Starts never move. A dead node points to itself, and a live end
        // only advances, so these two links identify both original spans.
        if nodes[left].next != right || nodes[right].next != after {
            continue;
        }
        nodes[right].next = right;
        nodes[left].next = after;
        nodes[after].prev = left;
        if left != 0 {
            queue(&mut heap, &nodes, nodes[left].prev);
        }
        queue(&mut heap, &nodes, left);
    }
    let mut i = 0;
    std::iter::from_fn(move || {
        if i == end {
            return None;
        }
        let start = nodes[i].start;
        i = nodes[i].next;
        Some(&text[start..nodes[i].start])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranks_of(pairs: &[(&str, &str)]) -> Ranks {
        let mut rows = MergeRows::default();
        for (left, right) in pairs {
            rows.push(left, right).unwrap();
        }
        rows.into_ranks()
    }

    #[test]
    fn merge_matches_repeated_minimum_across_overlapping_candidates() {
        let pairs = [
            ("bb", "a"),
            ("a", "a"),
            ("b", "b"),
            ("a", "b"),
            ("aa", "b"),
            ("a", "bb"),
            ("a", "a"),
        ];
        let ranks = ranks_of(&pairs);
        let vocab: HashMap<_, _> = ["bba", "aa", "bb", "ab", "aab", "abb"]
            .into_iter()
            .enumerate()
            .map(|(i, token)| (token.to_string(), i as u32))
            .collect();
        // Every binary word up to length eight, including the empty word.
        for bits in 1..512_u32 {
            let word: String = (0..bits.ilog2())
                .rev()
                .map(|i| if (bits >> i) & 1 == 0 { 'a' } else { 'b' })
                .collect();
            for explicit in [false, true] {
                let mut expected: Vec<_> = word.chars().map(|c| c.to_string()).collect();
                while let Some((_, i)) = expected
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, w)| {
                        let rank = if explicit {
                            pairs.iter().position(|&(a, b)| w[0] == a && w[1] == b)?
                        } else {
                            *vocab.get(&w.concat())? as usize
                        };
                        Some((rank, i))
                    })
                    .min()
                {
                    let tail = expected.remove(i + 1);
                    expected[i].push_str(&tail);
                }
                let actual = encoded(&word, explicit.then_some(&ranks), &vocab).collect::<Vec<_>>();
                assert_eq!(actual, expected, "{word} explicit={explicit}");
            }
        }
    }

    #[test]
    fn merge_keeps_leftmost_ties_and_rechecks_only_changed_neighbors() {
        let run = |symbols: &str, pairs: &[(&str, &str)]| {
            apply(
                &ranks_of(pairs),
                symbols.split_ascii_whitespace().map(str::to_owned),
            )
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
