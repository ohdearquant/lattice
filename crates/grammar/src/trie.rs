//! Trie-accelerated vocabulary walks for grammar constraints: the mask for
//! states outside the precomputed `VocabPartition` (issue #734) and the
//! per-state classification that builds the partition itself.
//!
//! # Motivation
//!
//! `GrammarEngine::mask_by_simulation` computes the mask for a runtime state
//! that has no precomputed bitmask by running `simulate_token` independently
//! for every vocabulary token: O(vocab_size × token_len) byte-walks, almost
//! all of which reject on the very first byte. A byte trie built once over
//! `vocab_bytes` lets the PDA walk the *shared prefix structure* of the
//! vocabulary instead: a single rejected byte transition at a trie node
//! prunes every token beneath it in one step, since they all share that
//! prefix and would reject identically.
//!
//! # Mask contract
//!
//! [`ByteTrie::mask`] reproduces `mask_by_simulation`'s contract bit for bit:
//! a non-empty token is allowed iff `simulate_token(state, grammar,
//! token_bytes)` would return `SimResult::Accept` — i.e. every byte of the
//! token is accepted by the PDA in order, with no rejection at any position.
//! Both `SimResult::Reject` (first-byte rejection) and
//! `SimResult::ContextDependent` (rejection after a partial prefix) block the
//! token identically: a DFS walk that fails to reach a token's terminal trie
//! node covers both cases without needing to distinguish them. Empty tokens
//! are not in the trie and are always blocked (see "Partition classification"
//! below).
//!
//! # Partition classification
//!
//! `ByteTrie::classify` walks the same trie from one grammar state and
//! reproduces `simulate_token`'s three-way result for every non-empty token at
//! once. Empty tokens are not in the trie: they are always blocked, as in the
//! previous partition builder and `mask_by_simulation` (an empty token emits
//! no bytes, so allowing one would let decoding make no progress), even though
//! `simulate_token` itself returns `Accept` for an empty byte slice.
//!
//! - a byte rejected at the trie root rejects every token in that child's
//!   subtree (`SimResult::Reject`, first-byte rejection);
//! - a byte rejected below the root makes every token in that child's
//!   subtree `SimResult::ContextDependent`;
//! - a byte whose step exceeds the matcher's stack limits makes every token in
//!   that child's subtree `SimResult::StackLimitExceeded`: none of them is
//!   reported as accepted or context-dependent, and the walk reports that the
//!   limit was hit;
//! - a terminal reached through accepted edges only is `SimResult::Accept`.
//!
//! `VocabPartition` calls it once per precomputed state, so building the
//! partition costs one shared-prefix walk per state instead of one
//! `simulate_token` call per (state, token) pair.
//!
//! # DFS state handling
//!
//! Trie construction is independent of any grammar (it depends only on
//! `vocab_bytes`). `GrammarEngine::new` builds it once, uses it to build the
//! `VocabPartition`, and keeps it for every over-cap `mask_logits` call on
//! that engine. Masking DFS-walks the trie
//! borrowing the parent stacks and calling `step_stacks` once per edge.
//!
//! - A rejected edge prunes the whole subtree below it (no recursion).
//! - An accepted edge whose destination node has terminal token ids marks
//!   those tokens allowed (the path from root to that node — and therefore
//!   every byte of that token — was accepted).
//!
//! Masking needs only byte reachability. It neither appends prefix bytes
//! nor checks completion, since neither affects the next transition.
//! Classification still uses `advance_byte` and clears the history to keep
//! clones proportional to stack depth.

use crate::pda::{
    CompiledGrammar, GrammarState, StackFrame, StackLimitError, StepResult, advance_byte,
    step_stacks,
};

// Reused across every `ByteTrie::mask` call on this thread so the hot
// over-cap path doesn't heap-allocate a fresh `vocab_size / 64`-word bitvec
// every time (issue #734 follow-up: this buffer was previously a
// `vec![0u64; stride]` per call, ~31KB of allocator traffic at 248K-token
// vocab). `ByteTrie::mask` takes `&self`, so a `RefCell` field can't hand
// out a mutably-borrowed buffer across calls without risking a
// double-borrow if `mask` were ever re-entered on the same thread; it
// isn't (the DFS never calls back into `mask`), so a plain thread-local
// scratch buffer is sound and avoids that hazard entirely — concurrent
// callers on other threads each get their own buffer, so there's no data
// race to reason about either.
thread_local! {
    static MASK_SCRATCH: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// One node in the byte trie. Children are kept as a small sorted-free
/// association list rather than a fixed 256-entry table: vocab tries are
/// deep and sparse (most nodes have very few children), so a `Vec` avoids
/// paying 256 pointers per node.
struct TrieNode {
    /// `(byte, child_node_index)`, insertion order (not sorted — node
    /// fan-out is small enough that a linear scan beats maintaining order).
    children: Vec<(u8, u32)>,
    /// Token ids whose full byte sequence ends exactly at this node.
    /// Almost always empty or length 1; multiple ids only when the
    /// vocabulary contains duplicate byte sequences under different ids.
    terminals: Vec<u32>,
}

/// A byte trie over a model vocabulary, built once and reused for every
/// masking call against that vocabulary.
pub struct ByteTrie {
    /// Arena of nodes; index 0 is always the root (zero bytes consumed).
    nodes: Vec<TrieNode>,
}

impl ByteTrie {
    /// Build a trie over `vocab_bytes`. Empty-byte tokens are not inserted
    /// (they are unconditionally blocked, matching `mask_by_simulation`'s
    /// explicit empty-token handling and the previous partition builder) —
    /// they simply never get a set mask bit, which is the correct "blocked"
    /// default.
    pub fn build(vocab_bytes: &[Vec<u8>]) -> Self {
        let mut nodes = vec![TrieNode {
            children: Vec::new(),
            terminals: Vec::new(),
        }];

        for (token_id, bytes) in vocab_bytes.iter().enumerate() {
            if bytes.is_empty() {
                continue;
            }
            let mut cur = 0u32;
            for &b in bytes {
                cur = match nodes[cur as usize]
                    .children
                    .iter()
                    .find(|&&(cb, _)| cb == b)
                {
                    Some(&(_, child)) => child,
                    None => {
                        let new_idx = nodes.len() as u32;
                        nodes.push(TrieNode {
                            children: Vec::new(),
                            terminals: Vec::new(),
                        });
                        nodes[cur as usize].children.push((b, new_idx));
                        new_idx
                    }
                };
            }
            nodes[cur as usize].terminals.push(token_id as u32);
        }

        Self { nodes }
    }

    /// Compute the grammar mask for `state` by DFS-walking the trie, and
    /// apply it to `logits` in place (same contract as
    /// `GrammarEngine::mask_by_simulation`: sets disallowed positions to
    /// `f32::NEG_INFINITY`, leaves allowed positions' original values
    /// untouched).
    ///
    /// # Errors
    ///
    /// Returns [`StackLimitError`] when a byte step exceeds the matcher's stack
    /// limits; `logits` is left untouched in that case, since the mask cannot
    /// be computed exactly.
    pub fn mask(
        &self,
        state: &GrammarState,
        grammar: &CompiledGrammar,
        vocab_size: usize,
        logits: &mut [f32],
    ) -> Result<(), StackLimitError> {
        let mask_stride = vocab_size.div_ceil(64);
        MASK_SCRATCH.with(|scratch| {
            let mut allowed = scratch.borrow_mut();
            allowed.clear();
            allowed.resize(mask_stride, 0u64);
            self.mark_allowed(state, grammar, &mut allowed)?;
            apply_allowed_mask(&allowed, vocab_size, logits);
            Ok(())
        })
    }

    /// One zeroed bit per vocabulary ID. Discard partial marks on error.
    pub(crate) fn mark_allowed(
        &self,
        state: &GrammarState,
        grammar: &CompiledGrammar,
        allowed: &mut [u64],
    ) -> Result<(), StackLimitError> {
        mark_allowed(&self.nodes, 0, &state.stacks, grammar, allowed)
    }

    /// Classify every non-empty vocabulary token against `state` in one walk,
    /// matching `simulate_token` per token: `SimResult::Accept` tokens get
    /// their bit set in `accepted`, `SimResult::ContextDependent` token ids
    /// are appended to `context_dependent`, and `SimResult::Reject` tokens are
    /// left untouched. Tokens for which `simulate_token` would return
    /// `SimResult::StackLimitExceeded` are also left untouched (no bit, no
    /// entry in `context_dependent`); the return value is `true` when there is
    /// at least one such token. Empty tokens are not in the trie, so they are
    /// never reported and stay blocked (the previous partition builder's
    /// behaviour, not `simulate_token`'s `Accept` for an empty slice).
    ///
    /// `accepted` must hold `vocab_size.div_ceil(64)` words; bits are only
    /// ever OR-ed in. `context_dependent` ids arrive in walk order, not
    /// token-id order, so a caller that needs them sorted sorts them. The walk
    /// keeps an explicit stack, so its call depth does not grow with token
    /// length.
    #[must_use = "a true result means some tokens were not classified"]
    pub(crate) fn classify(
        &self,
        state: &GrammarState,
        grammar: &CompiledGrammar,
        accepted: &mut [u64],
        context_dependent: &mut Vec<usize>,
    ) -> bool {
        classify_node(
            &self.nodes,
            0,
            walk_root_state(state),
            grammar,
            accepted,
            context_dependent,
        )
    }
}

/// Build the classification walk's root state from the live decode-step `state`.
///
/// Carries a clone of `stacks` and `complete` (the only fields `advance_byte`
/// and `is_accepting` ever read) but starts `partial_token_bytes` empty
/// instead of cloning the live state's history. `advance_byte` (pda.rs)
/// unconditionally *appends* to `partial_token_bytes` and nothing in PDA
/// matching ever reads it — it exists only for external context-dependent
/// inspection of a state returned to a caller, which the trie walk's
/// throwaway internal states are not. Cloning the live field here would
/// make every non-last-child classification clone pay for the entire
/// generated-so-far byte history instead of O(stack depth), since
/// `partial_token_bytes` grows once per accepted byte for the whole
/// decode, not just within one trie walk.
fn walk_root_state(state: &GrammarState) -> GrammarState {
    GrammarState {
        stacks: state.stacks.clone(),
        partial_token_bytes: Vec::new(),
        complete: state.complete,
    }
}

/// DFS from `node_idx` borrowing the parent stacks. Marks every
/// terminal token reachable via an all-accepted byte path as allowed in
/// `allowed`. Fails if any byte step exceeds the matcher's stack limits.
fn mark_allowed(
    nodes: &[TrieNode],
    node_idx: u32,
    stacks: &[Vec<StackFrame>],
    grammar: &CompiledGrammar,
    allowed: &mut [u64],
) -> Result<(), StackLimitError> {
    let node = &nodes[node_idx as usize];
    for &token_id in &node.terminals {
        let idx = token_id as usize;
        allowed[idx / 64] |= 1u64 << (idx % 64);
    }

    for &(byte, child_idx) in &node.children {
        let next = step_stacks(stacks, grammar, byte)?;
        if !next.is_empty() {
            mark_allowed(nodes, child_idx, &next, grammar, allowed)?;
        }
    }
    Ok(())
}

/// DFS from `root_idx` carrying an owned live `root_state`, classifying tokens
/// the way `simulate_token` does. Terminals at a node reached through accepted
/// edges are `Accept`. A rejected child edge drops its whole subtree: at the
/// root that is `Reject` (nothing to record), below the root every token in
/// it is `ContextDependent`. A child edge whose step exceeds the stack limits
/// drops its subtree without recording any of its tokens, since each of them
/// is `StackLimitExceeded`. Returns `true` when any edge below `root_idx`
/// exceeded the limits.
///
/// Iterative over an explicit stack, so the native call depth does not grow
/// with the longest token's byte length. Walk states drop
/// `partial_token_bytes` after each accepted byte (nothing in PDA matching
/// reads it), so a clone copies only the PDA stack.
fn classify_node(
    nodes: &[TrieNode],
    root_idx: u32,
    root_state: GrammarState,
    grammar: &CompiledGrammar,
    accepted: &mut [u64],
    context_dependent: &mut Vec<usize>,
) -> bool {
    let mut limit_hit = false;
    let mut pending = vec![(root_idx, root_state)];
    while let Some((node_idx, state)) = pending.pop() {
        let node = &nodes[node_idx as usize];
        for &token_id in &node.terminals {
            let idx = token_id as usize;
            accepted[idx / 64] |= 1u64 << (idx % 64);
        }

        let children = &node.children;
        let Some((&last, rest)) = children.split_last() else {
            continue;
        };
        let below_root = node_idx != 0;

        // Only non-last children clone.
        for &(byte, child_idx) in rest {
            let mut child_state = state.clone();
            match advance_byte(&mut child_state, grammar, byte) {
                StepResult::Accepted => {
                    child_state.partial_token_bytes.clear();
                    pending.push((child_idx, child_state));
                }
                StepResult::Rejected => {
                    if below_root {
                        collect_subtree_terminals(nodes, child_idx, context_dependent);
                    }
                }
                StepResult::StackLimitExceeded => limit_hit = true,
            }
        }

        let (byte, child_idx) = last;
        let mut last_state = state;
        match advance_byte(&mut last_state, grammar, byte) {
            StepResult::Accepted => {
                last_state.partial_token_bytes.clear();
                pending.push((child_idx, last_state));
            }
            StepResult::Rejected => {
                if below_root {
                    collect_subtree_terminals(nodes, child_idx, context_dependent);
                }
            }
            StepResult::StackLimitExceeded => limit_hit = true,
        }
    }
    limit_hit
}

/// Append every terminal token id in the subtree rooted at `node_idx`
/// (including the node's own terminals). Needs no PDA work. Iterative, so the
/// native call depth does not grow with token length.
fn collect_subtree_terminals(nodes: &[TrieNode], node_idx: u32, out: &mut Vec<usize>) {
    let mut pending = vec![node_idx];
    while let Some(idx) = pending.pop() {
        let node = &nodes[idx as usize];
        out.extend(node.terminals.iter().map(|&t| t as usize));
        pending.extend(node.children.iter().map(|&(_, child_idx)| child_idx));
    }
}

/// Apply a bitmask (1 = allowed) to `logits`, blocking every position whose
/// bit is unset. Word-scanning structure mirrors
/// `VocabPartition::apply_mask` (skip all-allowed words, fast-fill
/// all-blocked words).
pub(crate) fn apply_allowed_mask(allowed: &[u64], vocab_size: usize, logits: &mut [f32]) {
    let mask_stride = allowed.len();
    for word_idx in 0..mask_stride {
        let word = allowed[word_idx];
        let base_token = word_idx * 64;
        if word == u64::MAX {
            continue;
        }
        if word == 0 {
            let end = (base_token + 64).min(vocab_size);
            for l in logits[base_token..end].iter_mut() {
                *l = f32::NEG_INFINITY;
            }
            continue;
        }
        for bit in 0..64u32 {
            let token_idx = base_token + bit as usize;
            if token_idx >= vocab_size {
                break;
            }
            if word & (1u64 << bit) == 0 {
                logits[token_idx] = f32::NEG_INFINITY;
            }
        }
    }
}

#[cfg(test)]
mod tests;
