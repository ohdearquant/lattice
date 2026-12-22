//! Document families and the split screen run before anything is fitted.
//!
//! Documents that could carry the same text into two splits are joined into one
//! family: documents sharing a link key recorded at review (an author, alias,
//! edition, series or related work), byte-identical cleaned texts, and near copies a
//! reviewer chose to keep together. [`screen`] finds the exact duplicate sets and
//! flags candidate near copies, [`families`] joins everything into connected
//! families once every flagged pair has a review decision, and [`check_split_table`]
//! refuses a split table that puts one family in two splits, leaves a document out
//! or puts a probed family in the sealed test.
//!
//! Of each exact duplicate set the bytewise lowest identifier is kept; the others
//! are dropped from encoding, but their link keys still join families. The near-copy
//! screen compares the sets of consecutive five-word sequences of the kept texts,
//! splitting on ASCII whitespace and lowercasing ASCII letters for the comparison
//! only, and flags a pair whose shared sequences reach four fifths of the smaller
//! set, compared by integer cross multiplication. Texts shorter than one sequence
//! are listed for separate review. The sequence length and the ratio are proposed
//! screening values, and the screen does not catch paraphrase.

use std::collections::{BTreeMap, BTreeSet};

use super::ledger::Split;

/// Words in one compared sequence.
pub const SEQUENCE_WORDS: usize = 5;
/// Numerator of the share of the smaller sequence set that flags a pair.
pub const FLAG_NUM: u64 = 4;
/// Denominator of the share of the smaller sequence set that flags a pair.
pub const FLAG_DEN: u64 = 5;

const MAX_CANDIDATES: usize = 4_000_000;

/// One cleaned document and the link keys its review recorded.
#[derive(Debug, Clone, Copy)]
pub struct Document<'a> {
    /// The approved document identifier.
    pub id: &'a str,
    /// Keys naming its author, aliases, edition, series and related works. Documents
    /// sharing a key belong to one family.
    pub links: &'a [&'a str],
    /// The cleaned text.
    pub text: &'a str,
}

/// Why a screen, a family set or a split table was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum FamilyError {
    /// A document identifier is empty.
    #[error("a document identifier is empty")]
    EmptyId,
    /// Two documents share an identifier.
    #[error("document {0:?} appears twice")]
    DuplicateId(String),
    /// A name that is no document of the set.
    #[error("no document is named {0:?}")]
    UnknownDocument(String),
    /// The screen would have to verify too many distinct candidate pairs.
    #[error("the near-copy screen exceeds its candidate pair limit")]
    PairLimit,
    /// No encoded document represents an excluded document.
    #[error("excluded document {0:?} has no encoded representative")]
    NoRepresentative(String),
    /// A flagged pair has no review decision.
    #[error("the flagged pair {0:?} and {1:?} has no review decision")]
    Unreviewed(String, String),
    /// A review decision for a pair the screen did not flag.
    #[error("the pair {0:?} and {1:?} was not flagged")]
    NotFlagged(String, String),
    /// A flagged pair has more than one review decision.
    #[error("the flagged pair {0:?} and {1:?} has more than one review decision")]
    DuplicateReview(String, String),
    /// A review excludes a document outside its pair.
    #[error("a review of a pair excludes {0:?}, which is not in the pair")]
    BadExclusion(String),
    /// A document that is encoded has no split.
    #[error("document {0:?} has no split")]
    Unassigned(String),
    /// The split table names a document that is not encoded.
    #[error("document {0:?} is not encoded and takes no split")]
    NotAMember(String),
    /// One family appears in two splits.
    #[error("family {family:?} is in both {first} and {second}")]
    CrossSplit {
        /// The family.
        family: String,
        /// The split of its first member.
        first: &'static str,
        /// The other split.
        second: &'static str,
    },
    /// A family a tokenizer probe read is in the sealed test.
    #[error("family {0:?} was read by a tokenizer probe and cannot be test text")]
    ProbedInTest(String),
}

/// One set of byte-identical cleaned texts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplicateSet {
    /// The bytewise lowest identifier, which is kept.
    pub kept: String,
    /// The others, in identifier order.
    pub dropped: Vec<String>,
}

/// Two kept documents whose sequence sets overlap at or above the flag share.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NearPair {
    /// The lower identifier.
    pub first: String,
    /// The higher identifier.
    pub second: String,
    /// The sequences both hold.
    pub shared: u64,
    /// The size of the smaller sequence set.
    pub smaller: u64,
}

/// What the screen found, in identifier order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Screen {
    /// The exact duplicate sets.
    pub duplicates: Vec<DuplicateSet>,
    /// The flagged near pairs.
    pub near: Vec<NearPair>,
    /// Kept texts shorter than one sequence.
    pub short: Vec<String>,
}

/// A reviewer's decision on one flagged pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Review<'a> {
    /// One document of the pair.
    pub first: &'a str,
    /// The other.
    pub second: &'a str,
    /// The document to drop from encoding, or `None` to keep both in one family.
    pub exclude: Option<&'a str>,
}

/// One family and the documents of it that are encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Family {
    /// The bytewise lowest identifier among all its linked documents.
    pub name: String,
    /// The encoded documents, in identifier order.
    pub members: Vec<String>,
}

/// The families of a document set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Families {
    /// The families with at least one encoded document, in name order.
    pub families: Vec<Family>,
    /// Dropped duplicates and excluded near copies, in identifier order.
    pub excluded: Vec<String>,
    /// For each excluded document, the families its text stands for, in name
    /// order: the family it was joined to, and the family of every document reached
    /// by following, in turn, the document it duplicates and each document it was
    /// excluded as a near copy of. A family with no encoded document is left out.
    pub ties: BTreeMap<String, Vec<String>>,
}

/// Find the exact duplicate sets, flag near copies among the kept texts and list
/// the kept texts shorter than one sequence. The result does not depend on the
/// order of `documents`. At most four million distinct candidate pairs may
/// undergo exact intersection. Each counts once, even if it matches several
/// prefix sequences or falls below the flag threshold.
pub fn screen(documents: &[Document<'_>]) -> Result<Screen, FamilyError> {
    screen_with_limit(documents, MAX_CANDIDATES)
}

fn screen_with_limit(
    documents: &[Document<'_>],
    mut remaining: usize,
) -> Result<Screen, FamilyError> {
    check_ids(documents)?;
    let mut by_text: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for document in documents {
        by_text.entry(document.text).or_default().push(document.id);
    }
    let mut duplicates = Vec::new();
    let mut kept = BTreeSet::new();
    for ids in by_text.values_mut() {
        ids.sort_unstable();
        let Some((&first, rest)) = ids.split_first() else {
            continue;
        };
        kept.insert(first);
        if !rest.is_empty() {
            duplicates.push(DuplicateSet {
                kept: first.to_owned(),
                dropped: rest.iter().map(|id| (*id).to_owned()).collect(),
            });
        }
    }
    duplicates.sort_by(|a, b| a.kept.cmp(&b.kept));

    let mut ordered: Vec<&Document<'_>> = documents
        .iter()
        .filter(|document| kept.contains(document.id))
        .collect();
    ordered.sort_by_key(|document| document.id);
    let mut short = Vec::new();
    let mut sets = Vec::new();
    let mut holders: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for document in ordered {
        let words: Vec<String> = document
            .text
            .split_ascii_whitespace()
            .map(str::to_ascii_lowercase)
            .collect();
        if words.len() < SEQUENCE_WORDS {
            short.push(document.id.to_owned());
            continue;
        }
        let index = sets.len();
        let mut size = 0usize;
        for window in words.windows(SEQUENCE_WORDS) {
            let list = holders.entry(window.join(" ")).or_default();
            if list.last() != Some(&index) {
                list.push(index);
                size += 1;
            }
        }
        sets.push((document.id, size, Vec::new()));
    }

    // The stable sort preserves byte order for equal frequencies. Singletons
    // come first and never match, but still contribute to each full set size.
    let mut lists: Vec<_> = holders
        .into_values()
        .filter(|list| list.len() > 1)
        .collect();
    lists.sort_by_key(Vec::len);
    for (rank, list) in lists.iter().enumerate() {
        for &index in list {
            sets[index].2.push(rank);
        }
    }

    let mut near = Vec::new();
    let mut seen = vec![sets.len(); sets.len()];
    for (a, (_, size, ranks)) in sets.iter().enumerate() {
        let required =
            (*size as u128 * u128::from(FLAG_NUM)).div_ceil(u128::from(FLAG_DEN)) as usize;
        if ranks.len() < required {
            continue;
        }
        // The suffix holds only required - 1 possible matches. Probe the smaller
        // prefix against the entire larger set, breaking equal sizes by ID.
        let prefix = ranks.len() - required + 1;
        for &rank in &ranks[..prefix] {
            for &b in &lists[rank] {
                let (_, other_size, other) = &sets[b];
                if (size, a) >= (other_size, b) || seen[b] == a {
                    continue;
                }
                seen[b] = a;
                remaining = remaining.checked_sub(1).ok_or(FamilyError::PairLimit)?;
                let shared = ranks
                    .iter()
                    .filter(|key| other.binary_search(key).is_ok())
                    .count();
                if shared >= required {
                    near.push(NearPair {
                        first: sets[a.min(b)].0.to_owned(),
                        second: sets[a.max(b)].0.to_owned(),
                        shared: shared as u64,
                        smaller: *size as u64,
                    });
                }
            }
        }
    }
    near.sort_unstable_by(|x, y| (&x.first, &x.second).cmp(&(&y.first, &y.second)));
    Ok(Screen {
        duplicates,
        near,
        short,
    })
}

/// Join `documents` into families by shared link keys, exact duplicates and the
/// near pairs `reviews` keep together. Every pair `found` flagged needs exactly one
/// decision in `reviews`; a decision for an unflagged pair, or a second decision
/// for one pair, is refused. Following the exclusions of any dropped document
/// must reach an encoded document.
pub fn families(
    documents: &[Document<'_>],
    found: &Screen,
    reviews: &[Review<'_>],
) -> Result<Families, FamilyError> {
    check_ids(documents)?;
    let mut ordered: Vec<&Document<'_>> = documents.iter().collect();
    ordered.sort_by_key(|document| document.id);
    let index: BTreeMap<&str, usize> = ordered
        .iter()
        .enumerate()
        .map(|(position, document)| (document.id, position))
        .collect();
    let lookup = |id: &str| {
        index
            .get(id)
            .copied()
            .ok_or_else(|| FamilyError::UnknownDocument(id.to_owned()))
    };
    let mut union = Union::new(ordered.len());
    let mut first_holder: BTreeMap<&str, usize> = BTreeMap::new();
    for (position, document) in ordered.iter().enumerate() {
        for link in document.links {
            match first_holder.get(link) {
                Some(&holder) => union.join(position, holder),
                None => {
                    first_holder.insert(link, position);
                }
            }
        }
    }
    let mut stands_for: Vec<Vec<usize>> = vec![Vec::new(); ordered.len()];
    for set in &found.duplicates {
        let kept = lookup(&set.kept)?;
        for dropped in &set.dropped {
            let dropped = lookup(dropped)?;
            union.join(kept, dropped);
            stands_for[dropped].push(kept);
        }
    }
    let flagged: BTreeSet<(&str, &str)> = found
        .near
        .iter()
        .map(|pair| (pair.first.as_str(), pair.second.as_str()))
        .collect();
    let mut reviewed = BTreeSet::new();
    for review in reviews {
        let pair = if review.first <= review.second {
            (review.first, review.second)
        } else {
            (review.second, review.first)
        };
        if !flagged.contains(&pair) {
            return Err(FamilyError::NotFlagged(
                pair.0.to_owned(),
                pair.1.to_owned(),
            ));
        }
        if !reviewed.insert(pair) {
            return Err(FamilyError::DuplicateReview(
                pair.0.to_owned(),
                pair.1.to_owned(),
            ));
        }
        let (a, b) = (lookup(pair.0)?, lookup(pair.1)?);
        match review.exclude {
            None => union.join(a, b),
            Some(name) if name == pair.0 || name == pair.1 => {
                let (gone, other) = if name == pair.0 { (a, b) } else { (b, a) };
                stands_for[gone].push(other);
            }
            Some(name) => return Err(FamilyError::BadExclusion(name.to_owned())),
        }
    }
    if let Some((first, second)) = flagged.difference(&reviewed).next() {
        return Err(FamilyError::Unreviewed(
            (*first).to_owned(),
            (*second).to_owned(),
        ));
    }

    let mut groups: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (position, document) in ordered.iter().enumerate() {
        if stands_for[position].is_empty() {
            groups
                .entry(union.find(position))
                .or_default()
                .push(document.id.to_owned());
        }
    }
    let mut ties: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (position, edges) in stands_for.iter().enumerate() {
        if edges.is_empty() {
            continue;
        }
        let mut reached = BTreeSet::from([position]);
        let mut pending = vec![position];
        while let Some(node) = pending.pop() {
            for &next in &stands_for[node] {
                if reached.insert(next) {
                    pending.push(next);
                }
            }
        }
        // A shared author can give a cycle a family name without retaining its text.
        if !reached.iter().any(|&node| stands_for[node].is_empty()) {
            return Err(FamilyError::NoRepresentative(
                ordered[position].id.to_owned(),
            ));
        }
        let names = reached
            .into_iter()
            .map(|node| union.find(node))
            .filter(|root| groups.contains_key(root))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|root| ordered[root].id.to_owned())
            .collect();
        ties.insert(ordered[position].id.to_owned(), names);
    }
    let families = groups
        .into_iter()
        .map(|(root, members)| Family {
            name: ordered[root].id.to_owned(),
            members,
        })
        .collect();
    let excluded = ties.keys().cloned().collect();
    Ok(Families {
        families,
        excluded,
        ties,
    })
}

/// Check a frozen split table that names the split of every encoded document: each
/// family lies in one split, every encoded document has a split, the table names
/// nothing else, and no family a document in `probed` stands for is test text. An
/// excluded document stands for the families in [`Families::ties`]; a probed name
/// that is no document of the set is refused. Every excluded document must
/// stand for at least one family with an encoded member.
pub fn check_split_table(
    families: &Families,
    splits: &BTreeMap<&str, Split>,
    probed: &[&str],
) -> Result<(), FamilyError> {
    let mut family_of: BTreeMap<&str, &str> = BTreeMap::new();
    for family in &families.families {
        for member in &family.members {
            family_of.insert(member.as_str(), family.name.as_str());
        }
    }
    let live: BTreeSet<_> = family_of.values().copied().collect();
    for id in &families.excluded {
        if !families.ties.get(id).is_some_and(|names| {
            !names.is_empty() && names.iter().all(|name| live.contains(name.as_str()))
        }) {
            return Err(FamilyError::NoRepresentative(id.clone()));
        }
    }
    let mut probed_families: BTreeSet<&str> = BTreeSet::new();
    for &id in probed {
        if let Some(&name) = family_of.get(id) {
            probed_families.insert(name);
        } else if let Some(names) = families.ties.get(id) {
            probed_families.extend(names.iter().map(String::as_str));
        } else {
            return Err(FamilyError::UnknownDocument(id.to_owned()));
        }
    }
    for family in &families.families {
        let mut first: Option<Split> = None;
        let was_probed = probed_families.contains(family.name.as_str());
        for member in &family.members {
            let split = *splits
                .get(member.as_str())
                .ok_or_else(|| FamilyError::Unassigned(member.clone()))?;
            match first {
                None => first = Some(split),
                Some(earlier) if earlier != split => {
                    return Err(FamilyError::CrossSplit {
                        family: family.name.clone(),
                        first: earlier.as_str(),
                        second: split.as_str(),
                    });
                }
                Some(_) => {}
            }
        }
        if was_probed && first == Some(Split::Test) {
            return Err(FamilyError::ProbedInTest(family.name.clone()));
        }
    }
    if let Some(extra) = splits.keys().find(|id| !family_of.contains_key(*id)) {
        return Err(FamilyError::NotAMember((*extra).to_owned()));
    }
    Ok(())
}

fn check_ids(documents: &[Document<'_>]) -> Result<(), FamilyError> {
    let mut ids = BTreeSet::new();
    for document in documents {
        if document.id.is_empty() {
            return Err(FamilyError::EmptyId);
        }
        if !ids.insert(document.id) {
            return Err(FamilyError::DuplicateId(document.id.to_owned()));
        }
    }
    Ok(())
}

/// Disjoint sets whose root is always the lowest index of the set.
struct Union {
    parent: Vec<usize>,
}

impl Union {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
        }
    }

    fn find(&mut self, mut node: usize) -> usize {
        while self.parent[node] != node {
            self.parent[node] = self.parent[self.parent[node]];
            node = self.parent[node];
        }
        node
    }

    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            let (low, high) = if a < b { (a, b) } else { (b, a) };
            self.parent[high] = low;
        }
    }
}

#[cfg(test)]
mod tests;
