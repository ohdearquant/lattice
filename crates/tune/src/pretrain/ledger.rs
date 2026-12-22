//! The rights ledger of one token shard.
//!
//! Every shard carries an ordered ledger: one row per document, in document order,
//! recording where the text came from, which byte ranges of the original were kept,
//! the rights decision and who attested it, and the document's token interval in the
//! shard. The shard header binds the SHA-256 of the ledger's canonical bytes.
//!
//! [`check_row`] admits a row only when it names a reviewer and a date, its rights basis is one the run
//! accepts, the uses and jurisdictions it records cover the run's, and the reviewer
//! recorded no finding against it. [`verify_source`] checks a row against the original
//! file and the notice it was reviewed against, and rebuilds the cleaned text.
//! [`check_shard`] resolves every document of an opened shard to exactly one admitted
//! row of the right split. [`trace_withdrawal`] lists the shards and the manifests or
//! checkpoints a withdrawn edition reaches.
//!
//! These checks enforce what the review recorded. They do not make the rights
//! decision, and a row that passes them is only as sound as the review behind it.
//!
//! The `reviewer` and `attested_on` fields record who attested the review and when; nothing here
//! authenticates them. The ledger's integrity rests on the shard header binding its
//! SHA-256 and on the run pinning each shard's trailer digest, so a ledger is trusted
//! only from storage the run controls, as a checkpoint is.
//!
//! [`check_shard`] reads no original file. A shard is admitted to a run only when
//! [`check_shard`] passes and, for every row, [`verify_source`] passes against the
//! original and notice it names and [`verify_tokens`] passes for the cleaned text it
//! returns, encoded by the tokenizer the shard header binds.

use std::collections::BTreeSet;

use sha2::{Digest, Sha256};

use super::canon::{Canon, CanonError};
use super::shard::ShardReader;

/// The ledger schema this module writes and reads.
pub const LEDGER_SCHEMA: &str = "lattice-pretrain-ledger/1";

const LEDGER_KEYS: [&str; 3] = ["rows", "schema", "shard"];
const ROW_KEYS: [&str; 24] = [
    "acquired_on",
    "attested_on",
    "author",
    "cleaned_sha256",
    "collection_revision",
    "edition_id",
    "exclusions",
    "family",
    "findings",
    "jurisdictions",
    "notice_sha256",
    "ordinal",
    "original_sha256",
    "publication_evidence",
    "retained_ranges",
    "reviewer",
    "rights_basis",
    "source_url",
    "split",
    "title",
    "token_end",
    "token_start",
    "transformation_version",
    "uses",
];

/// The rights basis a reviewer recorded for an edition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightsBasis {
    /// Documented public-domain text.
    PublicDomain,
    /// A CC0 dedication by the rights holder.
    Cc0,
}

impl RightsBasis {
    /// The name written in the ledger.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PublicDomain => "public-domain",
            Self::Cc0 => "cc0",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        match text {
            "public-domain" => Some(Self::PublicDomain),
            "cc0" => Some(Self::Cc0),
            _ => None,
        }
    }
}

/// The split a document's family was assigned to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// Training text.
    Train,
    /// Validation text.
    Validation,
    /// Sealed test text.
    Test,
}

impl Split {
    /// The name written in the ledger.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        match text {
            "train" => Some(Self::Train),
            "validation" => Some(Self::Validation),
            "test" => Some(Self::Test),
            _ => None,
        }
    }
}

/// One document of a shard and the review behind it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerRow {
    /// The document's index in the shard.
    pub ordinal: u64,
    /// The edition's identifier.
    pub edition_id: String,
    /// Where the original was acquired.
    pub source_url: String,
    /// The revision of the collection it was acquired from.
    pub collection_revision: String,
    /// The author.
    pub author: String,
    /// The title.
    pub title: String,
    /// The evidence for the publication facts the rights decision rests on.
    pub publication_evidence: String,
    /// The acquisition date, `YYYY-MM-DD`.
    pub acquired_on: String,
    /// SHA-256 of the original file.
    pub original_sha256: [u8; 32],
    /// SHA-256 of the cleaned text.
    pub cleaned_sha256: [u8; 32],
    /// The half-open byte ranges of the original that were kept, in order.
    pub retained_ranges: Vec<(u64, u64)>,
    /// The version of the cleaning transformation.
    pub transformation_version: String,
    /// SHA-256 of the notice snapshot the review read.
    pub notice_sha256: [u8; 32],
    /// The rights basis.
    pub rights_basis: RightsBasis,
    /// The jurisdictions the edition was cleared for.
    pub jurisdictions: Vec<String>,
    /// The uses the review approved.
    pub uses: Vec<String>,
    /// What was cut from the original and why.
    pub exclusions: Vec<String>,
    /// Problems the reviewer recorded; any finding refuses the row.
    pub findings: Vec<String>,
    /// Who attested the review.
    pub reviewer: String,
    /// The attestation date, `YYYY-MM-DD`.
    pub attested_on: String,
    /// The family the edition was grouped into.
    pub family: String,
    /// The family's split.
    pub split: Split,
    /// The first token of the document in the shard.
    pub token_start: u64,
    /// The end of the document's token interval, its separator included.
    pub token_end: u64,
}

/// The ledger of one shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ledger {
    /// The shard's name.
    pub shard: String,
    /// One row per document, in document order.
    pub rows: Vec<LedgerRow>,
}

/// What a run requires of every row it trains or evaluates on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionPolicy {
    /// The rights bases the run accepts.
    pub bases: Vec<RightsBasis>,
    /// Uses every row must have approved, such as tokenizer fitting, training on the
    /// selected rental, evaluation and redistribution.
    pub uses: Vec<String>,
    /// Jurisdictions every row must be cleared for, the rental's included.
    pub jurisdictions: Vec<String>,
    /// The cleaning transformation the run's text was produced with.
    pub transformation_version: String,
}

/// Why a ledger, a row or a shard was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LedgerError {
    /// The ledger bytes are not a canonical ledger.
    #[error("the ledger is malformed: {0}")]
    Malformed(#[from] CanonError),
    /// A field holds a value outside its form.
    #[error("the ledger is malformed: {0}")]
    Field(&'static str),
    /// A row was refused.
    #[error("document {ordinal} ({edition}): {fault}")]
    Row {
        /// The row's document index.
        ordinal: u64,
        /// The row's edition.
        edition: String,
        /// Why.
        fault: RowFault,
    },
    /// The ledger does not resolve the shard's documents.
    #[error("shard {shard}: {fault}")]
    Shard {
        /// The shard's name.
        shard: String,
        /// Why.
        fault: ShardFault,
    },
}

/// Why one row was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RowFault {
    /// A required field is empty.
    #[error("{0} is empty")]
    Empty(&'static str),
    /// The review records no reviewer or attestation date.
    #[error("the review records no reviewer or attestation date")]
    Unattested,
    /// A date is not a calendar date.
    #[error("{0} is not a calendar date YYYY-MM-DD")]
    BadDate(&'static str),
    /// The rights basis is not one the run accepts.
    #[error("rights basis {0} is not accepted for this run")]
    Basis(&'static str),
    /// The reviewer recorded a finding.
    #[error("the review recorded: {0}")]
    Finding(String),
    /// A use the run needs was not approved.
    #[error("use {0} is not approved")]
    MissingUse(String),
    /// A jurisdiction the run needs was not cleared.
    #[error("jurisdiction {0} is not cleared")]
    MissingJurisdiction(String),
    /// The text was cleaned by another transformation.
    #[error("transformation {found}, the run uses {expected}")]
    Transformation {
        /// The run's version.
        expected: String,
        /// The row's version.
        found: String,
    },
    /// The retained ranges are empty, hold an empty range, or are out of order.
    #[error("the retained ranges are empty, hold an empty range or overlap")]
    Ranges,
    /// A retained range ends past the original.
    #[error("a retained range ends past the original's {0} bytes")]
    RangePastEnd(u64),
    /// A retained range is not UTF-8 on its own.
    #[error("a retained range is not UTF-8 on its own")]
    Utf8,
    /// The original is not the reviewed file.
    #[error("the original's bytes differ from the reviewed ones")]
    ChangedOriginal,
    /// The notice is not the reviewed snapshot.
    #[error("the notice differs from the reviewed snapshot")]
    StaleNotice,
    /// The cleaned text is not the reviewed text.
    #[error("the cleaned text differs from the reviewed one")]
    ChangedCleaned,
    /// The row's split is not the shard's.
    #[error("the row is in split {found}, the shard in {expected}")]
    WrongSplit {
        /// The shard's split.
        expected: &'static str,
        /// The row's split.
        found: &'static str,
    },
    /// The row's token interval is not the document's.
    #[error("token interval {found:?}, the shard holds {expected:?}")]
    Interval {
        /// The shard's interval.
        expected: (u64, u64),
        /// The row's interval.
        found: (u64, u64),
    },
    /// The shard has no document at the row's ordinal.
    #[error("the shard holds no such document")]
    NoDocument,
    /// The shard's ids are not the encoded cleaned text.
    #[error("the shard's ids differ from the encoded cleaned text at position {position}")]
    ChangedIds {
        /// The first shard position where they differ.
        position: u64,
    },
}

/// Why a ledger does not resolve a shard.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ShardFault {
    /// The ledger names another shard.
    #[error("the ledger is for shard {0}")]
    Name(String),
    /// The shard header binds another ledger.
    #[error("the header binds another ledger")]
    Digest,
    /// A document has no row.
    #[error("document {0} has no row")]
    Gap(u64),
    /// A document has more than one row.
    #[error("document {0} has more than one row")]
    DuplicateOrdinal(u64),
    /// The ledger has rows past the shard's documents.
    #[error("{rows} rows for {documents} documents")]
    Count {
        /// Rows in the ledger.
        rows: u64,
        /// Documents in the shard.
        documents: u64,
    },
    /// An edition appears twice.
    #[error("edition {0} appears twice")]
    DuplicateEdition(String),
}

impl LedgerRow {
    fn to_canon(&self) -> Canon {
        let ranges = self
            .retained_ranges
            .iter()
            .map(|&(start, end)| Canon::List(vec![Canon::Int(start), Canon::Int(end)]))
            .collect();
        Canon::object([
            ("acquired_on", Canon::str(&self.acquired_on)),
            ("attested_on", Canon::str(&self.attested_on)),
            ("author", Canon::str(&self.author)),
            ("cleaned_sha256", Canon::hex(&self.cleaned_sha256)),
            ("collection_revision", Canon::str(&self.collection_revision)),
            ("edition_id", Canon::str(&self.edition_id)),
            ("exclusions", Canon::strs(&self.exclusions)),
            ("family", Canon::str(&self.family)),
            ("findings", Canon::strs(&self.findings)),
            ("jurisdictions", Canon::strs(&self.jurisdictions)),
            ("notice_sha256", Canon::hex(&self.notice_sha256)),
            ("ordinal", Canon::Int(self.ordinal)),
            ("original_sha256", Canon::hex(&self.original_sha256)),
            (
                "publication_evidence",
                Canon::str(&self.publication_evidence),
            ),
            ("retained_ranges", Canon::List(ranges)),
            ("reviewer", Canon::str(&self.reviewer)),
            ("rights_basis", Canon::str(self.rights_basis.as_str())),
            ("source_url", Canon::str(&self.source_url)),
            ("split", Canon::str(self.split.as_str())),
            ("title", Canon::str(&self.title)),
            ("token_end", Canon::Int(self.token_end)),
            ("token_start", Canon::Int(self.token_start)),
            (
                "transformation_version",
                Canon::str(&self.transformation_version),
            ),
            ("uses", Canon::strs(&self.uses)),
        ])
    }

    fn from_canon(value: &Canon) -> Result<Self, LedgerError> {
        let row = value.fields(&ROW_KEYS)?;
        let mut retained_ranges = Vec::new();
        for range in row.list("retained_ranges")? {
            let pair = range.as_list()?;
            let [start, end] = pair else {
                return Err(LedgerError::Field("a retained range is not a pair"));
            };
            retained_ranges.push((start.as_int()?, end.as_int()?));
        }
        Ok(Self {
            ordinal: row.int("ordinal")?,
            edition_id: row.str("edition_id")?.to_owned(),
            source_url: row.str("source_url")?.to_owned(),
            collection_revision: row.str("collection_revision")?.to_owned(),
            author: row.str("author")?.to_owned(),
            title: row.str("title")?.to_owned(),
            publication_evidence: row.str("publication_evidence")?.to_owned(),
            acquired_on: row.str("acquired_on")?.to_owned(),
            original_sha256: row.digest("original_sha256")?,
            cleaned_sha256: row.digest("cleaned_sha256")?,
            retained_ranges,
            transformation_version: row.str("transformation_version")?.to_owned(),
            notice_sha256: row.digest("notice_sha256")?,
            rights_basis: RightsBasis::parse(row.str("rights_basis")?)
                .ok_or(LedgerError::Field("an unknown rights basis"))?,
            jurisdictions: row.strs("jurisdictions")?,
            uses: row.strs("uses")?,
            exclusions: row.strs("exclusions")?,
            findings: row.strs("findings")?,
            reviewer: row.str("reviewer")?.to_owned(),
            attested_on: row.str("attested_on")?.to_owned(),
            family: row.str("family")?.to_owned(),
            split: Split::parse(row.str("split")?).ok_or(LedgerError::Field("an unknown split"))?,
            token_start: row.int("token_start")?,
            token_end: row.int("token_end")?,
        })
    }

    fn fault(&self, fault: RowFault) -> LedgerError {
        LedgerError::Row {
            ordinal: self.ordinal,
            edition: self.edition_id.clone(),
            fault,
        }
    }
}

impl Ledger {
    /// The canonical bytes the shard header binds.
    pub fn to_bytes(&self) -> Vec<u8> {
        Canon::object([
            (
                "rows",
                Canon::List(self.rows.iter().map(LedgerRow::to_canon).collect()),
            ),
            ("schema", Canon::str(LEDGER_SCHEMA)),
            ("shard", Canon::str(&self.shard)),
        ])
        .to_bytes()
    }

    /// Parse canonical ledger bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self, LedgerError> {
        let value = Canon::parse(bytes)?;
        let fields = value.fields(&LEDGER_KEYS)?;
        if fields.str("schema")? != LEDGER_SCHEMA {
            return Err(LedgerError::Field("an unknown ledger schema"));
        }
        let rows = fields
            .list("rows")?
            .iter()
            .map(LedgerRow::from_canon)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            shard: fields.str("shard")?.to_owned(),
            rows,
        })
    }

    /// SHA-256 of the canonical bytes.
    pub fn sha256(&self) -> [u8; 32] {
        Sha256::digest(self.to_bytes()).into()
    }
}

/// Admit one row under `policy`: attested, every required field present, a basis the
/// run accepts, no finding, every use and jurisdiction the run needs, and the run's
/// transformation.
pub fn check_row(row: &LedgerRow, policy: &AdmissionPolicy) -> Result<(), LedgerError> {
    let required = [
        ("edition_id", &row.edition_id),
        ("source_url", &row.source_url),
        ("collection_revision", &row.collection_revision),
        ("author", &row.author),
        ("title", &row.title),
        ("publication_evidence", &row.publication_evidence),
        ("acquired_on", &row.acquired_on),
        ("family", &row.family),
    ];
    if let Some((name, _)) = required.iter().find(|(_, value)| value.trim().is_empty()) {
        return Err(row.fault(RowFault::Empty(name)));
    }
    if row.reviewer.trim().is_empty() || row.attested_on.trim().is_empty() {
        return Err(row.fault(RowFault::Unattested));
    }
    if !is_date(&row.acquired_on) {
        return Err(row.fault(RowFault::BadDate("acquired_on")));
    }
    if !is_date(&row.attested_on) {
        return Err(row.fault(RowFault::BadDate("attested_on")));
    }
    if !policy.bases.contains(&row.rights_basis) {
        return Err(row.fault(RowFault::Basis(row.rights_basis.as_str())));
    }
    if let Some(finding) = row.findings.first() {
        return Err(row.fault(RowFault::Finding(finding.clone())));
    }
    if let Some(missing) = policy.uses.iter().find(|use_| !row.uses.contains(use_)) {
        return Err(row.fault(RowFault::MissingUse(missing.clone())));
    }
    if let Some(missing) = policy
        .jurisdictions
        .iter()
        .find(|place| !row.jurisdictions.contains(place))
    {
        return Err(row.fault(RowFault::MissingJurisdiction(missing.clone())));
    }
    if row.transformation_version != policy.transformation_version {
        return Err(row.fault(RowFault::Transformation {
            expected: policy.transformation_version.clone(),
            found: row.transformation_version.clone(),
        }));
    }
    check_ranges(&row.retained_ranges).map_err(|fault| row.fault(fault))
}

fn check_ranges(ranges: &[(u64, u64)]) -> Result<(), RowFault> {
    if ranges.is_empty() {
        return Err(RowFault::Ranges);
    }
    let mut previous_end = 0;
    for (index, &(start, end)) in ranges.iter().enumerate() {
        if start >= end || (index > 0 && start < previous_end) {
            return Err(RowFault::Ranges);
        }
        previous_end = end;
    }
    Ok(())
}

/// The cleaned text of `original`: the retained ranges in order, each valid UTF-8 on
/// its own, joined, with CRLF and lone CR mapped to LF and every other byte kept.
pub fn clean(original: &[u8], ranges: &[(u64, u64)]) -> Result<String, RowFault> {
    check_ranges(ranges)?;
    let len = original.len() as u64;
    let mut joined = String::new();
    for &(start, end) in ranges {
        if end > len {
            return Err(RowFault::RangePastEnd(len));
        }
        let piece = original
            .get(start as usize..end as usize)
            .ok_or(RowFault::RangePastEnd(len))?;
        joined.push_str(std::str::from_utf8(piece).map_err(|_| RowFault::Utf8)?);
    }
    let mut cleaned = String::with_capacity(joined.len());
    let mut chars = joined.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            cleaned.push('\n');
        } else {
            cleaned.push(ch);
        }
    }
    Ok(cleaned)
}

/// Check a row against the original file and the notice snapshot it was reviewed
/// against, rebuild the cleaned text and check it against the reviewed hash. Returns
/// the cleaned text.
pub fn verify_source(
    row: &LedgerRow,
    original: &[u8],
    notice: &[u8],
) -> Result<String, LedgerError> {
    if sha256(original) != row.original_sha256 {
        return Err(row.fault(RowFault::ChangedOriginal));
    }
    if sha256(notice) != row.notice_sha256 {
        return Err(row.fault(RowFault::StaleNotice));
    }
    let cleaned = clean(original, &row.retained_ranges).map_err(|fault| row.fault(fault))?;
    if sha256(cleaned.as_bytes()) != row.cleaned_sha256 {
        return Err(row.fault(RowFault::ChangedCleaned));
    }
    Ok(cleaned)
}

/// Check that the ids of `row`'s document in `reader` are `encoded` followed by the
/// separator. `encoded` is the text [`verify_source`] returns for this row, encoded
/// by the tokenizer whose digest the shard header binds, so a pass binds the
/// reviewed text to the ids a run trains on. Only the ids before the separator are
/// read here: [`ShardReader::open`] refuses a shard in which any document does not
/// end with the end-of-text id, so every reader already holds that separator.
pub fn verify_tokens(
    row: &LedgerRow,
    reader: &ShardReader,
    encoded: &[u32],
) -> Result<(), LedgerError> {
    let Some(interval) = reader.document(row.ordinal) else {
        return Err(row.fault(RowFault::NoDocument));
    };
    if (row.token_start, row.token_end) != (interval.start, interval.end) {
        return Err(row.fault(RowFault::Interval {
            expected: (interval.start, interval.end),
            found: (row.token_start, row.token_end),
        }));
    }
    let body = usize::try_from(interval.end.saturating_sub(interval.start + 1))
        .map_err(|_| LedgerError::Field("token_end"))?;
    let mut ids = vec![0u32; body];
    reader
        .copy_tokens(interval.start, &mut ids)
        .map_err(|_| row.fault(RowFault::NoDocument))?;
    let differs = ids
        .iter()
        .zip(encoded)
        .position(|(found, expected)| found != expected)
        .or_else(|| (ids.len() != encoded.len()).then(|| ids.len().min(encoded.len())));
    if let Some(offset) = differs {
        return Err(row.fault(RowFault::ChangedIds {
            position: interval.start + offset as u64,
        }));
    }
    Ok(())
}

/// Resolve every document of `reader` to exactly one admitted row of `ledger`: the
/// header binds this ledger, the rows run over the documents in order with no gap or
/// repeat, each row's token interval is its document's, each row is in `split` and
/// passes [`check_row`], and no edition appears twice. It reads no original file:
/// success means the ledger is consistent with the shard and the policy, not that
/// the sources still match; admission also runs [`verify_source`] and
/// [`verify_tokens`] on every row.
pub fn check_shard(
    ledger: &Ledger,
    name: &str,
    reader: &ShardReader,
    split: Split,
    policy: &AdmissionPolicy,
) -> Result<(), LedgerError> {
    let shard_fault = |fault| LedgerError::Shard {
        shard: name.to_owned(),
        fault,
    };
    if ledger.shard != name {
        return Err(shard_fault(ShardFault::Name(ledger.shard.clone())));
    }
    if reader.ledger_sha256() != ledger.sha256() {
        return Err(shard_fault(ShardFault::Digest));
    }
    let documents = reader.documents();
    let mut editions = BTreeSet::new();
    for (index, row) in (0u64..).zip(&ledger.rows) {
        if row.ordinal < index {
            return Err(shard_fault(ShardFault::DuplicateOrdinal(row.ordinal)));
        }
        if row.ordinal > index {
            return Err(shard_fault(ShardFault::Gap(index)));
        }
        let Some(interval) = reader.document(index) else {
            return Err(shard_fault(ShardFault::Count {
                rows: ledger.rows.len() as u64,
                documents,
            }));
        };
        if row.split != split {
            return Err(row.fault(RowFault::WrongSplit {
                expected: split.as_str(),
                found: row.split.as_str(),
            }));
        }
        if (row.token_start, row.token_end) != (interval.start, interval.end) {
            return Err(row.fault(RowFault::Interval {
                expected: (interval.start, interval.end),
                found: (row.token_start, row.token_end),
            }));
        }
        check_row(row, policy)?;
        if !editions.insert(row.edition_id.as_str()) {
            return Err(shard_fault(ShardFault::DuplicateEdition(
                row.edition_id.clone(),
            )));
        }
    }
    let rows = ledger.rows.len() as u64;
    if rows < documents {
        return Err(shard_fault(ShardFault::Gap(rows)));
    }
    Ok(())
}

/// A shard and its ledger, for tracing a withdrawal.
#[derive(Debug, Clone, Copy)]
pub struct TracedShard<'a> {
    /// The shard's name.
    pub name: &'a str,
    /// Its ledger.
    pub ledger: &'a Ledger,
    /// Its trailer digest.
    pub shard_sha256: [u8; 32],
}

/// Something built from shards: a split manifest or a checkpoint generation, named
/// with the trailer digests of the shards it depends on.
#[derive(Debug, Clone, Copy)]
pub struct Dependent<'a> {
    /// Its name.
    pub name: &'a str,
    /// The shards it depends on.
    pub shards: &'a [[u8; 32]],
}

/// What a withdrawal reaches.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Withdrawal {
    /// Shards holding a withdrawn edition, in name order.
    pub shards: Vec<String>,
    /// Manifests and checkpoints depending on one of those shards, in name order.
    pub dependents: Vec<String>,
    /// Withdrawn editions no ledger holds, which a rehearsal must treat as a failure
    /// to trace rather than as nothing to do.
    pub unmatched: Vec<String>,
}

/// The shards holding any of `withdrawn` and everything depending on them.
pub fn trace_withdrawal(
    withdrawn: &[&str],
    shards: &[TracedShard<'_>],
    dependents: &[Dependent<'_>],
) -> Withdrawal {
    let mut found = BTreeSet::new();
    let mut affected = BTreeSet::new();
    let mut digests = BTreeSet::new();
    for shard in shards {
        for row in &shard.ledger.rows {
            if withdrawn.contains(&row.edition_id.as_str()) {
                found.insert(row.edition_id.as_str());
                affected.insert(shard.name.to_owned());
                digests.insert(shard.shard_sha256);
            }
        }
    }
    let reached: BTreeSet<String> = dependents
        .iter()
        .filter(|dependent| {
            dependent
                .shards
                .iter()
                .any(|digest| digests.contains(digest))
        })
        .map(|dependent| dependent.name.to_owned())
        .collect();
    let unmatched: BTreeSet<String> = withdrawn
        .iter()
        .filter(|edition| !found.contains(*edition))
        .map(|edition| (*edition).to_owned())
        .collect();
    Withdrawal {
        shards: affected.into_iter().collect(),
        dependents: reached.into_iter().collect(),
        unmatched: unmatched.into_iter().collect(),
    }
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// `YYYY-MM-DD` naming a day of the proleptic Gregorian calendar.
fn is_date(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    let number = |range: std::ops::Range<usize>| -> Option<u32> {
        let part = &bytes[range];
        if !part.iter().all(u8::is_ascii_digit) {
            return None;
        }
        part.iter()
            .try_fold(0u32, |acc, digit| Some(acc * 10 + u32::from(digit - b'0')))
    };
    let (Some(year), Some(month), Some(day)) = (number(0..4), number(5..7), number(8..10)) else {
        return false;
    };
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return false,
    };
    (1..=days).contains(&day)
}

#[cfg(test)]
pub(super) mod tests;
