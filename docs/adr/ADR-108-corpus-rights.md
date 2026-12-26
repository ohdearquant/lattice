# ADR-108: Rights review for the English prose corpus

**Status**: Proposed
**Date**: 2026-12-19
**Crate**: lattice-tune

## Context

Requirement: the pretraining work stays open source.

The [pretraining plan](INDEX.md#pretraining-plan-labels) §2a requires human clearance before training. A reversible token file can expose a whole book. Review the text, tokenizer, weights, samples and data release separately from the Rust code.

## Decision

Start with individually reviewed original English prose editions. Admit only documented public-domain text or CC0 contributions from authorized rights holders, with every underlying layer cleared. No collection is approved wholesale. This review gates the first training run only: the code under this ADR is built and tested on synthetic fixtures before any corpus is cleared.

### Key Design Choices

| Candidate                                   | Published basis                                                                                                                                           | First-run disposition                                                                                                                                                |
| ------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Common Pile, filtered Project Gutenberg [1] | English public-domain metadata plus PG19 inclusions. The card warns of incorrect labels and residual preambles. No blanket grant verified.                | Discovery only. Resolve each ID to the original edition and notice.                                                                                                  |
| Project Gutenberg originals [2]             | Project Gutenberg License, especially §§1.C–E. US-unrestricted works coexist with permission-only books and separate compilation and trademark interests. | Preferred. Use authorized mirrors or harvest. Inspect the original notice before stripping the licence, all project references and added matter from eligible texts. |
| Standard Ebooks [3]                         | Underlying works believed US public domain. Publisher contributions dedicated under CC0 1.0, which cannot clear others’ rights.                           | Reserve source. Check the edition, access terms and every retained contribution independently.                                                                       |
| English Wikipedia [4]                       | Most text under CC BY-SA 4.0 and GFDL, with exceptions.                                                                                                   | Defer. Attribution and adaptation obligations need a separate plan. No conclusion here about share-alike applying to weights.                                        |

A reviewer must document lawful acquisition, copies and transformations, tokenizer fitting, commercial training on the selected rental, evaluation and unrestricted redistribution of intended artifacts in the relevant jurisdictions. Check US status and each additional jurisdiction, including distribution. Record separate permissions for raw text and shards. Withhold source files and shards absent express review.

Use OSI’s Open Source AI Definition 1.0 [5] as the proposed release test. Publish source IDs and acquisition paths for all training data, scope, selection and filtering decisions, recipe, notices, complete preprocessing, training, evaluation and inference code with settings, tokenizer, configuration and weights under appropriate open terms. Require OSI-approved terms for data information and parameters and approved licences for code. Block the open-source claim if required disclosures cannot be made.

Reject missing or conflicting evidence, permission-only books, translations, unclear editorial additions, noncommercial, no-derivatives or research-only terms, unreviewed crawls, sensitive personal material and customer data. Block publication on unresolved memorization or rights complaints. Trace affected runs, quarantine artifacts and rebuild from a newly approved manifest if needed.

For each shard keep an ordered ledger row per document with source URL, collection revision, edition ID, author, title, publication evidence, acquisition date, original and cleaned SHA-256, retained ranges, transformation version, notice snapshot digest, rights basis, jurisdictions, approved uses, exclusions, reviewer and sign-off date, family, split, ordinal and token interval. Bind the ledger digest in ADR-109. Preserve rejected IDs and reasons separately. Keep review evidence outside model input.

### Source of approval

In v1, sign-off means a review recorded independently of the ledger. The designated publisher for the run checks each edition, source digest, retained ranges, uses, jurisdictions, reviewer and date against that record before admitting the text. Only this publisher may create and pin a generation under [ADR-111](ADR-111-preprocessing.md).

The reviewer and date fields remain unauthenticated, so v1 establishes where a ledger came from without proving who wrote a row. V1 defines no keys or signature format. Authenticated attestations would require a separate decision.

### Alternatives Considered

| Alternative                           | Pros          | Cons                                            | Why Not              |
| ------------------------------------- | ------------- | ----------------------------------------------- | -------------------- |
| Trust collection labels               | Fast          | Misses edition exceptions                       | Fails the human gate |
| Include attribution-licensed text now | Broader prose | Requires durable attribution and release review | Defer until covered  |

## Consequences

### Positive

- A disputed passage can be traced from token interval to edition and decision.

### Negative

- Review limits volume and may bias the corpus toward older prose.

### Risks

- A US determination cannot establish worldwide clearance. Stop on gaps or insufficient eligible targets before rental.

### Implementation checks

- Accept a synthetic public-domain fixture with a matching independent review record. Reject missing sign-off, conflicting in-book permission, changed bytes, unclear additions and an unapproved rental region.
- Resolve every offset interval to exactly one approved row. Fail on a gap, duplicate, stale notice or wrong split. Rehearse withdrawal through dependent manifests and checkpoints.

## References

- [1] [Common Pile card](https://huggingface.co/datasets/common-pile/project_gutenberg_filtered/blob/main/README.md), description and License Issues, [revision](https://huggingface.co/datasets/common-pile/project_gutenberg_filtered/commit/3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7).
- [2] [Project Gutenberg terms](https://www.gutenberg.org/policy/license.html), Books Not Protected and Copyrighted Books, [access rules](https://www.gutenberg.org/policy/robot_access.html).
- [3] [Standard Ebooks statement](https://standardebooks.org/about/standard-ebooks-and-the-public-domain), [CC0 §§2–4](https://creativecommons.org/publicdomain/zero/1.0/legalcode.en).
- [4] [Wikipedia copyrights](https://en.wikipedia.org/wiki/Wikipedia:Copyrights), Reusers’ rights and obligations.
- [5] [Open Source AI Definition 1.0](https://opensource.org/ai/open-source-ai-definition), Preferred form and Open Source models and weights.
- Code licence only, `Cargo.toml:43` (workspace.package.license) at `d84d5c2ee9d45dee99455ad2ff6d5c8115a01be5`.
