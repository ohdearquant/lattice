# Changelog

## [Unreleased]

### Added

- `download::cached_pinned_snapshot` is a public, doc-hidden minor-version addition.
  It verifies a cached snapshot without network access or installation. It returns
  `None` only for an absent directory with a known name.

### Fixed

- `download::has_cached_model_files` recognizes complete pinned snapshots,
  including sharded weights. It checks file presence only.
