# Changelog

All notable changes to DriftSentinel are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-17

### Added
- CSV / JSONL / JSON-array loading with per-cell type inference.
- Profile builder: numeric (mean, population std, quantiles, decile bins,
  capped sorted sample), categorical (top-k, cardinality, distribution),
  and text (length/word statistics) columns, with automatic kind detection.
- Drift metrics vs a reference profile: PSI, two-sample KS, Jensen–Shannon
  divergence, chi-square-style statistic, missing-rate delta, range
  violations, unseen categories, schema changes (added/removed/retyped).
- Prediction drift: label-distribution shift, confidence mean/quantile
  shift, and calibration bins + ECE when ground-truth labels are provided.
- Severity thresholds, health score, and a pass/fail quality gate.
- JSON, Markdown, and self-contained HTML reports.
- CLI: `drift-sentinel profile|compare|gate|synth` (also
  `python -m drift_sentinel`); `gate` exits 0/1 for CI.
- Seeded synthetic data generator with injectable compound drift.
- 48 unit tests (known-value statistics, gate behaviour, CLI end-to-end).
