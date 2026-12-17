# DriftSentinel

**ML data & prediction drift monitoring with data-quality gates — pure Python, zero dependencies, fully offline.**

[![Python](https://img.shields.io/badge/python-%3E%3D3.10-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-48%20passing-brightgreen.svg)](tests/)
[![CI](https://github.com/Karanchhunchha/drift-sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/Karanchhunchha/drift-sentinel/actions/workflows/ci.yml)

DriftSentinel profiles a **reference** dataset (the window your model was
trained/validated on), then compares every **current** window against it:
feature drift, data-quality regressions, and prediction drift — ending in a
single pass/fail **gate** you can drop into CI or a scheduled job.

## Why drift monitoring matters

Models rarely fail loudly. The world moves — a new market opens, a form
field breaks and starts sending nulls, a pricing change shifts the plan
mix — and the model keeps scoring a population it no longer understands.
Accuracy decays silently, and by the time labels arrive to prove it, weeks
of bad predictions are already out. Drift monitoring is the early-warning
system: it needs no labels, runs on the features and predictions you
already log, and turns "something feels off" into a number with a
threshold and an exit code.

## Features

- **Loaders** — CSV, JSONL/NDJSON, and JSON arrays, with per-cell type
  inference (`"42"` → `42`, `""`/`"NULL"` → missing, `"true"` → `True`).
- **Profiles** — per-column kind detection (numeric / categorical / text):
  mean, population std, quantiles (p1–p99), decile bins; top-k frequencies
  and cardinality; text length/word statistics; missing rates. Profiles
  save to JSON and become the contract future windows are checked against.
- **Drift metrics** — PSI and two-sample Kolmogorov–Smirnov for numeric
  columns; Jensen–Shannon divergence, PSI, and a chi-square-style statistic
  for categorical; missing-rate delta, out-of-reference-range rate, unseen
  categories, and schema changes (added / removed / retyped columns).
- **Prediction drift** — predicted-label distribution shift, confidence
  mean/quantile shift, and calibration bins with ECE when ground-truth
  labels are available.
- **Gate** — warn/fail severity per column, a 0–100 health score, and a
  pass/fail verdict with human-readable reasons. `gate` exits `0`/`1`.
- **Reports** — JSON (machine-readable), Markdown (PRs/issues), and a
  self-contained HTML page (no external assets).
- **Synthetic data** — a seeded generator with injectable compound drift
  for demos and tests.
- **Zero dependencies** — standard library only, Python ≥ 3.10. Every
  statistic (quantiles, PSI binning with smoothing, KS, JS divergence) is
  implemented and unit-tested in this repo.

## Architecture

```mermaid
flowchart LR
    A[Reference CSV/JSONL] --> B[build_profile]
    B --> C[(reference-profile.json)]
    D[Current CSV/JSONL] --> E[build_profile]
    C --> F[compare_profiles]
    E --> F
    F --> G[DriftReport<br/>severity + health + gate]
    G --> H[JSON / Markdown / HTML report]
    G --> I{gate}
    I -->|pass, exit 0| J[CI continues]
    I -->|fail, exit 1| K[CI blocks / alert fires]
```

Modules: `loaders` (IO + type inference) · `profile` (column profiles,
prediction summary) · `stats` (pure-Python statistics) · `compare`
(metrics, severity, health, gate) · `report` (renderers) · `synth`
(synthetic data) · `cli` (argparse front end).

## Quickstart

No install needed from a clone (or `pip install -e .` for the
`drift-sentinel` command):

```bash
git clone https://github.com/Karanchhunchha/drift-sentinel.git
cd drift-sentinel

# 1. Generate a demo: 2,000 reference rows + 2,000 rows with injected drift
python -m drift_sentinel synth --out-dir demo-data --rows 2000

# 2. Profile the reference window once
python -m drift_sentinel profile demo-data/reference.csv \
  -o demo-data/reference-profile.json \
  --label-col predicted_label --confidence-col confidence --true-col true_label

# 3. Gate the current window against it (exit 1 = drift found)
python -m drift_sentinel gate demo-data/reference-profile.json demo-data/current.csv \
  -o demo-data/report.html \
  --label-col predicted_label --confidence-col confidence --true-col true_label
echo "exit=$?"
```

Real output of step 3 (the synthetic current window has an income shift,
more missing incomes, a plan-mix change, a brand-new country `BR`, longer
support notes, and an over-confident stale model — so the gate correctly
fails, and the health score floors at 0 under that many simultaneous
failures):

```text
gate: FAIL | health 0/100 | severity fail | 2 ok, 1 warn, 7 fail
  [warn] age: KS 0.135 (warn: warn>=0.1, fail>=0.2)
  [fail] income: PSI 1.243 (fail: warn>=0.1, fail>=0.25); KS 0.468 (fail: warn>=0.1, fail>=0.2); 5.3% of values outside reference range [8000.0, 127266.6] (fail); missing rate 2.6% -> 17.4% (fail)
  [fail] session_minutes: PSI 0.504 (fail: warn>=0.1, fail>=0.25); KS 0.302 (fail: warn>=0.1, fail>=0.2); 3.3% of values outside reference range [0.5, 41.31] (warn)
  [fail] plan: JS divergence 0.112 (warn: warn>=0.05, fail>=0.15); PSI 0.653 (fail)
  [fail] country: PSI 0.585 (fail); unseen categories ['BR'] cover 8.6% of rows (fail)
  [fail] support_note: mean text length shifted 135% (46.0 -> 108.0 chars, fail)
  [fail] predicted_label: JS divergence 0.195 (fail: warn>=0.05, fail>=0.15); PSI 1.766 (fail)
  [fail] confidence: PSI 4.377 (fail: warn>=0.1, fail>=0.25); KS 0.640 (fail: warn>=0.1, fail>=0.2)
  [fail] prediction: predicted-label distribution shifted (JS 0.195, PSI 1.766, fail); mean confidence moved +0.161 (0.698 -> 0.859, fail); calibration ECE 0.199 (was 0.015, fail)
  gate reason: failing columns: income, session_minutes, plan, country, support_note, predicted_label, confidence
  gate reason: prediction drift severity is fail
  gate reason: health score 0 below minimum 70
exit=1
```

The same gate on a healthy window (same distribution, fresh sample)
passes cleanly — run `python examples/demo.py` to see both verdicts and
generate JSON/Markdown/HTML reports.

## Metrics and thresholds

| Metric | Applies to | Warn ≥ | Fail ≥ | What it catches |
|---|---|---:|---:|---|
| PSI | numeric (reference decile bins), categorical, labels | 0.10 | 0.25 | overall distribution shift |
| KS statistic | numeric | 0.10 | 0.20 | CDF gap anywhere in the range |
| JS divergence (base 2, 0–1) | categorical, labels | 0.05 | 0.15 | category-mix change |
| Missing-rate delta | all | 0.05 | 0.10 | broken pipelines / form changes |
| Range-violation rate | numeric | 0.01 | 0.05 | values outside the reference range |
| Unseen-category rate | categorical | 0.01 | 0.05 | new codes the model never saw |
| Text-length shift (relative) | text | 0.25 | 0.50 | input-format / population change |
| Confidence mean delta | predictions | 0.05 | 0.10 | model certainty drifting |
| Calibration ECE | predictions + labels | 0.05 | 0.10 | confidence no longer matching accuracy |

Notes on interpretation:

- PSI bands (< 0.10 stable, 0.10–0.25 moderate, > 0.25 major) are the
  long-standing credit-scoring convention. The other cut-offs are
  conservative starting points — tune them per domain via `Thresholds` or
  CLI flags (`--psi-fail`, `--ks-warn`, `--min-health`, `--fail-on-warn`, …).
- The chi-square-style statistic is reported for magnitude only, never for
  severity: with large N even trivial shifts produce enormous values (and
  unseen categories inflate it further, by design).
- **Health score** = 100 − 20 per failing column − 7 per warning column
  (prediction section counts the same), floored at 0. It is a triage
  number; the per-column metrics are the evidence.
- **Gate** fails if any column or the prediction section fails, or the
  health score drops below `--min-health` (default 70). `--fail-on-warn`
  makes warnings fail the gate too.

## Python API

```python
from drift_sentinel import (
    PredictionSpec, Thresholds, build_profile, compare_profiles,
    load_rows, write_report,
)

spec = PredictionSpec(label_col="predicted_label",
                      confidence_col="confidence",
                      true_label_col="true_label")  # optional: enables ECE

reference = build_profile(load_rows("reference.csv"), prediction=spec)
reference.save("reference-profile.json")   # check this into your repo

current = build_profile(load_rows("current.csv"), prediction=spec)
report = compare_profiles(reference, current, Thresholds(min_health=80))

print(report.health_score, report.gate_passed, report.gate_reasons)
print(report.column("income").metrics["psi"])
write_report(report, "report.html")        # format by extension
```

## Using the gate in CI

Commit the reference profile, then gate each new data window (a nightly
export, a staging snapshot, a model-release candidate's scoring log):

```yaml
- name: Drift gate
  run: |
    pip install -e .
    drift-sentinel gate reference-profile.json current.csv \
      -o drift-report.md \
      --label-col predicted_label --confidence-col confidence
    # exit code 1 fails the job; upload drift-report.md as an artifact
```

`compare` prints a full Markdown (or `--format json`) report and always
exits 0 — use it for dashboards; use `gate` when the verdict should block.

## CLI reference

```text
drift-sentinel profile INPUT [-o profile.json] [--top-k N]
                             [--label-col C] [--confidence-col C] [--true-col C]
drift-sentinel compare REF CUR [-o report.json|.md|.html] [--format markdown|json]
                               [prediction flags] [threshold flags]
drift-sentinel gate    REF CUR [-o report...] [prediction flags] [threshold flags]
drift-sentinel synth   [--out-dir DIR] [--rows N] [--seed S] [--no-drift]
```

`REF`/`CUR` each accept a CSV/JSONL file **or** a saved profile JSON, so
you can profile once and compare many windows. Exit codes: `0` success /
gate passed, `1` gate failed, `2` input error.

## Tests

```bash
python -m unittest discover -s tests -v   # 48 tests, stdlib unittest
```

Coverage includes known-value statistics (hand-computed PSI/KS/JS/quantile
cases), PSI/KS/JS properties (identity, symmetry, bounds, zero-bin
smoothing), profile building and round-tripping, gate behaviour on
healthy vs injected-drift data, report rendering/escaping, and CLI
end-to-end runs including exit codes.

## Limitations

- **Univariate only.** Each column is checked independently; correlation
  drift (features moving together differently) is not detected.
- **No p-values.** Severity comes from effect-size thresholds, not
  significance tests — deliberate, since with large windows everything is
  "significant", but it means small windows can warn on noise.
- **Profiles keep a capped sample** (≤ 10,000 sorted values per numeric
  column, ≤ 200 categories) so profile files stay portable; beyond the cap
  KS/PSI are computed on a systematic subsample.
- **Text drift is length/word statistics only** — no embeddings or topic
  drift. **Calibration** needs ground-truth labels in both windows.
- Batch files only (CSV/JSONL); no streaming or database connectors.

## Roadmap

- [ ] Multivariate drift (correlation-matrix distance, classifier two-sample test)
- [ ] Per-segment drift (slice by a categorical column)
- [ ] Wasserstein distance for numeric columns
- [ ] Rolling reference windows and drift-over-time trend reports
- [ ] Parquet/Arrow input via optional extras (core stays dependency-free)

## Author

**Karan Chhunchha** — aspiring AI engineer (agents, LLMs, RAG, MCP) ·
[GitHub](https://github.com/Karanchhunchha) ·
[karanchhunchha.in](https://karanchhunchha.in)

## License

[MIT](LICENSE)
