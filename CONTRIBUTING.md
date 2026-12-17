# Contributing to DriftSentinel

Thanks for your interest. DriftSentinel is deliberately small and
dependency-free; contributions that keep it that way are the most welcome.

## Ground rules

- **Standard library only.** No new runtime dependencies — the point of the
  project is that it runs anywhere Python ≥ 3.10 runs, offline.
- **Statistics must be verifiable.** Any new metric needs a known-value unit
  test (a hand-computable case), not just "does not crash".
- **No silent behaviour changes** to thresholds, severity, or the health
  score — those are user-facing contracts; discuss them in an issue first.

## Development setup

```bash
git clone https://github.com/Karanchhunchha/drift-sentinel.git
cd drift-sentinel
pip install -e .          # optional; the package also runs from the repo root
python -m unittest discover -s tests -v
python examples/demo.py
```

## Making a change

1. Open an issue describing the problem or metric you want to add.
2. Branch, implement, and add tests in `tests/` (`unittest`, stdlib only).
3. Update `CHANGELOG.md` under an "Unreleased" heading.
4. Open a pull request; CI runs the suite on Python 3.10–3.12.

## Reporting bugs

Include the smallest CSV/JSONL (or synthetic seed) that reproduces the
issue, the command you ran, and the output you got vs expected.
