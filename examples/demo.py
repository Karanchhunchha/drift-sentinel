#!/usr/bin/env python3
"""End-to-end demo: synthetic reference vs drifted current window.

Run from the repository root:

    python examples/demo.py

Writes demo-data/reference.csv, demo-data/current.csv, the reference
profile, and JSON/Markdown/HTML reports under demo-data/, then shows the
gate verdict for the drifted window and for a healthy (no-drift) window.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drift_sentinel import (  # noqa: E402
    PredictionSpec, build_profile, compare_profiles, generate_dataset,
    load_rows, to_markdown, write_csv, write_report,
)

OUT = Path(__file__).resolve().parent.parent / "demo-data"
SPEC = PredictionSpec(label_col="predicted_label",
                      confidence_col="confidence",
                      true_label_col="true_label")


def main() -> int:
    reference_rows = generate_dataset(2000, seed=42, drift=False)
    current_rows = generate_dataset(2000, seed=43, drift=True)
    healthy_rows = generate_dataset(2000, seed=44, drift=False)
    write_csv(reference_rows, OUT / "reference.csv")
    write_csv(current_rows, OUT / "current.csv")

    # Profile the reference once; in production this file is the contract
    # every new window is checked against.
    reference = build_profile(load_rows(OUT / "reference.csv"),
                              source="reference.csv", prediction=SPEC)
    reference.save(OUT / "reference-profile.json")
    print(f"reference profile: {reference.n_rows} rows x {reference.n_cols} columns "
          f"-> {OUT / 'reference-profile.json'}")

    current = build_profile(load_rows(OUT / "current.csv"),
                            source="current.csv", prediction=SPEC)
    report = compare_profiles(reference, current)
    print()
    print(to_markdown(report))
    for name in ("report.json", "report.md", "report.html"):
        write_report(report, OUT / name)
    print(f"reports written to {OUT}/report.json, report.md, report.html")
    print(f"gate (drifted window): {'PASS' if report.gate_passed else 'FAIL'} "
          f"(health {report.health_score:.0f}/100)")

    healthy = build_profile(healthy_rows, source="healthy", prediction=SPEC)
    healthy_report = compare_profiles(reference, healthy)
    print(f"gate (healthy window): {'PASS' if healthy_report.gate_passed else 'FAIL'} "
          f"(health {healthy_report.health_score:.0f}/100, "
          f"{healthy_report.summary['ok']} ok / {healthy_report.summary['warn']} warn / "
          f"{healthy_report.summary['fail']} fail)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
