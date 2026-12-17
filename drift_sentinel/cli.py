"""Command-line interface: ``drift-sentinel profile|compare|gate|synth``.

Exit codes: 0 = success / gate passed, 1 = gate failed, 2 = usage or
input error (argparse convention).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from .compare import Thresholds, compare_profiles
from .loaders import load_rows, write_csv
from .profile import PredictionSpec, Profile, build_profile
from .report import to_json, to_markdown, write_report
from .synth import generate_dataset


def _add_prediction_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--label-col", help="predicted-label column")
    parser.add_argument("--confidence-col", help="prediction-confidence column")
    parser.add_argument("--true-col", help="ground-truth label column (enables calibration)")


def _add_threshold_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--psi-warn", type=float)
    parser.add_argument("--psi-fail", type=float)
    parser.add_argument("--ks-warn", type=float)
    parser.add_argument("--ks-fail", type=float)
    parser.add_argument("--js-warn", type=float)
    parser.add_argument("--js-fail", type=float)
    parser.add_argument("--min-health", type=float)
    parser.add_argument("--fail-on-warn", action="store_true",
                        help="treat warnings as gate failures")


def _spec(args: argparse.Namespace) -> PredictionSpec:
    return PredictionSpec(label_col=args.label_col,
                          confidence_col=args.confidence_col,
                          true_label_col=args.true_col)


def _thresholds(args: argparse.Namespace) -> Thresholds:
    th = Thresholds()
    for attr in ("psi_warn", "psi_fail", "ks_warn", "ks_fail",
                 "js_warn", "js_fail", "min_health"):
        value = getattr(args, attr, None)
        if value is not None:
            setattr(th, attr, value)
    th.fail_on_warn = bool(getattr(args, "fail_on_warn", False))
    return th


def _load_profile_or_data(path: str, spec: PredictionSpec) -> Profile:
    if Profile.is_profile_file(path):
        return Profile.load(path)
    rows = load_rows(path)
    return build_profile(rows, source=str(path), prediction=spec)


def _cmd_profile(args: argparse.Namespace) -> int:
    rows = load_rows(args.input)
    profile = build_profile(rows, source=str(args.input), top_k=args.top_k,
                            prediction=_spec(args))
    if args.output:
        profile.save(args.output)
        print(f"profiled {profile.n_rows} rows x {profile.n_cols} columns "
              f"-> {args.output}")
        for name, col in profile.columns.items():
            print(f"  {name}: {col.kind}, missing {col.missing_rate:.1%}")
    else:
        import json
        print(json.dumps(profile.to_dict(), indent=2))
    return 0


def _run_compare(args: argparse.Namespace):
    spec = _spec(args)
    reference = _load_profile_or_data(args.reference, spec)
    current = _load_profile_or_data(args.current, spec)
    return compare_profiles(reference, current, _thresholds(args))


def _cmd_compare(args: argparse.Namespace) -> int:
    report = _run_compare(args)
    if args.output:
        write_report(report, args.output)
        print(f"report written to {args.output}")
    print(to_json(report) if args.format == "json" else to_markdown(report))
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    report = _run_compare(args)
    if args.output:
        write_report(report, args.output)
    status = "PASS" if report.gate_passed else "FAIL"
    print(f"gate: {status} | health {report.health_score:.0f}/100 | "
          f"severity {report.overall_severity} | "
          f"{report.summary['ok']} ok, {report.summary['warn']} warn, "
          f"{report.summary['fail']} fail")
    for col in report.columns:
        if col.severity != "ok":
            print(f"  [{col.severity}] {col.name}: {'; '.join(col.reasons)}")
    if report.prediction and report.prediction["severity"] != "ok":
        print(f"  [{report.prediction['severity']}] prediction: "
              f"{'; '.join(report.prediction['reasons'])}")
    for reason in report.gate_reasons:
        print(f"  gate reason: {reason}")
    return 0 if report.gate_passed else 1


def _cmd_synth(args: argparse.Namespace) -> int:
    out = Path(args.out_dir)
    reference = generate_dataset(args.rows, seed=args.seed, drift=False)
    current = generate_dataset(args.rows, seed=args.seed + 1, drift=not args.no_drift)
    write_csv(reference, out / "reference.csv")
    write_csv(current, out / "current.csv")
    print(f"wrote {args.rows} reference rows and {args.rows} current rows "
          f"({'with' if not args.no_drift else 'without'} injected drift) to {out}/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drift-sentinel",
        description="ML data & prediction drift monitoring with data-quality gates.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("profile", help="build a reference profile from CSV/JSONL")
    p.add_argument("input")
    p.add_argument("-o", "--output", help="profile JSON path (default: print to stdout)")
    p.add_argument("--top-k", type=int, default=10)
    _add_prediction_args(p)
    p.set_defaults(func=_cmd_profile)

    for name, func, help_text in (
            ("compare", _cmd_compare, "compare current data/profile vs reference, print report"),
            ("gate", _cmd_gate, "compare and exit 0 (pass) / 1 (fail) for CI")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("reference", help="reference CSV/JSONL or saved profile JSON")
        p.add_argument("current", help="current CSV/JSONL or saved profile JSON")
        p.add_argument("-o", "--output", help="also write report (.json/.md/.html by extension)")
        if name == "compare":
            p.add_argument("--format", choices=("markdown", "json"), default="markdown")
        _add_prediction_args(p)
        _add_threshold_args(p)
        p.set_defaults(func=func)

    p = sub.add_parser("synth", help="generate synthetic reference/current CSVs for a demo")
    p.add_argument("--out-dir", default="demo-data")
    p.add_argument("--rows", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-drift", action="store_true")
    p.set_defaults(func=_cmd_synth)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
