"""DriftSentinel — ML data & prediction drift monitoring + data-quality gates.

Standard-library-only, offline. Typical use::

    from drift_sentinel import build_profile, compare_profiles, load_rows, PredictionSpec

    spec = PredictionSpec(label_col="predicted_label",
                          confidence_col="confidence",
                          true_label_col="true_label")
    reference = build_profile(load_rows("reference.csv"), prediction=spec)
    current = build_profile(load_rows("current.csv"), prediction=spec)
    report = compare_profiles(reference, current)
    print(report.health_score, report.gate_passed)
"""
from .compare import ColumnDrift, DriftReport, Thresholds, compare_profiles
from .loaders import load_rows, write_csv, write_jsonl
from .profile import ColumnProfile, PredictionSpec, Profile, build_profile
from .report import to_html, to_json, to_markdown, write_report
from .synth import generate_dataset

__version__ = "0.1.0"

__all__ = [
    "ColumnDrift", "ColumnProfile", "DriftReport", "PredictionSpec", "Profile",
    "Thresholds", "build_profile", "compare_profiles", "generate_dataset",
    "load_rows", "to_html", "to_json", "to_markdown", "write_csv",
    "write_jsonl", "write_report", "__version__",
]
