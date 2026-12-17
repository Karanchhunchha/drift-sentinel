"""Drift comparison, severity scoring, health score, and quality gate."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from . import stats
from .profile import ColumnProfile, Profile

SEVERITY_ORDER = {"ok": 0, "warn": 1, "fail": 2}


@dataclass
class Thresholds:
    """Warn/fail cut-offs. Defaults follow common monitoring practice:
    PSI < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 major shift
    (credit-scoring convention); KS/JS/missing cut-offs are deliberately
    conservative starting points — tune them to your domain."""
    psi_warn: float = 0.10
    psi_fail: float = 0.25
    ks_warn: float = 0.10
    ks_fail: float = 0.20
    js_warn: float = 0.05
    js_fail: float = 0.15
    missing_delta_warn: float = 0.05
    missing_delta_fail: float = 0.10
    range_violation_warn: float = 0.01
    range_violation_fail: float = 0.05
    unseen_warn: float = 0.01
    unseen_fail: float = 0.05
    text_length_shift_warn: float = 0.25   # relative change in mean length
    text_length_shift_fail: float = 0.50
    confidence_delta_warn: float = 0.05
    confidence_delta_fail: float = 0.10
    ece_warn: float = 0.05
    ece_fail: float = 0.10
    min_health: float = 70.0
    fail_on_warn: bool = False


def _severity(value: float, warn: float, fail: float) -> str:
    if value >= fail:
        return "fail"
    if value >= warn:
        return "warn"
    return "ok"


def _worst(*severities: str) -> str:
    return max(severities, key=lambda s: SEVERITY_ORDER[s]) if severities else "ok"


@dataclass
class ColumnDrift:
    name: str
    kind: str
    severity: str
    metrics: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "severity": self.severity,
                "metrics": self.metrics, "reasons": self.reasons}


@dataclass
class DriftReport:
    reference_rows: int
    current_rows: int
    columns: list[ColumnDrift]
    health_score: float
    overall_severity: str
    gate_passed: bool
    gate_reasons: list[str]
    added_columns: list[str] = field(default_factory=list)
    removed_columns: list[str] = field(default_factory=list)
    prediction: Optional[dict[str, Any]] = None
    thresholds: Optional[Thresholds] = None

    @property
    def summary(self) -> dict[str, int]:
        counts = {"ok": 0, "warn": 0, "fail": 0}
        for col in self.columns:
            counts[col.severity] += 1
        return counts

    def column(self, name: str) -> ColumnDrift:
        for col in self.columns:
            if col.name == name:
                return col
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "drift-sentinel/report",
            "version": 1,
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "health_score": round(self.health_score, 2),
            "overall_severity": self.overall_severity,
            "gate_passed": self.gate_passed,
            "gate_reasons": self.gate_reasons,
            "summary": self.summary,
            "added_columns": self.added_columns,
            "removed_columns": self.removed_columns,
            "columns": [c.to_dict() for c in self.columns],
            "prediction": self.prediction,
        }


def _compare_numeric(ref: ColumnProfile, cur: ColumnProfile,
                     th: Thresholds) -> ColumnDrift:
    metrics: dict[str, Any] = {}
    reasons: list[str] = []
    severities: list[str] = []

    cur_props = stats.bin_proportions(cur.sample, ref.bin_edges)
    psi_value = stats.psi(ref.bin_proportions, cur_props)
    metrics["psi"] = round(psi_value, 6)
    sev = _severity(psi_value, th.psi_warn, th.psi_fail)
    severities.append(sev)
    if sev != "ok":
        reasons.append(f"PSI {psi_value:.3f} ({sev}: warn>={th.psi_warn}, fail>={th.psi_fail})")

    if ref.sample and cur.sample:
        ks_value = stats.ks_statistic(ref.sample, cur.sample)
        metrics["ks"] = round(ks_value, 6)
        sev = _severity(ks_value, th.ks_warn, th.ks_fail)
        severities.append(sev)
        if sev != "ok":
            reasons.append(f"KS {ks_value:.3f} ({sev}: warn>={th.ks_warn}, fail>={th.ks_fail})")

        outside = sum(1 for v in cur.sample if v < ref.min or v > ref.max)  # type: ignore[operator]
        violation = outside / len(cur.sample)
        metrics["range_violation_rate"] = round(violation, 6)
        sev = _severity(violation, th.range_violation_warn, th.range_violation_fail)
        severities.append(sev)
        if sev != "ok":
            reasons.append(f"{violation:.1%} of values outside reference range "
                           f"[{ref.min}, {ref.max}] ({sev})")

    metrics["mean_reference"] = ref.mean
    metrics["mean_current"] = cur.mean
    if ref.mean is not None and cur.mean is not None:
        metrics["mean_delta"] = round(cur.mean - ref.mean, 6)
        if ref.std:
            metrics["mean_shift_in_ref_std"] = round((cur.mean - ref.mean) / ref.std, 4)
    metrics["quantile_shift"] = {
        q: round(cur.quantiles[q] - ref.quantiles[q], 6)
        for q in ref.quantiles if q in cur.quantiles
    }
    return ColumnDrift(ref.name, "numeric", _worst(*severities), metrics, reasons)


def _compare_categorical(ref: ColumnProfile, cur: ColumnProfile,
                         th: Thresholds) -> ColumnDrift:
    metrics: dict[str, Any] = {}
    reasons: list[str] = []
    severities: list[str] = []

    js_value = stats.js_divergence(ref.distribution, cur.distribution)
    metrics["js_divergence"] = round(js_value, 6)
    sev = _severity(js_value, th.js_warn, th.js_fail)
    severities.append(sev)
    if sev != "ok":
        reasons.append(f"JS divergence {js_value:.3f} ({sev}: warn>={th.js_warn}, fail>={th.js_fail})")

    # PSI over the union of categories, aligned by name.
    keys = sorted(set(ref.distribution) | set(cur.distribution))
    psi_value = stats.psi([ref.distribution.get(k, 0.0) for k in keys],
                          [cur.distribution.get(k, 0.0) for k in keys])
    metrics["psi"] = round(psi_value, 6)
    sev = _severity(psi_value, th.psi_warn, th.psi_fail)
    severities.append(sev)
    if sev != "ok":
        reasons.append(f"PSI {psi_value:.3f} ({sev})")

    cur_non_missing = max(cur.count - cur.missing, 0)
    cur_counts = {k: round(v * cur_non_missing) for k, v in cur.distribution.items()}
    chi2, df = stats.chi_square(ref.distribution, cur_counts)
    metrics["chi_square"] = round(chi2, 4)
    metrics["chi_square_df"] = df

    unseen = sorted(set(cur.distribution) - set(ref.distribution))
    unseen_rate = sum(cur.distribution[k] for k in unseen)
    metrics["unseen_categories"] = unseen
    metrics["unseen_rate"] = round(unseen_rate, 6)
    sev = _severity(unseen_rate, th.unseen_warn, th.unseen_fail)
    severities.append(sev)
    if sev != "ok":
        reasons.append(f"unseen categories {unseen} cover {unseen_rate:.1%} of rows ({sev})")

    metrics["cardinality_reference"] = ref.cardinality
    metrics["cardinality_current"] = cur.cardinality
    metrics["distribution_reference"] = ref.distribution
    metrics["distribution_current"] = cur.distribution
    return ColumnDrift(ref.name, "categorical", _worst(*severities), metrics, reasons)


def _compare_text(ref: ColumnProfile, cur: ColumnProfile,
                  th: Thresholds) -> ColumnDrift:
    metrics: dict[str, Any] = {
        "length_mean_reference": ref.length_mean,
        "length_mean_current": cur.length_mean,
        "words_mean_reference": ref.words_mean,
        "words_mean_current": cur.words_mean,
    }
    reasons: list[str] = []
    severities: list[str] = []
    if ref.length_mean:
        shift = abs((cur.length_mean or 0.0) - ref.length_mean) / ref.length_mean
        metrics["length_mean_relative_shift"] = round(shift, 6)
        sev = _severity(shift, th.text_length_shift_warn, th.text_length_shift_fail)
        severities.append(sev)
        if sev != "ok":
            reasons.append(f"mean text length shifted {shift:.0%} "
                           f"({ref.length_mean:.1f} -> {cur.length_mean:.1f} chars, {sev})")
    return ColumnDrift(ref.name, "text", _worst(*severities), metrics, reasons)


def _compare_prediction(ref: Profile, cur: Profile,
                        th: Thresholds) -> Optional[dict[str, Any]]:
    if not ref.prediction or not cur.prediction:
        return None
    out: dict[str, Any] = {"severity": "ok", "reasons": []}
    severities: list[str] = []

    ref_labels = ref.prediction.get("label_distribution")
    cur_labels = cur.prediction.get("label_distribution")
    if ref_labels and cur_labels:
        js_value = stats.js_divergence(ref_labels, cur_labels)
        keys = sorted(set(ref_labels) | set(cur_labels))
        psi_value = stats.psi([ref_labels.get(k, 0.0) for k in keys],
                              [cur_labels.get(k, 0.0) for k in keys])
        out["label_js_divergence"] = round(js_value, 6)
        out["label_psi"] = round(psi_value, 6)
        out["label_distribution_reference"] = ref_labels
        out["label_distribution_current"] = cur_labels
        sev = _worst(_severity(js_value, th.js_warn, th.js_fail),
                     _severity(psi_value, th.psi_warn, th.psi_fail))
        severities.append(sev)
        if sev != "ok":
            out["reasons"].append(f"predicted-label distribution shifted "
                                  f"(JS {js_value:.3f}, PSI {psi_value:.3f}, {sev})")

    ref_conf = ref.prediction.get("confidence")
    cur_conf = cur.prediction.get("confidence")
    if ref_conf and cur_conf:
        delta = cur_conf["mean"] - ref_conf["mean"]
        out["confidence_mean_reference"] = ref_conf["mean"]
        out["confidence_mean_current"] = cur_conf["mean"]
        out["confidence_mean_delta"] = round(delta, 6)
        out["confidence_quantile_shift"] = {
            q: round(cur_conf["quantiles"][q] - ref_conf["quantiles"][q], 6)
            for q in ref_conf["quantiles"] if q in cur_conf["quantiles"]
        }
        sev = _severity(abs(delta), th.confidence_delta_warn, th.confidence_delta_fail)
        severities.append(sev)
        if sev != "ok":
            out["reasons"].append(f"mean confidence moved {delta:+.3f} "
                                  f"({ref_conf['mean']:.3f} -> {cur_conf['mean']:.3f}, {sev})")

    ref_cal = ref.prediction.get("calibration")
    cur_cal = cur.prediction.get("calibration")
    if ref_cal and cur_cal:
        out["ece_reference"] = round(ref_cal["ece"], 6)
        out["ece_current"] = round(cur_cal["ece"], 6)
        out["accuracy_reference"] = ref_cal["accuracy"]
        out["accuracy_current"] = cur_cal["accuracy"]
        out["calibration_bins_current"] = cur_cal["bins"]
        sev = _severity(cur_cal["ece"], th.ece_warn, th.ece_fail)
        severities.append(sev)
        if sev != "ok":
            out["reasons"].append(f"calibration ECE {cur_cal['ece']:.3f} "
                                  f"(was {ref_cal['ece']:.3f}, {sev})")

    out["severity"] = _worst(*severities)
    return out


def compare_profiles(reference: Profile, current: Profile,
                     thresholds: Optional[Thresholds] = None) -> DriftReport:
    """Compare a current window against a reference profile.

    Health score: 100 minus 20 per failing column, 7 per warning column,
    and the same again for the prediction section, floored at 0. It is a
    triage number, not a statistical quantity — the per-column metrics are
    the evidence.
    """
    th = thresholds or Thresholds()
    added = sorted(set(current.columns) - set(reference.columns))
    removed = sorted(set(reference.columns) - set(current.columns))

    columns: list[ColumnDrift] = []
    for name, ref_col in reference.columns.items():
        cur_col = current.columns.get(name)
        if cur_col is None:
            columns.append(ColumnDrift(name, ref_col.kind, "fail", {},
                                       ["column present in reference is missing now"]))
            continue
        if ref_col.kind != cur_col.kind:
            columns.append(ColumnDrift(
                name, ref_col.kind, "fail",
                {"kind_reference": ref_col.kind, "kind_current": cur_col.kind},
                [f"column type changed: {ref_col.kind} -> {cur_col.kind}"]))
            continue
        if ref_col.kind == "numeric":
            drift = _compare_numeric(ref_col, cur_col, th)
        elif ref_col.kind == "categorical":
            drift = _compare_categorical(ref_col, cur_col, th)
        else:
            drift = _compare_text(ref_col, cur_col, th)

        missing_delta = cur_col.missing_rate - ref_col.missing_rate
        drift.metrics["missing_rate_reference"] = round(ref_col.missing_rate, 6)
        drift.metrics["missing_rate_current"] = round(cur_col.missing_rate, 6)
        drift.metrics["missing_rate_delta"] = round(missing_delta, 6)
        sev = _severity(abs(missing_delta), th.missing_delta_warn, th.missing_delta_fail)
        if sev != "ok":
            drift.reasons.append(
                f"missing rate {ref_col.missing_rate:.1%} -> {cur_col.missing_rate:.1%} ({sev})")
            drift.severity = _worst(drift.severity, sev)
        columns.append(drift)

    prediction = _compare_prediction(reference, current, th)

    penalty = sum(20 if c.severity == "fail" else 7 if c.severity == "warn" else 0
                  for c in columns)
    if prediction:
        penalty += {"fail": 20, "warn": 7, "ok": 0}[prediction["severity"]]
    if added:
        penalty += 7
    health = max(0.0, 100.0 - penalty)

    overall = _worst(*[c.severity for c in columns],
                     prediction["severity"] if prediction else "ok",
                     "warn" if added else "ok")

    gate_reasons: list[str] = []
    failing = [c.name for c in columns if c.severity == "fail"]
    warning = [c.name for c in columns if c.severity == "warn"]
    if failing:
        gate_reasons.append(f"failing columns: {', '.join(failing)}")
    if prediction and prediction["severity"] == "fail":
        gate_reasons.append("prediction drift severity is fail")
    if health < th.min_health:
        gate_reasons.append(f"health score {health:.0f} below minimum {th.min_health:.0f}")
    if th.fail_on_warn and (warning or (prediction and prediction["severity"] == "warn")):
        gate_reasons.append(f"warnings present and fail_on_warn is set: {', '.join(warning)}")
    gate_passed = not gate_reasons

    return DriftReport(
        reference_rows=reference.n_rows, current_rows=current.n_rows,
        columns=columns, health_score=health, overall_severity=overall,
        gate_passed=gate_passed, gate_reasons=gate_reasons,
        added_columns=added, removed_columns=removed,
        prediction=prediction, thresholds=th,
    )
