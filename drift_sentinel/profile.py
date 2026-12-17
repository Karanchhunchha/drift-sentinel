"""Reference/current profile building.

A profile is a JSON-serialisable summary of a dataset window. Numeric
columns keep a sorted sample (capped, systematically subsampled) so PSI
binning, KS, and range checks against a later window stay exact for
realistic window sizes without shipping the raw dataset around.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from . import stats
from .loaders import Row

QUANTILE_POINTS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
MAX_SAMPLE = 10_000
MAX_CATEGORIES = 200


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and not (isinstance(value, float) and math.isnan(value))


def _cap_sample(sorted_values: list[float]) -> list[float]:
    if len(sorted_values) <= MAX_SAMPLE:
        return sorted_values
    step = len(sorted_values) / MAX_SAMPLE
    return [sorted_values[int(i * step)] for i in range(MAX_SAMPLE)]


@dataclass
class ColumnProfile:
    name: str
    kind: str  # "numeric" | "categorical" | "text"
    count: int
    missing: int
    # numeric
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    quantiles: dict[str, float] = field(default_factory=dict)
    bin_edges: list[float] = field(default_factory=list)
    bin_proportions: list[float] = field(default_factory=list)
    sample: list[float] = field(default_factory=list)
    # categorical
    cardinality: int = 0
    distribution: dict[str, float] = field(default_factory=dict)
    top_k: list[dict[str, Any]] = field(default_factory=list)
    # text
    length_mean: Optional[float] = None
    length_std: Optional[float] = None
    length_min: Optional[int] = None
    length_max: Optional[int] = None
    length_quantiles: dict[str, float] = field(default_factory=dict)
    words_mean: Optional[float] = None

    @property
    def missing_rate(self) -> float:
        return self.missing / self.count if self.count else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ColumnProfile":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class PredictionSpec:
    label_col: Optional[str] = None
    confidence_col: Optional[str] = None
    true_label_col: Optional[str] = None


@dataclass
class Profile:
    n_rows: int
    columns: dict[str, ColumnProfile]
    source: str = ""
    prediction: Optional[dict[str, Any]] = None

    @property
    def n_cols(self) -> int:
        return len(self.columns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "drift-sentinel/profile",
            "version": 1,
            "source": self.source,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "columns": {name: col.to_dict() for name, col in self.columns.items()},
            "prediction": self.prediction,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Profile":
        if data.get("format") != "drift-sentinel/profile":
            raise ValueError("not a drift-sentinel profile document")
        return cls(
            n_rows=int(data["n_rows"]),
            source=data.get("source", ""),
            columns={name: ColumnProfile.from_dict(col)
                     for name, col in data["columns"].items()},
            prediction=data.get("prediction"),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Profile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def is_profile_file(cls, path: str | Path) -> bool:
        p = Path(path)
        if p.suffix.lower() != ".json":
            return False
        try:
            head = p.read_text(encoding="utf-8")[:4096]
            return '"drift-sentinel/profile"' in head
        except OSError:
            return False


def _profile_column(name: str, values: list[Any], top_k: int) -> ColumnProfile:
    count = len(values)
    present = [v for v in values if v is not None]
    missing = count - len(present)
    numeric = [float(v) for v in present if _is_number(v)]

    if present and len(numeric) >= 0.9 * len(present):
        ordered = sorted(numeric)
        edges = stats.decile_edges(ordered)
        return ColumnProfile(
            name=name, kind="numeric", count=count, missing=missing,
            mean=stats.mean(ordered), std=stats.std(ordered),
            min=ordered[0], max=ordered[-1],
            quantiles=stats.quantiles(ordered, QUANTILE_POINTS),
            bin_edges=edges,
            bin_proportions=stats.bin_proportions(ordered, edges),
            sample=_cap_sample(ordered),
            cardinality=len(set(ordered)),
        )

    strings = [str(v) for v in present]
    counter = Counter(strings)
    cardinality = len(counter)
    # Low-cardinality strings (or booleans) are categorical; long, mostly
    # unique strings are text, where length/word stats are the useful signal.
    avg_len = stats.mean([len(s) for s in strings]) if strings else 0.0
    # Long strings are text even when the vocabulary is small (e.g. canned
    # support notes): category-by-category drift on sentences is noise,
    # while length/word shifts are the real signal.
    if avg_len <= 40 and (cardinality <= 30
                          or (strings and cardinality / len(strings) <= 0.1)):
        total = len(strings) or 1
        distribution = {k: c / total for k, c in counter.most_common(MAX_CATEGORIES)}
        return ColumnProfile(
            name=name, kind="categorical", count=count, missing=missing,
            cardinality=cardinality,
            distribution=distribution,
            top_k=[{"value": k, "count": c, "proportion": c / total}
                   for k, c in counter.most_common(top_k)],
        )

    lengths = [len(s) for s in strings]
    words = [len(s.split()) for s in strings]
    return ColumnProfile(
        name=name, kind="text", count=count, missing=missing,
        cardinality=cardinality,
        length_mean=stats.mean(lengths) if lengths else 0.0,
        length_std=stats.std(lengths) if lengths else 0.0,
        length_min=min(lengths) if lengths else 0,
        length_max=max(lengths) if lengths else 0,
        length_quantiles=stats.quantiles(lengths, QUANTILE_POINTS) if lengths else {},
        words_mean=stats.mean(words) if words else 0.0,
        top_k=[{"value": k, "count": c, "proportion": c / (len(strings) or 1)}
               for k, c in counter.most_common(top_k)],
    )


def _prediction_summary(rows: list[Row], spec: PredictionSpec) -> dict[str, Any]:
    summary: dict[str, Any] = {"spec": {
        "label_col": spec.label_col,
        "confidence_col": spec.confidence_col,
        "true_label_col": spec.true_label_col,
    }}
    if spec.label_col:
        labels = [str(r[spec.label_col]) for r in rows if r.get(spec.label_col) is not None]
        summary["label_distribution"] = stats.distribution(labels)
        summary["label_count"] = len(labels)
    confidences = []
    if spec.confidence_col:
        confidences = [float(r[spec.confidence_col]) for r in rows
                       if _is_number(r.get(spec.confidence_col))]
        if confidences:
            summary["confidence"] = {
                "count": len(confidences),
                "mean": stats.mean(confidences),
                "std": stats.std(confidences),
                "quantiles": stats.quantiles(confidences, QUANTILE_POINTS),
            }
    if spec.confidence_col and spec.label_col and spec.true_label_col:
        # 10 equal-width confidence bins over [0, 1]; accuracy per bin needs
        # row-level (confidence, correct) pairs, so it is captured here.
        bins = [{"lo": i / 10, "hi": (i + 1) / 10, "count": 0,
                 "confidence_sum": 0.0, "correct": 0} for i in range(10)]
        labelled = 0
        correct_total = 0
        for r in rows:
            conf = r.get(spec.confidence_col)
            if not _is_number(conf) or r.get(spec.label_col) is None \
                    or r.get(spec.true_label_col) is None:
                continue
            conf = min(max(float(conf), 0.0), 1.0)
            idx = min(int(conf * 10), 9)
            is_correct = str(r[spec.label_col]) == str(r[spec.true_label_col])
            bins[idx]["count"] += 1
            bins[idx]["confidence_sum"] += conf
            bins[idx]["correct"] += int(is_correct)
            labelled += 1
            correct_total += int(is_correct)
        ece = 0.0
        out_bins = []
        for b in bins:
            if b["count"]:
                mean_conf = b["confidence_sum"] / b["count"]
                accuracy = b["correct"] / b["count"]
                ece += (b["count"] / labelled) * abs(accuracy - mean_conf) if labelled else 0.0
            else:
                mean_conf = accuracy = None
            out_bins.append({"lo": b["lo"], "hi": b["hi"], "count": b["count"],
                             "mean_confidence": mean_conf, "accuracy": accuracy})
        summary["calibration"] = {
            "bins": out_bins,
            "ece": ece,
            "labelled": labelled,
            "accuracy": (correct_total / labelled) if labelled else None,
        }
    return summary


def build_profile(rows: list[Row], *, source: str = "", top_k: int = 10,
                  prediction: Optional[PredictionSpec] = None) -> Profile:
    """Build a profile from loaded rows. Column order follows first sighting."""
    names: list[str] = []
    for row in rows:
        for key in row:
            if key not in names:
                names.append(key)
    columns = {name: _profile_column(name, [r.get(name) for r in rows], top_k)
               for name in names}
    pred = None
    if prediction and (prediction.label_col or prediction.confidence_col):
        pred = _prediction_summary(rows, prediction)
    return Profile(n_rows=len(rows), columns=columns, source=source, prediction=pred)
