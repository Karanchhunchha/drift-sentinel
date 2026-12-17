"""JSON / Markdown / self-contained HTML rendering of a DriftReport."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .compare import DriftReport

_KEY_METRICS = ("psi", "ks", "js_divergence", "missing_rate_delta",
                "range_violation_rate", "unseen_rate",
                "length_mean_relative_shift", "chi_square")


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) or "-"
    return str(value)


def to_json(report: DriftReport) -> str:
    return json.dumps(report.to_dict(), indent=2)


def to_markdown(report: DriftReport) -> str:
    lines = [
        "# DriftSentinel report",
        "",
        f"- Reference rows: **{report.reference_rows}**  |  Current rows: **{report.current_rows}**",
        f"- Health score: **{report.health_score:.0f}/100**  |  Overall severity: **{report.overall_severity}**",
        f"- Gate: **{'PASS' if report.gate_passed else 'FAIL'}**"
        + (f" — {'; '.join(report.gate_reasons)}" if report.gate_reasons else ""),
        f"- Columns: {report.summary['ok']} ok, {report.summary['warn']} warn, "
        f"{report.summary['fail']} fail",
    ]
    if report.added_columns:
        lines.append(f"- Added columns: {', '.join(report.added_columns)}")
    if report.removed_columns:
        lines.append(f"- Removed columns: {', '.join(report.removed_columns)}")
    lines += ["", "| Column | Kind | Severity | Key metrics | Reasons |",
              "|---|---|---|---|---|"]
    for col in report.columns:
        metrics = ", ".join(f"{k}={_fmt(col.metrics[k])}"
                            for k in _KEY_METRICS if k in col.metrics)
        reasons = "; ".join(col.reasons) or "-"
        lines.append(f"| {col.name} | {col.kind} | {col.severity} | {metrics} | {reasons} |")
    if report.prediction:
        p = report.prediction
        lines += ["", "## Prediction drift", "",
                  f"- Severity: **{p['severity']}**"]
        for key in ("label_js_divergence", "label_psi", "confidence_mean_delta",
                    "ece_reference", "ece_current",
                    "accuracy_reference", "accuracy_current"):
            if key in p:
                lines.append(f"- {key}: {_fmt(p[key])}")
        for reason in p.get("reasons", []):
            lines.append(f"- {reason}")
    lines.append("")
    return "\n".join(lines)


def to_html(report: DriftReport) -> str:
    esc = html.escape
    badge = {"ok": "#1a7f37", "warn": "#b58900", "fail": "#cf222e"}
    rows_html = []
    for col in report.columns:
        metrics = "<br>".join(f"{esc(k)} = {_fmt(col.metrics[k])}"
                               for k in _KEY_METRICS if k in col.metrics) or "-"
        reasons = "<br>".join(esc(r) for r in col.reasons) or "-"
        rows_html.append(
            f"<tr><td>{esc(col.name)}</td><td>{esc(col.kind)}</td>"
            f"<td><span class='badge' style='background:{badge[col.severity]}'>"
            f"{col.severity}</span></td><td>{metrics}</td><td>{reasons}</td></tr>")
    prediction_html = ""
    if report.prediction:
        p = report.prediction
        items = "".join(
            f"<li>{esc(k)}: {_fmt(p[k])}</li>"
            for k in ("label_js_divergence", "label_psi", "confidence_mean_delta",
                      "ece_reference", "ece_current",
                      "accuracy_reference", "accuracy_current") if k in p)
        reasons = "".join(f"<li>{esc(r)}</li>" for r in p.get("reasons", []))
        prediction_html = (f"<h2>Prediction drift "
                           f"<span class='badge' style='background:{badge[p['severity']]}'>"
                           f"{p['severity']}</span></h2><ul>{items}{reasons}</ul>")
    gate_color = badge["ok"] if report.gate_passed else badge["fail"]
    gate_text = "PASS" if report.gate_passed else "FAIL"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>DriftSentinel report</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:2rem auto;max-width:960px;padding:0 1rem;color:#1f2328}}
table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #d0d7de;padding:.5rem .75rem;text-align:left;vertical-align:top;font-size:.92rem}}
th{{background:#f6f8fa}}
.badge{{color:#fff;border-radius:999px;padding:.1rem .6rem;font-size:.82rem;font-weight:600}}
.cards{{display:flex;gap:1rem;flex-wrap:wrap;margin:1rem 0}}
.card{{border:1px solid #d0d7de;border-radius:8px;padding:1rem 1.25rem;min-width:150px}}
.card .big{{font-size:1.8rem;font-weight:700}}
</style></head><body>
<h1>DriftSentinel report</h1>
<div class="cards">
<div class="card"><div>Health score</div><div class="big">{report.health_score:.0f}/100</div></div>
<div class="card"><div>Gate</div><div class="big" style="color:{gate_color}">{gate_text}</div></div>
<div class="card"><div>Overall severity</div><div class="big">{esc(report.overall_severity)}</div></div>
<div class="card"><div>Rows (ref → current)</div><div class="big">{report.reference_rows} → {report.current_rows}</div></div>
</div>
<p>Columns: {report.summary['ok']} ok, {report.summary['warn']} warn, {report.summary['fail']} fail.
{esc('; '.join(report.gate_reasons))}</p>
<table><thead><tr><th>Column</th><th>Kind</th><th>Severity</th><th>Key metrics</th><th>Reasons</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table>
{prediction_html}
<p><small>Generated by DriftSentinel. PSI &lt; 0.10 stable, 0.10–0.25 moderate, &gt; 0.25 major shift.</small></p>
</body></html>
"""


def write_report(report: DriftReport, path: str | Path) -> Path:
    """Write by file extension: .json, .md/.markdown, .html/.htm."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        text = to_json(report)
    elif suffix in {".md", ".markdown"}:
        text = to_markdown(report)
    elif suffix in {".html", ".htm"}:
        text = to_html(report)
    else:
        raise ValueError(f"unsupported report format {suffix!r} (use .json, .md, or .html)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
