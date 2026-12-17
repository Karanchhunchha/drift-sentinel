"""Loading tabular data (CSV / JSONL / JSON array) with type inference."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

Row = dict[str, Any]

_MISSING_STRINGS = {"", "null", "none", "nan", "na", "n/a"}


def infer_value(raw: Any) -> Any:
    """Convert a raw cell to int/float/bool/None/str where it clearly is one."""
    if raw is None or isinstance(raw, (int, float, bool)):
        return raw
    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    if text.lower() in _MISSING_STRINGS:
        return None
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        value = float(text)
    except ValueError:
        return raw
    return value


def load_csv(path: str | Path) -> list[Row]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return []
        return [{k: infer_value(v) for k, v in row.items() if k is not None}
                for row in reader]


def load_jsonl(path: str | Path) -> list[Row]:
    rows: list[Row] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object per line")
            rows.append({k: infer_value(v) if isinstance(v, str) else v
                         for k, v in obj.items()})
    return rows


def load_json(path: str | Path) -> list[Row]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, list) and all(isinstance(r, dict) for r in data):
        return data
    raise ValueError(f"{path}: expected a JSON array of objects "
                     "(a saved profile is loaded via Profile.load instead)")


def load_rows(path: str | Path) -> list[Row]:
    """Load rows from .csv, .jsonl/.ndjson, or .json (array of objects)."""
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return load_csv(path)
    if suffix in {".jsonl", ".ndjson"}:
        return load_jsonl(path)
    if suffix == ".json":
        return load_json(path)
    raise ValueError(f"unsupported file type {suffix!r} for {path} "
                     "(expected .csv, .jsonl, or .json)")


def write_csv(rows: list[Row], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
    return path


def write_jsonl(rows: list[Row], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
