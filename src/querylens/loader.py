"""Dataset loaders and type inference for CSV, JSON, and JSONL files."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Dataset:
    name: str
    columns: list[str]
    rows: list[dict[str, Any]]


def is_null(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() in {"", "null", "NULL", "None", "NA", "N/A"}:
        return True
    return False


def try_parse_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            num = float(stripped)
            return num if math.isfinite(num) else None
        except ValueError:
            return None
    return None


def infer_scalar_type(value: Any) -> str:
    if is_null(value):
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float" if math.isfinite(value) else "string"
    if isinstance(value, str):
        s = value.strip()
        if s.lower() in {"true", "false"}:
            return "bool"
        try:
            int(s)
            return "int"
        except ValueError:
            pass
        try:
            num = float(s)
            if math.isfinite(num):
                return "float"
        except ValueError:
            pass
        try:
            datetime.fromisoformat(s.replace("Z", "+00:00"))
            return "datetime"
        except ValueError:
            pass
        return "string"
    return "json"


def infer_column_type(values: list[Any]) -> str:
    types = {infer_scalar_type(v) for v in values}
    types.discard("null")
    if not types:
        return "null"
    if types == {"int"}:
        return "int"
    if types <= {"int", "float"}:
        return "float"
    if len(types) == 1:
        return next(iter(types))
    return "mixed"


def load_dataset(path: str | Path, fmt: str | None = None) -> Dataset:
    file_path = Path(path)
    resolved_fmt = (fmt or file_path.suffix.lstrip(".")).lower()

    if resolved_fmt == "csv":
        with file_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            columns = list(reader.fieldnames or [])
            rows = [dict(row) for row in reader]
        return Dataset(name=file_path.stem, columns=columns, rows=rows)

    if resolved_fmt in {"jsonl", "ndjson"}:
        rows: list[dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    obj = json.loads(stripped)
                    if not isinstance(obj, dict):
                        raise ValueError("JSONL lines must be JSON objects")
                    rows.append(obj)
        columns = _collect_columns(rows)
        return Dataset(name=file_path.stem, columns=columns, rows=rows)

    if resolved_fmt == "json":
        with file_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
            raise ValueError("JSON dataset must be an array of objects")
        columns = _collect_columns(data)
        return Dataset(name=file_path.stem, columns=columns, rows=data)

    raise ValueError(f"Unsupported format: {resolved_fmt}")


def _collect_columns(rows: list[dict[str, Any]]) -> list[str]:
    seen: dict[str, None] = {}
    for row in rows:
        for key in row.keys():
            seen.setdefault(str(key), None)
    return list(seen.keys())
