"""In-memory SQLite query runner over loaded datasets."""

from __future__ import annotations

import sqlite3
from typing import Any

from .loader import Dataset, infer_column_type, is_null, try_parse_number


def _sqlite_affinity(inferred: str) -> str:
    if inferred == "int":
        return "INTEGER"
    if inferred == "float":
        return "REAL"
    return "TEXT"


def _coerce_value(value: Any, inferred: str) -> Any:
    if is_null(value):
        return None
    if inferred == "int":
        num = try_parse_number(value)
        return int(num) if num is not None else str(value)
    if inferred == "float":
        num = try_parse_number(value)
        return float(num) if num is not None else str(value)
    return str(value)


def run_sql_query(
    datasets: list[Dataset], query: str
) -> tuple[list[str], list[tuple[Any, ...]]]:
    conn = sqlite3.connect(":memory:")
    try:
        for ds in datasets:
            table_name = "".join(
                ch if (ch.isalnum() or ch == "_") else "_" for ch in ds.name
            )
            col_types = {
                col: infer_column_type([r.get(col) for r in ds.rows])
                for col in ds.columns
            }
            col_defs = ", ".join(
                f'"{col}" {_sqlite_affinity(col_types[col])}' for col in ds.columns
            )
            conn.execute(f'CREATE TABLE "{table_name}" ({col_defs})')

            placeholders = ", ".join("?" for _ in ds.columns)
            col_names = ", ".join(f'"{c}"' for c in ds.columns)
            insert_sql = (
                f'INSERT INTO "{table_name}" ({col_names}) VALUES ({placeholders})'
            )
            payload = [
                tuple(_coerce_value(row.get(c), col_types[c]) for c in ds.columns)
                for row in ds.rows
            ]
            conn.executemany(insert_sql, payload)

        cursor = conn.execute(query)
        headers = [desc[0] for desc in (cursor.description or [])]
        rows = cursor.fetchall()
        return headers, rows
    finally:
        conn.close()
