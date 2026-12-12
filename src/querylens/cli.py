"""Command-line interface for querylens."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .drift import DriftReport, compare_datasets
from .loader import load_dataset
from .profiler import DatasetProfile, profile_dataset
from .sql_runner import run_sql_query


def format_profile_markdown(profile: DatasetProfile) -> str:
    lines = [
        f"### Dataset Profile: `{profile.name}`",
        "",
        f"- **Rows:** {profile.row_count} | **Columns:** {profile.column_count}",
        "",
        "| Column | Type | Null % | Distinct | Min | Mean | p50 | p95 | Max | IQR Outliers |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in profile.columns:
        fmt = lambda v: "-" if v is None else str(v)
        lines.append(
            f"| `{c.name}` | {c.inferred_type} | {c.null_pct}% | {c.distinct_count} | "
            f"{fmt(c.min_value)} | {fmt(c.mean)} | {fmt(c.p50)} | {fmt(c.p95)} | "
            f"{fmt(c.max_value)} | {c.iqr_outliers} |"
        )
    return "\n".join(lines)


def format_drift_markdown(report: DriftReport) -> str:
    status = "BREAKING DRIFT DETECTED" if report.has_breaking_drift else "NO BREAKING DRIFT"
    lines = [
        f"### Schema & Drift Report: `{report.baseline_name}` -> `{report.candidate_name}`",
        "",
        f"- **Status:** {status}",
        f"- **Row Delta:** {report.row_delta:+d}",
        f"- **Added Columns:** {', '.join(report.added_columns) or 'none'}",
        f"- **Removed Columns:** {', '.join(report.removed_columns) or 'none'}",
    ]
    if report.type_changes:
        lines.append(
            "- **Type Changes:** "
            + "; ".join(f"`{d.column}` ({d.detail})" for d in report.type_changes)
        )
    if report.null_rate_shifts:
        lines.append(
            "- **Null Rate Shifts:** "
            + "; ".join(f"`{d.column}` ({d.detail})" for d in report.null_rate_shifts)
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="querylens",
        description="Profile CSV/JSONL datasets, detect schema drift, and query with SQLite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prof = sub.add_parser("profile", help="Profile a dataset")
    p_prof.add_argument("path", help="Path to CSV, JSON, or JSONL file")
    p_prof.add_argument("--format", choices=["markdown", "json"], default="markdown")

    p_diff = sub.add_parser("diff", help="Compare baseline and candidate datasets")
    p_diff.add_argument("baseline", help="Baseline dataset path")
    p_diff.add_argument("candidate", help="Candidate dataset path")
    p_diff.add_argument("--null-threshold", type=float, default=5.0)
    p_diff.add_argument("--format", choices=["markdown", "json"], default="markdown")
    p_diff.add_argument("--fail-on-breaking", action="store_true")

    p_sql = sub.add_parser("sql", help="Query dataset(s) using SQLite SQL")
    p_sql.add_argument("query", help="SQL query string (table name = file stem)")
    p_sql.add_argument("files", nargs="+", help="One or more dataset files")
    p_sql.add_argument("--format", choices=["json", "csv"], default="json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "profile":
        ds = load_dataset(args.path)
        prof = profile_dataset(ds)
        if args.format == "json":
            print(json.dumps(prof.to_dict(), indent=2))
        else:
            print(format_profile_markdown(prof))
        return 0

    if args.command == "diff":
        base = load_dataset(args.baseline)
        cand = load_dataset(args.candidate)
        report = compare_datasets(
            base, cand, null_shift_threshold_pct=args.null_threshold
        )
        if args.format == "json":
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(format_drift_markdown(report))
        if args.fail_on_breaking and report.has_breaking_drift:
            return 1
        return 0

    if args.command == "sql":
        datasets = [load_dataset(p) for p in args.files]
        headers, rows = run_sql_query(datasets, args.query)
        if args.format == "json":
            records = [dict(zip(headers, row)) for row in rows]
            print(json.dumps(records, indent=2))
        else:
            print(",".join(headers))
            for row in rows:
                print(",".join("" if v is None else str(v) for v in row))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
