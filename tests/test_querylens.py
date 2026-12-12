"""Unit and integration tests for querylens."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from querylens import (
    compare_datasets,
    load_dataset,
    profile_dataset,
    run_sql_query,
)
from querylens.cli import main as cli_main


class QueryLensTests(unittest.TestCase):
    def test_profile_csv_and_iqr_outliers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "orders.csv"
            csv_path.write_text(
                "id,amount,region\n"
                "1,10,us\n"
                "2,12,us\n"
                "3,11,eu\n"
                "4,13,eu\n"
                "5,12,apac\n"
                "6,500,us\n"
                "7,,eu\n",
                encoding="utf-8",
            )
            ds = load_dataset(csv_path)
            prof = profile_dataset(ds)

            self.assertEqual(prof.row_count, 7)
            self.assertEqual(prof.column_count, 3)

            amt = next(c for c in prof.columns if c.name == "amount")
            self.assertEqual(amt.inferred_type, "int")
            self.assertEqual(amt.null_count, 1)
            self.assertEqual(amt.iqr_outliers, 1)
            self.assertEqual(amt.max_value, 500.0)

    def test_schema_and_null_drift_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "v1.jsonl"
            cand_path = Path(tmp) / "v2.jsonl"

            base_path.write_text(
                '{"id": 1, "score": 90, "legacy": "x"}\n'
                '{"id": 2, "score": 80, "legacy": "y"}\n',
                encoding="utf-8",
            )
            cand_path.write_text(
                '{"id": 1, "score": "ninety", "tag": "a"}\n'
                '{"id": 2, "score": null, "tag": "b"}\n',
                encoding="utf-8",
            )

            base = load_dataset(base_path)
            cand = load_dataset(cand_path)
            report = compare_datasets(base, cand, null_shift_threshold_pct=10.0)

            self.assertTrue(report.has_breaking_drift)
            self.assertEqual(report.added_columns, ["tag"])
            self.assertEqual(report.removed_columns, ["legacy"])
            self.assertEqual(report.type_changes[0].column, "score")
            self.assertEqual(report.null_rate_shifts[0].column, "score")

    def test_sql_join_across_datasets_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            users_path = Path(tmp) / "users.csv"
            events_path = Path(tmp) / "events.jsonl"

            users_path.write_text("id,name\n1,Alice\n2,Bob\n", encoding="utf-8")
            events_path.write_text(
                '{"user_id": 1, "latency": 12.5}\n'
                '{"user_id": 1, "latency": 17.5}\n'
                '{"user_id": 2, "latency": 30.0}\n',
                encoding="utf-8",
            )

            ds_users = load_dataset(users_path)
            ds_events = load_dataset(events_path)
            headers, rows = run_sql_query(
                [ds_users, ds_events],
                "SELECT u.name, AVG(e.latency) AS avg_lat "
                "FROM users u JOIN events e ON u.id = e.user_id "
                "GROUP BY u.name ORDER BY u.name",
            )
            self.assertEqual(headers, ["name", "avg_lat"])
            self.assertEqual(rows, [("Alice", 15.0), ("Bob", 30.0)])

            # Smoke test CLI exit code with --fail-on-breaking
            rc = cli_main(["profile", str(users_path), "--format", "json"])
            self.assertEqual(rc, 0)
            rc_diff = cli_main(
                ["diff", str(users_path), str(events_path), "--fail-on-breaking"]
            )
            self.assertEqual(rc_diff, 1)


if __name__ == "__main__":
    unittest.main()
