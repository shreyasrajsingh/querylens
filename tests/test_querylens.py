"""Unit and integration tests for querylens."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from querylens import (
    compare_datasets,
    load_dataset,
    profile_dataset,
    run_sql_query,
)
from querylens.cli import main as cli_main
from querylens.loader import Dataset, infer_scalar_type, try_parse_number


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

    def test_non_finite_values_stay_safe_in_loader_and_profiler(self) -> None:
        self.assertIsNone(try_parse_number("nan"))
        self.assertIsNone(try_parse_number("inf"))
        self.assertIsNone(try_parse_number(float("inf")))
        self.assertEqual(infer_scalar_type("nan"), "string")
        self.assertEqual(infer_scalar_type("inf"), "string")

        ds = Dataset(
            name="metrics",
            columns=["val"],
            rows=[{"val": "1.5"}, {"val": "NaN"}, {"val": "2.5"}],
        )
        prof = profile_dataset(ds)
        col = prof.columns[0]
        self.assertEqual(col.inferred_type, "mixed")
        self.assertIsNone(col.mean)

    def test_profile_columns_flag_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "items.csv"
            csv_path.write_text("id,name,price\n1,Pen,10\n2,Book,50\n", encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["profile", str(csv_path), "--columns", "id,price", "--format", "json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual([c["name"] for c in payload["columns"]], ["id", "price"])

            self.assertEqual(cli_main(["profile", str(csv_path), "--columns", "missing"]), 2)
            self.assertEqual(cli_main(["profile", str(csv_path), "--columns", ",,,"]), 2)

    def test_mean_shift_drift_detection_and_cli_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "base.csv"
            cand_path = Path(tmp) / "cand.csv"
            base_path.write_text("id,latency,offset\n1,10,0\n2,20,0\n", encoding="utf-8")
            cand_path.write_text("id,latency,offset\n1,30,0\n2,30,2\n", encoding="utf-8")

            base = load_dataset(base_path)
            cand = load_dataset(cand_path)
            report = compare_datasets(base, cand, mean_shift_threshold_pct=25.0)
            self.assertFalse(report.has_breaking_drift)
            self.assertEqual(len(report.mean_shifts), 2)
            self.assertEqual(report.mean_shifts[0].column, "latency")
            self.assertIn("+100.0%", report.mean_shifts[0].detail)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    ["diff", str(base_path), str(cand_path), "--mean-threshold", "25"]
                )
            self.assertEqual(rc, 0)
            self.assertIn("Mean Shifts", buf.getvalue())

    def test_sql_csv_escaping_bool_coercion_and_error_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "accounts.csv"
            csv_path.write_text(
                'id,label,active\n1,"Alpha, Inc.",true\n2,"He said ""ok""",false\n',
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "sql",
                        "SELECT id, label, active FROM accounts WHERE active = 1 ORDER BY id",
                        str(csv_path),
                        "--format",
                        "csv",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().strip(), 'id,label,active\n1,"Alpha, Inc.",1')

            ds = load_dataset(csv_path)
            with self.assertRaises(ValueError):
                run_sql_query([ds, ds], "SELECT * FROM accounts")
            with self.assertRaises(ValueError):
                run_sql_query([Dataset(name="empty", columns=[], rows=[])], "SELECT 1")


if __name__ == "__main__":
    unittest.main()
