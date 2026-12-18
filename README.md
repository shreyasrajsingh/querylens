# querylens

Zero-dependency Python CLI and library for profiling CSV/JSON/JSONL datasets, detecting schema and distribution drift, and running ad-hoc SQLite SQL queries across local files.

## Features

- **Column Profiling:** Automatic type inference (`int`, `float`, `bool`, `datetime`, `string`), null percentages, distinct cardinality, `min / mean / stddev / p50 / p95 / max`, and Tukey **IQR outlier detection**.
- **Schema & Drift Checks:** Compare a baseline dataset against a candidate dataset for added/removed columns, inferred type changes, and null-rate shifts—with `--fail-on-breaking` for CI data quality gates.
- **In-Memory SQLite Analytics:** Load multiple CSV/JSON/JSONL files as SQLite tables (with typed affinities) and run `JOIN` / `GROUP BY` queries directly from the terminal.
- **Zero Dependencies:** Runs anywhere Python 3.10+ is installed.

## Quickstart

```bash
git clone https://github.com/shreyasrajsingh/querylens.git
cd querylens

# Profile a CSV or JSONL file (optionally filtering columns)
PYTHONPATH=src python3 -m querylens profile data.csv
PYTHONPATH=src python3 -m querylens profile data.csv --columns id,amount

# Compare baseline vs candidate datasets in CI (with optional numeric mean-shift check)
PYTHONPATH=src python3 -m querylens diff v1.jsonl v2.jsonl --fail-on-breaking --mean-threshold 20

# Run SQL across multiple files
PYTHONPATH=src python3 -m querylens sql \
  "SELECT u.name, COUNT(*) FROM users u JOIN events e ON u.id = e.user_id GROUP BY u.name" \
  users.csv events.jsonl

# Run tests
python3 -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
