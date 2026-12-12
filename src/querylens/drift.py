"""Schema and statistical drift detection between two datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .loader import Dataset
from .profiler import ColumnProfile, profile_dataset


@dataclass(frozen=True)
class ColumnDrift:
    column: str
    kind: str
    detail: str


@dataclass(frozen=True)
class DriftReport:
    baseline_name: str
    candidate_name: str
    row_delta: int
    added_columns: list[str]
    removed_columns: list[str]
    type_changes: list[ColumnDrift]
    null_rate_shifts: list[ColumnDrift]
    has_breaking_drift: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_datasets(
    baseline: Dataset,
    candidate: Dataset,
    null_shift_threshold_pct: float = 5.0,
) -> DriftReport:
    base_prof = profile_dataset(baseline)
    cand_prof = profile_dataset(candidate)

    base_map: dict[str, ColumnProfile] = {c.name: c for c in base_prof.columns}
    cand_map: dict[str, ColumnProfile] = {c.name: c for c in cand_prof.columns}

    added = [c for c in cand_map if c not in base_map]
    removed = [c for c in base_map if c not in cand_map]

    type_changes: list[ColumnDrift] = []
    null_shifts: list[ColumnDrift] = []

    for col_name, base_col in base_map.items():
        if col_name not in cand_map:
            continue
        cand_col = cand_map[col_name]
        if base_col.inferred_type != cand_col.inferred_type:
            type_changes.append(
                ColumnDrift(
                    column=col_name,
                    kind="type_change",
                    detail=f"{base_col.inferred_type} -> {cand_col.inferred_type}",
                )
            )
        delta_null = round(cand_col.null_pct - base_col.null_pct, 2)
        if abs(delta_null) >= null_shift_threshold_pct:
            sign = "+" if delta_null > 0 else ""
            null_shifts.append(
                ColumnDrift(
                    column=col_name,
                    kind="null_rate_shift",
                    detail=f"{base_col.null_pct}% -> {cand_col.null_pct}% ({sign}{delta_null}pp)",
                )
            )

    has_breaking = bool(removed or type_changes)
    return DriftReport(
        baseline_name=baseline.name,
        candidate_name=candidate.name,
        row_delta=cand_prof.row_count - base_prof.row_count,
        added_columns=added,
        removed_columns=removed,
        type_changes=type_changes,
        null_rate_shifts=null_shifts,
        has_breaking_drift=has_breaking,
    )
