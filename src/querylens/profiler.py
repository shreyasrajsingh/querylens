"""Statistical profiling and IQR outlier detection for tabular datasets."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from .loader import Dataset, infer_column_type, is_null, try_parse_number


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    inferred_type: str
    total_count: int
    null_count: int
    null_pct: float
    distinct_count: int
    min_value: float | None
    max_value: float | None
    mean: float | None
    stddev: float | None
    p50: float | None
    p95: float | None
    iqr_outliers: int
    top_values: list[tuple[str, int]]


@dataclass(frozen=True)
class DatasetProfile:
    name: str
    row_count: int
    column_count: int
    columns: list[ColumnProfile]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return round(sorted_vals[lo], 4)
    weight = pos - lo
    return round(sorted_vals[lo] * (1 - weight) + sorted_vals[hi] * weight, 4)


def profile_dataset(dataset: Dataset, top_k: int = 3) -> DatasetProfile:
    col_profiles: list[ColumnProfile] = []
    total_rows = len(dataset.rows)

    for col in dataset.columns:
        raw_values = [row.get(col) for row in dataset.rows]
        inferred = infer_column_type(raw_values)
        non_null = [v for v in raw_values if not is_null(v)]
        null_count = total_rows - len(non_null)
        null_pct = round((null_count / total_rows) * 100, 2) if total_rows else 0.0

        str_values = [str(v) for v in non_null]
        counts = Counter(str_values)
        distinct_count = len(counts)
        top_values = counts.most_common(top_k)

        min_val = max_val = mean_val = std_val = p50 = p95 = None
        outliers = 0

        if inferred in {"int", "float"} and non_null:
            nums = sorted(
                n for n in (try_parse_number(v) for v in non_null) if n is not None
            )
            if nums:
                min_val = round(nums[0], 4)
                max_val = round(nums[-1], 4)
                mean_raw = sum(nums) / len(nums)
                mean_val = round(mean_raw, 4)
                variance = sum((x - mean_raw) ** 2 for x in nums) / len(nums)
                std_val = round(math.sqrt(variance), 4)
                p50 = _quantile(nums, 0.50)
                p95 = _quantile(nums, 0.95)
                q1 = _quantile(nums, 0.25)
                q3 = _quantile(nums, 0.75)
                iqr = q3 - q1
                low_fence = q1 - 1.5 * iqr
                high_fence = q3 + 1.5 * iqr
                outliers = sum(1 for x in nums if x < low_fence or x > high_fence)

        col_profiles.append(
            ColumnProfile(
                name=col,
                inferred_type=inferred,
                total_count=total_rows,
                null_count=null_count,
                null_pct=null_pct,
                distinct_count=distinct_count,
                min_value=min_val,
                max_value=max_val,
                mean=mean_val,
                stddev=std_val,
                p50=p50,
                p95=p95,
                iqr_outliers=outliers,
                top_values=top_values,
            )
        )

    return DatasetProfile(
        name=dataset.name,
        row_count=total_rows,
        column_count=len(dataset.columns),
        columns=col_profiles,
    )
