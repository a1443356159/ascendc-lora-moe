#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Summarize Ascend op_summary CSVs used by the MoE GMM benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

PROFILE_CATEGORIES = (
    "Cumsum",
    "TensorMove",
    "MoeInitRouting",
    "GroupedMatmul",
    "AI_CPU",
)


def _duration(row: dict[str, str]) -> float:
    value = row.get("Task Duration(us)", "0").strip()
    return float(value or 0)


def summarize(path: Path) -> dict[str, object]:
    categories: dict[str, dict[str, float | int]] = {
        category: {"count": 0, "duration_us": 0.0}
        for category in PROFILE_CATEGORIES
    }
    cumsum_shapes: Counter[str] = Counter()
    cumsum_samples: list[dict[str, object]] = []

    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        for row in csv.DictReader(csv_file):
            op_name = row.get("Op Name", "")
            op_type = row.get("OP Type", "")
            task_type = row.get("Task Type", "")
            duration_us = _duration(row)
            haystack = f"{op_name} {op_type}".lower()
            matched = []
            if "cumsum" in haystack:
                matched.append("Cumsum")
                input_shapes = row.get("Input Shapes", "")
                cumsum_shapes[input_shapes] += 1
                if len(cumsum_samples) < 4:
                    cumsum_samples.append({
                        "op_name": op_name,
                        "op_type": op_type,
                        "task_type": task_type,
                        "duration_us": duration_us,
                        "input_shapes": input_shapes,
                    })
            if "tensormove" in haystack:
                matched.append("TensorMove")
            if "moeinitrouting" in haystack:
                matched.append("MoeInitRouting")
            if "groupedmatmul" in haystack or "grouped_matmul" in haystack:
                matched.append("GroupedMatmul")
            if "ai_cpu" in task_type.lower() or "aicpu" in task_type.lower():
                matched.append("AI_CPU")
            for category in matched:
                categories[category]["count"] += 1
                categories[category]["duration_us"] += duration_us

    return {
        "source": str(path),
        "categories": dict(categories),
        "cumsum_shapes": dict(cumsum_shapes),
        "cumsum_samples": cumsum_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {path.stem: summarize(path) for path in args.csv}
    output = json.dumps(result, indent=2, ensure_ascii=False)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
