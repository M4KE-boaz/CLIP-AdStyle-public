#!/usr/bin/env python3
"""Compare fixed held-out Base/LoRA rankings with independently human-rated labels."""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.evaluation.retrieval import evaluate_pair
from adstyle.utils.artifacts import read_jsonl, write_json


def read_labels(path):
    if path.suffix != ".csv":
        return read_jsonl(path)
    rows = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            # Untouched pool rows are unjudged, not ratings by an invented annotator.
            if not row["annotator_id"].strip() and not row["grade"].strip():
                continue
            if row["is_mock"].lower() not in ("true", "false"):
                raise ValueError("CSV is_mock must be true/false")
            rows.append(
                {
                    key: row[key]
                    for key in (
                        "schema_version",
                        "query_id",
                        "image_id",
                        "annotator_id",
                        "notes",
                        "label_version",
                    )
                }
                | {
                    "is_mock": row["is_mock"].lower() == "true",
                    "grade": int(row["grade"]) if row["grade"].strip() else None,
                }
            )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base-results", "lora-results", "queries", "labels", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--allow-mock", action="store_true")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    report = evaluate_pair(
        json.loads(args.base_results.read_text()),
        json.loads(args.lora_results.read_text()),
        read_jsonl(args.queries, "query_id"),
        read_labels(args.labels),
        allow_mock=args.allow_mock,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    write_json(args.output, report)
    print({"status": report["status"], "metrics": report["metrics"]})


if __name__ == "__main__":
    main()
