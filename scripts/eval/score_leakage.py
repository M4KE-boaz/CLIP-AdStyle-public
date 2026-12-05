#!/usr/bin/env python3
"""Score the leakage sheet from make_generation_sheets.py (EVALUATION.md 2-3).

Leakage rate per run (adapter scale) and condition = share of G1 / G2 samples judged
"copied" (Y). An item that
stands for several identical samples counts for each of them. With several annotators a
sample is "copied" if a majority said Y (ties count as copied, the conservative choice).
Standard library only.

Example:
  python scripts/score_leakage.py --provenance <sheets>/leakage/provenance.json \
    --judgments leakage-minseo.csv --output results/experiments/generation/leakage.json
"""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provenance", type=Path, required=True)
    p.add_argument("--judgments", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    prov = json.loads(args.provenance.read_text())
    items = prov["items"]
    votes = {k: {} for k in items}
    for path in args.judgments:
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                choice = (row.get("choice") or "").strip().upper()
                if not choice:
                    continue
                if row.get("sheet_id") != prov["sheet_id"]:
                    raise ValueError(f"{path}: wrong sheet_id {row.get('sheet_id')}")
                item, ann = row["query_id"], (row.get("annotator_id") or "").strip()
                if item not in items or choice not in ("Y", "N") or not ann:
                    raise ValueError(f"{path}: bad row {row}")
                if ann in votes[item]:
                    raise ValueError(f"duplicate judgment {item} by {ann}")
                votes[item][ann] = choice == "Y"

    per_sample = {}
    for item, v in votes.items():
        if not v:
            continue
        copied = sum(v.values()) * 2 >= len(v)
        run = items[item].get("run", "run1")
        for sid in items[item]["sample_ids"]:
            per_sample[(run, sid)] = copied
    report = {"schema_version": "1.0.0", "status": "CPU_MOCK" if prov.get("is_mock") else "REAL",
              "created_at": datetime.now(timezone.utc).isoformat(), "sheet_id": prov["sheet_id"],
              "annotators": sorted({a for v in votes.values() for a in v}),
              "unjudged_items": sum(1 for v in votes.values() if not v), "by_run": {}}
    scales = {it.get("run", "run1"): it.get("adapter_scale") for it in items.values()}
    for run in sorted({r for r, _ in per_sample}):
        entry = {"adapter_scale": scales.get(run)}
        for cond in ("G1", "G2", "all"):
            flags = [c for (r, sid), c in per_sample.items()
                     if r == run and (cond == "all" or sid.endswith("__" + cond))]
            entry[cond] = {"judged_samples": len(flags), "copied": sum(flags),
                           "leakage_rate": sum(flags) / len(flags) if flags else None}
        report["by_run"][run] = entry
    report["copied_samples"] = sorted(f"{r}:{s}" for (r, s), c in per_sample.items() if c)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for run, e in report["by_run"].items():
        print(f"status={report['status']} run={run} (adapter_scale {e['adapter_scale']}): " + "  ".join(
            f"{c} {e[c]['copied']}/{e[c]['judged_samples']}" for c in ("G1", "G2", "all")))


if __name__ == "__main__":
    main()
