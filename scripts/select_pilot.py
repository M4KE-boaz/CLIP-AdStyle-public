#!/usr/bin/env python3
"""Select a reproducible pilot subset manifest (e.g. 25 from imgs_4 + 25 from imgs_9).

Per source archive, rows are stratified by category when categories exist (round-robin
over shuffled categories); otherwise a seeded random sample is drawn. Product-category
balance is NOT background-style balance: inspect the review gallery separately.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import sys


def archive_key(row):
    match = re.search(r"bg60k_imgs_(\d+)", row.get("zip_member", "") + " " + row.get("zip_source", ""))
    return f"imgs_{match.group(1)}" if match else "unknown"


def select(rows, per_archive, seed, exclude=()):
    rng = random.Random(seed)
    by_archive = defaultdict(list)
    for row in rows:
        if row.get("status") == "valid" and row["image_id"] not in exclude:
            by_archive[archive_key(row)].append(row)
    chosen, notes = [], {}
    for key in sorted(by_archive):
        pool = sorted(by_archive[key], key=lambda r: int(r["image_id"]) if r["image_id"].isdigit() else r["image_id"])
        by_category = defaultdict(list)
        for row in pool:
            by_category[row.get("category") or "__missing__"].append(row)
        for values in by_category.values():
            rng.shuffle(values)
        categories = sorted(by_category)
        rng.shuffle(categories)
        picked, seen_groups = [], set()
        while len(picked) < min(per_archive, len(pool)) and any(by_category.values()):
            for category in categories:
                while by_category[category]:
                    row = by_category[category].pop()
                    # Avoid near-duplicate series inside one pilot.
                    if row.get("duplicate_group_id") not in seen_groups:
                        picked.append(row)
                        seen_groups.add(row.get("duplicate_group_id"))
                        break
                if len(picked) >= per_archive:
                    break
        chosen.extend(picked)
        notes[key] = {"available": len(pool), "selected": len(picked),
                      "categories_available": len([c for c in categories if c != "__missing__"]),
                      "categories_selected": len({r.get("category") for r in picked if r.get("category")}),
                      "method": "category round-robin" if len(categories) > 1 else "seeded random (no categories)"}
    return chosen, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Subset manifest JSONL")
    parser.add_argument("--per-archive", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[],
                        help="Manifest(s) whose IDs must not be reselected (e.g. A/B set)")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    exclude = set()
    for path in args.exclude_manifest:
        exclude |= {json.loads(l)["image_id"] for l in path.read_text().splitlines() if l.strip()}
    chosen, notes = select(rows, args.per_archive, args.seed, exclude)
    if args.output.exists():
        print(f"refusing to overwrite {args.output}", file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen), encoding="utf-8")
    meta = {"source_manifest": str(args.manifest), "seed": args.seed, "per_archive": args.per_archive,
            "excluded_ids": len(exclude), "archives": notes,
            "image_ids": [r["image_id"] for r in chosen]}
    Path(str(args.output) + ".selection.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "image_ids"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
