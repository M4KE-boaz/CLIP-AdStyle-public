#!/usr/bin/env python3
"""Create 50 blank human query templates, or a blinded Base/LoRA Top-5 pool."""

import argparse
import csv
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.evaluation.retrieval import validate_comparison
from adstyle.utils.artifacts import read_jsonl, write_json, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--templates", action="store_true")
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--queries", type=Path)
    p.add_argument("--base-results", type=Path)
    p.add_argument("--lora-results", type=Path)
    p.add_argument("--allow-mock", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.templates:
        if not 40 <= args.count <= 60:
            p.error("human evaluation template count must be 40–60")
        rows = [
            {
                "schema_version": "1.0.0",
                "is_mock": False,
                "query_id": f"style-{i+1:03d}",
                "text_en": "",
                "author_id": "",
                "source": "human",
                "query_version": "human-v1",
                "category_cross": i % 5 == 0,
            }
            for i in range(args.count)
        ]
        (args.output / "queries.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        (args.output / "instructions.md").write_text(
            """# Human style evaluation\n\nFill text_en and author_id yourself. These blank templates are not valid evaluation queries yet. Write 40–60 distinct English background-style requests independently of Qwen captions and retrieval scores. Cover palette, lighting, material, setting, composition and mood. Avoid product identity as the relevance criterion. Keep the marked category_cross queries: review whether the same style matches images containing different product types.\n\nGrade 0: background style unrelated; 1: some requested style traits match; 2: strong match to the requested background style. For example, soft warm lighting plus pale minimal surfaces may be grade 2 even when the product is a shoe instead of a bottle. Matching only the product type is grade 0. Leave grade blank if not judged; enter annotator_id and notes explaining background evidence. Do not use model scores as labels.\n\nPool rows hide model identity and rank. Multiple raters may provide separate records; disagreements require an additional annotator_id=adjudicated final rating. Category-cross queries should record distinct product categories and background evidence in notes; metrics alone do not establish freedom from category bias.\n"""
        )
        print(
            "50-template workflow ready; human query authoring and labels NOT_RUN"
            if args.count == 50
            else "Templates ready"
        )
        return
    if not all((args.queries, args.base_results, args.lora_results)):
        p.error("pool requires --queries --base-results --lora-results")
    queries = read_jsonl(args.queries, "query_id")
    base = json.loads(args.base_results.read_text())
    lora = json.loads(args.lora_results.read_text())
    validate_comparison(base, lora, queries, args.allow_mock)
    candidates = []
    for q in queries:
        rows = {
            r["image_id"]: r
            for run in (base, lora)
            for r in run["rankings"][q["query_id"]][:5]
        }
        for iid, row in sorted(rows.items()):
            candidates.append(
                {
                    "schema_version": "1.0.0",
                    "is_mock": q["is_mock"],
                    "query_id": q["query_id"],
                    "text_en": q["text_en"],
                    "image_id": iid,
                    "image_path": row["image_path"],
                    "category_cross": q["category_cross"],
                    "annotator_id": "",
                    "grade": "",
                    "notes": "",
                    "label_version": "human-v1",
                }
            )
    random.Random(args.seed).shuffle(candidates)
    fields = [
        "schema_version",
        "is_mock",
        "query_id",
        "text_en",
        "image_id",
        "image_path",
        "category_cross",
        "annotator_id",
        "grade",
        "notes",
        "label_version",
    ]
    with (args.output / "ratings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(candidates)
    write_json(
        args.output / "pool_provenance.json",
        {
            "schema_version": "1.0.0",
            "seed": args.seed,
            "candidate_count": len(candidates),
            "queries_file_sha256": sha256(args.queries),
            "base_results_sha256": sha256(args.base_results),
            "lora_results_sha256": sha256(args.lora_results),
            "pool_scope": "union of both top-5; incomplete judgments outside pool",
            "blinded_fields": "model names, rank and cosine scores omitted from ratings.csv",
        },
    )
    print({"pooled_candidates": len(candidates), "human_labels": "NOT_RUN"})


if __name__ == "__main__":
    main()
