#!/usr/bin/env python3
"""Frozen CLIP text queries against a compatible float32 NumPy index."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.clip.cli import model_arguments, get_bundle
from adstyle.search.retrieve import search, load_index
from adstyle.evaluation.retrieval import validate_queries
from adstyle.utils.artifacts import read_jsonl, object_hash, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    model_arguments(p)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=5)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--query")
    group.add_argument("--queries", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    bundle = get_bundle(args)
    if args.query is not None:
        write_json(
            args.output,
            {
                "schema_version": "1.0.0",
                "is_mock": args.mock,
                "query": args.query,
                "results": search(bundle, args.index, args.query, k=args.top_k),
            },
        )
        return
    queries = read_jsonl(args.queries, "query_id")
    validate_queries(queries, allow_mock=args.mock)
    _, ids, _, meta = load_index(args.index, bundle=bundle)
    write_json(
        args.output,
        {
            "schema_version": "1.0.0",
            "is_mock": args.mock,
            "queries_sha256": object_hash(queries),
            "index_meta": meta,
            "image_ids": ids,
            "rankings": {
                q["query_id"]: search(bundle, args.index, q["text_en"], k=args.top_k)
                for q in queries
            },
        },
    )


if __name__ == "__main__":
    main()
