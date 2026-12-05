#!/usr/bin/env python3
"""20 synthetic images -> real tiny-CLIP LoRA step -> re-index -> retrieval -> toy metrics."""

from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import resource
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from adstyle.clip.fixtures import make_fixture
from adstyle.clip.dataset import StyleDataset
from adstyle.clip.model import make_mock_bundle, inject_vision_lora, load_adapter
from adstyle.clip.trainer import train, TrainConfig
from adstyle.search.embed_gallery import build_gallery
from adstyle.search.retrieve import search, load_index
from adstyle.evaluation.retrieval import evaluate_pair, ranking_metrics
from adstyle.utils.artifacts import ROOT, write_json, object_hash


def smoke(output, data_version="1.0.0"):
    started = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest, captions, splits = make_fixture(output / "fixture", ROOT)
    if data_version == "2.0.0":
        from adstyle.data.readiness import import_delivery
        from adstyle.data.split import make_splits

        target = output / "fixture-v2"
        import_delivery(manifest, captions, target, migrate_legacy=True)
        manifest, captions, splits = (
            target / "manifest.jsonl",
            target / "captions.jsonl",
            target / "splits",
        )
        make_splits(manifest, captions, splits, allow_mock=True, ratios=(0.6, 0.1, 0.3))
    datasets = {
        name: StyleDataset(manifest, captions, splits, name, allow_mock=True)
        for name in ("train", "val", "test")
    }
    bundle = make_mock_bundle()
    inject_vision_lora(bundle)
    before = {name: p.detach().clone() for name, p in bundle.model.named_parameters()}
    result = train(
        bundle,
        datasets["train"],
        datasets["val"],
        output / "training",
        TrainConfig(batch_size=4, max_steps=1, epochs=1),
    )
    changed = [
        name
        for name, p in bundle.model.named_parameters()
        if not torch.equal(before[name], p)
    ]
    if not changed or any(
        "vision_model" not in n or ".lora_" not in n for n in changed
    ):
        raise AssertionError("freeze/LoRA update contract failed")
    base = make_mock_bundle()
    tuned = make_mock_bundle()
    load_adapter(tuned, Path(result["latest_checkpoint"]) / "adapter")
    queries = [
        {
            "schema_version": "1.0.0",
            "is_mock": True,
            "query_id": f"q{i}",
            "text_en": text,
            "author_id": "fixture",
            "source": "synthetic",
            "query_version": "fixture-v1",
            "category_cross": True,
        }
        for i, text in enumerate(("Warm geometric studio", "Cool soft lighting"))
    ]
    rankings = {}
    for name, model in [("base", base), ("lora", tuned)]:
        index = output / f"{name}-index"
        meta = build_gallery(model, datasets["test"], index, batch_size=3)
        _, ids, _, _ = load_index(index, bundle=model)
        rankings[name] = {
            "schema_version": "1.0.0",
            "is_mock": True,
            "queries_sha256": object_hash(queries),
            "index_meta": meta,
            "image_ids": ids,
            "rankings": {
                q["query_id"]: search(model, index, q["text_en"]) for q in queries
            },
        }
        write_json(output / f"{name}-results.json", rankings[name])
    # Arbitrary handcrafted fixture labels exercise arithmetic, not semantic quality.
    labels = [
        {
            "schema_version": "1.0.0",
            "is_mock": True,
            "query_id": q["query_id"],
            "image_id": row["image_id"],
            "annotator_id": "synthetic-test",
            "grade": i % 3,
            "notes": "arbitrary toy grade; not human evidence",
            "label_version": "fixture-v1",
        }
        for q in queries
        for i, row in enumerate(datasets["test"].rows)
    ]
    for name, rows in [("queries", queries), ("labels", labels)]:
        (output / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    metrics = evaluate_pair(
        rankings["base"],
        rankings["lora"],
        queries,
        labels,
        allow_mock=True,
        bootstrap=100,
    )
    write_json(output / "toy_metrics.json", metrics)
    report = {
        "schema_version": "1.0.0",
        "status": "CPU_MOCK",
        "cpu_checks": "PASS",
        "is_mock": True,
        "real_training": "NOT_RUN",
        "real_retrieval_metrics": "BLOCKED",
        "real_checkpoint_512d": "NOT_TESTED",
        "counts": {k: len(v) for k, v in datasets.items()},
        "training": result,
        "changed_parameter_names": changed,
        "frozen_unchanged": True,
        "embedding_dim": 512,
        "toy_hand_calculated": ranking_metrics(
            ["a", "b", "c", "d", "e"], {"a": 2, "b": 0, "c": 1, "d": None, "e": 0}
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "process_peak_rss_native_units": resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss,
        "rss_units": "bytes on macOS; KiB on Linux",
        "peak_vram_bytes": None,
        "cost_usd": 0,
        "limitations": [
            "Random tiny CLIP is not openai pretrained CLIP.",
            "Toy scores are not real retrieval performance.",
            "NVIDIA AMP/VRAM and actual checkpoint architecture remain NOT_TESTED.",
        ],
    }
    write_json(output / "report.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--data-version", choices=["1.0.0", "2.0.0"], default="1.0.0")
    args = p.parse_args()
    output = args.output or ROOT / "results" / "clip" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    if not output.resolve().is_relative_to(ROOT):
        p.error("output must remain inside project")
    report = smoke(output, args.data_version)
    print(
        json.dumps(
            {
                "status": report["status"],
                "cpu_checks": report["cpu_checks"],
                "report": str(output / "report.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
