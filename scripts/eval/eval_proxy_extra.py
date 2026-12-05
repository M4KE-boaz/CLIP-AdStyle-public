#!/usr/bin/env python3
"""Proxy retrieval extras on existing Base/LoRA held-out indexes (EVALUATION.md 1-2).

A. Paraphrase robustness: T->I R@K/MedR/MRR with query texts taken from caption fields
   other than the training text (e.g. palette, lighting, single-sentence captions).
B. Category bias: product-category match rate of the Top-5 *excluding* the ground-truth
   image, against a random-retrieval baseline.

Only the frozen CLIP text encoder runs (CPU is fine). LoRA touches the vision tower only,
so query embeddings are shared by both indexes; pass --adapter to verify that explicitly.
Image files are NOT needed unless --require-images is given.

Example (repo root, real data):
  .venv/bin/python scripts/eval_proxy_extra.py \
    --model-dir <local CLIP dir> --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 \
    --adapter results/clip/qwen-main-pilot-001/checkpoint-000126/adapter \
    --base-index indexes/qwen-pilot-001-base-test \
    --lora-index indexes/qwen-pilot-001-lora126-test \
    --query-set main=data/processed/qwen-4-9-ready/captions.jsonl:style_caption_en \
    --query-set palette=data/processed/qwen-4-9-ready/captions.jsonl:palette \
    --query-set lighting=data/processed/qwen-4-9-ready/captions.jsonl:lighting \
    --query-set background=data/processed/qwen-4-9-ready/captions.jsonl:background \
    --query-set composition=data/processed/qwen-4-9-ready/captions.jsonl:composition \
    --query-set sentence=<single-sentence caption jsonl>:auto \
    --output results/experiments/retrieval-proxy-extra

The `main` set reproduces the pilot proxy table (sanity check). All numbers are PROXY:
Qwen captions are pseudo-labels, not human relevance.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # scripts/eval/<this>
sys.path.insert(0, str(ROOT / "src"))
from adstyle.clip.cli import model_arguments, get_bundle  # noqa: E402
from adstyle.search.retrieve import MODEL_KEYS, SORTING, load_index  # noqa: E402

META_FIELDS = {
    "schema_version", "is_mock", "image_id", "model_id", "model_revision",
    "caption_prompt_version", "timestamp", "status", "error_reason", "image_path",
    "category", "duplicate_group_id", "source_format", "prompt_version",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_index_files(directory, require_images):
    """Checksum/shape-verified index load. Image existence only checked on request."""
    path = Path(directory)
    if require_images:
        vectors, ids, rows, meta = load_index(path)
        return vectors, ids, rows, meta
    meta = json.loads((path / "index_meta.json").read_text())
    for file, key in [
        ("embeddings.npy", "embeddings_sha256"),
        ("image_ids.json", "image_ids_sha256"),
        ("metadata.jsonl", "metadata_sha256"),
    ]:
        if sha256_file(path / file) != meta.get(key):
            raise ValueError(f"{path}: checksum mismatch for {file}")
    ids = json.loads((path / "image_ids.json").read_text())
    rows = [json.loads(x) for x in (path / "metadata.jsonl").read_text().splitlines() if x.strip()]
    vectors = np.load(path / "embeddings.npy", allow_pickle=False)
    if (
        vectors.dtype != np.float32
        or vectors.shape != (len(ids), 512)
        or len(set(ids)) != len(ids)
        or [r["image_id"] for r in rows] != ids
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    ):
        raise ValueError(f"{path}: index shape/order/normalization mismatch")
    return vectors, ids, rows, meta


def check_pair(base_meta, lora_meta, base_ids, lora_ids, bundle, gallery_check=None):
    if base_ids != lora_ids:
        raise ValueError("base/LoRA indexes have different image_ids (gallery must be identical)")
    for key in (*MODEL_KEYS, "gallery_role", "gallery_split", "sorting", "is_mock", "schema_version"):
        if base_meta.get(key) != lora_meta.get(key):
            raise ValueError(f"unfair comparison: index_meta.{key} differs")
        if key in MODEL_KEYS and base_meta.get(key) != bundle.provenance.get(key):
            raise ValueError(f"index/model mismatch: {key}")
    if base_meta.get("gallery_role") != "evaluation" or base_meta.get("gallery_split") not in ("val", "test"):
        # Server indexes were embedded with the demo role (no split label, built-in leakage check skipped).
        # Accept them only with a PASS report from check_gallery_split.py (zero overlap with training data).
        report = json.loads(Path(gallery_check).read_text()) if gallery_check else {}
        if report.get("status") != "PASS" or report.get("gallery_split_sha256") != base_meta.get("split_sha256"):
            raise ValueError("held-out evaluation gallery (val/test) required "
                             "(or pass --gallery-check with a PASS report for this gallery)")
        print("NOTE: demo-role index accepted via gallery_check PASS (no overlap with adapter training data)")
    if base_meta.get("sorting") != SORTING:
        raise ValueError("unexpected sorting policy")
    if base_meta.get("adapter_sha256") is not None or not lora_meta.get("adapter_sha256"):
        raise ValueError("base index must have no adapter and LoRA index must have one")


def norm_id(value):
    value = str(value)
    if value.startswith("bg60k/"):
        value = value[len("bg60k/"):]
    return value[:-4] if value.lower().endswith(".png") else value


def read_query_set(spec, gallery_ids):
    name, _, rest = spec.partition("=")
    path_str, _, field = rest.rpartition(":")
    if not name or not path_str or not field:
        raise ValueError(f"--query-set must be NAME=PATH:FIELD (got {spec!r})")
    path = Path(path_str)
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if field == "auto":
        candidates = sorted(
            {k for r in records for k, v in r.items() if k not in META_FIELDS and isinstance(v, str) and v.strip()}
        )
        if len(candidates) != 1:
            raise ValueError(f"{name}: cannot auto-pick field, candidates={candidates}; pass :FIELD explicitly")
        field = candidates[0]
    gallery = set(gallery_ids)
    by_norm = {norm_id(i): i for i in gallery_ids}
    texts, stats = {}, {"records": len(records), "non_valid_status": 0, "missing_field": 0,
                        "not_in_gallery": 0, "conflicting_duplicates": 0, "id_normalized": 0}
    for r in records:
        if "status" in r and r["status"] != "valid":
            stats["non_valid_status"] += 1
            continue
        text = r.get(field)
        if not isinstance(text, str) or not text.strip():
            stats["missing_field"] += 1
            continue
        iid = r.get("image_id")
        if iid not in gallery:
            mapped = by_norm.get(norm_id(iid))
            if mapped is None:
                stats["not_in_gallery"] += 1
                continue
            iid = mapped
            stats["id_normalized"] += 1
        text = " ".join(text.split())
        if iid in texts and texts[iid] != text:
            stats["conflicting_duplicates"] += 1  # last valid record wins
        texts[iid] = text
    if not texts:
        sample = [r.get("image_id") for r in records[:3]]
        raise ValueError(f"{name}: no captions matched gallery ids (sample caption ids={sample}, gallery={gallery_ids[:3]})")
    return name, path, field, texts, stats


def encode_texts(bundle, items):
    vectors, kept, too_long = [], [], []
    for iid, text in items:
        try:
            vectors.append(bundle.encode_query(text).cpu().numpy()[0].astype(np.float32))
            kept.append(iid)
        except ValueError:
            too_long.append(iid)
    return (np.stack(vectors) if vectors else np.zeros((0, 512), np.float32)), kept, too_long


def evaluate(query_vecs, gt_idx, gallery, ids, categories, ks):
    """Rank of GT under score-desc / image_id-asc order + Top-5-excluding-GT category stats."""
    scores = query_vecs @ gallery.T
    id_arr = np.asarray(ids)
    id_rank = np.argsort(np.argsort(id_arr, kind="stable"), kind="stable")
    n = len(gt_idx)
    ranks = np.empty(n, dtype=np.int64)
    cat_match = np.full(n, np.nan)
    random_base = np.full(n, np.nan)
    cat_arr = np.asarray(categories, dtype=object)
    for q in range(n):
        row, g = scores[q], gt_idx[q]
        gt = row[g]
        ranks[q] = 1 + int(np.sum(row > gt)) + int(np.sum((row == gt) & (id_rank < id_rank[g])))
        c = cat_arr[g]
        if c is None:
            continue
        order = np.lexsort((id_rank, -row))
        top = [i for i in order[:6] if i != g][:5]
        cat_match[q] = float(np.mean([cat_arr[i] == c for i in top]))
        same = int(np.sum(cat_arr == c)) - 1
        random_base[q] = same / (len(ids) - 1)
    hits = {k: (ranks <= k).astype(float) for k in ks}
    valid_cat = ~np.isnan(cat_match)
    summary = {
        **{f"R@{k}": float(hits[k].mean()) for k in ks},
        "MedR": float(np.median(ranks)),
        "MeanR": float(ranks.mean()),
        "MRR": float(np.mean(1.0 / ranks)),
        "top5_category_match_excl_gt": float(np.mean(cat_match[valid_cat])) if valid_cat.any() else None,
        "random_category_match": float(np.mean(random_base[valid_cat])) if valid_cat.any() else None,
        "category_queries": int(valid_cat.sum()),
    }
    if summary["random_category_match"]:
        summary["category_lift"] = summary["top5_category_match_excl_gt"] / summary["random_category_match"]
    per_query = {"rank": ranks, "rr": 1.0 / ranks, "cat": cat_match, **{f"hit@{k}": hits[k] for k in ks}}
    return summary, per_query


def paired_ci(a, b, iters, rng):
    mask = ~(np.isnan(a) | np.isnan(b))
    diff = (b - a)[mask]
    if len(diff) < 2 or iters <= 0:
        return {"delta": float(diff.mean()) if len(diff) else None, "ci95": None, "n": int(len(diff))}
    idx = rng.integers(0, len(diff), size=(iters, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"delta": float(diff.mean()), "ci95": [float(lo), float(hi)], "n": int(len(diff))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    model_arguments(p)
    p.add_argument("--base-index", type=Path, required=True)
    p.add_argument("--lora-index", type=Path, required=True)
    p.add_argument("--query-set", action="append", required=True, help="NAME=PATH:FIELD (FIELD may be 'auto')")
    p.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--require-images", action="store_true", help="also verify every image_path exists")
    p.add_argument("--output", type=Path, required=True, help="new output directory")
    p.add_argument("--gallery-check", type=Path, help="check_gallery_split.py report for demo-role indexes")
    args = p.parse_args()

    adapter = args.adapter
    args.adapter = None
    bundle = get_bundle(args)  # base text encoder (frozen, shared by both models)
    base_vecs, ids, rows, base_meta = load_index_files(args.base_index, args.require_images)
    lora_vecs, lora_ids, _, lora_meta = load_index_files(args.lora_index, args.require_images)
    check_pair(base_meta, lora_meta, ids, lora_ids, bundle, args.gallery_check)
    categories = [r.get("category") for r in rows]
    id_pos = {iid: i for i, iid in enumerate(ids)}

    invariance = None
    if adapter is not None:
        args.adapter = adapter
        tuned = get_bundle(args)
        if tuned.adapter_sha256 != lora_meta["adapter_sha256"]:
            raise ValueError("--adapter does not match the LoRA index adapter_sha256")
        invariance = {"adapter_sha256": tuned.adapter_sha256, "checked_queries": 0, "max_abs_diff": 0.0}

    rng = np.random.default_rng(args.seed)
    sets, table = {}, []
    for spec in args.query_set:
        name, path, field, texts, stats = read_query_set(spec, ids)
        items = sorted(texts.items(), key=lambda kv: id_pos[kv[0]])
        qv, kept, too_long = encode_texts(bundle, items)
        if invariance is not None:
            for iid, text in items[:20]:
                if iid in kept:
                    d = float(np.abs(tuned.encode_query(text).cpu().numpy()[0] - qv[kept.index(iid)]).max())
                    invariance["max_abs_diff"] = max(invariance["max_abs_diff"], d)
                    invariance["checked_queries"] += 1
            if invariance["max_abs_diff"] > 1e-5:
                raise ValueError("text embeddings differ with adapter; shared-query assumption invalid")
        gt = np.array([id_pos[i] for i in kept])
        stats.update(queries=len(kept), skipped_over_77_tokens=len(too_long),
                     gallery_coverage=len(kept) / len(ids))
        base_sum, base_pq = evaluate(qv, gt, base_vecs, ids, categories, args.k)
        lora_sum, lora_pq = evaluate(qv, gt, lora_vecs, ids, categories, args.k)
        deltas = {
            "R@5": paired_ci(base_pq["hit@5"], lora_pq["hit@5"], args.bootstrap, rng) if 5 in args.k else None,
            "MRR": paired_ci(base_pq["rr"], lora_pq["rr"], args.bootstrap, rng),
            "top5_category_match_excl_gt": paired_ci(base_pq["cat"], lora_pq["cat"], args.bootstrap, rng),
        }
        sets[name] = {"file": str(path), "file_sha256": sha256_file(path), "field": field,
                      "stats": stats, "base": base_sum, "lora": lora_sum, "delta_lora_minus_base": deltas}
        for model, s in (("base", base_sum), ("lora", lora_sum)):
            table.append({"query_set": name, "field": field, "model": model, "n": len(kept),
                          **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}})

    is_mock = bool(base_meta.get("is_mock"))
    report = {
        "schema_version": "1.0.0",
        "status": "CPU_MOCK" if is_mock else "REAL",
        "is_mock": is_mock,
        "metric_kind": "PROXY (Qwen pseudo-label captions as queries; NOT human relevance)",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script_sha256": sha256_file(__file__),
        "policy": {
            "ranking": SORTING,
            "ks": args.k,
            "category_match": "Top-5 excluding the GT image; GT with null category skipped",
            "random_baseline": "(same-category gallery images - 1) / (N - 1), averaged",
            "bootstrap": {"iterations": args.bootstrap, "seed": args.seed, "method": "paired query resampling, percentile 95%"},
        },
        "model": {k: bundle.provenance.get(k) for k in MODEL_KEYS},
        "indexes": {
            name: {"path": str(path), "index_id": m.get("index_id"), "adapter_sha256": m.get("adapter_sha256"),
                   "embeddings_sha256": m.get("embeddings_sha256"), "gallery_split": m.get("gallery_split"),
                   "row_count": m.get("row_count")}
            for name, path, m in (("base", args.base_index, base_meta), ("lora", args.lora_index, lora_meta))
        },
        "text_encoder_invariance": invariance or "not checked (pass --adapter)",
        "gallery_check": str(args.gallery_check) if args.gallery_check else None,
        "query_sets": sets,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    with (args.output / "summary.csv").open("w", newline="") as f:
        fields = list(dict.fromkeys(k for row in table for k in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(f"{row['query_set']:>12} {row['model']:>4}  n={row['n']:<5} R@5={row.get('R@5')}  MedR={row['MedR']}  "
              f"cat@5={row['top5_category_match_excl_gt']} (random {row['random_category_match']})")
    print(f"status={report['status']}  →  {args.output}/metrics.json, summary.csv")


if __name__ == "__main__":
    main()
