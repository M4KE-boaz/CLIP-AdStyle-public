#!/usr/bin/env python3
"""Verify that the search gallery was never used to train the LoRA adapters.

The server indexes (indexes/versions/*-test) were embedded with --role demo, which skips the
built-in leakage check and drops the split label (gallery_split=mixed_demo). No split files are
on the server, but every LoRA index stores the adapter's full training identity
(training_identity: train image ids, duplicate groups, image SHA-256). This script re-runs the
same leakage check that build_gallery --role evaluation would have run:

  1. all indexes cover the same gallery (identical image id list, same split file hash)
  2. for every LoRA index, the stored training identity equals the adapter's own record
     (adstyle_adapter.json), so the identity belongs to the adapter actually used
  3. gallery image ids, duplicate groups and image file SHA-256 share nothing with training

Usage (repo root):
  python check_gallery_split.py --index indexes/versions/base-test indexes/versions/lora-60k-test \
      indexes/versions/lora-40k-test --adapter lora-60k-test=<adapter dir> lora-40k-test=<adapter dir> \
      --output results/eval-auto/gallery_check.json
Exit code 0 and status PASS only when every check passes.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", nargs="+", type=Path, required=True)
    p.add_argument("--adapter", nargs="*", default=[], help="INDEX_NAME=ADAPTER_DIR")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    adapters = dict(x.split("=", 1) for x in a.adapter)

    checks, ok = [], True

    def check(name, passed, detail=""):
        nonlocal ok
        ok &= bool(passed)
        checks.append({"check": name, "pass": bool(passed), "detail": detail})
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}", flush=True)

    loaded = []
    for idx in a.index:
        meta = json.loads((idx / "index_meta.json").read_text())
        ids = json.loads((idx / "image_ids.json").read_text())
        loaded.append((idx, meta, ids, rows(idx / "metadata.jsonl")))

    first = loaded[0]
    for idx, meta, ids, _ in loaded:
        check(f"{idx.name}: same gallery ids as {first[0].name}", ids == first[2], f"rows={len(ids)}")
        check(f"{idx.name}: same gallery split file as {first[0].name}",
              meta.get("split_sha256") == first[1].get("split_sha256"), str(meta.get("split_sha256"))[:12])

    gallery_rows = first[3]
    gallery_ids = {r["image_id"] for r in gallery_rows}
    gallery_groups = {r.get("duplicate_group_id") for r in gallery_rows} - {None}
    print(f"hashing {len(gallery_rows)} gallery image files ...", flush=True)
    gallery_sha = {sha_file(a.root / r["image_path"]) for r in gallery_rows}

    summary = {}
    for idx, meta, ids, _ in loaded:
        if meta.get("adapter_sha256") is None:
            continue
        train = meta.get("training_identity") or {}
        has = all(isinstance(train.get(k), list) for k in ("image_ids", "duplicate_groups", "image_sha256"))
        check(f"{idx.name}: index stores the adapter training identity", has,
              f"train_images={len(train.get('image_ids') or [])}")
        if not has:
            continue
        ad = adapters.get(idx.name)
        if ad:
            ad_meta = json.loads((Path(ad) / "adstyle_adapter.json").read_text())
            ad_train = ad_meta.get("training_identity") or (ad_meta.get("provenance") or {}).get("training_identity")
            check(f"{idx.name}: index built with this adapter ({Path(ad).parent.parent.name})",
                  ad_meta.get("adapter_sha256") == meta.get("adapter_sha256"), str(meta.get("adapter_sha256"))[:12])
            check(f"{idx.name}: identity equals adapter record",
                  ad_train == train, "adstyle_adapter.json")
        shared_ids = gallery_ids & set(train["image_ids"])
        shared_groups = gallery_groups & set(train["duplicate_groups"])
        shared_sha = gallery_sha & set(train["image_sha256"])
        check(f"{idx.name}: no gallery image id in training", not shared_ids, f"shared={len(shared_ids)}")
        check(f"{idx.name}: no gallery duplicate group in training", not shared_groups, f"shared={len(shared_groups)}")
        check(f"{idx.name}: no gallery image file (SHA-256) in training", not shared_sha, f"shared={len(shared_sha)}")
        summary[idx.name] = {"train_images": len(train["image_ids"]), "shared_ids": len(shared_ids),
                             "shared_groups": len(shared_groups), "shared_sha256": len(shared_sha),
                             "train_split_sha256": (train.get("data") or {}).get("split_sha256")}

    report = {"status": "PASS" if ok else "FAIL", "gallery_rows": len(gallery_rows),
              "gallery_split_sha256": first[1].get("split_sha256"), "per_adapter": summary, "checks": checks,
              "note": "Split label (test vs val) is not stored in demo-role indexes; held-out status is verified "
                      "by zero overlap with each adapter's recorded training data."}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"status={report['status']} -> {a.output}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
