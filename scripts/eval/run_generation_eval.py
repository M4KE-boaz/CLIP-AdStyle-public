#!/usr/bin/env python3
"""Generate the G0/G1/G2 (+ G2_B0) comparison set (EVALUATION.md 2-1), final demo settings.

Adapted for the NVIDIA A100 server and the final demo pipeline:
  G0     text-only SD1.5 inpainting (no retrieval), prompt preset = final preset
  G1     Base CLIP Top-1 reference, reference cleaning (crop) + IP-Adapter 0.45 + clean_neg
  G2     LoRA CLIP Top-1 reference, same final settings as G1
  G2_B0  LoRA CLIP Top-1 reference, pre-improvement baseline (no cleaning, IP 0.3, default prompt)

For every reference condition the reference's own product mask (rembg, same config as the
A1 cleaning step) is saved as reference_mask.png next to reference.png (512 fitted), so
eval_generation.py can mask the product in the reference too.

  G0  text-only SD1.5 inpainting (no retrieval)
  G1  Base CLIP Top-1 reference + IP-Adapter
  G2  LoRA CLIP Top-1 reference + IP-Adapter

Products x style queries are planned once (plan.csv), Top-1 references are retrieved from
the SAME held-out gallery for Base and LoRA, and every condition uses identical seed /
steps / guidance / adapter_scale / canvas. Generation calls the repo's own
prepare_product -> generate_ad -> save_result path, i.e. the same code the demo uses.
A failed reference generation is recorded as ERROR/BLOCKED; there is no silent text-only
fallback. Re-running the same command resumes and skips finished samples.

Example (server, repo root):
  .venv-cuda/bin/python scripts/run_generation_eval.py \
    --model-dir $CLIP_DIR --revision $REV --adapter $ADAPTER \
    --base-index indexes/qwen-pilot-001-base-test --lora-index indexes/qwen-pilot-001-lora126-test \
    --demo-config <app config json used by the web server> \
    --products eval/products --queries eval/queries.filled.jsonl \
    --output results/experiments/generation

Products: put 10 product photos in --products (png/jpg/webp). A PNG with transparency is
used as-is; otherwise `<name>_mask.png` (white = product) is used if present; otherwise the
local rembg model from the demo config. CPU test: add --mock (mock CLIP + mock diffusion).
"""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # scripts/eval/<this>
sys.path.insert(0, str(ROOT / "src"))
from adstyle.clip.cli import model_arguments, get_bundle  # noqa: E402
from adstyle.search.retrieve import search, load_index, release_search_models  # noqa: E402
from adstyle.evaluation.retrieval import validate_queries  # noqa: E402
from adstyle.generation.composite import prepare_product  # noqa: E402
from adstyle.generation.pipeline import generate_ad, save_result, MockDiffusionBackend  # noqa: E402
from adstyle.generation.types import CanvasConfig, GenerationOptions  # noqa: E402
from adstyle.generation.reference_clean import CleanConfig, ReferenceCleanCache, clean_reference, fit_reference  # noqa: E402
from adstyle.utils.artifacts import read_jsonl  # noqa: E402

CONDITIONS = ("G0", "G1", "G2", "G2_B0")
REF_OF = {"G0": None, "G1": "G1", "G2": "G2", "G2_B0": "G2"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_products(directory):
    files = sorted(p for p in Path(directory).iterdir()
                   if p.suffix.lower() in IMAGE_EXT and not p.stem.endswith("_mask"))
    if not files:
        raise SystemExit(f"no product images in {directory}")
    return files


def make_plan(products, queries, per_product, seed, plan_path):
    if plan_path:
        with Path(plan_path).open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        names = {p.stem for p in products}
        qids = {q["query_id"] for q in queries}
        for r in rows:
            if r["product_id"] not in names or r["query_id"] not in qids:
                raise SystemExit(f"plan row refers to unknown product/query: {r}")
        return rows
    need = len(products) * per_product
    if need > len(queries):
        raise SystemExit(f"need {need} distinct queries but only {len(queries)} available")
    chosen = [q["query_id"] for q in queries]
    random.Random(seed).shuffle(chosen)
    chosen = chosen[:need]
    return [{"product_id": p.stem, "product_file": p.name, "query_id": chosen[i * per_product + j]}
            for i, p in enumerate(products) for j in range(per_product)]


def load_product(path):
    with Image.open(path) as src:
        image = src.copy()
        image.info = src.info.copy()
    mask_path = path.with_name(path.stem + "_mask.png")
    mask = None
    if mask_path.is_file():
        with Image.open(mask_path) as src:
            mask = src.copy()
    has_alpha = image.mode in ("RGBA", "LA") or "transparency" in image.info
    return image, mask, has_alpha


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    model_arguments(p)  # --mock --model-dir --revision --adapter --seed (retrieval CLIP)
    p.add_argument("--base-index", type=Path, required=True)
    p.add_argument("--lora-index", type=Path, required=True)
    p.add_argument("--products", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--plan", type=Path, help="optional CSV product_id,product_file,query_id to fix the pairing")
    p.add_argument("--styles-per-product", type=int, default=2)
    p.add_argument("--demo-config", type=Path, help="web/demo app config JSON (sd_dir, ip_dir, revisions, rembg)")
    p.add_argument("--sd-dir", type=Path)
    p.add_argument("--sd-revision")
    p.add_argument("--ip-dir", type=Path)
    p.add_argument("--ip-revision")
    p.add_argument("--rembg-model", type=Path)
    p.add_argument("--gen-seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--adapter-scale", type=float, default=0.45, help="final setting (G1/G2)")
    p.add_argument("--b0-adapter-scale", type=float, default=0.3, help="pre-improvement baseline (G2_B0)")
    p.add_argument("--cleaning", choices=("off", "crop", "blur"), default="crop", help="final reference cleaning")
    p.add_argument("--prompt-preset", default="clean_neg", help="final prompt preset (G0/G1/G2)")
    p.add_argument("--clean-dir", type=Path, default=ROOT / "results" / "reference-clean")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--product-scale", type=float, default=0.65)
    p.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    out = args.output
    samples_dir = out / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # ---------- model/config resolution ----------
    sd_dir, sd_rev, ip_dir, ip_rev, rembg = args.sd_dir, args.sd_revision, args.ip_dir, args.ip_revision, args.rembg_model
    if args.demo_config:
        from adstyle.demo.service import DemoConfig
        cfg = DemoConfig.from_file(args.demo_config, gpu_approved=True)
        sd_dir, sd_rev = sd_dir or cfg.sd_dir, sd_rev or cfg.sd_revision
        ip_dir, ip_rev = ip_dir or cfg.ip_dir, ip_rev or cfg.ip_revision
        rembg = rembg or cfg.rembg_model
    if not args.mock and (not sd_dir or not sd_rev):
        raise SystemExit("real run needs --demo-config or --sd-dir/--sd-revision")
    if not args.mock and {"G1", "G2"} & set(args.conditions) and (not ip_dir or not ip_rev):
        raise SystemExit("G1/G2 need the IP-Adapter dir/revision (--demo-config or --ip-dir/--ip-revision)")

    queries = read_jsonl(args.queries, "query_id")
    validate_queries(queries, allow_mock=args.mock)
    qtext = {q["query_id"]: q["text_en"] for q in queries}
    products = list_products(args.products)
    plan_file = out / "plan.csv"
    if plan_file.exists() and not args.plan:
        args.plan = plan_file  # resume with the exact same pairing
    plan = make_plan(products, queries, args.styles_per_product, args.gen_seed, args.plan)
    if not plan_file.exists():
        with plan_file.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["product_id", "product_file", "query_id"])
            w.writeheader()
            w.writerows({k: r[k] for k in ("product_id", "product_file", "query_id")} for r in plan)

    # ---------- retrieval: Top-1 per (query, model) on the same held-out gallery ----------
    refs_file = out / "references.json"
    if refs_file.exists():
        refs = json.loads(refs_file.read_text())
    else:
        adapter = args.adapter
        args.adapter = None
        base_bundle = get_bundle(args)
        args.adapter = adapter
        lora_bundle = get_bundle(args)
        _, base_ids, _, base_meta = load_index(args.base_index, bundle=base_bundle)
        _, lora_ids, _, lora_meta = load_index(args.lora_index, bundle=lora_bundle)
        if base_ids != lora_ids or base_meta.get("gallery_split") != lora_meta.get("gallery_split"):
            raise SystemExit("Base and LoRA indexes must cover the same gallery")
        refs = {"index": {"base": {"path": str(args.base_index), "index_id": base_meta.get("index_id")},
                          "lora": {"path": str(args.lora_index), "index_id": lora_meta.get("index_id"),
                                   "adapter_sha256": lora_meta.get("adapter_sha256")},
                          "gallery_split": base_meta.get("gallery_split")},
                "top1": {}}
        for qid in sorted({r["query_id"] for r in plan}):
            b = search(base_bundle, args.base_index, qtext[qid], k=1)[0]
            lo = search(lora_bundle, args.lora_index, qtext[qid], k=1)[0]
            refs["top1"][qid] = {"G1": b, "G2": lo, "same_reference": b["image_id"] == lo["image_id"]}
        refs_file.write_text(json.dumps(refs, indent=2, ensure_ascii=False) + "\n")
        del base_bundle, lora_bundle
        release_search_models()

    # ---------- generation ----------
    remover = None
    if rembg and not args.mock:
        from adstyle.generation.masks import LocalRembg
        remover = LocalRembg(ROOT / rembg if not Path(rembg).is_absolute() else rembg)
    if remover is None and not args.mock:
        raise SystemExit("reference masks need the local rembg model (--demo-config or --rembg-model)")
    clean_cfg = CleanConfig(method=args.cleaning if args.cleaning != "off" else "crop")
    clean_cache = ReferenceCleanCache(args.clean_dir, clean_cfg)
    cleaned = {}

    def reference_and_mask(ref):
        """(original, fitted 512, product mask, CleanResult) for one gallery hit (cached)."""
        key = ref["image_id"]
        if key not in cleaned:
            path = ROOT / ref["image_path"]
            original = Image.open(path).convert("RGB")
            digest = sha256_file(path)
            res = clean_cache.get(key, digest)
            if res is None:
                res = clean_reference(original, remover=remover, config=clean_cfg)
                clean_cache.put(key, digest, res)
            cleaned[key] = (original, fit_reference(original, clean_cfg.size), res.mask, res)
        return cleaned[key]
    if args.mock:
        backend = MockDiffusionBackend()
        device, dtype = "cpu", "float32"
    else:
        from adstyle.generation.sd_inpaint import SDInpaintBackend
        from adstyle.generation.ip_adapter import IPAdapterConfig
        backend = SDInpaintBackend(sd_dir, revision=sd_rev, allow_real=True,
                                   ip_config=IPAdapterConfig(ip_dir, ip_rev) if ip_dir else None)
        device, dtype = "cuda", args.dtype
    canvas_cfg = CanvasConfig(width=args.size, height=args.size, product_scale=args.product_scale)
    canvases = {}
    counts = {"done": 0, "skipped_existing": 0, "failed": 0}
    failures = []
    started = time.time()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch = None

    # Grouped by condition so the IP-Adapter is attached/detached as few times as possible.
    for cond in args.conditions:
        for row in plan:
            pid, qid = row["product_id"], row["query_id"]
            sample_id = f"{pid}__{qid}__{cond}"
            dest = samples_dir / sample_id
            if (dest / "metadata.json").is_file():
                prev = json.loads((dest / "metadata.json").read_text()).get("status")
                if prev in ("REAL", "CPU_MOCK"):
                    counts["skipped_existing"] += 1
                    continue
            if dest.exists():
                shutil.rmtree(dest)  # failed or interrupted sample: regenerate
            if pid not in canvases:
                image, mask, has_alpha = load_product(args.products / row["product_file"])
                canvases[pid] = prepare_product(image, canvas_cfg, user_mask=mask,
                                                remover=None if (mask is not None or has_alpha) else remover)
            canvas = canvases[pid]
            ref = refs["top1"][qid].get(REF_OF[cond]) if REF_OF[cond] else None
            baseline = cond == "G2_B0"
            cleaning = "off" if baseline else args.cleaning
            scale = args.b0_adapter_scale if baseline else args.adapter_scale
            preset = "default" if baseline else args.prompt_preset
            reference = fitted = ref_mask = clean_res = None
            clean_info = None
            if ref is not None:
                original, fitted, ref_mask, clean_res = reference_and_mask(ref)
                applied = cleaning != "off" and clean_res.image is not None
                reference = clean_res.image if applied else original  # same rule as DemoService
                clean_info = {"method": cleaning, "applied": applied, "status": clean_res.status,
                              "mask_ratio": clean_res.metadata.get("mask_ratio"),
                              "crop_box": clean_res.metadata.get("crop_box")}
            options = GenerationOptions(mode="reference" if ref else "text_only", seed=args.gen_seed,
                                        steps=args.steps, guidance=args.guidance,
                                        adapter_scale=scale, device=device, dtype=dtype,
                                        prompt_preset=preset)
            result = generate_ad(canvas, reference, qtext[qid], options, backend=backend)
            save_result(result, canvas, dest)
            meta = json.loads((dest / "metadata.json").read_text())
            meta["evaluation"] = {
                "sample_id": sample_id, "condition": cond, "product_id": pid,
                "product_file": row["product_file"], "query_id": qid, "query_text": qtext[qid],
                "reference": ref, "same_reference_G1_G2": refs["top1"][qid]["same_reference"],
                "canvas": asdict(canvas_cfg),
                "settings": {"reference_cleaning": cleaning, "adapter_scale": scale, "prompt_preset": preset},
                "reference_cleaning": clean_info,
            }
            (dest / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
            if fitted is not None:
                fitted.save(dest / "reference.png")          # original reference, 512 fitted
                ref_mask.save(dest / "reference_mask.png")   # its product (white), same geometry
                if clean_info["applied"]:
                    reference.save(dest / "cleaned_reference.png")
            if result.status in ("REAL", "CPU_MOCK"):
                counts["done"] += 1
            else:
                counts["failed"] += 1
                failures.append({"sample_id": sample_id, "status": result.status,
                                 "error": result.metadata.get("error")})
            print(f"[{cond}] {sample_id}: {result.status}", flush=True)

    run = {
        "schema_version": "1.0.0",
        "status": "CPU_MOCK" if args.mock else "REAL",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_seconds_this_invocation": round(time.time() - started, 1),
        "peak_vram_mb": (torch.cuda.max_memory_allocated() / 2**20
                         if torch is not None and torch.cuda.is_available() else None),
        "conditions": args.conditions,
        "plan_rows": len(plan),
        "counts_this_invocation": counts,
        "failures_this_invocation": failures,
        "same_reference_queries": sum(v["same_reference"] for v in refs["top1"].values()),
        "options": {"seed": args.gen_seed, "steps": args.steps, "guidance": args.guidance,
                    "adapter_scale": args.adapter_scale, "b0_adapter_scale": args.b0_adapter_scale,
                    "reference_cleaning": args.cleaning, "prompt_preset": args.prompt_preset,
                    "clean_config_key": clean_cfg.key(), "size": args.size,
                    "product_scale": args.product_scale, "dtype": dtype, "device": device},
        "models": {"sd_dir": str(sd_dir) if sd_dir else None, "sd_revision": sd_rev,
                   "ip_dir": str(ip_dir) if ip_dir else None, "ip_revision": ip_rev,
                   "retrieval": refs["index"]},
        "inputs_sha256": {"queries": sha256_file(args.queries), "plan": sha256_file(plan_file)},
    }
    (out / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: run[k] for k in ("status", "counts_this_invocation", "same_reference_queries")}))
    if failures:
        print(f"WARNING: {len(failures)} samples failed — see run.json (rerun the same command to retry)")


if __name__ == "__main__":
    main()
