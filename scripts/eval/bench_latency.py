#!/usr/bin/env python3
"""Latency / VRAM benchmark of the demo pipeline (EVALUATION.md 3).

Uses the same DemoService (search -> select -> generate -> save) and config as the web demo.

Two scenarios:
  stage_warm  N searches back to back, then N generations back to back (models stay loaded).
              The first call of each is reported separately as cold start (model load).
  user_flow   N rounds of search -> generate, exactly like a user clicking through the demo.
              DemoService closes SD on every search and frees CLIP on every generate, so this
              includes those model reloads.

For each generation, model_seconds = generate_ad wall time (diffusion + composite) and
prep_save_seconds = rest (rembg/product prep, file saving).

Example (server, repo root, GPU):
  .venv-cuda/bin/python scripts/bench_latency.py --demo-config $DEMO_CFG \
    --product eval/products/<one photo> --queries eval/queries.filled.jsonl \
    --runs 20 --output results/experiments/system/latency.json
"""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # scripts/eval/<this>
sys.path.insert(0, str(ROOT / "src"))
from adstyle.demo.service import DemoConfig, DemoService  # noqa: E402
from adstyle.generation.types import GenerationOptions  # noqa: E402


def stats(values):
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    return {"n": len(a), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())}


def cuda():
    try:
        import torch
        return torch if torch.cuda.is_available() else None
    except ImportError:
        return None


FINAL = {}  # filled from CLI: adapter_scale, prompt_preset, reference_cleaning


def run_generate(service, product, query, session, mode, seed, mask=None):
    torch = cuda()
    if torch:
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = service.generate(product, query, session if mode == "reference" else None, 0,
                           options=GenerationOptions(mode=mode, seed=seed, adapter_scale=FINAL["adapter_scale"],
                                                     prompt_preset=FINAL["prompt_preset"]),
                           user_mask=mask, reference_cleaning=FINAL["reference_cleaning"])
    total = time.perf_counter() - t
    meta = out.result.metadata
    model = meta.get("wall_seconds")
    return {"status": out.result.status, "total_seconds": total, "model_seconds": model,
            "prep_save_seconds": total - model if model is not None else None,
            "error": meta.get("error")}


def run_search(service, query):
    t = time.perf_counter()
    session = service.search(query)
    return session, time.perf_counter() - t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--demo-config", type=Path, required=True, help="the web/demo app config JSON")
    p.add_argument("--product", type=Path, required=True, help="one product photo (rembg is timed if no alpha)")
    p.add_argument("--queries", type=Path, required=True, help="queries.jsonl; text_en cycled over runs")
    p.add_argument("--runs", type=int, default=20, help="warm repetitions per stage (and user_flow rounds)")
    p.add_argument("--flow-runs", type=int, default=None, help="user_flow rounds (default = --runs)")
    p.add_argument("--mode", choices=("reference", "text_only"), default="reference")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--adapter-scale", type=float, default=0.45)
    p.add_argument("--prompt-preset", default="clean_neg")
    p.add_argument("--reference-cleaning", default="crop", choices=("off", "crop", "blur"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    FINAL.update(adapter_scale=args.adapter_scale, prompt_preset=args.prompt_preset,
                 reference_cleaning=args.reference_cleaning)
    config = DemoConfig.from_file(args.demo_config, gpu_approved=True)
    texts = [json.loads(x)["text_en"] for x in args.queries.read_text(encoding="utf-8").splitlines() if x.strip()]
    with Image.open(args.product) as src:
        product = src.copy()
        product.info = src.info.copy()
    mask_path = args.product.with_name(args.product.stem + "_mask.png")
    mask = None
    if mask_path.is_file():  # same convention as run_generation_eval.py (white = product)
        with Image.open(mask_path) as src:
            mask = src.copy()
    torch = cuda()
    errors = []

    # ---------- scenario 1: stage_warm ----------
    service = DemoService(config)
    sessions, search_times = [], []
    for i in range(args.runs + 1):  # +1: first call is cold
        session, dt = run_search(service, texts[i % len(texts)])
        sessions.append(session)
        search_times.append(dt)
    if torch:
        torch.cuda.reset_peak_memory_stats()
    gens = []
    for i in range(args.runs + 1):
        r = run_generate(service, product, texts[i % len(texts)], sessions[i], args.mode, args.seed, mask)
        gens.append(r)
        if r["status"] not in ("REAL", "CPU_MOCK"):
            errors.append({"scenario": "stage_warm", "round": i, **r})
    peak_vram = torch.cuda.max_memory_allocated() / 2**20 if torch else None
    service.release()
    ok = [g for g in gens[1:] if g["status"] in ("REAL", "CPU_MOCK")]
    stage = {
        "search_cold_seconds": search_times[0],
        "search_warm": stats(search_times[1:]),
        "generate_cold_seconds": gens[0]["total_seconds"],
        "generate_warm_total": stats([g["total_seconds"] for g in ok]),
        "generate_warm_model": stats([g["model_seconds"] for g in ok if g["model_seconds"] is not None]),
        "generate_warm_prep_save": stats([g["prep_save_seconds"] for g in ok if g["prep_save_seconds"] is not None]),
        "peak_vram_mb_generation": peak_vram,
    }

    # ---------- scenario 2: user_flow ----------
    service = DemoService(config)
    flow = []
    for i in range(args.flow_runs or args.runs):
        q = texts[(i + 7) % len(texts)]
        session, s_dt = run_search(service, q)
        r = run_generate(service, product, q, session, args.mode, args.seed, mask)
        if r["status"] not in ("REAL", "CPU_MOCK"):
            errors.append({"scenario": "user_flow", "round": i, **r})
        flow.append({"search_seconds": s_dt, **r, "round_total_seconds": s_dt + r["total_seconds"]})
    service.release()
    flow_ok = [f for f in flow if f["status"] in ("REAL", "CPU_MOCK")]
    user_flow = {
        "first_round_seconds": flow[0]["round_total_seconds"] if flow else None,
        "search": stats([f["search_seconds"] for f in flow[1:]]),
        "generate": stats([f["total_seconds"] for f in flow_ok[1:]]),
        "round_total": stats([f["round_total_seconds"] for f in flow_ok[1:]]),
        "note": "search closes the SD backend and generate frees CLIP (DemoService design), so each step reloads its model",
    }

    def version(pkg):
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return None

    report = {
        "schema_version": "1.0.0",
        "status": "CPU_MOCK" if config.mock else "REAL",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "runs": args.runs,
        "product": str(args.product),
        "product_has_alpha": product.mode in ("RGBA", "LA") or "transparency" in product.info,
        "product_mask_file": mask_path.name if mask is not None else None,
        "stage_warm": stage,
        "user_flow": user_flow,
        "errors": errors,
        "environment": {
            "gpu": torch.cuda.get_device_name(0) if torch else None,
            "cuda": torch.version.cuda if torch else None,
            "python": platform.python_version(),
            "torch": version("torch"), "diffusers": version("diffusers"), "transformers": version("transformers"),
            "cpu": platform.processor() or platform.machine(),
        },
        "options": {"seed": args.seed, "steps": GenerationOptions().steps, "guidance": GenerationOptions().guidance,
                    "adapter_scale": args.adapter_scale, "prompt_preset": args.prompt_preset,
                    "reference_cleaning": args.reference_cleaning,
                    "note": "reference cleaning results are cached per gallery image; warm runs reuse the cache"},
        "scope": "model-side latency inside DemoService; browser/network/frontend time not included",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    def fmt(s, unit=1.0, suffix="s"):
        return f"p50 {s['p50'] * unit:.2f}{suffix} / p95 {s['p95'] * unit:.2f}{suffix}" if s else "NA"

    print(f"status={report['status']} mode={args.mode} errors={len(errors)}")
    print(f"  search   cold {stage['search_cold_seconds']:.2f}s | warm {fmt(stage['search_warm'], 1000, 'ms')}")
    print(f"  generate cold {stage['generate_cold_seconds']:.2f}s | warm {fmt(stage['generate_warm_total'])}"
          f" (model {fmt(stage['generate_warm_model'])})")
    print(f"  user flow round (search+generate) {fmt(user_flow['round_total'])}")
    print(f"  peak VRAM {peak_vram:.0f} MB" if peak_vram else "  peak VRAM: n/a (no CUDA)")
    print(f"→ {args.output}")


if __name__ == "__main__":
    main()
