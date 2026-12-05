#!/usr/bin/env python3
"""Automatic metrics for the G0/G1/G2 generation set (EVALUATION.md 2-2).

Every metric is computed on a BACKGROUND VIEW of the generated ad: the product region
(keep_mask) is filled with neutral grey so the pasted original product does not count.

  clip_t        cos(style query text, background view)      CLIP ViT-L/14  (higher = better)
  ref_dino      cos(background view, reference ad)          DINOv2         (higher = closer)
  ref_clip      cos(background view, reference ad)          CLIP ViT-L/14 image-image
  palette_de    palette distance to the reference, LAB dE76 (lower = closer)
  product_diff  max |result - placed product| on opaque pixels (sanity check, should be 0)

Reference side (fix requested in review): the reference ad's own product is masked too.
run_generation_eval.py saves reference_mask.png (rembg product mask of the 512-fitted
reference, dilated 12px); that region is filled with the same grey 127 and excluded from
the reference palette, so ref_* compare background with background only.

G2_B0 = pre-improvement baseline (no cleaning, IP 0.3, default prompt) on the same LoRA
reference as G2; G2-G2_B0 measures the generation-quality changes (A1 + prompt + IP 0.45).

G0 has no reference; its reference metrics use the G2 reference of the same
(product, query) as a "no IP-Adapter" baseline. Encoders are different from the
retrieval CLIP (ViT-B/32) to avoid self-grading.

Paired statistics over (product, query): mean delta, paired bootstrap 95% CI and a
sign-flip permutation p-value for G2-G1, G2-G0, G1-G0 (G2-G1 also on the subset where
Base and LoRA retrieved different references).

Example:
  .venv-cuda/bin/python scripts/eval_generation.py --run results/experiments/generation \
    --clip-model <local dir or openai/clip-vit-large-patch14> \
    --dino-model <local dir or facebook/dinov2-base>
"""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image

METRICS = ("clip_t", "ref_dino", "ref_clip", "palette_de")
HIGHER_IS_BETTER = {"clip_t": True, "ref_dino": True, "ref_clip": True, "palette_de": False}


# ---------------- image helpers ----------------
def background_view(result_path, keep_path):
    img = np.asarray(Image.open(result_path).convert("RGB")).copy()
    keep = np.asarray(Image.open(keep_path).convert("L")) > 0
    img[keep] = 127
    return Image.fromarray(img), ~keep


def reference_view(ref_path):
    """Reference ad with its own product region filled grey 127 (if a mask was saved)."""
    img = np.asarray(Image.open(ref_path).convert("RGB")).copy()
    mask_path = ref_path.with_name("reference_mask.png")
    if not mask_path.is_file():
        return Image.fromarray(img), np.ones(img.shape[:2], dtype=bool), False
    prod = np.asarray(Image.open(mask_path).convert("L").resize(img.shape[1::-1], Image.NEAREST)) > 0
    img[prod] = 127
    return Image.fromarray(img), ~prod, True


def srgb_to_lab(rgb):
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def palette(pixels_rgb, k=5, seed=0, sample=20000, iters=25):
    rng = np.random.default_rng(seed)
    if len(pixels_rgb) > sample:
        pixels_rgb = pixels_rgb[rng.choice(len(pixels_rgb), sample, replace=False)]
    lab = srgb_to_lab(pixels_rgb)
    k = min(k, len(np.unique(lab.round(3), axis=0)))
    centers = lab[rng.choice(len(lab), k, replace=False)]
    for _ in range(iters):
        assign = np.argmin(((lab[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        new = np.array([lab[assign == j].mean(0) if np.any(assign == j) else centers[j] for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    weights = np.bincount(assign, minlength=k) / len(lab)
    return centers, weights


def palette_distance(pa, pb):
    """Symmetric size-weighted nearest-colour dE76 between two palettes."""
    (ca, wa), (cb, wb) = pa, pb
    d = np.sqrt(((ca[:, None, :] - cb[None]) ** 2).sum(-1))
    return float(0.5 * ((wa * d.min(1)).sum() + (wb * d.min(0)).sum()))


# ---------------- encoders ----------------
class Encoders:
    def __init__(self, clip_model, dino_model, device):
        import torch
        from transformers import CLIPModel, CLIPProcessor, AutoModel, AutoImageProcessor
        self.torch = torch
        self.device = device
        self.clip = CLIPModel.from_pretrained(clip_model).to(device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(clip_model)
        self.dino = self.dino_proc = None
        if dino_model:
            self.dino = AutoModel.from_pretrained(dino_model).to(device).eval()
            self.dino_proc = AutoImageProcessor.from_pretrained(dino_model)

    def _norm(self, x):
        return (x / x.norm(dim=-1, keepdim=True)).float().cpu().numpy()

    def clip_images(self, images, bs=16):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(images), bs):
                px = self.clip_proc(images=images[i:i + bs], return_tensors="pt")["pixel_values"].to(self.device)
                out.append(self._norm(self.clip.get_image_features(pixel_values=px)))
        return np.concatenate(out)

    def clip_texts(self, texts, bs=32):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), bs):
                tok = self.clip_proc(text=texts[i:i + bs], return_tensors="pt", padding=True, truncation=True)
                tok = {k: v.to(self.device) for k, v in tok.items()}
                out.append(self._norm(self.clip.get_text_features(**tok)))
        return np.concatenate(out)

    def dino_images(self, images, bs=16):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(images), bs):
                px = self.dino_proc(images=images[i:i + bs], return_tensors="pt")["pixel_values"].to(self.device)
                out.append(self._norm(self.dino(pixel_values=px).pooler_output))
        return np.concatenate(out)


# ---------------- statistics ----------------
def paired_stats(diff, iters, rng):
    diff = np.asarray([d for d in diff if d is not None and np.isfinite(d)], dtype=float)
    n = len(diff)
    if n == 0:
        return {"n": 0, "delta": None, "ci95": None, "p_perm": None}
    res = {"n": n, "delta": float(diff.mean()), "ci95": None, "p_perm": None}
    if n >= 2 and iters > 0:
        idx = rng.integers(0, n, size=(iters, n))
        res["ci95"] = [float(x) for x in np.quantile(diff[idx].mean(1), [0.025, 0.975])]
        obs = abs(diff.mean()) - 1e-12
        if n <= 20:  # exact: enumerate all 2^n sign flips
            signs = ((np.arange(2**n, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(np.int8) * 2 - 1
            perm = np.abs(signs @ diff / n)
            res["p_perm"] = float(np.mean(perm >= obs))
            res["p_method"] = "exact sign-flip"
        else:
            signs = rng.choice([-1.0, 1.0], size=(20000, n))
            perm = np.abs((signs * diff).mean(1))
            res["p_perm"] = float((np.sum(perm >= obs) + 1) / (len(perm) + 1))
            res["p_method"] = "Monte Carlo sign-flip (20000)"
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="output dir of run_generation_eval.py")
    p.add_argument("--clip-model", required=True, help="CLIP ViT-L/14 local dir or HF id")
    p.add_argument("--dino-model", help="DINOv2 local dir or HF id (omit to skip ref_dino)")
    p.add_argument("--device", default=None)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    samples = []
    for meta_path in sorted((args.run / "samples").glob("*/metadata.json")):
        meta = json.loads(meta_path.read_text())
        ev = meta.get("evaluation")
        if ev is None:
            continue
        samples.append({"dir": meta_path.parent, "meta": meta, "ev": ev, "status": meta.get("status")})
    ok = [s for s in samples if s["status"] in ("REAL", "CPU_MOCK") and (s["dir"] / "result.png").is_file()]
    if not ok:
        raise SystemExit("no successful samples found")
    by_key = {(s["ev"]["product_id"], s["ev"]["query_id"], s["ev"]["condition"]): s for s in ok}

    # reference image per sample (G0 borrows the G2 reference of the same pair)
    for s in ok:
        ev = s["ev"]
        ref_dir = s["dir"] if ev["condition"] != "G0" else None
        if ref_dir is None:
            g2 = by_key.get((ev["product_id"], ev["query_id"], "G2"))
            ref_dir = g2["dir"] if g2 else None
        s["ref_path"] = ref_dir / "reference.png" if ref_dir and (ref_dir / "reference.png").is_file() else None

    device = args.device
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = Encoders(args.clip_model, args.dino_model, device)

    views, bg_masks = zip(*[background_view(s["dir"] / "result.png", s["dir"] / "keep_mask.png") for s in ok])
    views = list(views)
    ref_views = [reference_view(s["ref_path"]) if s["ref_path"] else None for s in ok]
    refs = [rv[0] if rv else None for rv in ref_views]
    ref_bg = [rv[1] if rv else None for rv in ref_views]
    ref_masked = [rv[2] for rv in ref_views if rv]
    if ref_masked and not all(ref_masked):
        print(f"WARNING: {ref_masked.count(False)} references have no reference_mask.png (used whole)")
    ref_idx = [i for i, r in enumerate(refs) if r is not None]

    view_clip = enc.clip_images(views)
    text_clip = enc.clip_texts([s["ev"]["query_text"] for s in ok])
    ref_clip = np.full((len(ok), view_clip.shape[1]), np.nan)
    if ref_idx:
        ref_clip[ref_idx] = enc.clip_images([refs[i] for i in ref_idx])
    view_dino = ref_dino = None
    if enc.dino is not None:
        view_dino = enc.dino_images(views)
        ref_dino = np.full_like(view_dino, np.nan)
        if ref_idx:
            ref_dino[ref_idx] = enc.dino_images([refs[i] for i in ref_idx])

    rows = []
    for i, s in enumerate(ok):
        ev = s["ev"]
        has_ref = refs[i] is not None
        bg_pixels = np.asarray(views[i])[bg_masks[i]]
        pal_de = None
        if has_ref:
            pal_de = palette_distance(palette(bg_pixels, seed=args.seed),
                                      palette(np.asarray(refs[i])[ref_bg[i]], seed=args.seed))
        rows.append({
            "sample_id": ev["sample_id"], "condition": ev["condition"], "product_id": ev["product_id"],
            "query_id": ev["query_id"], "status": s["status"],
            "reference_image_id": (ev["reference"] or {}).get("image_id") if ev["condition"] != "G0" else None,
            "same_reference_G1_G2": ev["same_reference_G1_G2"],
            "reference_cleaning_applied": (ev.get("reference_cleaning") or {}).get("applied"),
            "adapter_scale": (ev.get("settings") or {}).get("adapter_scale"),
            "prompt_preset": (ev.get("settings") or {}).get("prompt_preset"),
            "clip_t": float(view_clip[i] @ text_clip[i]),
            "ref_clip": float(view_clip[i] @ ref_clip[i]) if has_ref else None,
            "ref_dino": float(view_dino[i] @ ref_dino[i]) if (has_ref and view_dino is not None) else None,
            "palette_de": pal_de,
            "product_diff": s["meta"].get("opaque_product_max_abs_diff"),
        })

    out_dir = args.run
    with (out_dir / "auto_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    rng = np.random.default_rng(args.seed)
    table = {(r["product_id"], r["query_id"], r["condition"]): r for r in rows}
    pairs = sorted({(r["product_id"], r["query_id"]) for r in rows})
    per_condition = {}
    for cond in [c for c in ("G0", "G1", "G2", "G2_B0") if any(r["condition"] == c for r in rows)]:
        cr = [r for r in rows if r["condition"] == cond]
        per_condition[cond] = {"n": len(cr), **{
            m: (float(np.mean([r[m] for r in cr if r[m] is not None]))
                if any(r[m] is not None for r in cr) else None) for m in METRICS}}
    comparisons = {}
    for a, b, label in (("G2", "G1", "G2-G1"), ("G2", "G0", "G2-G0"), ("G1", "G0", "G1-G0"),
                        ("G2", "G2_B0", "G2-G2_B0")):
        comparisons[label] = {}
        for m in METRICS:
            diffs = [table[(pp, qq, a)][m] - table[(pp, qq, b)][m]
                     for pp, qq in pairs if (pp, qq, a) in table and (pp, qq, b) in table
                     and table[(pp, qq, a)][m] is not None and table[(pp, qq, b)][m] is not None]
            comparisons[label][m] = paired_stats(diffs, args.bootstrap, rng)
    diff_ref = {m: paired_stats([table[(pp, qq, "G2")][m] - table[(pp, qq, "G1")][m]
                                 for pp, qq in pairs if (pp, qq, "G2") in table and (pp, qq, "G1") in table
                                 and not table[(pp, qq, "G2")]["same_reference_G1_G2"]
                                 and table[(pp, qq, "G2")][m] is not None and table[(pp, qq, "G1")][m] is not None],
                                args.bootstrap, rng) for m in METRICS}
    comparisons["G2-G1 (different references only)"] = diff_ref

    statuses = {}
    for s in samples:
        statuses[s["status"]] = statuses.get(s["status"], 0) + 1
    is_mock = any(s["status"] == "CPU_MOCK" for s in ok)
    summary = {
        "schema_version": "1.0.0",
        "status": "CPU_MOCK" if is_mock else "REAL",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "encoders": {"clip": args.clip_model, "dino": args.dino_model, "device": device},
        "sample_status_counts": statuses,
        "failed_samples": [s["ev"]["sample_id"] for s in samples if s not in ok],
        "pairs": len(pairs),
        "same_reference_pairs": sum(table[(pp, qq, "G2")]["same_reference_G1_G2"] for pp, qq in pairs
                                    if (pp, qq, "G2") in table),
        "direction": {m: ("higher is better/closer" if HIGHER_IS_BETTER[m] else "lower is closer") for m in METRICS},
        "product_diff_max": max((r["product_diff"] for r in rows if r["product_diff"] is not None), default=None),
        "per_condition_mean": per_condition,
        "paired_comparisons": comparisons,
        "notes": [
            "Background view = generated image with the product (keep_mask) filled grey 127.",
            "Reference ads: their own product (reference_mask.png) is filled grey 127 and excluded from the palette.",
            "G2-G2_B0: final settings (crop cleaning, IP 0.45, clean_neg) minus pre-improvement baseline (off, IP 0.3, default), same LoRA reference.",
            "G0 reference metrics use the G2 reference of the same (product, query): a no-IP-Adapter baseline.",
            "Key retrieval effect on generation = clip_t G2-G1; ref_* G1 vs G2 are expected to be similar.",
            "p_perm: two-sided sign-flip permutation test on paired differences; ci95: paired bootstrap percentile.",
        ],
    }
    (out_dir / "auto_metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"status={summary['status']} samples={len(ok)} pairs={len(pairs)} same_ref={summary['same_reference_pairs']}")
    for cond, v in per_condition.items():
        print(f"  {cond}: " + "  ".join(f"{m}={v[m]:.4f}" if v[m] is not None else f"{m}=NA" for m in METRICS))
    for m in METRICS:
        c = comparisons["G2-G1"][m]
        print(f"  G2-G1 {m}: delta={c['delta']} ci95={c['ci95']} p={c['p_perm']}")
    print(f"→ {out_dir}/auto_metrics.csv, auto_metrics_summary.json")


if __name__ == "__main__":
    main()
