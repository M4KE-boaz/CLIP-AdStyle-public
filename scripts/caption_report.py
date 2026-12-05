#!/usr/bin/env python3
"""Caption QA artifacts: metrics JSON, failures JSONL, HTML gallery, review CSV, contact sheets.

Metrics are format/length/diversity checks only; visual correctness needs review.
Existing review CSVs are never overwritten (human annotations are preserved).
"""
import argparse
import base64
from collections import Counter
import csv
import html
import io
import json
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.caption_v2.schema import STYLE_FIELDS, is_trainable, validate_caption  # noqa: E402

GENERIC = ("premium", "beautiful", "elegant", "luxurious", "luxury", "stunning", "high-end", "sophisticated")
REVIEW_COLUMNS = ["image_id", "archive", "category", "style_caption_en", "palette_ok", "lighting_ok",
                  "background_ok", "composition_ok", "product_or_brand_leak", "hallucination",
                  "too_generic", "approved", "reviewer", "notes"]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"min": ordered[0], "median": statistics.median(ordered), "mean": statistics.fmean(ordered),
            "p90": ordered[min(len(ordered) - 1, round(0.9 * len(ordered)) - 1)], "max": ordered[-1]}


def archive_of(row):
    match = re.search(r"bg60k_imgs_(\d+)", (row or {}).get("zip_member", ""))
    return f"imgs_{match.group(1)}" if match else "unknown"


def metrics(captions, manifest, tokenizer=None):
    valid = [c for c in captions if not validate_caption(c) and c["status"] == "valid"]
    texts = [c["style_caption_en"] for c in valid]
    words = [len(t.split()) for t in texts]
    out = {"rows": len(captions), "schema_valid": sum(not validate_caption(c) for c in captions),
           "status_valid": len(valid), "status_error": sum(c.get("status") == "error" for c in captions),
           "trainable": sum(is_trainable(c) for c in captions),
           "json_success_rate": len(valid) / len(captions) if captions else None,
           "unique_ids": len({c.get("image_id") for c in captions}) == len(captions),
           "manifest_join_missing": sorted(c["image_id"] for c in captions if c.get("image_id") not in manifest),
           "caption_words": summarize(words),
           "captions_in_20_35_words": sum(20 <= w <= 35 for w in words),
           "duplicate_caption_texts": sum(n - 1 for n in Counter(texts).values() if n > 1),
           "generic_term_captions": sum(any(g in t.lower() for g in GENERIC) for t in texts),
           "unknown_field_values": {f: sum(c[f].strip().lower() == "unknown" for c in valid) for f in STYLE_FIELDS},
           "by_archive": dict(Counter(archive_of(manifest.get(c["image_id"])) for c in captions))}
    bigrams = Counter()
    for t in texts:
        tokens = re.findall(r"[a-z']+", t.lower())
        bigrams.update(zip(tokens, tokens[1:]))
    total = sum(bigrams.values())
    out["distinct_2"] = len(bigrams) / total if total else None
    out["top_bigrams"] = [" ".join(k) for k, _ in bigrams.most_common(15)]
    if tokenizer is not None:
        lengths = [len(tokenizer(t)["input_ids"]) for t in texts]
        out["clip_tokens"] = summarize(lengths)
        out["clip_tokens_over_77"] = sum(n > 77 for n in lengths)
    return out


def thumb_b64(path, size=256):
    from PIL import Image
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((size, size))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=82)
    return base64.b64encode(buffer.getvalue()).decode()


def gallery(captions, manifest, root, path, title):
    cards = []
    for c in captions:
        row = manifest.get(c["image_id"], {})
        image = root / row.get("image_path", "")
        img = f'<img src="data:image/jpeg;base64,{thumb_b64(image)}">' if image.is_file() else "<div>missing image</div>"
        fields = "".join(f"<dt>{f}</dt><dd>{html.escape(c.get(f, ''))}</dd>" for f in STYLE_FIELDS[:-1])
        status = c.get("status")
        cards.append(f'<div class="card {status}">{img}<div><b>{html.escape(c["image_id"])}</b> · '
                     f'{archive_of(row)} · {html.escape(str(row.get("category")))} · {status}'
                     f'<p>{html.escape(c.get("style_caption_en", ""))}</p><dl>{fields}</dl>'
                     f'{"<p class=err>" + html.escape(c.get("error_reason") or "") + "</p>" if status == "error" else ""}</div></div>')
    page = f"""<!doctype html><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:14px system-ui;margin:16px;background:#fafafa;color:#222}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:12px}}
.card{{display:flex;gap:10px;background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px}}.card img{{width:256px;height:256px;object-fit:contain;background:#eee}}
.error{{border-color:#c33}}dt{{font-weight:600;color:#555;font-size:12px}}dd{{margin:0 0 4px 0}}p{{margin:6px 0}}.err{{color:#c33}}</style>
<h1>{html.escape(title)}</h1><p>{len(captions)} records. Qwen pseudo-labels; judge against the image, not the text.</p><div class="grid">{''.join(cards)}</div>"""
    path.write_text(page, encoding="utf-8")


def contact_sheets(captions, manifest, root, out_dir, per_sheet=10, cell=360):
    from PIL import Image, ImageDraw
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for start in range(0, len(captions), per_sheet):
        chunk = captions[start:start + per_sheet]
        cols = 5
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell, rows * (cell + 24)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, c in enumerate(chunk):
            with Image.open(root / manifest[c["image_id"]]["image_path"]) as image:
                image = image.convert("RGB")
                image.thumbnail((cell, cell))
                x, y = (i % cols) * cell, (i // cols) * (cell + 24)
                sheet.paste(image, (x, y + 24))
                draw.text((x + 4, y + 4), f"#{c['image_id']}", fill="black")
        path = out_dir / f"sheet_{start // per_sheet:02d}.jpg"
        sheet.save(path, quality=85)
        paths.append(str(path))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--failures-output", type=Path)
    parser.add_argument("--gallery", type=Path)
    parser.add_argument("--review-csv", type=Path)
    parser.add_argument("--contact-sheets", type=Path)
    parser.add_argument("--clip-tokenizer", help="HF tokenizer id/path for 77-token check (local cache)")
    parser.add_argument("--run-report", type=Path, help="generate_captions .report.json to embed")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = {r["image_id"]: r for r in read_jsonl(args.manifest)}
    captions = read_jsonl(args.captions)
    tokenizer = None
    if args.clip_tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.clip_tokenizer)
    report = metrics(captions, manifest, tokenizer)
    report["captions_file"] = str(args.captions)
    report["manifest_file"] = str(args.manifest)
    if args.run_report:
        report["run"] = json.loads(args.run_report.read_text())
    errors_path = Path(str(args.captions) + ".errors.jsonl")
    attempts = read_jsonl(errors_path) if errors_path.exists() else []
    report["failed_attempts_logged"] = len(attempts)
    if args.failures_output:
        args.failures_output.parent.mkdir(parents=True, exist_ok=True)
        final = {c["image_id"]: c["status"] for c in captions}
        args.failures_output.write_text("".join(
            json.dumps({**a, "final_status": final.get(a["image_id"])}, ensure_ascii=False) + "\n"
            for a in attempts), encoding="utf-8")
    if args.gallery:
        args.gallery.parent.mkdir(parents=True, exist_ok=True)
        gallery(captions, manifest, root, args.gallery, args.captions.name)
    if args.review_csv:
        if args.review_csv.exists():
            print(f"review CSV exists; preserved: {args.review_csv}", file=sys.stderr)
        else:
            args.review_csv.parent.mkdir(parents=True, exist_ok=True)
            with args.review_csv.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, REVIEW_COLUMNS)
                writer.writeheader()
                for c in captions:
                    row = manifest.get(c["image_id"], {})
                    writer.writerow({"image_id": c["image_id"], "archive": archive_of(row),
                                     "category": row.get("category") or "",
                                     "style_caption_en": c.get("style_caption_en", "")})
    if args.contact_sheets:
        report["contact_sheets"] = contact_sheets(captions, manifest, root, args.contact_sheets)
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in ("rows", "status_valid", "status_error", "json_success_rate",
                                              "caption_words", "duplicate_caption_texts")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
