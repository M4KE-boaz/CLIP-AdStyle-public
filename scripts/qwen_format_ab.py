#!/usr/bin/env python3
"""A/B: (A) style sentence only vs (B) five-field JSON, same images/model/decoding.

Each image is run one at a time (batch 1) in both modes so per-image wall time is
comparable. Outputs raw replies, parse status, latency and generated-token counts.
Results are REAL Qwen outputs but are NOT written in the caption contract file; the
five-field contract is unchanged regardless of the comparison outcome.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.caption_v2.qwen_captioner import (  # noqa: E402
    PROMPT_VERSION, QwenCaptioner, _input_rows, _latency_summary, parse_model_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--allow-real", action="store_true", required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--fields-mode", default="fields", choices=["fields", "fields_caption_first"],
                        help="Prompt variant for the five-field arm (B)")
    args = parser.parse_args()
    rows = _input_rows(args.manifest, args.root.resolve())[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = QwenCaptioner(revision=args.revision, allow_real=True, mode=args.fields_mode)
    fields.warmup()
    sentence = QwenCaptioner(revision=args.revision, allow_real=True, mode="sentence")
    # Share loaded weights; only the prompt differs.
    sentence._model, sentence._processor, sentence._torch = fields._model, fields._processor, fields._torch
    records, summary = [], {}
    for mode, backend in (("A_sentence", sentence), ("B_fields", fields)):
        backend.generate_text([rows[0][1]])  # warm CUDA kernels; excluded from timing
        backend._generated_tokens.clear()
        backend._input_tokens.clear()
        times, ok = [], 0
        for row, path in rows:
            tick = time.perf_counter()
            text = backend.generate_text([path])[0]
            elapsed = time.perf_counter() - tick
            times.append(elapsed)
            parsed, error = None, None
            if mode == "B_fields":
                try:
                    parsed = parse_model_json(text)
                except ValueError as exc:
                    error = str(exc)
            else:
                text = " ".join(text.split())
                if not text or text.lstrip().startswith("{"):
                    error = "empty or non-sentence reply"
            ok += error is None
            caption = parsed["style_caption_en"] if parsed else (text if mode == "A_sentence" else None)
            records.append({"mode": mode, "image_id": row["image_id"], "seconds": elapsed,
                            "generated_tokens": backend._generated_tokens[-1],
                            "raw": text, "parsed": parsed, "caption": caption,
                            "caption_words": len(caption.split()) if caption else None,
                            "error": error})
        words = [r["caption_words"] for r in records if r["mode"] == mode and r["caption_words"]]
        summary[mode] = {"n": len(rows), "format_success": ok, "latency": _latency_summary(times),
                         "generated_tokens_mean": statistics.fmean(backend._generated_tokens),
                         "caption_words_mean": statistics.fmean(words) if words else None}
    out = args.output_dir / "qwen_format_ab.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    report = {"timestamp": datetime.now(timezone.utc).isoformat(), "model_revision": args.revision,
              "caption_prompt_version": PROMPT_VERSION, "batch_size": 1, "decoding": "greedy",
              "manifest": str(args.manifest), "image_ids": [r["image_id"] for r, _ in rows],
              "fields_mode": args.fields_mode, "summary": summary, "gpu": fields.stats().get("gpu_name"),
              "note": "Accuracy must be judged by visual review; this file only measures speed/format."}
    (args.output_dir / "qwen_format_ab_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
