#!/usr/bin/env python3
"""SUPPLEMENTARY sentence-only style captions (not the bg60k-style-v2 contract file).

Motivation (results/qwen/ab): on the same 10 images, a sentence-only prompt produced
more specific background sentences with fewer product mentions and ~2.8x fewer
generated tokens than the five-field JSON prompt. This script writes those sentences
to a separate JSONL so the CLIP owner can compare; the five-field file is unchanged.

Output rows: schema_version="bg60k-style-sentence-v1", image_id, style_caption_en,
is_mock=false, model_id, model_revision, caption_prompt_version, timestamp, status,
error_reason. Resumable: image_ids already present with status=valid are skipped.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.caption_v2.qwen_captioner import QwenCaptioner, _input_rows  # noqa: E402

SCHEMA = "bg60k-style-sentence-v1"
PROMPT_VERSION = "background-sentence-v1"


def clean_sentence(text):
    text = " ".join(text.split()).strip().strip('"')
    if not text or text.startswith("{") or len(text.split()) < 5:
        raise ValueError(f"not a sentence: {text[:120]!r}")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--allow-real", action="store_true", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    rows = _input_rows(args.manifest, args.root.resolve())
    done = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("schema_version") != SCHEMA or record.get("model_revision") != args.revision \
                    or record.get("caption_prompt_version") != PROMPT_VERSION:
                raise SystemExit("existing output has different schema/revision/prompt; use a new path")
            done[record["image_id"]] = record["status"]
    pending = [(r, p) for r, p in rows if done.get(r["image_id"]) != "valid"]
    backend = QwenCaptioner(revision=args.revision, allow_real=True, mode="sentence",
                            max_new_tokens=args.max_new_tokens)
    backend.warmup()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started, failed = time.perf_counter(), 0
    with args.output.open("a", encoding="utf-8") as stream:
        for start in range(0, len(pending), args.batch_size):
            chunk = pending[start:start + args.batch_size]
            texts = backend.generate_text([p for _, p in chunk])
            for (row, path), text in zip(chunk, texts):
                status, reason, sentence = "valid", None, None
                try:
                    sentence = clean_sentence(text)
                except ValueError:
                    try:
                        sentence = clean_sentence(backend.generate_text([path], attempt=1)[0])
                    except ValueError as exc:
                        status, reason, sentence = "error", str(exc), "unknown"
                        failed += 1
                stream.write(json.dumps({
                    "schema_version": SCHEMA, "image_id": row["image_id"], "style_caption_en": sentence,
                    "is_mock": False, "model_id": backend.model_id, "model_revision": args.revision,
                    "caption_prompt_version": PROMPT_VERSION,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "status": status, "error_reason": reason}, ensure_ascii=False) + "\n")
            stream.flush()
            if (start // args.batch_size) % 20 == 0:
                done_n = start + len(chunk)
                rate = (time.perf_counter() - started) / done_n
                print(json.dumps({"progress": done_n, "of": len(pending), "failed": failed,
                                  "sec_per_image": round(rate, 3)}), flush=True)
    report = {"written": len(pending), "failed": failed, "elapsed_seconds": time.perf_counter() - started,
              "schema_version": SCHEMA, "caption_prompt_version": PROMPT_VERSION, **backend.stats()}
    Path(str(args.output) + ".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
