#!/usr/bin/env python3
"""Run the full CPU-only data CLI chain on 40 clearly synthetic images."""
import argparse
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import uuid
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def create_fixture(directory, count):
    """Write generated fixtures only; never read or copy a real dataset."""
    rng = np.random.default_rng(20261110)
    directory.mkdir(parents=True, exist_ok=True)
    images, masks = directory / "synthetic_images.zip", directory / "synthetic_masks.zip"
    metadata = directory / "synthetic_metadata.csv"
    with ZipFile(images, "w", compression=ZIP_DEFLATED) as image_zip, \
            ZipFile(masks, "w", compression=ZIP_DEFLATED) as mask_zip, \
            metadata.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("image_id", "category"))
        writer.writeheader()
        for index in range(count):
            stem = f"synthetic-{index:03d}"
            # Coarse random texture yields distinct low-frequency pHash features.
            coarse = rng.integers(0, 256, size=(12, 12, 3), dtype=np.uint8)
            image = Image.fromarray(coarse).resize((96, 96), Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(image)
            x, y = int(rng.integers(20, 55)), int(rng.integers(20, 55))
            draw.rectangle((x, y, x + 18, y + 24), fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
            mask = Image.new("L", (96, 96), 0)
            ImageDraw.Draw(mask).rectangle((x, y, x + 18, y + 24), fill=255)
            for archive, picture, folder in ((image_zip, image, "images"), (mask_zip, mask, "masks")):
                buffer = io.BytesIO()
                picture.save(buffer, format="PNG")
                archive.writestr(f"{folder}/{stem}.png", buffer.getvalue())
            writer.writerow({"image_id": f"bg60k/{stem}", "category": f"synthetic-category-{index % 4}"})
    (directory / "MOCK_ONLY.json").write_text(json.dumps({
        "schema_version": "1.0.0", "is_mock": True, "count": count,
        "source": "Procedural NumPy/Pillow fixture, no BG60K or real product images",
        "known_fixture_mask_polarity": "white_product; real BG60K polarity remains unverified",
    }, indent=2) + "\n", encoding="utf-8")
    return images, masks, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/mock_data"))
    parser.add_argument("--count", type=int, default=40)
    args = parser.parse_args()
    if not 30 <= args.count <= 50:
        parser.error("--count must be 30..50 for this fixture smoke")
    base = (ROOT / args.output_dir).resolve()
    if not base.is_relative_to(ROOT):
        parser.error("--output-dir must stay within this repository")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run = base / run_id
    run.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    images, masks, metadata = create_fixture(run / "fixtures", args.count)
    manifest, captions = run / "manifest.jsonl", run / "captions.mock.jsonl"

    def relative(path):
        return str(path.relative_to(ROOT))

    steps = [
        ("inspect", ["scripts/inspect_bg60k.py", "--images", relative(images), "--output", relative(run / "archive_audit.json")]),
        ("manifest", ["scripts/build_manifest.py", "--images", relative(images), "--masks", relative(masks),
                      "--metadata", relative(metadata), "--metadata-format", "csv", "--output", relative(manifest),
                      "--extract-dir", relative(run / "extracted"), "--mock"]),
        ("masks", ["scripts/audit_masks.py", "--manifest", relative(manifest), "--output-dir", relative(run / "mask_qc"),
                   "--limit", str(args.count)]),
        ("captions", ["scripts/generate_captions.py", "--manifest", relative(manifest), "--output", relative(captions),
                      "--mock-captioner", "--limit", "50", "--qc-output", relative(run / "caption_qc.csv")]),
        ("resume", ["scripts/generate_captions.py", "--manifest", relative(manifest), "--output", relative(captions),
                    "--mock-captioner", "--limit", "50"]),
        ("validate", ["scripts/validate_captions.py", "--input", relative(captions), "--output", relative(run / "caption_validation.json")]),
        ("split", ["scripts/make_splits.py", "--manifest", relative(manifest), "--captions", relative(captions),
                   "--output-dir", relative(run / "splits"), "--seed", "42", "--allow-mock"]),
    ]
    report = {"schema_version": "1.0.0", "is_mock": True, "mode": "CPU_MOCK", "run_id": run_id,
              "run_path": relative(run), "status": "RUNNING", "steps": [], "real_bg60k_qwen": "BLOCKED_NOT_TESTED"}
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for name, arguments in steps:
        command = [sys.executable, *arguments]
        step_start = time.perf_counter()
        result = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True, check=False)
        log_path = run / f"{name}.log"
        log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
        report["steps"].append({"name": name, "command": [".venv/bin/python", *arguments],
                                "exit_code": result.returncode, "seconds": time.perf_counter() - step_start,
                                "log": relative(log_path)})
        print(f"{name}: exit={result.returncode} log={relative(log_path)}")
        if result.returncode:
            report["status"] = "FAIL"
            break
    else:
        manifest_rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        caption_rows = [json.loads(line) for line in captions.read_text().splitlines()]
        split_report = json.loads((run / "splits/split_report.json").read_text())
        good = (len(manifest_rows) == args.count == len(caption_rows)
                and len({row["image_id"] for row in caption_rows}) == args.count
                and all(row["is_mock"] and row["status"] == "valid" for row in manifest_rows + caption_rows)
                and sum(split_report["counts"].values()) == args.count
                and not split_report["leakage_errors"])
        report.update(status="PASS" if good else "FAIL", manifest_rows=len(manifest_rows),
                      caption_rows=len(caption_rows), split_counts=split_report["counts"],
                      group_count=split_report["group_count"], unique_caption_ids=len({row["image_id"] for row in caption_rows}))
    report["seconds"] = time.perf_counter() - started
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    report["max_child_peak_rss_bytes"] = int(rss if sys.platform == "darwin" else rss * 1024)
    report["memory_measurement"] = "OS RUSAGE_CHILDREN ru_maxrss: largest child process peak RSS, not simultaneous total or GPU VRAM"
    report["python"] = sys.version.split()[0]
    report_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    (run / "smoke_report.json").write_text(report_text, encoding="utf-8")
    (base / "latest.json").write_text(report_text, encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "mode", "run_path", "seconds", "max_child_peak_rss_bytes")}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
