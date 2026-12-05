"""Twenty tiny synthetic images, never actual CLIP training/evaluation evidence."""

from datetime import datetime, timezone
from pathlib import Path
import json
from PIL import Image, ImageDraw
from adstyle.utils.artifacts import sha256
from adstyle.caption.schema import STYLE_FIELDS


def make_fixture(output, root):
    output = Path(output)
    root = Path(root).resolve()
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    splits = output / "splits"
    splits.mkdir()
    manifests = []
    captions = []
    for i in range(20):
        path = images / f"{i:03d}.png"
        im = Image.new("RGB", (32, 32), (i * 11 % 256, i * 29 % 256, i * 47 % 256))
        ImageDraw.Draw(im).rectangle(
            (i % 8, 5, 20 + i % 8, 26), outline="white", width=2
        )
        im.save(path)
        iid = f"bg60k/mock-{i:03d}"
        manifests.append(
            {
                "schema_version": "1.0.0",
                "is_mock": True,
                "dataset_id": "bg60k",
                "image_id": iid,
                "image_path": path.resolve().relative_to(root).as_posix(),
                "mask_path": None,
                "category": ["bottle", "shoe"][i % 2],
                "zip_source": "synthetic-fixture",
                "zip_member": path.name,
                "width": 32,
                "height": 32,
                "sha256": sha256(path),
                "phash": f"{i:016x}",
                "duplicate_group_id": f"fixture-{i}",
                "status": "valid",
                "exclusion_reason": None,
                "mask_polarity": "unknown",
            }
        )
        captions.append(
            {
                "schema_version": "1.0.0",
                "is_mock": True,
                "image_id": iid,
                **{key: "synthetic studio fixture" for key in STYLE_FIELDS},
                "style_caption_en": f"Geometric studio, hue {i}, soft light",
                "model_id": "mock/background-style-v1",
                "model_revision": "mock-v1",
                "caption_prompt_version": "fixture-v1",
                "timestamp": "2026-11-11T00:00:00+00:00",
                "status": "valid",
                "error_reason": None,
            }
        )

    def jsonl(path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    manifest = output / "manifest.jsonl"
    caps = output / "captions.jsonl"
    jsonl(manifest, manifests)
    jsonl(caps, captions)
    for name, subset in [
        ("train", manifests[:12]),
        ("val", manifests[12:14]),
        ("test", manifests[14:]),
    ]:
        jsonl(
            splits / f"{name}.jsonl",
            [
                {
                    "schema_version": "1.0.0",
                    "is_mock": True,
                    "image_id": r["image_id"],
                    "duplicate_group_id": r["duplicate_group_id"],
                    "split": name,
                    "seed": 42,
                    "manifest_sha256": sha256(manifest),
                    "captions_sha256": sha256(caps),
                }
                for r in subset
            ],
        )
    return manifest, caps, splits
