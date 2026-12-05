#!/usr/bin/env python3
"""Export CLIP training pairs: manifest ⋈ captions, keeping ONLY real valid captions.

Error records, mock records, schema-invalid rows, excluded manifest rows and rows with
missing images are dropped and counted. Output rows carry image_path + caption + IDs.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.caption_v2.schema import STYLE_FIELDS, is_trainable, validate_caption  # noqa: E402


def export_pairs(manifest_path, captions_path, output_path, root):
    manifest = {}
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            manifest[row["image_id"]] = row
    kept, dropped, seen = [], Counter(), set()
    for line in Path(captions_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        image_id = record.get("image_id")
        row = manifest.get(image_id)
        if image_id in seen:
            dropped["duplicate_image_id"] += 1
            continue
        seen.add(image_id)
        if validate_caption(record):
            dropped["schema_invalid"] += 1
        elif record["is_mock"]:
            dropped["mock"] += 1
        elif record["status"] != "valid":
            dropped["caption_error"] += 1
        elif row is None:
            dropped["missing_manifest_row"] += 1
        elif row.get("status") != "valid":
            dropped["excluded_manifest_row"] += 1
        elif not (Path(root) / row["image_path"]).is_file():
            dropped["missing_image_file"] += 1
        else:
            assert is_trainable(record)
            kept.append({"image_id": image_id, "image_path": row["image_path"],
                         "category": row.get("category"), "duplicate_group_id": row.get("duplicate_group_id"),
                         **{f: record[f] for f in STYLE_FIELDS},
                         "schema_version": record["schema_version"], "model_id": record["model_id"],
                         "model_revision": record["model_revision"],
                         "caption_prompt_version": record["caption_prompt_version"]})
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    return {"kept": len(kept), "dropped": dict(dropped), "output": str(output_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(json.dumps(export_pairs(args.manifest, args.captions, args.output, args.root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
