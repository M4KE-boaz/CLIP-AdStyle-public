"""Fail-closed manifest/caption/split join. No silent skipping in training."""

from pathlib import Path
from collections import defaultdict
import random
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from adstyle.caption.schema import validate_caption
from adstyle.data.contracts import data_version, bare_id
from adstyle.data.split import _valid_manifest, validate_splits
from adstyle.utils.artifacts import (
    ROOT,
    read_jsonl,
    sha256,
    safe_image_path,
    object_hash,
)


class StyleDataset(Dataset):
    def __init__(
        self, manifest, captions, splits, split, *, root=ROOT, allow_mock=False
    ):
        if split not in ("train", "val", "test"):
            raise ValueError("unsupported split")
        self.root = Path(root).resolve()
        self.split = split
        manifests = read_jsonl(manifest, "image_id")
        caption_rows = read_jsonl(captions, "image_id")
        self.schema_version = data_version(manifests)
        if data_version(caption_rows) != self.schema_version:
            raise ValueError("manifest/caption schema version mismatch")
        by_id = {row["image_id"]: row for row in manifests}
        caps = {row["image_id"]: row for row in caption_rows}
        eligible_ids = {
            row["image_id"] for row in manifests if row.get("status") == "valid"
        }
        if set(caps) != eligible_ids:
            raise ValueError("caption/valid-manifest IDs must match exactly")
        paths = {
            name: Path(splits) / f"{name}.jsonl" for name in ("train", "val", "test")
        }
        records = []
        mh, ch = sha256(manifest), sha256(captions)
        for name, path in paths.items():
            rows = read_jsonl(path, "image_id")
            for row in rows:
                if (
                    row.get("schema_version") != self.schema_version
                    or row.get("split") != name
                    or type(row.get("seed")) is not int
                    or type(row.get("is_mock")) is not bool
                    or row.get("manifest_sha256") != mh
                    or row.get("captions_sha256") != ch
                ):
                    raise ValueError("split provenance/schema mismatch")
            records.extend(rows)
        errors = validate_splits(records, manifests)
        if errors:
            raise ValueError("; ".join(errors))
        if {row["image_id"] for row in records} != eligible_ids:
            raise ValueError("split coverage must include every valid manifest ID")
        self.rows = []
        # Check all assigned rows, including held-out inputs, before any training.
        for record in records:
            row = by_id[record["image_id"]]
            cap = caps.get(row["image_id"])
            if not _valid_manifest(row) or row["status"] != "valid":
                raise ValueError("malformed/excluded manifest row")
            if cap is None or validate_caption(cap) or cap["status"] != "valid":
                raise ValueError("missing/invalid caption")
            if not row["is_mock"] == cap["is_mock"] == record["is_mock"]:
                raise ValueError("mock provenance mismatch")
            if row["is_mock"] and not allow_mock:
                raise ValueError("mock inputs require explicit allow_mock")
            path = safe_image_path(row["image_path"], self.root)
            if not row["is_mock"] and path.stem != bare_id(
                row["image_id"], self.schema_version
            ):
                raise ValueError("image ID must equal filename stem: " + row["image_id"])
            if sha256(path) != row["sha256"]:
                raise ValueError("image checksum mismatch: " + row["image_id"])
            try:
                with Image.open(path) as im:
                    if ImageOps.exif_transpose(im).size != (
                        row["width"],
                        row["height"],
                    ):
                        raise ValueError("image dimensions mismatch")
                    im.load()
            except (OSError, SyntaxError) as exc:
                raise ValueError("malformed image: " + str(path)) from exc
            if record["split"] == split:
                self.rows.append({**row, "style_caption_en": cap["style_caption_en"]})
        self.rows.sort(key=lambda row: row["image_id"])
        if not self.rows:
            raise ValueError("empty selected split")
        self.is_mock = any(row["is_mock"] for row in self.rows)
        if len({r["is_mock"] for r in self.rows}) != 1:
            raise ValueError("mixed real/mock split")
        self.provenance = {
            "manifest_sha256": mh,
            "captions_sha256": ch,
            "split_sha256": sha256(paths[split]),
            "all_splits_sha256": object_hash({k: sha256(v) for k, v in paths.items()}),
        }

    def __len__(self):
        return len(self.rows)

    def limit_train(self, count, seed=42):
        """Select whole train groups for a bounded pilot; never move held-out rows."""
        if self.split != "train" or type(count) is not int or count < 2:
            raise ValueError("train-limit requires train split and >=2 rows")
        groups = defaultdict(list)
        for row in self.rows:
            groups[row["duplicate_group_id"]].append(row)
        keys = sorted(groups)
        random.Random(seed).shuffle(keys)
        selected = []
        for key in keys:
            if len(selected) + len(groups[key]) <= count:
                selected.extend(groups[key])
        if len(selected) < 2:
            raise ValueError("no full duplicate groups fit train-limit")
        self.rows = sorted(selected, key=lambda row: row["image_id"])
        self.provenance["train_selection_sha256"] = object_hash(
            [r["image_id"] for r in self.rows]
        )

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(safe_image_path(row["image_path"], self.root)) as im:
            image = ImageOps.exif_transpose(im).convert("RGB").copy()
        return {**row, "image": image}


def collate_items(items):
    """Keep PIL CPU preprocessing separate from accelerator execution."""
    return items


def make_loader(
    dataset, batch_size=8, *, shuffle=False, generator=None, drop_last=False
):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        drop_last=drop_last,
        collate_fn=collate_items,
    )
