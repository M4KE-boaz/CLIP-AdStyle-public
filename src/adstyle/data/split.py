"""Deterministic group-disjoint splits; never train on mock data by default."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import random
import re

from adstyle.caption.schema import validate_caption
from adstyle.data.contracts import DATA_VERSIONS, valid_id, data_version

SCHEMA_VERSION = "1.0.0"
NAMES = ("train", "val", "test")
ROOT = Path(__file__).resolve().parents[3]


def _valid_manifest(row):
    required = {
        "schema_version",
        "is_mock",
        "dataset_id",
        "image_id",
        "image_path",
        "mask_path",
        "category",
        "zip_source",
        "zip_member",
        "width",
        "height",
        "sha256",
        "phash",
        "duplicate_group_id",
        "status",
        "exclusion_reason",
        "mask_polarity",
    }
    if not required <= row.keys():
        return False
    strings = ("image_path", "zip_source", "zip_member", "duplicate_group_id")
    return (
        row["schema_version"] in DATA_VERSIONS
        and type(row["is_mock"]) is bool
        and row["dataset_id"] == "bg60k"
        and valid_id(row["image_id"], row["schema_version"])
        and all(isinstance(row[key], str) and row[key].strip() for key in strings)
        and all(type(row[key]) is int and row[key] > 0 for key in ("width", "height"))
        and all(
            row[key] is None or isinstance(row[key], str)
            for key in ("mask_path", "category")
        )
        and re.fullmatch(r"[a-f0-9]{64}", str(row["sha256"])) is not None
        and re.fullmatch(r"[a-f0-9]{16}", str(row["phash"])) is not None
        and row["exclusion_reason"] is None
        and row["mask_polarity"] in ("unknown", "white_product", "black_product")
    )


def _read_jsonl(path):
    records = []
    seen = set()
    for number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: malformed JSON") from error
        if not isinstance(record, dict) or not isinstance(record.get("image_id"), str):
            raise ValueError(f"{path}:{number}: record requires string image_id")
        image_id = record["image_id"]
        if image_id in seen:
            raise ValueError(f"{path}:{number}: duplicate image_id {image_id}")
        seen.add(image_id)
        records.append(record)
    return records


def _image_path(root, value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("invalid_image_path")
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts or ":" in value:
        raise ValueError("invalid_image_path")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("invalid_image_path")
    if not resolved.is_file():
        raise ValueError("missing_image_file")
    return resolved


def _atomic_text(path, text):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def validate_splits(records, manifest_rows):
    """Return explicit duplicate-ID, group, SHA, and unknown-record failures."""
    errors, ids, groups, hashes = [], set(), {}, {}
    manifest = {row["image_id"]: row for row in manifest_rows}
    for row in records:
        image_id, group, split = (
            row.get(key) for key in ("image_id", "duplicate_group_id", "split")
        )
        if image_id in ids:
            errors.append(f"duplicate image_id: {image_id}")
        ids.add(image_id)
        if split not in NAMES:
            errors.append(f"invalid split: {split}")
        original = manifest.get(image_id)
        if original is None:
            errors.append(f"unknown image_id: {image_id}")
            continue
        if not group or group != original.get("duplicate_group_id"):
            errors.append(f"group mismatch: {image_id}")
        if group in groups and groups[group] != split:
            errors.append(f"group leakage: {group}")
        groups[group] = split
        digest = original.get("sha256")
        if digest:
            if digest in hashes and hashes[digest] != split:
                errors.append(f"SHA leakage: {digest}")
            hashes[digest] = split
    return errors


def make_splits(
    manifest_path,
    captions_path,
    output_dir,
    *,
    root=ROOT,
    seed=42,
    ratios=(0.8, 0.1, 0.1),
    allow_mock=False,
):
    """Write auditable JSONL splits. Existing derived files are atomically replaced."""
    if (
        len(ratios) != 3
        or any(not math.isfinite(r) or r < 0 for r in ratios)
        or not math.isclose(sum(ratios), 1.0, abs_tol=1e-9)
    ):
        raise ValueError("ratios must be three finite nonnegative values summing to 1")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    root = Path(root).resolve()
    manifest_path, captions_path, output_dir = map(
        Path, (manifest_path, captions_path, output_dir)
    )
    rows = _read_jsonl(manifest_path)
    caption_rows = _read_jsonl(captions_path)
    version = data_version(rows)
    if caption_rows and data_version(caption_rows) != version:
        raise ValueError("manifest/caption schema version mismatch; migrate explicitly")
    captions = {row["image_id"]: row for row in caption_rows}
    eligible, exclusions, excluded = [], Counter(), []
    sha_groups = {}
    for row in sorted(rows, key=lambda item: item["image_id"]):
        reason = None
        image_id = row["image_id"]
        caption = captions.get(image_id)
        if row.get("status") != "valid":
            reason = "excluded_manifest"
        elif not _valid_manifest(row):
            reason = "invalid_manifest_contract"
        elif caption is None:
            reason = "missing_caption"
        elif validate_caption(caption) or caption.get("status") != "valid":
            reason = "invalid_caption"
        elif not allow_mock and (row["is_mock"] or caption["is_mock"]):
            reason = "mock_disallowed"
        elif row["is_mock"] != caption["is_mock"]:
            reason = "mock_provenance_mismatch"
        else:
            try:
                _image_path(root, row.get("image_path"))
            except ValueError as error:
                reason = str(error)
        if reason:
            exclusions[reason] += 1
            excluded.append({"image_id": image_id, "reason": reason})
            continue
        digest, group = row["sha256"], row["duplicate_group_id"]
        if digest in sha_groups and sha_groups[digest] != group:
            raise ValueError(
                "SHA appears in different duplicate groups; rebuild manifest groups"
            )
        sha_groups[digest] = group
        eligible.append(row)

    grouped = defaultdict(list)
    for row in eligible:
        grouped[row["duplicate_group_id"]].append(row)
    group_ids = sorted(grouped)
    random.Random(seed).shuffle(group_ids)
    counts = dict.fromkeys(NAMES, 0)
    targets = dict(zip(NAMES, (len(eligible) * ratio for ratio in ratios)))
    active = [name for name, ratio in zip(NAMES, ratios) if ratio > 0]
    assignments = {}
    for position, group_id in enumerate(group_ids):
        empty = [name for name in active if counts[name] == 0]
        remaining = len(group_ids) - position
        choices = empty if remaining <= len(empty) else active
        chosen = max(
            choices, key=lambda name: (targets[name] - counts[name], -NAMES.index(name))
        )
        assignments[group_id] = chosen
        counts[chosen] += len(grouped[group_id])

    provenance = {
        "seed": seed,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "captions_sha256": hashlib.sha256(captions_path.read_bytes()).hexdigest(),
    }
    outputs = {name: [] for name in NAMES}
    categories = {name: Counter() for name in NAMES}
    for row in eligible:
        name = assignments[row["duplicate_group_id"]]
        outputs[name].append(
            {
                "schema_version": version,
                "is_mock": row["is_mock"],
                "image_id": row["image_id"],
                "duplicate_group_id": row["duplicate_group_id"],
                "split": name,
                **provenance,
            }
        )
        categories[name][row.get("category") or "unknown"] += 1
    leakage = validate_splits(
        [row for values in outputs.values() for row in values], rows
    )
    if leakage:
        raise ValueError("; ".join(leakage))
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "CPU_MOCK" if allow_mock else "REAL_INPUTS",
        "is_mock": any(row["is_mock"] for row in eligible),
        "status": "PASS" if eligible else "BLOCKED_NO_ELIGIBLE_ROWS",
        "input_count": len(rows),
        "eligible_count": len(eligible),
        "group_count": len(grouped),
        "counts": counts,
        "exclusions": dict(exclusions),
        "excluded_records": excluded,
        "assignments": dict(sorted(assignments.items())),
        "requested_ratios": dict(zip(NAMES, ratios)),
        "actual_ratios": {
            name: count / len(eligible) if eligible else 0.0
            for name, count in counts.items()
        },
        "category_distribution": {
            name: dict(sorted(values.items())) for name, values in categories.items()
        },
        "stratification": "none; shuffled group assignment, category distribution reported only",
        "algorithm": "sorted groups + Python Random(seed) shuffle + largest row deficit; reserve empty splits",
        "limitations": [
            "Group sizes can prevent requested ratios.",
            "pHash/manual series groups must be audited upstream; no CLIPScore filtering.",
            "At least three distinct groups are needed for three nonempty splits.",
        ],
        "leakage_errors": leakage,
        **provenance,
    }
    if version == "2.0.0" and any(
        (output_dir / f"{name}.jsonl").exists() for name in NAMES
    ):
        raise FileExistsError(
            "v2 splits require a new output directory; existing splits are preserved"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in outputs.items():
        _atomic_text(
            output_dir / f"{name}.jsonl",
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in values),
        )
    _atomic_text(
        output_dir / "split_report.json",
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
    )
    return report
