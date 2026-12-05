"""Audited extraction and manifest construction. Does not download data."""

import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import warnings
import zipfile

import numpy as np
from PIL import Image, ImageOps

from .inspect_archives import inspect_archive, safe_member_path

REPO_ROOT = Path(__file__).resolve().parents[3]
from adstyle.data.contracts import DATA_VERSIONS, valid_id, bare_id

SCHEMA_VERSION = "1.0.0"


def repo_path(path):
    """Return lexical relative path, rejecting escapes and symlink components."""
    path = Path(path)
    absolute = path if path.is_absolute() else REPO_ROOT / path
    if ".." in absolute.parts:
        raise ValueError("parent traversal is not allowed")
    relative = absolute.relative_to(REPO_ROOT)
    cursor = REPO_ROOT
    for component in relative.parts:
        cursor = cursor / component
        if cursor.is_symlink():
            raise ValueError(f"symlink path is not allowed: {cursor}")
    return relative.as_posix()


def _write_bytes_preserving(path, content):
    path = Path(path)
    repo_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(content)
    except FileExistsError:
        if path.read_bytes() != content:
            raise FileExistsError(
                f"refusing to overwrite existing file: {path}"
            ) from None


@lru_cache(maxsize=1)
def _dct_basis():
    x = np.arange(32, dtype=np.float64)
    k = np.arange(8, dtype=np.float64)[:, None]
    return np.cos(np.pi * (2 * x + 1) * k / 64)


def phash(image):
    """Custom numpy-dct-v1: 64-bit hash, DC excluded from median threshold.

    The unnormalized cosine basis is part of this versioned algorithm. These
    values do not claim bitwise parity with scipy/imagehash implementations.
    """
    pixels = np.asarray(
        image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64
    )
    basis = _dct_basis()
    coefficients = basis @ pixels @ basis.T
    bits = coefficients > np.median(coefficients.flatten()[1:])
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def load_metadata(path, format_name, schema_version="1.0.0"):
    if path is None:
        return {}
    if format_name not in {"csv", "json"}:
        raise ValueError(
            "metadata format unverified: inspect actual bg60k_info.txt first; specify normalized csv/json"
        )
    path = Path(path)
    if format_name == "csv":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or set(reader.fieldnames) != {
                "image_id",
                "category",
            }:
                raise ValueError(
                    "metadata CSV must have exactly image_id,category columns"
                )
            pairs = [(row["image_id"], row["category"] or None) for row in reader]
    else:

        class ObjectPairs(list):
            pass

        pairs = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=ObjectPairs
        )
        if not isinstance(pairs, ObjectPairs):
            raise ValueError("metadata JSON must be an image_id to category object")
    result = {}
    for image_id, category in pairs:
        if not valid_id(image_id, schema_version):
            raise ValueError("metadata IDs must match selected data schema version")
        if category is not None and not isinstance(category, str):
            raise ValueError("metadata category must be string or null")
        key = "bg60k/" + image_id if schema_version == "2.0.0" else image_id
        if key in result:
            raise ValueError(f"duplicate metadata ID: {image_id}")
        result[key] = category
    return result


def _archive_members(paths):
    members = []
    reports = []
    for path in sorted(map(Path, paths), key=str):
        if path.is_dir():
            repo_path(path)
            entries = []
            total = 0
            for item in sorted(path.rglob("*")):
                if item.is_symlink():
                    raise ValueError("symlink in image directory")
                if not item.is_file() or item.suffix.lower() != ".png":
                    continue
                size = item.stat().st_size
                total += size
                if (
                    size > 256 * 1024**2
                    or total > 30 * 1024**3
                    or len(entries) >= 100_000
                ):
                    raise ValueError("image directory size/entry limit")
                relative = item.relative_to(path).as_posix()
                safe_member_path(relative)
                repo_path(item)
                image_id = "bg60k/" + item.stem
                members.append((image_id, path, relative))
                entries.append({"path": relative, "image_id": image_id})
            reports.append(
                {
                    "source": str(path),
                    "source_kind": "existing_directory",
                    "status": "valid",
                    "entries": entries,
                    "png_count": len(entries),
                }
            )
            continue
        report = inspect_archive(path)
        reports.append(report)
        if report["status"] != "valid":
            raise ValueError(f'archive rejected: {path}: {report["errors"]}')
        for entry in report["entries"]:
            if entry["image_id"]:
                members.append((entry["image_id"], path, entry["path"]))
    return members, reports


def _read_member(source, member):
    if source.is_dir():
        target = source / str(safe_member_path(member))
        repo_path(target)
        return target.read_bytes()
    with zipfile.ZipFile(source) as handle:
        return handle.read(member)


def _group_rows(rows, threshold, series_groups):
    """Union SHA, pHash candidates, and explicit series using a Hamming BK tree."""
    valid = [row for row in rows if row["status"] == "valid"]
    parent = list(range(len(valid)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(b)] = find(a)

    sha_seen, series_seen = {}, {}
    tree = None
    for i, row in enumerate(valid):
        digest = row["sha256"]
        if digest in sha_seen:
            union(i, sha_seen[digest])
        sha_seen[digest] = i
        series = series_groups.get(row["image_id"])
        if series is not None:
            if series in series_seen:
                union(i, series_seen[series])
            series_seen[series] = i
        value = int(row["phash"], 16)
        if tree is None:
            tree = (value, i, {})
            continue
        pending = [tree]
        while pending:
            candidate, j, children = pending.pop()
            distance = (value ^ candidate).bit_count()
            if distance <= threshold:
                union(i, j)
            pending.extend(
                child
                for edge, child in children.items()
                if distance - threshold <= edge <= distance + threshold
            )
        node = tree
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance not in node[2]:
                node[2][distance] = (value, i, {})
                break
            node = node[2][distance]
    groups = {}
    for i, row in enumerate(valid):
        groups.setdefault(find(i), []).append(row)
    for values in groups.values():
        members = "\n".join(sorted(row["image_id"] for row in values))
        group = "group/" + hashlib.sha256(members.encode()).hexdigest()[:16]
        for row in values:
            row["duplicate_group_id"] = group


def build_manifest(
    image_zips,
    output,
    extract_dir,
    mask_zips=None,
    metadata_path=None,
    metadata_format=None,
    is_mock=False,
    *,
    phash_threshold=4,
    min_side=8,
    max_pixels=40_000_000,
    exclusions=None,
    series_groups=None,
    schema_version="1.0.0",
):
    """Create one row per ID. Duplicate IDs are excluded, never overwritten.

    Source archive paths may be external; extracted paths/output must stay in repo.
    Real bg60k_info.txt parsing is intentionally blocked until its format is reviewed.
    """
    if schema_version not in DATA_VERSIONS:
        raise ValueError("unsupported manifest version")
    if schema_version == "2.0.0" and Path(output).exists():
        raise FileExistsError("v2 manifest output must be new")
    if not 0 <= phash_threshold <= 64:
        raise ValueError("phash_threshold must be between 0 and 64")
    if min_side < 1 or max_pixels < 1:
        raise ValueError("image limits must be positive")
    if not image_zips:
        raise ValueError("at least one image ZIP is required")
    extract_dir, output = Path(extract_dir), Path(output)
    repo_path(extract_dir)
    repo_path(output)
    report_output = Path(str(output) + ".report.json")
    repo_path(report_output)
    input_paths = [*image_zips, *(mask_zips or [])]
    if metadata_path is not None:
        input_paths.append(metadata_path)
    if {output.resolve(), report_output.resolve()} & {
        Path(p).resolve() for p in input_paths
    }:
        raise ValueError("manifest outputs must not overwrite an input artifact")
    metadata = load_metadata(metadata_path, metadata_format, schema_version)
    images, image_reports = _archive_members(image_zips)
    masks, mask_reports = _archive_members(mask_zips or [])
    images_by_id, masks_by_id = {}, {}
    for item in images:
        images_by_id.setdefault(item[0], []).append(item)
    for item in masks:
        masks_by_id.setdefault(item[0], []).append(item)
    exclusions = exclusions or {}
    series_groups = series_groups or {}
    if schema_version == "2.0.0":
        for mapping in (exclusions, series_groups):
            if not isinstance(mapping, dict) or any(
                not valid_id(k, schema_version) for k in mapping
            ):
                raise ValueError("v2 mapping IDs must be extension-free strings")
        exclusions = {"bg60k/" + k: v for k, v in exclusions.items()}
        series_groups = {"bg60k/" + k: v for k, v in series_groups.items()}
    for name, mapping in [("exclusions", exclusions), ("series_groups", series_groups)]:
        if not isinstance(mapping, dict) or any(
            not isinstance(k, str)
            or not k.startswith("bg60k/")
            or not isinstance(v, str)
            or not v.strip()
            for k, v in mapping.items()
        ):
            raise ValueError(f"{name} must map bg60k IDs to nonempty strings")
    rows = []
    for image_id in sorted(images_by_id):
        variants = images_by_id[image_id]
        _, source, member = variants[0]
        safe = safe_member_path(member)
        # Source-path hash avoids colliding archive basenames without assuming ZIP ID ranges.
        source_key = (
            source.stem
            + "-"
            + hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:8]
        )
        image_target = extract_dir / "images" / source_key / str(safe)
        if source.is_dir():
            image_target = source / str(safe)
        row = dict(
            schema_version=SCHEMA_VERSION,
            is_mock=bool(is_mock),
            dataset_id="bg60k",
            image_id=image_id,
            image_path=repo_path(image_target),
            mask_path=None,
            category=metadata.get(image_id),
            zip_source=str(source),
            zip_member=member,
            width=None,
            height=None,
            sha256=None,
            phash=None,
            duplicate_group_id=None,
            status="valid",
            exclusion_reason=None,
            mask_polarity="unknown",
            mask_status="missing",
        )
        reason = "duplicate_image_id" if len(variants) > 1 else exclusions.get(image_id)
        if reason:
            row.update(status="excluded", exclusion_reason=reason)
            rows.append(row)
            continue
        try:
            content = _read_member(source, member)
            row["sha256"] = hashlib.sha256(content).hexdigest()
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(content)) as image:
                    width, height = image.size
                    if min(width, height) < min_side or width * height > max_pixels:
                        raise ValueError(f"image_size_out_of_bounds: {width}x{height}")
                    image.load()
                    image = ImageOps.exif_transpose(image)
                    row["width"], row["height"] = image.size
                    row["phash"] = phash(image)
        except (
            OSError,
            ValueError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as exc:
            row.update(
                status="excluded",
                exclusion_reason=f"invalid_image: {type(exc).__name__}: {exc}",
            )
            rows.append(row)
            continue
        _write_bytes_preserving(image_target, content)
        mask_variants = masks_by_id.get(image_id, [])
        if len(mask_variants) > 1:
            row["mask_status"] = "duplicate_id"
        elif mask_variants:
            _, mask_source, mask_member = mask_variants[0]
            mask_key = (
                mask_source.stem
                + "-"
                + hashlib.sha256(str(mask_source.resolve()).encode()).hexdigest()[:8]
            )
            mask_target = (
                extract_dir / "masks" / mask_key / str(safe_member_path(mask_member))
            )
            if mask_source.is_dir():
                mask_target = mask_source / str(safe_member_path(mask_member))
            mask_content = _read_member(mask_source, mask_member)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(io.BytesIO(mask_content)) as image:
                        if image.width * image.height > max_pixels:
                            raise ValueError("mask_size_out_of_bounds")
                        image.load()
                        mask_size = image.size
                _write_bytes_preserving(mask_target, mask_content)
                row["mask_path"] = repo_path(mask_target)
                row["mask_status"] = (
                    "unverified"
                    if mask_size == (row["width"], row["height"])
                    else "size_mismatch"
                )
            except (
                OSError,
                ValueError,
                Image.DecompressionBombError,
                Image.DecompressionBombWarning,
            ) as exc:
                # File conflicts must not be silently treated as corrupt masks.
                if isinstance(exc, FileExistsError):
                    raise
                row["mask_status"] = "invalid"
        rows.append(row)
    _group_rows(rows, phash_threshold, series_groups or {})
    if schema_version == "2.0.0":
        rows = [
            {
                **r,
                "schema_version": schema_version,
                "image_id": bare_id(r["image_id"], "1.0.0"),
            }
            for r in rows
        ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    report = dict(
        schema_version=schema_version,
        is_mock=bool(is_mock),
        rows=len(rows),
        valid=sum(row["status"] == "valid" for row in rows),
        excluded=sum(row["status"] == "excluded" for row in rows),
        missing_metadata=sum(row["category"] is None for row in rows),
        unique_groups=len(
            {r["duplicate_group_id"] for r in rows if r["status"] == "valid"}
        ),
        phash_threshold=phash_threshold,
        phash_is_candidate_only=True,
        phash_algorithm="numpy-dct-v1",
        grouping="SHA-256 + DCT pHash Hamming candidates + explicit series",
        preprocess="full_image",
        metadata_format=metadata_format,
        actual_bg60k_metadata_format="NOT_VERIFIED",
        duplicate_ids={
            k: [f"{s}:{m}" for _, s, m in v]
            for k, v in images_by_id.items()
            if len(v) > 1
        },
        archive_reports=image_reports,
        mask_archive_reports=mask_reports,
    )
    report_output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return rows
