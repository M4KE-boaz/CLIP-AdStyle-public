"""Non-destructive Qwen delivery import and fail-closed CPU preflight."""

from collections import Counter
from pathlib import Path
import json
import re
from PIL import Image, ImageOps
from adstyle.caption.schema import (
    validate_caption,
    STYLE_FIELDS_V2,
)
from adstyle.data.contracts import (
    LATEST,
    DATA_VERSIONS,
    bare_id,
    data_version,
    valid_id,
)
from adstyle.data.split import _valid_manifest, validate_splits
from adstyle.utils.artifacts import (
    ROOT,
    read_jsonl,
    sha256,
    write_json,
    safe_image_path,
    object_hash,
)


def write_jsonl(path, rows):
    Path(path).write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    )


def convert_qwen_v2_record(row):
    """Explicit branch-format bridge; change only the schema tag, never caption content."""
    if row.get("schema_version") != "bg60k-style-v2":
        raise ValueError("qwen-v2 input requires five-field bg60k-style-v2 records")
    converted = {**row, "schema_version": LATEST}
    errors = validate_caption(converted)
    if errors:
        raise ValueError(f"{row.get('image_id')}: {errors}")
    return converted


def import_delivery(
    manifest, captions, output, *, provenance=None, migrate_legacy=False,
    source_format="canonical",
):
    """Write canonical v2 to a NEW directory; source bytes and old splits/index stay intact."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(
            "delivery output must be new; never overwrite source data"
        )
    mr = read_jsonl(manifest, "image_id")
    cr = read_jsonl(captions, "image_id")
    if source_format == "qwen-v2":
        cr = [convert_qwen_v2_record(row) for row in cr]
    elif source_format != "canonical":
        raise ValueError("unsupported source format")
    mv = data_version(mr)
    if mv == "1.0.0" and not migrate_legacy:
        raise ValueError("v1 manifest needs explicit --migrate-legacy")
    for r in mr:
        if r.get("status") == "valid" and not _valid_manifest(r):
            raise ValueError("invalid manifest contract")
        if r.get("status") not in ("valid", "excluded"):
            raise ValueError("invalid manifest status")
    new_manifest = [
        {**r, "schema_version": LATEST, "image_id": bare_id(r["image_id"], mv)}
        for r in mr
    ]
    if len({r["image_id"] for r in new_manifest}) != len(mr):
        raise ValueError("ID collision on manifest migration")
    delivered = []
    legacy_count = 0
    source_versions = set()
    for r in cr:
        version = r.get("schema_version")
        if version is not None and not isinstance(version, str):
            raise ValueError("caption schema_version must be string")
        source_versions.add(version)
        if version in DATA_VERSIONS:
            errors = validate_caption(r)
            if errors:
                raise ValueError(f"{r['image_id']}: {errors}")
            if version == "1.0.0":
                if not migrate_legacy:
                    raise ValueError("v1 captions need explicit --migrate-legacy")
                legacy_count += 1
                # Explicit mechanical mapping, never rewrite the training sentence or invent mood.
                converted = {
                    k: v
                    for k, v in r.items()
                    if k not in ("setting", "background_material", "mood")
                }
                converted["background"] = (
                    f"setting: {r['setting']}; material: {r['background_material']}"
                )
            else:
                converted = dict(r)
            converted.update(
                schema_version=LATEST, image_id=bare_id(r["image_id"], version)
            )
        elif version is None:
            if set(r) != {"image_id", *STYLE_FIELDS_V2}:
                raise ValueError(
                    "raw delivery must contain image_id + exactly five fields; metadata must be explicit, never overwritten"
                )
            if provenance is None:
                raise ValueError(
                    "raw delivery requires Python provenance sidecar (model/revision/prompt/time/is_mock)"
                )
            permitted = {
                "model_id",
                "model_revision",
                "caption_prompt_version",
                "timestamp",
                "is_mock",
            }
            if set(provenance) != permitted:
                raise ValueError("provenance sidecar fields mismatch")
            converted = {
                **r,
                **provenance,
                "schema_version": LATEST,
                "status": "valid",
                "error_reason": None,
            }
        else:
            raise ValueError("unsupported caption version")
        errors = validate_caption(converted)
        if errors:
            raise ValueError(f"{r['image_id']}: {errors}")
        delivered.append(converted)
    if len(source_versions) != 1:
        raise ValueError(
            "mixed delivery schema versions; split files or migrate separately"
        )
    ids = [r["image_id"] for r in delivered]
    if len(set(ids)) != len(ids):
        raise ValueError("ID collision on caption migration")
    manifest_ids = {r["image_id"] for r in new_manifest if r["status"] == "valid"}
    if set(ids) != manifest_ids:
        raise ValueError(
            f"caption/valid-manifest IDs differ: missing={sorted(manifest_ids-set(ids))[:20]}, extra={sorted(set(ids)-manifest_ids)[:20]}"
        )
    by_id = {r["image_id"]: r for r in new_manifest}
    if any(r["is_mock"] != by_id[r["image_id"]]["is_mock"] for r in delivered):
        raise ValueError("mock provenance mismatch; do not relabel mock as real")
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "manifest.jsonl", new_manifest)
    write_jsonl(output / "captions.jsonl", delivered)
    report = {
        "schema_version": LATEST,
        "source_manifest_sha256": sha256(manifest),
        "source_captions_sha256": sha256(captions),
        "provenance_sha256": object_hash(provenance) if provenance else None,
        "rows": len(delivered),
        "legacy_rows": legacy_count,
        "source_format": source_format,
        "policy": "v1 background=setting + background_material; mood remains in original source, style_caption_en unchanged",
        "split_and_index": "REBUILD_REQUIRED; source hashes/IDs changed",
        "training": "NOT_RUN",
    }
    write_json(output / "import_report.json", report)
    return report


def local_clip_tokenizer(directory, revision):
    """Tokenizer files only, no CLIP encoder download or loading."""
    if not re.fullmatch("[a-f0-9]{40}", revision or ""):
        raise ValueError("tokenizer revision must be pinned 40-hex commit")
    directory = Path(directory)
    source = json.loads((directory / "adstyle_tokenizer_source.json").read_text())
    if not isinstance(source, dict) or not isinstance(source.get("files"), dict):
        raise ValueError("tokenizer source must contain a file checksum mapping")
    required = {
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    }
    files = source.get("files", {})
    if (
        source.get("model_id") != "openai/clip-vit-base-patch32"
        or source.get("revision") != revision
        or not required <= files.keys()
    ):
        raise ValueError("tokenizer source provenance mismatch")
    for name, digest in files.items():
        if Path(name).name != name or sha256(directory / name) != digest:
            raise ValueError("tokenizer file checksum mismatch")
    # Transformers can prefer these over vocab/merges; include every consumed artifact.
    for name in ("tokenizer.json", "added_tokens.json", "config.json"):
        if (directory / name).exists() and name not in files:
            raise ValueError(f"untracked tokenizer file: {name}")
    from transformers import CLIPTokenizerFast

    tokenizer = CLIPTokenizerFast.from_pretrained(str(directory), local_files_only=True)
    if tokenizer.model_max_length != 77 or tokenizer.vocab_size != 49408:
        raise ValueError("not the expected CLIP tokenizer configuration")
    return tokenizer, {
        "status": "REAL_LOCAL_TOKENIZER",
        "model_id": source["model_id"],
        "revision": revision,
        "files_sha256": object_hash(files),
    }


def preflight(
    manifest,
    captions,
    *,
    splits=None,
    root=ROOT,
    allow_mock=False,
    expected_count=12658,
    tokenizer=None,
    tokenizer_info=None,
    expected_prompt=None,
    max_caption_chars=4096,
):
    report = {
        "schema_version": "1.0.0",
        "status": "BLOCKED",
        "mode": "CPU_MOCK" if allow_mock else "REAL_INPUTS",
        "errors": [],
        "blockers": [],
        "counts": {},
        "tokenizer": tokenizer_info or {"status": "NOT_TESTED"},
        "token_overflow_ids": [],
        "missing_caption_ids": [],
        "extra_caption_ids": [],
        "input_hashes": {},
        "training": "NOT_RUN",
        "gpu_tested": False,
    }

    def error(code, detail):
        report["errors"].append({"code": code, "detail": str(detail)})

    try:
        mr = read_jsonl(manifest, "image_id")
        cr = read_jsonl(captions, "image_id")
        mv = data_version(mr)
        cv = data_version(cr)
        if mv != cv:
            error("version", "manifest/captions version mismatch")
        report["input_hashes"] = {
            "manifest": sha256(manifest),
            "captions": sha256(captions),
        }
    except (OSError, ValueError) as exc:
        error("input", exc)
        return report
    eligible = {r["image_id"]: r for r in mr if r.get("status") == "valid"}
    by_cap = {r["image_id"]: r for r in cr}
    report["counts"] = {
        "manifest": len(mr),
        "eligible_manifest": len(eligible),
        "captions": len(cr),
        "excluded_manifest": len(mr) - len(eligible),
    }
    if len(mr) != expected_count:
        error("candidate_count", f"expected {expected_count}, got {len(mr)}")
    missing = set(eligible) - set(by_cap)
    extra = set(by_cap) - set(eligible)
    report["missing_caption_ids"] = sorted(missing)
    report["extra_caption_ids"] = sorted(extra)
    if missing or extra:
        error("join", "caption IDs must equal valid manifest IDs")
    modes = {r.get("is_mock") for r in mr + cr if type(r.get("is_mock")) is bool}
    if len(modes) > 1 or (True in modes and not allow_mock):
        error("mock", "mock mixing/disallowed synthetic input")
    lengths = []
    revisions = set()
    prompts = set()
    models = set()
    hash_groups = {}
    for row in mr:
        if (
            not valid_id(row.get("image_id"), mv)
            or type(row.get("is_mock")) is not bool
            or row.get("status") not in ("valid", "excluded")
        ):
            error("manifest_contract", row.get("image_id"))
    for iid, row in eligible.items():
        if not _valid_manifest(row):
            error("manifest_contract", iid)
            continue
        digest = row["sha256"]
        group = row["duplicate_group_id"]
        if digest in hash_groups and hash_groups[digest] != group:
            error("duplicate_group", iid + " same SHA in different groups")
        hash_groups[digest] = group
        try:
            path = safe_image_path(row["image_path"], root)
            if not row["is_mock"] and path.stem != bare_id(iid, mv):
                raise ValueError("image ID must equal filename stem")
            if sha256(path) != digest:
                raise ValueError("image SHA mismatch")
            with Image.open(path) as im:
                if im.width * im.height > 40_000_000:
                    raise ValueError("image pixel limit")
                im.load()
                if ImageOps.exif_transpose(im).size != (row["width"], row["height"]):
                    raise ValueError("EXIF-normalized dimensions mismatch")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            error("image", f"{iid}: {exc}")
    for row in cr:
        iid = row["image_id"]
        errors = validate_caption(row)
        if errors:
            error("caption_schema", f"{iid}: {errors}")
            continue
        if row["status"] != "valid":
            error("caption_status", iid)
        text = row["style_caption_en"]
        if len(text) > max_caption_chars:
            error("caption_length", iid)
        if re.search("[\uac00-\ud7af]", text):
            error("caption_language", iid + " expected background-only English")
        models.add(row["model_id"])
        revisions.add(row["model_revision"])
        prompts.add(row["caption_prompt_version"])
        if tokenizer is not None:
            try:
                count = len(
                    tokenizer(text, add_special_tokens=True, truncation=False)[
                        "input_ids"
                    ]
                )
                lengths.append(count)
                if count > 77:
                    report["token_overflow_ids"].append(iid)
            except Exception as exc:
                error("tokenizer", f"{iid}: {exc}")
    if len(revisions) != 1 or len(prompts) != 1 or len(models) != 1:
        error("provenance", "mixed/missing model revision or prompt version")
    if expected_prompt and prompts != {expected_prompt}:
        error("prompt_version", f"expected {expected_prompt}, got {sorted(prompts)}")
    report["caption_provenance"] = {
        "models": sorted(models),
        "revisions": sorted(revisions),
        "prompt_versions": sorted(prompts),
    }
    report["token_count_max"] = max(lengths, default=None)
    if report["token_overflow_ids"]:
        error(
            "clip_77_tokens",
            "captions would be truncated; review/shorten before training",
        )
    info = report["tokenizer"]
    if tokenizer is None or (
        info.get("status") != "REAL_LOCAL_TOKENIZER"
        and not (allow_mock and info.get("status") == "CPU_MOCK")
    ):
        report["blockers"].append(
            "CLIP tokenizer 77-token check NOT_TESTED; provide verified local tokenizer assets"
        )
    if splits is None:
        report["blockers"].append(
            "train/val/test splits NOT_TESTED; create new group-disjoint splits then recheck"
        )
    else:
        assignments = []
        try:
            split_paths = {
                name: Path(splits) / f"{name}.jsonl"
                for name in ("train", "val", "test")
            }
            for name, path in split_paths.items():
                rows = read_jsonl(path, "image_id")
                report["counts"][name] = len(rows)
                if not rows:
                    error("split_empty", name)
                for row in rows:
                    if (
                        row.get("schema_version") != mv
                        or row.get("split") != name
                        or type(row.get("seed")) is not int
                        or row.get("manifest_sha256")
                        != report["input_hashes"]["manifest"]
                        or row.get("captions_sha256")
                        != report["input_hashes"]["captions"]
                    ):
                        error("split_provenance", row.get("image_id"))
                    original = eligible.get(row["image_id"])
                    if original is None or row.get("is_mock") != original["is_mock"]:
                        error("split_mock_or_excluded", row["image_id"])
                assignments.extend(rows)
            for message in validate_splits(assignments, mr):
                error("split_leakage", message)
            if {r["image_id"] for r in assignments} != set(eligible):
                error(
                    "split_coverage", "assigned IDs must equal all valid manifest IDs"
                )
            report["input_hashes"]["splits"] = {
                name: sha256(path) for name, path in split_paths.items()
            }
        except (OSError, ValueError) as exc:
            error("split", exc)
    if not report["errors"] and not report["blockers"]:
        report["status"] = "PASS"
    report["limitations"] = [
        "Schema validity does not prove caption visual truth or English/background-only quality.",
        "Near-duplicate group definitions require upstream pHash/series QC; this check detects recorded group/SHA leakage.",
        "No GPU training, model quality or human relevance metrics measured.",
    ]
    return report
