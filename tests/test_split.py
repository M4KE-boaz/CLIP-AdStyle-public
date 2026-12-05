"""Synthetic tests for trainability and duplicate-group isolation."""
import json
from pathlib import Path

import pytest

from adstyle.data.split import make_splits, validate_splits


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(row) + "\n" for row in records))


def inputs(tmp_path, count=12, mock=False):
    manifests, captions = [], []
    for index in range(count):
        image_id = f"bg60k/synthetic-{index:03d}"
        image_path = f"image-{index:03d}.png"
        (tmp_path / image_path).write_bytes(b"synthetic test path; decoder tested elsewhere")
        manifests.append({
            "schema_version": "1.0.0", "is_mock": mock, "dataset_id": "bg60k",
            "image_id": image_id, "image_path": image_path, "mask_path": None,
            "category": f"category-{index % 2}", "zip_source": "synthetic.zip",
            "zip_member": image_path, "width": 96, "height": 96,
            "sha256": f"{index:064x}", "phash": f"{index:016x}",
            "duplicate_group_id": f"group-{index // 2}", "status": "valid",
            "exclusion_reason": None, "mask_polarity": "unknown",
        })
        captions.append({
            "schema_version": "1.0.0", "is_mock": mock, "image_id": image_id,
            "palette": "unknown", "lighting": "soft", "setting": "studio",
            "background_material": "unknown", "composition": "centered",
            "mood": "quiet", "style_caption_en": "Soft light on a quiet background.",
            "model_id": "mock/style-v1" if mock else "Qwen/Qwen3-VL-4B-Instruct",
            "model_revision": "mock-v1" if mock else "a" * 40,
            "caption_prompt_version": "background-style-v1",
            "timestamp": "2026-11-10T00:00:00+00:00", "status": "valid",
            "error_reason": None,
        })
    manifest_path, captions_path = tmp_path / "manifest.jsonl", tmp_path / "captions.jsonl"
    write_jsonl(manifest_path, manifests)
    write_jsonl(captions_path, captions)
    return manifest_path, captions_path, manifests, captions


def test_group_split_is_deterministic_and_disjoint(tmp_path):
    manifest, captions, rows, caps = inputs(tmp_path)
    first = make_splits(manifest, captions, tmp_path / "one", root=tmp_path, seed=9)
    write_jsonl(manifest, list(reversed(rows)))
    write_jsonl(captions, list(reversed(caps)))
    second = make_splits(manifest, captions, tmp_path / "two", root=tmp_path, seed=9)
    assert first["assignments"] == second["assignments"]
    assert sum(first["counts"].values()) == 12
    assert all(first["counts"][name] > 0 for name in ("train", "val", "test"))
    records = [json.loads(line) for name in ("train", "val", "test")
               for line in (tmp_path / "one" / f"{name}.jsonl").read_text().splitlines()]
    assert validate_splits(records, rows) == []


def test_mock_is_excluded_unless_explicit(tmp_path):
    manifest, captions, _, _ = inputs(tmp_path, mock=True)
    report = make_splits(manifest, captions, tmp_path / "real", root=tmp_path)
    assert report["counts"] == {"train": 0, "val": 0, "test": 0}
    assert report["exclusions"]["mock_disallowed"] == 12
    report = make_splits(manifest, captions, tmp_path / "mock", root=tmp_path, allow_mock=True)
    assert sum(report["counts"].values()) == 12
    assert report["mode"] == "CPU_MOCK"


def test_missing_file_and_bad_caption_cannot_train(tmp_path):
    manifest, captions, rows, caps = inputs(tmp_path)
    (tmp_path / rows[0]["image_path"]).unlink()
    caps[1]["style_caption_en"] = ""
    caps[2]["status"] = "error"
    caps[2]["error_reason"] = "caption failure"
    write_jsonl(captions, caps)
    report = make_splits(manifest, captions, tmp_path / "splits", root=tmp_path)
    assert sum(report["counts"].values()) == 9


def test_duplicate_ids_and_malformed_json_rejected(tmp_path):
    manifest, captions, rows, _ = inputs(tmp_path)
    write_jsonl(manifest, rows + [rows[0]])
    with pytest.raises(ValueError, match="duplicate image_id"):
        make_splits(manifest, captions, tmp_path / "bad", root=tmp_path)
    manifest.write_text('{"image_id":\n')
    with pytest.raises(ValueError, match="JSON"):
        make_splits(manifest, captions, tmp_path / "bad", root=tmp_path)


def test_sha_group_inconsistency_rejected(tmp_path):
    manifest, captions, rows, _ = inputs(tmp_path)
    rows[2]["sha256"] = rows[0]["sha256"]
    write_jsonl(manifest, rows)
    with pytest.raises(ValueError, match="SHA.*groups"):
        make_splits(manifest, captions, tmp_path / "bad", root=tmp_path)


def test_leakage_validator_checks_id_group_and_sha(tmp_path):
    _, _, rows, _ = inputs(tmp_path, count=4)
    records = [{"image_id": row["image_id"], "duplicate_group_id": row["duplicate_group_id"],
                "split": "train" if i % 2 else "test"} for i, row in enumerate(rows)]
    assert any("group" in error for error in validate_splits(records, rows))
    records.append(records[0])
    assert any("duplicate image_id" in error for error in validate_splits(records, rows))
    rows[2]["sha256"] = rows[1]["sha256"]
    assert any("SHA" in error for error in validate_splits(records, rows))


def test_traversal_path_is_not_trainable(tmp_path):
    manifest, captions, rows, _ = inputs(tmp_path)
    rows[0]["image_path"] = "../outside.png"
    write_jsonl(manifest, rows)
    report = make_splits(manifest, captions, tmp_path / "splits", root=tmp_path)
    assert report["exclusions"]["invalid_image_path"] == 1


def test_ratios_must_be_finite_nonnegative_sum_one(tmp_path):
    manifest, captions, _, _ = inputs(tmp_path)
    for ratios in ((0.8, 0.1, 0.2), (1, -0.1, 0.1), (float("nan"), 0.1, 0.9)):
        with pytest.raises(ValueError, match="ratios"):
            make_splits(manifest, captions, tmp_path / "bad", root=tmp_path, ratios=ratios)


def test_manifest_field_types_must_be_valid_before_training(tmp_path):
    manifest, captions, rows, _ = inputs(tmp_path)
    rows[0]["width"] = "96"
    rows[1]["sha256"] = "z" * 64
    rows[2]["dataset_id"] = "other-dataset"
    del rows[3]["mask_path"]
    write_jsonl(manifest, rows)
    report = make_splits(manifest, captions, tmp_path / "splits", root=tmp_path)
    assert report["exclusions"]["invalid_manifest_contract"] == 4
    assert report["eligible_count"] == 8
