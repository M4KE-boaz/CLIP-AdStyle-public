import json
from pathlib import Path

import pytest

from adstyle.caption.schema import STYLE_FIELDS, validate_caption
from adstyle.caption.qwen_captioner import (
    MockCaptioner, QwenCaptioner, generate_captions, make_record,
)
from adstyle.caption.validate import validate_file


def manifest(tmp_path, count=3, is_mock=True):
    rows = []
    for i in range(count):
        image = tmp_path / f"{i}.png"
        image.write_bytes(b"synthetic path fixture; mock does not inspect image")
        rows.append({"schema_version": "1.0.0", "is_mock": is_mock,
                     "image_id": f"bg60k/{i}", "image_path": str(image.relative_to(Path.cwd())),
                     "status": "valid"})
    path = tmp_path / "manifest.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_record_schema_strict():
    row = make_record("bg60k/0", MockCaptioner(), MockCaptioner().caption(Path("unused")))
    assert validate_caption(row) == []
    for key, value in [("style_caption_en", ""), ("is_mock", "true"),
                       ("palette", []), ("timestamp", "yesterday"), ("status", [])]:
        assert validate_caption({**row, key: value})
    assert validate_caption({**row, "status": "error", "error_reason": None})


def test_resume_skips_success_and_keeps_unique_ids(tmp_path):
    source = manifest(tmp_path)
    output = tmp_path / "captions.jsonl"
    first = generate_captions(source, output, mock_captioner=True)
    before = output.read_bytes()
    second = generate_captions(source, output, mock_captioner=True)
    assert first["written"] == 3
    assert second["written"] == 0 and second["skipped_existing"] == 3
    assert output.read_bytes() == before
    report = validate_file(output)
    assert report["valid"] == 3 and report["invalid"] == 0
    assert all(json.loads(line)["is_mock"] for line in output.read_text().splitlines())


def test_bounded_retry_and_error_recovery(tmp_path):
    class Flaky(MockCaptioner):
        def __init__(self):
            self.calls = 0
        def caption(self, image_path):
            self.calls += 1
            if self.calls <= 2:
                raise RuntimeError("controlled failure")
            return super().caption(image_path)
    source = manifest(tmp_path, count=1)
    output = tmp_path / "captions.jsonl"
    backend = Flaky()
    report = generate_captions(source, output, backend=backend, max_retries=1)
    assert backend.calls == 2 and report["failed"] == 1
    assert json.loads(output.read_text())["status"] == "error"
    report = generate_captions(source, output, backend=backend, max_retries=1)
    assert report["written"] == 1
    assert len(output.read_text().splitlines()) == 1
    assert json.loads(output.read_text())["status"] == "valid"


def test_partial_tail_requires_explicit_repair(tmp_path):
    source = manifest(tmp_path, count=1)
    output = tmp_path / "captions.jsonl"
    generate_captions(source, output, mock_captioner=True)
    with output.open("ab") as f:
        f.write(b'{"image_id":')
    with pytest.raises(ValueError, match="partial|malformed"):
        generate_captions(source, output, mock_captioner=True)
    generate_captions(source, output, mock_captioner=True, repair_tail=True)
    assert len(output.read_text().splitlines()) == 1
    assert list(tmp_path.glob("captions.jsonl.tail-*.bak"))


def test_malformed_duplicate_and_mixed_records(tmp_path):
    row = make_record("bg60k/0", MockCaptioner(), MockCaptioner().caption(Path("unused")))
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\nnot json\n")
    report = validate_file(path)
    assert report["duplicate_ids"] == ["bg60k/0"] and report["invalid"] >= 2
    real = {**row, "image_id": "bg60k/1", "is_mock": False,
            "model_id": "Qwen/Qwen3-VL-4B-Instruct", "model_revision": "a" * 40}
    path.write_text(json.dumps(row) + "\n" + json.dumps(real) + "\n")
    assert validate_file(path)["invalid"] > 0


def test_invalid_model_output_becomes_error(tmp_path):
    class Empty(MockCaptioner):
        def caption(self, image_path):
            return {field: "" for field in STYLE_FIELDS}
    out = tmp_path / "captions.jsonl"
    report = generate_captions(manifest(tmp_path, 1), out, backend=Empty(), max_retries=0)
    assert report["failed"] == 1
    assert validate_caption(json.loads(out.read_text())) == []


def test_real_requires_authorization_and_pinned_revision(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="approval|authorized"):
        QwenCaptioner(revision="a" * 40)
    with pytest.raises(ValueError, match="revision"):
        QwenCaptioner(revision="main", allow_real=True)
    import importlib.metadata
    def missing_version(name):
        raise importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(importlib.metadata, "version", missing_version)
    assert QwenCaptioner(revision="a" * 40, allow_real=True).compatibility()["status"] == "BLOCKED"


def test_dry_run_writes_no_captions_and_qc_is_blank(tmp_path):
    source = manifest(tmp_path)
    output = tmp_path / "captions.jsonl"
    report = generate_captions(source, output, dry_run=True)
    assert report["mode"] == "DRY_RUN" and not output.exists()
    qc = tmp_path / "qc.csv"
    generate_captions(source, output, mock_captioner=True, qc_output=qc)
    assert "image_id,judgment,error_type,notes" in qc.read_text()
    assert "bg60k/0,,," in qc.read_text()


def test_real_rejects_mock_before_calling_backend(tmp_path):
    class FakeReal(MockCaptioner):
        is_mock = False
        model_id = "Qwen/Qwen3-VL-4B-Instruct"
        model_revision = "a" * 40
        def caption(self, image_path):
            raise AssertionError("mock dataset must not reach real model")
    with pytest.raises(ValueError, match="rejects mock"):
        generate_captions(manifest(tmp_path), tmp_path / "out.jsonl", backend=FakeReal())


def test_resume_rejects_revision_and_manifest_changes(tmp_path):
    source = manifest(tmp_path)
    output = tmp_path / "out.jsonl"
    generate_captions(source, output, mock_captioner=True)
    class Changed(MockCaptioner):
        model_revision = "mock-v2"
    with pytest.raises(ValueError, match="revision"):
        generate_captions(source, output, backend=Changed())
    rows = source.read_text().splitlines()
    source.write_text("\n".join(reversed(rows)) + "\n")
    with pytest.raises(ValueError, match="manifest/provenance changed"):
        generate_captions(source, output, mock_captioner=True)


def test_qc_existing_human_annotations_are_preserved(tmp_path):
    source = manifest(tmp_path)
    output = tmp_path / "out.jsonl"
    qc = tmp_path / "human.csv"
    qc.write_text("image_id,judgment,error_type,notes\nbg60k/0,accept,,reviewed\n")
    before = qc.read_bytes()
    generate_captions(source, output, mock_captioner=True, qc_output=qc)
    assert qc.read_bytes() == before


def test_pilot_cap_and_duplicate_manifest(tmp_path):
    source = manifest(tmp_path)
    with pytest.raises(ValueError, match="pilot"):
        generate_captions(source, tmp_path / "out.jsonl", mock_captioner=True, limit=12000)
    with source.open("a") as stream:
        stream.write(source.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="duplicate manifest"):
        generate_captions(source, tmp_path / "out.jsonl", mock_captioner=True)
