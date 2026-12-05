import json
from pathlib import Path

import pytest

from adstyle.caption_v2.schema import (
    STYLE_FIELDS, SCHEMA_VERSION, is_trainable, validate_caption, validate_style_content,
)
from adstyle.caption_v2.qwen_captioner import (
    MockCaptioner, QwenCaptioner, generate_captions, make_record, parse_model_json,
)
from adstyle.caption_v2.validate import validate_file


def manifest(tmp_path, count=3, is_mock=True):
    rows = []
    for i in range(count):
        image = tmp_path / f"{i}.png"
        image.write_bytes(b"synthetic path fixture; mock does not inspect image")
        rows.append({"schema_version": "2.0.0", "is_mock": is_mock,
                     "image_id": str(i), "image_path": str(image.relative_to(Path.cwd())),
                     "status": "valid"})
    path = tmp_path / "manifest.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def mock_row(image_id="0"):
    return make_record(image_id, MockCaptioner(), MockCaptioner().caption(Path("unused")))


def test_v2_has_exactly_five_model_fields():
    assert STYLE_FIELDS == ("palette", "lighting", "background", "composition", "style_caption_en")
    assert SCHEMA_VERSION == "bg60k-style-v2"


def test_record_schema_strict():
    row = mock_row()
    assert validate_caption(row) == []
    for key, value in [("style_caption_en", ""), ("is_mock", "true"),
                       ("palette", []), ("timestamp", "yesterday"), ("status", [])]:
        assert validate_caption({**row, key: value})
    assert validate_caption({**row, "status": "error", "error_reason": None})


@pytest.mark.parametrize("image_id", ["bg60k/0", "0.png", 0, "", "a/b"])
def test_image_id_must_be_bare_string_stem(image_id):
    assert validate_caption({**mock_row(), "image_id": image_id})


def test_legacy_seven_field_records_are_rejected():
    legacy = {**mock_row(), "schema_version": "1.0.0", "setting": "studio",
              "background_material": "paper", "mood": "calm"}
    del legacy["background"]
    assert any("legacy" in e for e in validate_caption(legacy))
    # Even with a v2 version string, legacy keys are not silently accepted.
    assert validate_caption({**mock_row(), "mood": "calm"})


def test_parse_model_json_accepts_fenced_and_rejects_bad_shapes():
    good = {k: f" value  {k} " for k in STYLE_FIELDS}
    parsed = parse_model_json("```json\n" + json.dumps(good) + "\n```")
    assert parsed["palette"] == "value palette"
    for bad in ["no json here", "{not json}", json.dumps({**good, "mood": "calm"}),
                json.dumps({k: v for k, v in good.items() if k != "background"}),
                json.dumps({**good, "lighting": ""}), json.dumps({**good, "palette": 3})]:
        with pytest.raises(ValueError):
            parse_model_json(bad)
    assert validate_style_content(good) == []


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
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert all(r["is_mock"] for r in rows)
    assert [r["image_id"] for r in rows] == ["0", "1", "2"]


def test_bounded_retry_and_error_recovery(tmp_path):
    class Flaky(MockCaptioner):
        def __init__(self):
            self.calls = 0
        def caption(self, image_path, attempt=0):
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
    errors = (tmp_path / "captions.jsonl.errors.jsonl").read_text().splitlines()
    assert [json.loads(e)["attempt"] for e in errors] == [1, 2]
    report = generate_captions(source, output, backend=backend, max_retries=1)
    assert report["written"] == 1
    assert len(output.read_text().splitlines()) == 1
    assert json.loads(output.read_text())["status"] == "valid"


def test_batched_backend_retries_only_failed_items(tmp_path):
    class Batched(MockCaptioner):
        def __init__(self):
            self.batches, self.singles = [], []
        def caption_batch(self, paths, attempt=0):
            self.batches.append(len(paths))
            return [ValueError("bad json") if Path(p).stem == "1" else self.caption(p) for p in paths]
        def caption(self, image_path, attempt=0):
            if attempt:
                self.singles.append(Path(image_path).stem)
            return super().caption(image_path)
    backend = Batched()
    out = tmp_path / "out.jsonl"
    report = generate_captions(manifest(tmp_path, 5), out, backend=backend, batch_size=4)
    assert backend.batches == [4, 1] and backend.singles == ["1"]
    assert report["failed"] == 0 and report["retried_items"] == 1
    assert report["per_image_seconds_amortized"]["count"] == 5


def test_whole_batch_failure_falls_back_per_item(tmp_path):
    class Boom(MockCaptioner):
        def caption_batch(self, paths, attempt=0):
            raise RuntimeError("CUDA OOM simulated")
    report = generate_captions(manifest(tmp_path, 3), tmp_path / "o.jsonl", backend=Boom(), batch_size=3)
    assert report["failed"] == 0 and report["retried_items"] == 3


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
    row = mock_row()
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\nnot json\n")
    report = validate_file(path)
    assert report["duplicate_ids"] == ["0"] and report["invalid"] >= 2
    real = {**row, "image_id": "1", "is_mock": False,
            "model_id": "Qwen/Qwen3-VL-4B-Instruct", "model_revision": "a" * 40}
    path.write_text(json.dumps(row) + "\n" + json.dumps(real) + "\n")
    assert validate_file(path)["invalid"] > 0


def test_invalid_model_output_becomes_error_and_is_not_trainable(tmp_path):
    class Empty(MockCaptioner):
        is_mock = False
        model_id = "Qwen/Qwen3-VL-4B-Instruct"
        model_revision = "b" * 40
        def caption(self, image_path, attempt=0):
            return {field: "" for field in STYLE_FIELDS}
    out = tmp_path / "captions.jsonl"
    report = generate_captions(manifest(tmp_path, 1, is_mock=False), out, backend=Empty(), max_retries=0)
    assert report["failed"] == 1
    record = json.loads(out.read_text())
    assert validate_caption(record) == [] and record["status"] == "error"
    assert not is_trainable(record)


def test_trainable_filter_excludes_mock_and_errors():
    real = {**mock_row(), "is_mock": False, "model_id": "Qwen/Qwen3-VL-4B-Instruct",
            "model_revision": "c" * 40}
    assert is_trainable(real)
    assert not is_trainable(mock_row())
    assert not is_trainable({**real, "status": "error", "error_reason": "x"})


def test_real_requires_authorization_and_pinned_revision(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="approval|authorized"):
        QwenCaptioner(revision="a" * 40)
    with pytest.raises(ValueError, match="revision"):
        QwenCaptioner(revision="main", allow_real=True)
    with pytest.raises(ValueError, match="mode"):
        QwenCaptioner(revision="a" * 40, allow_real=True, mode="poem")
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
    assert "\n0,,," in qc.read_text()


def test_real_rejects_mock_before_calling_backend(tmp_path):
    class FakeReal(MockCaptioner):
        is_mock = False
        model_id = "Qwen/Qwen3-VL-4B-Instruct"
        model_revision = "a" * 40
        def caption(self, image_path, attempt=0):
            raise AssertionError("mock dataset must not reach real model")
    with pytest.raises(ValueError, match="rejects mock"):
        generate_captions(manifest(tmp_path), tmp_path / "out.jsonl", backend=FakeReal())


def test_resume_rejects_revision_and_manifest_changes(tmp_path):
    source = manifest(tmp_path)
    output = tmp_path / "out.jsonl"
    generate_captions(source, output, mock_captioner=True)
    class Changed(MockCaptioner):
        model_revision = "mock-v3"
    with pytest.raises(ValueError, match="revision"):
        generate_captions(source, output, backend=Changed())
    rows = source.read_text().splitlines()
    source.write_text("\n".join(reversed(rows)) + "\n")
    with pytest.raises(ValueError, match="manifest/provenance changed"):
        generate_captions(source, output, mock_captioner=True)


def test_resume_refuses_legacy_v1_output(tmp_path):
    source = manifest(tmp_path, 1)
    output = tmp_path / "out.jsonl"
    legacy = {**mock_row(), "schema_version": "1.0.0", "mood": "calm"}
    output.write_text(json.dumps(legacy) + "\n")
    with pytest.raises(ValueError, match="legacy"):
        generate_captions(source, output, mock_captioner=True)
    assert json.loads(output.read_text())["schema_version"] == "1.0.0"


def test_v1_manifest_rejected(tmp_path):
    source = manifest(tmp_path, 1)
    row = json.loads(source.read_text())
    source.write_text(json.dumps({**row, "schema_version": "1.0.0"}) + "\n")
    with pytest.raises(ValueError, match="schema_version"):
        generate_captions(source, tmp_path / "o.jsonl", mock_captioner=True)
    source.write_text(json.dumps({**row, "image_id": "bg60k/0"}) + "\n")
    with pytest.raises(ValueError, match="image_id"):
        generate_captions(source, tmp_path / "o.jsonl", mock_captioner=True)


def test_qc_existing_human_annotations_are_preserved(tmp_path):
    source = manifest(tmp_path)
    output = tmp_path / "out.jsonl"
    qc = tmp_path / "human.csv"
    qc.write_text("image_id,judgment,error_type,notes\n0,accept,,reviewed\n")
    before = qc.read_bytes()
    generate_captions(source, output, mock_captioner=True, qc_output=qc)
    assert qc.read_bytes() == before


def test_lock_prevents_concurrent_writers(tmp_path):
    source = manifest(tmp_path)
    output = tmp_path / "out.jsonl"
    (tmp_path / "out.jsonl.lock").write_text("")
    with pytest.raises(ValueError, match="lock"):
        generate_captions(source, output, mock_captioner=True)


def test_pilot_cap_and_duplicate_manifest(tmp_path):
    source = manifest(tmp_path)
    with pytest.raises(ValueError, match="pilot"):
        generate_captions(source, tmp_path / "out.jsonl", mock_captioner=True, limit=12000)
    with source.open("a") as stream:
        stream.write(source.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="duplicate manifest"):
        generate_captions(source, tmp_path / "out.jsonl", mock_captioner=True)


def test_warmup_errors_abort_before_writing_records(tmp_path):
    class Broken(MockCaptioner):
        def warmup(self):
            raise ImportError("torchvision missing")
    out = tmp_path / "o.jsonl"
    with pytest.raises(ImportError):
        generate_captions(manifest(tmp_path, 2), out, backend=Broken())
    assert not out.exists() and not (tmp_path / "o.jsonl.lock").exists()


def test_consecutive_failures_circuit_breaker(tmp_path):
    class AlwaysBad(MockCaptioner):
        def caption(self, image_path, attempt=0):
            raise ValueError("bad")
    with pytest.raises(RuntimeError, match="consecutive"):
        generate_captions(manifest(tmp_path, 5), tmp_path / "o.jsonl", backend=AlwaysBad(),
                          max_retries=0, max_consecutive_failures=3)
    assert len((tmp_path / "o.jsonl").read_text().splitlines()) == 3
