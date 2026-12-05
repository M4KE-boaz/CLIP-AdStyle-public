import json
from pathlib import Path
import pytest
from adstyle.caption.schema import validate_caption
from adstyle.data.readiness import preflight, import_delivery
from adstyle.clip.fixtures import make_fixture


def test_tokenizer_rejects_untracked_optional_file(tmp_path):
    from adstyle.data.readiness import local_clip_tokenizer
    from adstyle.utils.artifacts import sha256

    names = ("tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt")
    for name in names:
        (tmp_path / name).write_text("{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "adstyle_tokenizer_source.json").write_text(json.dumps({
        "model_id": "openai/clip-vit-base-patch32", "revision": "a" * 40,
        "files": {name: sha256(tmp_path / name) for name in names},
    }))
    with pytest.raises(ValueError, match="untracked tokenizer file"):
        local_clip_tokenizer(tmp_path, "a" * 40)


def test_v2_five_fields_and_bare_id():
    record = {
        "schema_version": "2.0.0",
        "is_mock": False,
        "image_id": "4",
        "palette": "warm",
        "lighting": "soft",
        "background": "stone studio",
        "composition": "centered",
        "style_caption_en": "Warm soft studio on stone.",
        "model_id": "Qwen/Qwen3-VL-4B-Instruct",
        "model_revision": "a" * 40,
        "caption_prompt_version": "background-style-v2",
        "timestamp": "2026-11-12T00:00:00+00:00",
        "status": "valid",
        "error_reason": None,
    }
    assert validate_caption(record) == []
    for key, value in [
        ("image_id", "bg60k/4"),
        ("image_id", 4),
        ("background", []),
        ("style_caption_en", ""),
    ]:
        assert validate_caption({**record, key: value})
    assert validate_caption({**record, "mood": "happy"})


def fixture_v2(tmp_path):
    manifest, captions, _ = make_fixture(tmp_path / "legacy", Path.cwd())
    target = tmp_path / "v2"
    import_delivery(manifest, captions, target, migrate_legacy=True)
    from adstyle.data.split import make_splits

    make_splits(
        target / "manifest.jsonl",
        target / "captions.jsonl",
        target / "splits",
        allow_mock=True,
        ratios=(0.6, 0.1, 0.3),
    )
    return target


def toy_tokenizer(text, **kwargs):
    return {"input_ids": [0] * (len(text.split()) + 2)}


def check(folder, **kwargs):
    return preflight(
        folder / "manifest.jsonl",
        folder / "captions.jsonl",
        splits=folder / "splits",
        allow_mock=True,
        expected_count=20,
        tokenizer=toy_tokenizer,
        tokenizer_info={"status": "CPU_MOCK"},
        **kwargs,
    )


def test_import_is_non_destructive_and_v2_dataset(tmp_path):
    folder = fixture_v2(tmp_path)
    from adstyle.clip.dataset import StyleDataset

    ds = StyleDataset(
        folder / "manifest.jsonl",
        folder / "captions.jsonl",
        folder / "splits",
        "train",
        allow_mock=True,
    )
    assert ds.schema_version == "2.0.0" and len(ds) == 12
    assert all("/" not in r["image_id"] for r in ds.rows)
    assert check(folder)["status"] == "PASS"
    legacy = tmp_path / "legacy/captions.jsonl"
    assert "background_material" in legacy.read_text()
    assert "background_material" not in (folder / "captions.jsonl").read_text()
    with pytest.raises(FileExistsError):
        import_delivery(
            tmp_path / "legacy/manifest.jsonl", legacy, folder, migrate_legacy=True
        )
    with pytest.raises(ValueError, match="migrate"):
        import_delivery(
            tmp_path / "legacy/manifest.jsonl", legacy, tmp_path / "unapproved"
        )


def test_tokenizer_missing_and_boundary_are_not_silent(tmp_path):
    folder = fixture_v2(tmp_path)
    blocked = preflight(
        folder / "manifest.jsonl",
        folder / "captions.jsonl",
        splits=folder / "splits",
        allow_mock=True,
        expected_count=20,
    )
    assert (
        blocked["status"] == "BLOCKED"
        and blocked["tokenizer"]["status"] == "NOT_TESTED"
    )
    for n, passed in [(77, True), (78, False)]:
        r = preflight(
            folder / "manifest.jsonl",
            folder / "captions.jsonl",
            splits=folder / "splits",
            allow_mock=True,
            expected_count=20,
            tokenizer=lambda text, **kw: {"input_ids": [0] * n},
            tokenizer_info={"status": "CPU_MOCK"},
        )
        assert (r["status"] == "PASS") == passed


@pytest.mark.parametrize(
    "damage",
    [
        "duplicate",
        "missing",
        "extra",
        "mock",
        "empty",
        "long",
        "type",
        "prompt",
        "image",
        "group",
        "split",
    ],
)
def test_preflight_rejects_bad_deliveries(tmp_path, damage):
    from adstyle.data.readiness import write_jsonl
    from adstyle.utils.artifacts import sha256

    folder = fixture_v2(tmp_path)
    mp = folder / "manifest.jsonl"
    cp = folder / "captions.jsonl"
    rows = [json.loads(x) for x in cp.read_text().splitlines()]
    manifest = [json.loads(x) for x in mp.read_text().splitlines()]
    if damage == "duplicate":
        rows.append(rows[0])
    if damage == "missing":
        rows.pop()
    if damage == "extra":
        rows.append({**rows[0], "image_id": "unknown"})
    if damage == "mock":
        rows[0]["is_mock"] = False
    if damage == "empty":
        rows[0]["style_caption_en"] = ""
    if damage == "long":
        rows[0]["style_caption_en"] = "x" * 4097
    if damage == "type":
        rows[0]["palette"] = []
    if damage == "prompt":
        rows[0]["caption_prompt_version"] = "untracked-other"
    if damage == "image":
        (Path.cwd() / manifest[0]["image_path"]).write_bytes(b"broken")
    if damage == "group":
        manifest[1]["sha256"] = manifest[0]["sha256"]
    if damage == "split":
        (folder / "splits/test.jsonl").unlink()
    write_jsonl(cp, rows)
    write_jsonl(mp, manifest)
    # Update source hashes so failures exercise data validation, not just stale hashes.
    for path in (folder / "splits").glob("*.jsonl"):
        assignments = [json.loads(x) for x in path.read_text().splitlines()]
        for r in assignments:
            r.update(manifest_sha256=sha256(mp), captions_sha256=sha256(cp))
        write_jsonl(path, assignments)
    assert check(folder)["status"] == "BLOCKED"


def test_raw_five_fields_needs_python_provenance(tmp_path):
    from adstyle.data.readiness import write_jsonl
    from adstyle.caption.schema import STYLE_FIELDS_V2

    folder = fixture_v2(tmp_path)
    records = [
        json.loads(x) for x in (folder / "captions.jsonl").read_text().splitlines()
    ]
    raw = tmp_path / "raw.jsonl"
    write_jsonl(
        raw, [{k: r[k] for k in ("image_id", *STYLE_FIELDS_V2)} for r in records]
    )
    with pytest.raises(ValueError, match="provenance"):
        import_delivery(folder / "manifest.jsonl", raw, tmp_path / "blocked")
    source = {
        k: records[0][k]
        for k in (
            "model_id",
            "model_revision",
            "caption_prompt_version",
            "timestamp",
            "is_mock",
        )
    }
    result = import_delivery(
        folder / "manifest.jsonl", raw, tmp_path / "received", provenance=source
    )
    assert result["rows"] == 20


def test_v2_mock_qwen_and_manifest_metadata(tmp_path):
    from adstyle.caption.qwen_captioner import generate_captions
    from adstyle.data.build_manifest import load_metadata

    folder = fixture_v2(tmp_path)
    output = tmp_path / "qwen.jsonl"
    generate_captions(folder / "manifest.jsonl", output, mock_captioner=True, limit=2)
    rows = [json.loads(x) for x in output.read_text().splitlines()]
    assert len(rows) == 2 and all(r["schema_version"] == "2.0.0" for r in rows)
    assert all("background" in r and "mood" not in r for r in rows)
    path = tmp_path / "categories.csv"
    path.write_text("image_id,category\n4,bottle\n4,shoe\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_metadata(path, "csv", "2.0.0")


def test_group_bounded_pilot_selection(tmp_path):
    from adstyle.clip.dataset import StyleDataset

    folder = fixture_v2(tmp_path)
    ds = StyleDataset(
        folder / "manifest.jsonl",
        folder / "captions.jsonl",
        folder / "splits",
        "train",
        allow_mock=True,
    )
    ds.limit_train(8, 42)
    assert len(ds) == 8 and "train_selection_sha256" in ds.provenance


def test_v2_manifest_builder_keeps_string_filename_id(tmp_path):
    import io, zipfile
    from PIL import Image
    from adstyle.data.build_manifest import build_manifest

    image = io.BytesIO()
    Image.new("RGB", (16, 20), "red").save(image, format="PNG")
    archive = tmp_path / "imgs_4.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("4.png", image.getvalue())
    categories = tmp_path / "category.json"
    categories.write_text('{"4":"bottle"}')
    target = tmp_path / "manifest.jsonl"
    rows = build_manifest(
        [archive],
        target,
        tmp_path / "images",
        metadata_path=categories,
        metadata_format="json",
        schema_version="2.0.0",
        is_mock=True,
    )
    assert rows[0]["image_id"] == "4" and rows[0]["schema_version"] == "2.0.0"
    assert rows[0]["category"] == "bottle"
    with pytest.raises(FileExistsError):
        build_manifest([archive], target, tmp_path / "images", schema_version="2.0.0")


def test_existing_extracted_images_need_no_rezip_or_copy(tmp_path):
    from PIL import Image
    from adstyle.data.build_manifest import build_manifest

    source = tmp_path / "imgs_4"
    source.mkdir()
    Image.new("RGB", (20, 20), "blue").save(source / "14.png")
    rows = build_manifest(
        [source],
        tmp_path / "manifest.jsonl",
        tmp_path / "unused-extraction",
        schema_version="2.0.0",
        is_mock=True,
    )
    assert rows[0]["image_id"] == "14"
    assert (Path.cwd() / rows[0]["image_path"]).resolve() == (
        source / "14.png"
    ).resolve()
    assert not (tmp_path / "unused-extraction").exists()
