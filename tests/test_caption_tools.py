"""CPU tests for pilot selection, QA metrics and training-pair export."""
import json
from pathlib import Path

from adstyle.caption_v2.qwen_captioner import MockCaptioner, make_record
from scripts.caption_report import metrics
from scripts.export_caption_pairs import export_pairs
from scripts.select_pilot import select


def manifest_rows(n_per=10):
    rows = []
    for archive in (4, 9):
        for i in range(n_per):
            image_id = str(i * 10 + archive)
            rows.append({"image_id": image_id, "status": "valid", "category": f"c{i % 3}",
                         "zip_member": f"bg60k_imgs_{archive}/{image_id}.png",
                         "duplicate_group_id": f"g{image_id}", "image_path": f"{image_id}.png"})
    return rows


def real(image_id, **kw):
    record = make_record(image_id, MockCaptioner(), MockCaptioner().caption(Path("x")))
    return {**record, "is_mock": False, "model_id": "Qwen/Qwen3-VL-4B-Instruct",
            "model_revision": "d" * 40, "style_caption_en": f"A plain backdrop number {image_id}.", **kw}


def test_select_pilot_balances_archives_and_is_deterministic():
    rows = manifest_rows()
    first, notes = select(rows, 3, seed=1)
    again, _ = select(rows, 3, seed=1)
    assert [r["image_id"] for r in first] == [r["image_id"] for r in again]
    assert notes["imgs_4"]["selected"] == 3 and notes["imgs_9"]["selected"] == 3
    assert {r["image_id"][-1] for r in first} == {"4", "9"}
    assert notes["imgs_4"]["categories_selected"] == 3
    excluded, _ = select(rows, 3, seed=1, exclude={r["image_id"] for r in first})
    assert not {r["image_id"] for r in first} & {r["image_id"] for r in excluded}


def test_select_pilot_skips_duplicate_groups():
    rows = manifest_rows(4)
    for row in rows:
        row["duplicate_group_id"] = "same" if row["image_id"].endswith("4") else row["duplicate_group_id"]
    chosen, notes = select(rows, 3, seed=0)
    assert notes["imgs_4"]["selected"] == 1


def test_export_keeps_only_real_valid_joined_rows(tmp_path):
    rows = manifest_rows(3)
    for row in rows:
        (tmp_path / row["image_path"]).write_bytes(b"x")
    rows[1]["status"] = "excluded"
    (tmp_path / "m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ids = [r["image_id"] for r in rows]
    caps = [real(ids[0]), real(ids[1]),
            real(ids[2], status="error", error_reason="bad json"),
            make_record(ids[3], MockCaptioner(), MockCaptioner().caption(Path("x"))),
            real("999")]
    (tmp_path / "c.jsonl").write_text("".join(json.dumps(c) + "\n" for c in caps))
    result = export_pairs(tmp_path / "m.jsonl", tmp_path / "c.jsonl", tmp_path / "out.jsonl", tmp_path)
    assert result["kept"] == 1
    assert result["dropped"] == {"excluded_manifest_row": 1, "caption_error": 1, "mock": 1,
                                 "missing_manifest_row": 1}
    kept = json.loads((tmp_path / "out.jsonl").read_text())
    assert kept["image_id"] == ids[0] and kept["image_path"] == rows[0]["image_path"]


def test_metrics_counts_errors_duplicates_and_join():
    rows = {r["image_id"]: r for r in manifest_rows(2)}
    ids = list(rows)
    caps = [real(ids[0]), real(ids[1], style_caption_en="Same text."), real(ids[2], style_caption_en="Same text."),
            real(ids[3], status="error", error_reason="x"), real("777")]
    report = metrics(caps, rows)
    assert report["status_valid"] == 4 and report["status_error"] == 1
    assert report["duplicate_caption_texts"] == 1
    assert report["manifest_join_missing"] == ["777"]
    assert report["json_success_rate"] == 0.8


def test_compare_formats_leak_and_text_metrics():
    from scripts.compare_caption_formats import leaks, text_metrics
    assert leaks("A watch rests on white marble.", "swiss watch")
    assert leaks("Two running shoes on grey.", "running shoes")
    assert not leaks("Soft white backdrop with diffused light.", "Men casual shoes")
    assert not leaks("A plain backdrop.", None)
    texts = {"1": "A watch on marble.", "2": "Soft grey backdrop light.", "3": "Soft grey backdrop light."}
    out = text_metrics(texts, {"1": "swiss watch", "2": "cell phone", "3": "cell phone"})
    assert out["category_leak_images"] == 1 and out["images_sharing_text"] == 2
    assert out["unique_texts"] == 2 and out["top1_opener_share"] == round(2 / 3, 3)
