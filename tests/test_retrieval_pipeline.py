"""Reproducible CPU integration; all images/models/ratings here are synthetic."""

import json
from pathlib import Path
import numpy as np
import pytest
import torch
from adstyle.clip.fixtures import make_fixture
from adstyle.clip.dataset import StyleDataset
from adstyle.clip.model import (
    make_mock_bundle,
    inject_vision_lora,
    load_adapter,
    save_adapter,
)
from adstyle.clip.trainer import TrainConfig, train, load_relations, relations_for
from adstyle.search.embed_gallery import build_gallery
from adstyle.search.retrieve import load_index, search
from adstyle.evaluation.retrieval import evaluate_pair, resolve_labels
from adstyle.utils.artifacts import sha256, write_json, object_hash


@pytest.fixture
def data(tmp_path):
    manifest, captions, splits = make_fixture(tmp_path / "fixture", tmp_path)

    def dataset(split="train", **kwargs):
        return StyleDataset(
            manifest,
            captions,
            splits,
            split,
            root=tmp_path,
            allow_mock=kwargs.pop("allow_mock", True),
            **kwargs,
        )

    return tmp_path, manifest, captions, splits, dataset


def test_full_cpu_training_index_retrieval_evaluation(data):
    root, _, _, _, dataset = data
    bundle = make_mock_bundle()
    inject_vision_lora(bundle)
    before = {n: p.detach().clone() for n, p in bundle.model.named_parameters()}
    report = train(
        bundle,
        dataset(),
        dataset("val"),
        root / "train",
        TrainConfig(batch_size=4, epochs=1, max_steps=1),
    )
    changed = [
        n for n, p in bundle.model.named_parameters() if not torch.equal(p, before[n])
    ]
    assert changed and all("vision_model" in n and ".lora_" in n for n in changed)
    assert report["status"] == "CPU_MOCK" and report["peak_vram_bytes"] is None
    events = [
        json.loads(line)
        for line in (root / "train/events.jsonl").read_text().splitlines()
    ]
    assert events[0]["gradient_norms"] and np.isfinite(events[0]["loss"])
    tuned = make_mock_bundle()
    load_adapter(tuned, Path(report["latest_checkpoint"]) / "adapter")
    q = [
        {
            "schema_version": "1.0.0",
            "is_mock": True,
            "query_id": "q1",
            "text_en": "Warm studio",
            "author_id": "fixture",
            "source": "synthetic",
            "query_version": "v1",
            "category_cross": True,
        }
    ]
    runs = {}
    for name, model in [("base", make_mock_bundle()), ("lora", tuned)]:
        meta = build_gallery(model, dataset("test"), root / name, batch_size=2)
        vectors, ids, rows, _ = load_index(root / name, bundle=model, root=root)
        assert vectors.dtype == np.float32 and vectors.shape == (6, 512)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
        assert ids == [r["image_id"] for r in rows]
        hits = search(model, root / name, q[0]["text_en"], root=root)
        assert len(hits) == 5 and all((root / r["image_path"]).is_file() for r in hits)
        runs[name] = {
            "schema_version": "1.0.0",
            "queries_sha256": object_hash(q),
            "index_meta": meta,
            "image_ids": ids,
            "rankings": {"q1": hits},
        }
    labels = [
        {
            "schema_version": "1.0.0",
            "is_mock": True,
            "query_id": "q1",
            "image_id": iid,
            "annotator_id": "fixture",
            "grade": i % 3,
            "notes": "toy only",
            "label_version": "v1",
        }
        for i, iid in enumerate(ids)
    ]
    result = evaluate_pair(runs["base"], runs["lora"], q, labels, allow_mock=True)
    assert (
        result["status"] == "CPU_MOCK"
        and result["metrics"]["base"]["judged_coverage_at_5"] == 1
    )
    assert result["bootstrap"]["delta_lora_minus_base"]["p_at_5"]["ci_95"] is None
    blocked = evaluate_pair(runs["base"], runs["lora"], q, [], allow_mock=True)
    assert blocked["status"] == "BLOCKED" and blocked["metrics"] is None
    with pytest.raises(ValueError):
        load_index(root / "base", bundle=tuned, root=root)
    runs["lora"]["index_meta"]["preprocessing"] = {"wrong": True}
    with pytest.raises(ValueError, match="unfair"):
        evaluate_pair(runs["base"], runs["lora"], q, labels, allow_mock=True)


def test_resume_matches_uninterrupted_optimizer_steps(data):
    root, _, _, _, dataset = data

    def bundle():
        b = make_mock_bundle()
        inject_vision_lora(b)
        return b

    full = bundle()
    train(
        full,
        dataset(),
        dataset("val"),
        root / "full",
        TrainConfig(batch_size=4, epochs=1, max_steps=3, gradient_accumulation=2),
    )
    first = bundle()
    r = train(
        first,
        dataset(),
        dataset("val"),
        root / "first",
        TrainConfig(batch_size=4, epochs=1, max_steps=1, gradient_accumulation=2),
    )
    checkpoint = Path(r["latest_checkpoint"])
    resumed = make_mock_bundle()
    load_adapter(resumed, checkpoint / "adapter", trainable=True)
    train(
        resumed,
        dataset(),
        dataset("val"),
        root / "resume",
        TrainConfig(batch_size=4, epochs=1, max_steps=3, gradient_accumulation=2),
        resume=checkpoint,
    )
    assert all(
        torch.equal(p, dict(resumed.model.named_parameters())[name])
        for name, p in full.model.named_parameters()
    )
    other = make_mock_bundle()
    load_adapter(other, checkpoint / "adapter", trainable=True)
    with pytest.raises(ValueError, match="resume config"):
        train(
            other,
            dataset(),
            dataset("val"),
            root / "wrong-resume",
            TrainConfig(batch_size=4, max_steps=3, learning_rate=0.5),
            resume=checkpoint,
        )


def test_dataset_mock_malformed_and_missing_image(data):
    root, manifest, captions, splits, dataset = data
    with pytest.raises(ValueError, match="mock"):
        dataset(allow_mock=False)
    rows = dataset().rows
    path = root / rows[0]["image_path"]
    path.unlink()
    with pytest.raises(ValueError, match="image"):
        dataset()


def test_dataset_group_and_sha_leakage(data):
    _, manifest, captions, splits, dataset = data
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    rows[14]["duplicate_group_id"] = rows[0]["duplicate_group_id"]
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for path in splits.glob("*.jsonl"):
        assignments = [json.loads(line) for line in path.read_text().splitlines()]
        for r in assignments:
            r["manifest_sha256"] = sha256(manifest)
            if r["image_id"] == rows[14]["image_id"]:
                r["duplicate_group_id"] = rows[0]["duplicate_group_id"]
        path.write_text("".join(json.dumps(r) + "\n" for r in assignments))
    with pytest.raises(ValueError, match="group leakage"):
        dataset()


def test_index_order_version_paths_and_dimensions(data):
    root, _, _, _, dataset = data
    model = make_mock_bundle()
    index = root / "index"
    build_gallery(model, dataset("test"), index)
    meta = json.loads((index / "index_meta.json").read_text())
    original = dict(meta)
    meta["schema_version"] = "999"
    write_json(index / "index_meta.json", meta)
    with pytest.raises(ValueError, match="version"):
        load_index(index, root=root)
    write_json(index / "index_meta.json", original)
    ids = json.loads((index / "image_ids.json").read_text())
    write_json(index / "image_ids.json", ids[::-1])
    meta = dict(original)
    meta["image_ids_sha256"] = sha256(index / "image_ids.json")
    write_json(index / "index_meta.json", meta)
    with pytest.raises(ValueError, match="order"):
        load_index(index, root=root)
    write_json(index / "image_ids.json", ids)
    write_json(index / "index_meta.json", original)
    vectors = np.load(index / "embeddings.npy")
    np.save(index / "embeddings.npy", vectors[:, :256])
    meta = dict(original)
    meta["embeddings_sha256"] = sha256(index / "embeddings.npy")
    write_json(index / "index_meta.json", meta)
    with pytest.raises(ValueError, match="dimension"):
        load_index(index, root=root)
    np.save(index / "embeddings.npy", vectors)
    write_json(index / "index_meta.json", original)
    (root / dataset("test").rows[0]["image_path"]).unlink()
    with pytest.raises(ValueError, match="image"):
        search(model, index, "warm studio", root=root)


def test_checkpoint_hash_and_safe_training_gates(data):
    root, _, _, _, dataset = data
    model = make_mock_bundle()
    inject_vision_lora(model)
    save_adapter(model, root / "adapter")
    path = root / "adapter/adapter_model.safetensors"
    path.write_bytes(path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_adapter(make_mock_bundle(), root / "adapter")
    with pytest.raises(ValueError, match="approval"):
        TrainConfig().validate(False, 2000)
    with pytest.raises(ValueError, match="MPS"):
        TrainConfig(device="mps").validate(True, 12)
    with pytest.raises(ValueError, match="held-out"):
        build_gallery(make_mock_bundle(), dataset(), root / "leaked")
    with pytest.raises(ValueError, match="multi_positive"):
        train(
            model,
            dataset(),
            dataset("val"),
            root / "unreviewed",
            TrainConfig(loss_mode="multi_positive"),
        )


def test_reviewed_relations_and_disagreement(data):
    root, _, _, _, dataset = data
    items = [dataset()[i] for i in range(3)]
    args, _ = relations_for(
        items,
        TrainConfig(loss_mode="multi_positive"),
        {items[0]["image_id"]: "s", items[1]["image_id"]: "s"},
    )
    assert args["positives"].tolist() == [
        [True, True, False],
        [True, True, False],
        [False, False, True],
    ]
    path = root / "relations.jsonl"
    path.write_text(
        json.dumps(
            {
                "image_id": items[0]["image_id"],
                "style_group": "s",
                "human_reviewed": False,
                "evidence": "caption",
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="human_reviewed"):
        load_relations(path, dataset())
    label = {
        "schema_version": "1.0.0",
        "is_mock": True,
        "query_id": "q",
        "image_id": "i",
        "annotator_id": "a",
        "grade": 0,
        "notes": "",
        "label_version": "v1",
    }
    with pytest.raises(ValueError, match="disagreement"):
        resolve_labels(
            [label, {**label, "annotator_id": "b", "grade": 2}], {"q"}, {"i"}, True
        )
    result = resolve_labels(
        [
            label,
            {**label, "annotator_id": "b", "grade": 2},
            {**label, "annotator_id": "adjudicated", "grade": 1},
        ],
        {"q"},
        {"i"},
        True,
    )
    assert result["q"]["i"] == 1


def test_trained_adapter_rejects_relabelled_training_gallery(data):
    root, _, _, _, dataset = data
    bundle = make_mock_bundle()
    inject_vision_lora(bundle)
    train(
        bundle,
        dataset(),
        dataset("val"),
        root / "training",
        TrainConfig(batch_size=4, epochs=1, max_steps=1),
    )
    # Re-labelling train as test must not bypass the adapter's saved training provenance.
    leaked = dataset()
    leaked.split = "test"
    with pytest.raises(ValueError, match="training.*leakage"):
        build_gallery(bundle, leaked, root / "leaked-gallery")


def test_resume_unsupported_checkpoint_version(data):
    root, _, _, _, dataset = data
    bundle = make_mock_bundle()
    inject_vision_lora(bundle)
    run = train(
        bundle,
        dataset(),
        dataset("val"),
        root / "run",
        TrainConfig(batch_size=4, max_steps=1),
    )
    checkpoint = Path(run["latest_checkpoint"])
    meta = json.loads((checkpoint / "checkpoint.json").read_text())
    meta["schema_version"] = "999"
    write_json(checkpoint / "checkpoint.json", meta)
    resumed = make_mock_bundle()
    load_adapter(resumed, checkpoint / "adapter", trainable=True)
    with pytest.raises(ValueError, match="version"):
        train(
            resumed,
            dataset(),
            dataset("val"),
            root / "resume",
            TrainConfig(batch_size=4, max_steps=2),
            resume=checkpoint,
        )


def test_partial_epoch_validation_does_not_advance_early_stop(data):
    root, _, _, _, dataset = data
    bundle = make_mock_bundle()
    inject_vision_lora(bundle)
    run = train(
        bundle,
        dataset(),
        dataset("val"),
        root / "partial",
        TrainConfig(batch_size=4, max_steps=1),
    )
    meta = json.loads((Path(run["latest_checkpoint"]) / "checkpoint.json").read_text())
    assert meta["best_val_loss"] is None
    assert meta["bad_epochs"] == 0


def test_real_train_row_gate_defaults_to_pilot_and_expands_only_explicitly():
    base = dict(device="cuda", gpu_approved=True, batch_size=16)
    with pytest.raises(ValueError, match="1500"):
        TrainConfig(**base).validate(False, 10126)
    with pytest.raises(ValueError, match="1500"):
        TrainConfig(**base, max_train_rows=12000).validate(False, 1000)
    with pytest.raises(ValueError, match="max_train_rows"):
        TrainConfig(**base, max_train_rows=1000).validate(False, 2000)
    # Explicit expansion passes the row gate; remaining checks are about CUDA itself.
    try:
        TrainConfig(**base, max_train_rows=12000).validate(False, 10126)
    except ValueError as exc:
        assert "CUDA unavailable" in str(exc)
