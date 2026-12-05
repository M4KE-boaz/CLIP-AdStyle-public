"""Real PyTorch/PEFT on a tiny random CLIP, never pretrained downloads."""

import math
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
from adstyle.clip.model import (
    make_mock_bundle,
    inject_vision_lora,
    audit_trainable,
    load_adapter,
    save_adapter,
)
from adstyle.clip.losses import contrastive_loss, ambiguous_pairs
from adstyle.search.retrieve import cosine_top_k
from adstyle.evaluation.retrieval import (
    ranking_metrics,
    validate_queries,
    resolve_labels,
)


def test_only_vision_lora_changes_after_optimizer_step(tmp_path):
    bundle = make_mock_bundle(seed=7)
    inject_vision_lora(bundle, rank=2, alpha=4)
    before = {name: p.detach().clone() for name, p in bundle.model.named_parameters()}
    encoded = bundle.encode_batch(
        [Image.new("RGB", (16, 16), color) for color in ("red", "blue", "green")],
        ["warm red", "cool blue", "green studio"],
    )
    image, text = bundle.embeddings(encoded)
    assert image.shape == text.shape == (3, 512)
    assert torch.allclose(image.norm(dim=1), torch.ones(3), atol=1e-5)
    loss = contrastive_loss(image, text)
    optimizer = torch.optim.AdamW(
        [p for p in bundle.model.parameters() if p.requires_grad], lr=1e-3
    )
    loss.backward()
    assert all(
        p.grad is None
        for name, p in bundle.model.named_parameters()
        if not p.requires_grad
    )
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in bundle.model.parameters()
        if p.requires_grad
    )
    optimizer.step()
    changed = [
        name
        for name, p in bundle.model.named_parameters()
        if not torch.equal(before[name], p)
    ]
    assert changed and all("vision_model" in n and "lora_" in n for n in changed)
    audit = audit_trainable(bundle)
    assert audit["trainable_count"] > 0
    path = tmp_path / "adapter"
    save_adapter(bundle, path)
    restored = make_mock_bundle(seed=7)
    load_adapter(restored, path)
    restored.model.eval()
    bundle.model.eval()
    assert torch.allclose(
        bundle.embeddings(encoded)[0], restored.embeddings(encoded)[0]
    )
    with pytest.raises(ValueError, match="provenance"):
        load_adapter(make_mock_bundle(seed=8), path)


def test_missing_targets_fail():
    bundle = make_mock_bundle()
    bundle.model.vision_model = torch.nn.Identity()
    with pytest.raises(ValueError, match="target"):
        inject_vision_lora(bundle)


def test_losses_hand_calculation_masking_and_mult_positive():
    image = torch.eye(2, requires_grad=True)
    text = torch.eye(2)
    expected = math.log1p(math.exp(-1))
    assert contrastive_loss(image, text, temperature=1).item() == pytest.approx(
        expected
    )
    mask = torch.tensor([[False, True], [True, False]])
    assert contrastive_loss(
        image, text, temperature=1, ambiguous=mask
    ).item() == pytest.approx(0)
    positives = torch.ones((2, 2), dtype=torch.bool)
    loss = contrastive_loss(image, text, temperature=1, positives=positives)
    assert loss.item() == pytest.approx(0)
    loss.backward()
    assert torch.isfinite(image.grad).all()
    with pytest.raises(ValueError):
        contrastive_loss(torch.empty(0, 3), torch.empty(0, 3))
    with pytest.raises(ValueError):
        contrastive_loss(image, text, positives=torch.zeros(2, 2, dtype=torch.bool))
    with pytest.raises(ValueError):
        contrastive_loss(image, text, temperature=0)
    repeated = ambiguous_pairs(["same", "same"], ["g1", "g2"])
    assert repeated.tolist() == [[False, True], [True, False]]


def test_toy_cosine_top_k_and_ties():
    vectors = np.array([[1, 0], [0, 1], [-1, 0], [1, 0]], dtype=np.float32)
    order, scores = cosine_top_k(
        vectors, np.array([1, 0], dtype=np.float32), ["d", "b", "c", "a"], 4
    )
    assert order.tolist() == [3, 0, 1, 2]
    assert scores.tolist() == [1, 1, 0, -1]
    with pytest.raises(ValueError):
        cosine_top_k(vectors, np.zeros(2), ["d", "b", "c", "a"], 5)


def test_handcrafted_metrics_and_null_idcg():
    metrics = ranking_metrics(
        ["a", "b", "c", "d", "e"], {"a": 2, "b": 0, "c": 1, "d": None, "e": 0}
    )
    assert metrics["p_at_5"] == pytest.approx(0.4)
    assert metrics["ndcg_at_5"] == pytest.approx((3 + 1 / 2) / (3 + 1 / math.log2(3)))
    assert metrics["judged_coverage_at_5"] == pytest.approx(0.8)
    assert ranking_metrics(["a"], {"a": 0})["ndcg_at_5"] is None
    assert ranking_metrics(["a"], {"a": 1})["p_at_5"] == pytest.approx(0.2)


def test_duplicate_queries_and_ratings_fail():
    query = {
        "schema_version": "1.0.0",
        "is_mock": True,
        "query_id": "q",
        "text_en": "warm light",
        "source": "synthetic",
        "author_id": "fixture",
        "query_version": "v1",
        "category_cross": True,
    }
    with pytest.raises(ValueError):
        validate_queries([query, query], allow_mock=True)
    label = {
        "schema_version": "1.0.0",
        "is_mock": True,
        "query_id": "q",
        "image_id": "bg60k/a",
        "annotator_id": "fixture",
        "grade": 2,
        "notes": "",
        "label_version": "v1",
    }
    with pytest.raises(ValueError):
        resolve_labels([label, label], {"q"}, {"bg60k/a"}, allow_mock=True)


def test_query_length_rejected_caption_truncation_logged():
    bundle = make_mock_bundle()
    with pytest.raises(ValueError, match="77"):
        bundle.encode_query("a" * 100)
    encoded = bundle.encode_batch([Image.new("RGB", (16, 16))], ["a" * 100])
    assert encoded["truncated"] == [True]
