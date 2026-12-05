"""Always recompute the entire selected gallery with the current vision adapter."""

from datetime import datetime, timezone
import json
from pathlib import Path
import uuid
import numpy as np
import torch
from adstyle.clip.model import normalize
from adstyle.clip.dataset import make_loader
from adstyle.search.retrieve import MODEL_KEYS, SORTING
from adstyle.utils.artifacts import write_json, sha256


def build_gallery(bundle, dataset, output, *, batch_size=16, role="evaluation"):
    if role not in ("evaluation", "demo") or (
        role == "evaluation" and dataset.split not in ("val", "test")
    ):
        raise ValueError("evaluation requires held-out val/test gallery")
    if bundle.provenance["is_mock"] != dataset.is_mock:
        raise ValueError("model/data mock mismatch")
    if "lora_targets" in bundle.provenance and bundle.adapter_sha256 is None:
        raise ValueError("save adapter before indexing")
    training = bundle.provenance.get("training_identity")
    if (
        role == "evaluation"
        and "lora_targets" in bundle.provenance
        and training is None
    ):
        raise ValueError("adapter lacks audited training provenance")
    if role == "evaluation" and training:
        for key, stored in [
            ("image_id", "image_ids"),
            ("duplicate_group_id", "duplicate_groups"),
            ("sha256", "image_sha256"),
        ]:
            if {r[key] for r in dataset.rows} & set(training[stored]):
                raise ValueError("adapter training/gallery leakage: " + key)
        if (
            training["data"]["all_splits_sha256"]
            != dataset.provenance["all_splits_sha256"]
        ):
            raise ValueError(
                "gallery split provenance differs from audited adapter training split"
            )
    path = Path(output)
    path.mkdir(parents=True, exist_ok=False)
    bundle.model.eval()
    device = next(bundle.model.parameters()).device
    vectors = []
    with torch.no_grad():
        for items in make_loader(dataset, batch_size):
            pixels = bundle.encode_images([x["image"] for x in items]).to(device)
            vectors.append(
                normalize(bundle.model.get_image_features(pixel_values=pixels))
                .cpu()
                .numpy()
            )
    vectors = np.concatenate(vectors).astype(np.float32)
    if vectors.shape != (len(dataset), 512):
        raise ValueError("CLIP projection must be 512D")
    np.save(path / "embeddings.npy", vectors, allow_pickle=False)
    ids = [r["image_id"] for r in dataset.rows]
    write_json(path / "image_ids.json", ids)
    rows = [
        {
            key: r[key]
            for key in (
                "schema_version",
                "is_mock",
                "image_id",
                "image_path",
                "category",
                "duplicate_group_id",
            )
        }
        for r in dataset.rows
    ]
    (path / "metadata.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    meta = {key: bundle.provenance.get(key) for key in MODEL_KEYS}
    meta.update(
        schema_version=dataset.schema_version,
        is_mock=dataset.is_mock,
        index_id=uuid.uuid4().hex,
        adapter_sha256=bundle.adapter_sha256,
        embedding_dim=512,
        row_count=len(ids),
        dtype="float32",
        normalized=True,
        gallery_role=role,
        gallery_split=dataset.split if role == "evaluation" else "mixed_demo",
        sorting=SORTING,
        **dataset.provenance,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    meta["training_identity"] = training
    for file, key in [
        ("embeddings.npy", "embeddings_sha256"),
        ("image_ids.json", "image_ids_sha256"),
        ("metadata.jsonl", "metadata_sha256"),
    ]:
        meta[key] = sha256(path / file)
    write_json(path / "index_meta.json", meta)
    return meta
