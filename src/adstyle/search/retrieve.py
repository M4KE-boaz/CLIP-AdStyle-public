"""Deterministic cosine retrieval and strict artifact compatibility checks."""

import json
from pathlib import Path
import numpy as np
from adstyle.utils.artifacts import ROOT, read_jsonl, sha256, safe_image_path
from adstyle.data.contracts import DATA_VERSIONS, valid_id

SORTING = "score_desc_image_id_asc"
MODEL_KEYS = (
    "base_model_id",
    "base_model_revision",
    "processor_revision",
    "preprocessing",
    "base_config_sha256",
    "base_files_sha256",
)


def cosine_top_k(vectors, query, image_ids, k=5):
    vectors = np.asarray(vectors)
    query = np.asarray(query)
    if (
        vectors.ndim != 2
        or query.shape != (vectors.shape[1],)
        or not len(vectors)
        or len(image_ids) != len(vectors)
        or len(set(image_ids)) != len(image_ids)
        or type(k) is not int
        or k < 1
    ):
        raise ValueError("invalid retrieval shapes/IDs/k")
    if not np.isfinite(vectors).all() or not np.isfinite(query).all():
        raise ValueError("nonfinite embedding")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4) or not np.isclose(
        np.linalg.norm(query), 1, atol=1e-4
    ):
        raise ValueError("embeddings must be L2 normalized, nonzero")
    scores = vectors @ query
    order = np.lexsort((np.asarray(image_ids), -scores))[:k]
    return order, scores[order]


def load_index(directory, *, bundle=None, root=ROOT):
    path = Path(directory)
    meta = json.loads((path / "index_meta.json").read_text())
    if meta.get("schema_version") not in DATA_VERSIONS:
        raise ValueError("unsupported index version")
    for file, key in [
        ("embeddings.npy", "embeddings_sha256"),
        ("image_ids.json", "image_ids_sha256"),
        ("metadata.jsonl", "metadata_sha256"),
    ]:
        if sha256(path / file) != meta.get(key):
            raise ValueError("index checksum mismatch: " + file)
    ids = json.loads((path / "image_ids.json").read_text())
    rows = read_jsonl(path / "metadata.jsonl", "image_id")
    vectors = np.load(path / "embeddings.npy", allow_pickle=False)
    if (
        vectors.dtype != np.float32
        or vectors.shape != (len(ids), 512)
        or meta.get("embedding_dim") != 512
        or meta.get("row_count") != len(ids)
        or meta.get("dtype") != "float32"
        or meta.get("normalized") is not True
        or not ids
        or len(set(ids)) != len(ids)
        or [row["image_id"] for row in rows] != ids
    ):
        raise ValueError("index dimension/row order mismatch")
    cosine_top_k(vectors, vectors[0], ids, 1)
    for row in rows:
        if (
            row.get("schema_version") != meta["schema_version"]
            or not valid_id(row.get("image_id"), meta["schema_version"])
            or row.get("is_mock") != meta.get("is_mock")
        ):
            raise ValueError("metadata schema mismatch")
        safe_image_path(row.get("image_path"), root)
    if bundle:
        for key in MODEL_KEYS:
            if meta.get(key) != bundle.provenance.get(key):
                raise ValueError("index/model mismatch: " + key)
        if meta.get("adapter_sha256") != bundle.adapter_sha256:
            raise ValueError("index/adapter mismatch; rebuild gallery")
        if meta.get("is_mock") != bundle.provenance["is_mock"]:
            raise ValueError("index mock mismatch")
    return vectors, ids, rows, meta


def search(bundle, directory, query, *, k=5, root=ROOT):
    vectors, ids, rows, meta = load_index(directory, bundle=bundle, root=root)
    bundle.model.eval()
    embedded = bundle.encode_query(query).cpu().numpy()[0]
    order, scores = cosine_top_k(vectors, embedded, ids, k)
    return [
        {
            "rank": rank,
            "image_id": ids[i],
            "image_path": rows[i]["image_path"],
            "score": float(score),
        }
        for rank, (i, score) in enumerate(zip(order, scores), 1)
    ]


# Stable service boundary for a future UI; caches one local model, no network access.
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class ModelPaths:
    base_model_id: str
    base_model_revision: str
    adapter_path: Path | None
    adapter_sha256: str | None
    processor_revision: str
    local_base_dir: Path | None = None
    is_mock: bool = False
    mock_seed: int = 42


@dataclass(frozen=True)
class SearchResult:
    image_id: str
    image_path: Path
    score: float
    rank: int


@lru_cache(maxsize=1)
def _service_bundle(paths):
    from adstyle.clip.model import make_mock_bundle, load_base, load_adapter

    if paths.is_mock:
        bundle = make_mock_bundle(paths.mock_seed)
    else:
        if paths.local_base_dir is None:
            raise ValueError("local_base_dir required; downloads disabled")
        bundle = load_base(paths.local_base_dir, paths.base_model_revision)
    if paths.adapter_path is not None:
        load_adapter(bundle, paths.adapter_path)
    for key in ("base_model_id", "base_model_revision", "processor_revision"):
        if bundle.provenance[key] != getattr(paths, key):
            raise ValueError("ModelPaths mismatch: " + key)
    if bundle.adapter_sha256 != paths.adapter_sha256:
        raise ValueError("ModelPaths adapter checksum mismatch")
    return bundle


def retrieve_styles(style_query, top_k, index_path, model_paths):
    bundle = _service_bundle(model_paths)
    # Cached weights are immutable; detect an on-disk adapter replacement explicitly.
    if (
        model_paths.adapter_path is not None
        and sha256(Path(model_paths.adapter_path) / "adapter_model.safetensors")
        != model_paths.adapter_sha256
    ):
        raise ValueError(
            "cached adapter replaced; supply new ModelPaths and rebuild gallery"
        )
    return [
        SearchResult(
            r["image_id"], safe_image_path(r["image_path"]), r["score"], r["rank"]
        )
        for r in search(bundle, index_path, style_query, k=top_k)
    ]


def release_search_models():
    """Drop the single CPU model cache before generation or on explicit UI release."""
    _service_bundle.cache_clear()
