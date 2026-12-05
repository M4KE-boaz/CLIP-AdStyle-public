"""Resumable CPU mocks and an explicitly gated, local-only frozen Qwen backend.

Real adapter API reference (checked 2026-11-10):
https://huggingface.co/docs/transformers/model_doc/qwen3_vl
Runtime compatibility and actual weights remain separate checks.
"""

import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import time

from .schema import SCHEMA_VERSION, STYLE_FIELDS, FIELDS_BY_VERSION, validate_caption
from adstyle.data.contracts import DATA_VERSIONS, data_version

MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
PROMPT_VERSION = "background-style-v1"
STYLE_PROMPT = (
    "Describe only the visible advertising background style in English. Ignore the "
    "foreground product identity, brand, category and text as caption subjects. "
    "Do not infer unseen materials or invent details. Use 'unknown' for uncertain "
    "features. Return only one JSON object, no Markdown, with exactly these string "
    "keys: palette, lighting, setting, background_material, composition, mood, "
    "style_caption_en. The final style_caption_en is a concise English background "
    "style sentence. This is a noisy pseudo-label, not a verified annotation."
)

STYLE_PROMPT_V2 = STYLE_PROMPT.replace(
    "palette, lighting, setting, background_material, composition, mood, ",
    "palette, lighting, background, composition, ",
)


class MockCaptioner:
    is_mock = True
    model_id = "mock/background-style-v1"
    model_revision = "mock-v1"

    schema_version = "1.0.0"

    def __init__(self, schema_version="1.0.0"):
        self.schema_version = schema_version

    def caption(self, image_path):
        return {
            **{field: "unknown" for field in FIELDS_BY_VERSION[self.schema_version]},
            "style_caption_en": "MOCK: synthetic background style for pipeline testing only.",
        }


class QwenCaptioner:
    """No import/load until called; no network fallback under any configuration."""

    is_mock = False
    model_id = MODEL_ID

    def __init__(
        self,
        *,
        revision,
        allow_real=False,
        device="cuda",
        max_new_tokens=256,
        schema_version="2.0.0",
    ):
        if not allow_real:
            raise ValueError(
                "real Qwen requires explicit authorized compute approval (--allow-real)"
            )
        if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
            raise ValueError("revision must be a pinned 40-character commit hash")
        if device not in {"cpu", "cuda", "mps"}:
            raise ValueError("unsupported device")
        if schema_version not in DATA_VERSIONS:
            raise ValueError("unsupported Qwen output schema")
        self.schema_version = schema_version
        self.model_revision = revision
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._model = self._processor = self._torch = None

    def compatibility(self):
        report = {
            "model_id": MODEL_ID,
            "model_revision": self.model_revision,
            "status": "BLOCKED",
            "versions": {},
            "reason": None,
            "weights_loaded": False,
        }
        for package in ("torch", "transformers"):
            try:
                report["versions"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                report["reason"] = f"missing dependency: {package}"
                return report
        try:
            import transformers

            if not hasattr(
                transformers, "Qwen3VLForConditionalGeneration"
            ) or not hasattr(transformers, "AutoProcessor"):
                raise ImportError(
                    "required Qwen3VLForConditionalGeneration/AutoProcessor API absent"
                )
            report["status"] = "API_AVAILABLE_WEIGHTS_NOT_TESTED"
        except Exception as exc:
            report["reason"] = f"API import failed: {type(exc).__name__}: {exc}"
        return report

    def _load(self):
        if self._model is not None:
            return
        compat = self.compatibility()
        if compat["status"] == "BLOCKED":
            raise RuntimeError(f"Qwen compatibility BLOCKED: {compat['reason']}")
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; do not silently switch device")
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        # Fixed repo/revision + local_files_only prevents unapproved model downloads.
        kwargs = dict(
            revision=self.model_revision, local_files_only=True, trust_remote_code=False
        )
        self._processor = AutoProcessor.from_pretrained(MODEL_ID, **kwargs)
        if not callable(getattr(self._processor, "apply_chat_template", None)):
            raise RuntimeError("processor does not support apply_chat_template")
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            dtype=torch.float32 if self.device == "cpu" else torch.float16,
            attn_implementation="sdpa",
            **kwargs,
        ).to(self.device)
        self._model.eval()
        self._model.requires_grad_(False)
        self._torch = torch

    def caption(self, image_path):
        self._load()
        from PIL import Image, ImageOps

        with Image.open(image_path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {
                            "type": "text",
                            "text": (
                                STYLE_PROMPT_V2
                                if self.schema_version == "2.0.0"
                                else STYLE_PROMPT
                            ),
                        },
                    ],
                }
            ]
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self._model.device)
            inputs.pop("token_type_ids", None)
            with self._torch.inference_mode():
                tokens = self._model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
                )
            trimmed = [out[len(inp) :] for inp, out in zip(inputs["input_ids"], tokens)]
            text = self._processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
        return json.loads(text)


def make_record(image_id, backend, content=None, error_reason=None):
    version = getattr(backend, "schema_version", "1.0.0")
    fields = FIELDS_BY_VERSION[version]
    if error_reason is not None:
        content = {field: "unknown" for field in fields}
    if not isinstance(content, dict) or set(content) != set(fields):
        raise ValueError(
            "model output must contain exactly the versioned style string fields"
        )
    return {
        "schema_version": version,
        "is_mock": backend.is_mock,
        "image_id": image_id,
        **content,
        "model_id": backend.model_id,
        "model_revision": backend.model_revision,
        "caption_prompt_version": (
            "background-style-v2" if version == "2.0.0" else PROMPT_VERSION
        ),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "error" if error_reason else "valid",
        "error_reason": error_reason,
    }


def _append(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_atomic(path, records):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _existing(path, repair_tail=False):
    if not path.exists():
        return {}
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    records = {}
    offset = 0
    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            if i != len(lines) - 1 or line.endswith(b"\n") or not repair_tail:
                raise ValueError(
                    "malformed/partial caption JSONL; inspect or use --repair-tail for unfinished final line"
                ) from exc
            backup = path.with_name(path.name + f".tail-{time.time_ns()}.bak")
            backup.write_bytes(raw)
            with path.open("r+b") as stream:
                stream.truncate(offset)
            break
        errors = validate_caption(record)
        if errors:
            raise ValueError(f"invalid existing caption line {i + 1}: {errors}")
        if record["image_id"] in records:
            raise ValueError("duplicate existing caption image_id")
        records[record["image_id"]] = record
        offset += len(line)
    if path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        # A complete JSON record survived a crash just before its newline.
        with path.open("ab") as stream:
            stream.write(b"\n")
    return records


def _input_rows(manifest_path, root):
    rows, seen = [], set()
    for line_no, line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed manifest line {line_no}") from exc
        if not isinstance(row, dict):
            raise ValueError("manifest rows must be objects")
        if row.get("status") != "valid":
            continue
        image_id = row.get("image_id")
        if not isinstance(image_id, str) or image_id in seen:
            raise ValueError("missing or duplicate manifest image_id")
        seen.add(image_id)
        if (
            row.get("schema_version") not in DATA_VERSIONS
            or type(row.get("is_mock")) is not bool
        ):
            raise ValueError("invalid manifest schema_version/is_mock")
        value = row.get("image_path")
        if not isinstance(value, str) or not value or "\\" in value:
            raise ValueError("image_path must be repo-relative POSIX")
        relative = PurePosixPath(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe image_path")
        resolved = (root / value).resolve()
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError(f"image path missing or outside root: {value}")
        rows.append((row, resolved))
    return sorted(rows, key=lambda pair: pair[0]["image_id"])


def generate_captions(
    manifest_path,
    output_path,
    *,
    backend=None,
    mock_captioner=False,
    dry_run=False,
    limit=50,
    batch_size=1,
    max_retries=2,
    repair_tail=False,
    qc_output=None,
    qc_size=200,
    seed=42,
    allow_bulk=False,
    root=None,
):
    """Process small serial micro-batches, checkpoint each record, never call networks.

    Failed records are replaced atomically on resume; successful records are skipped.
    A separate errors JSONL retains retry history. One writer per output is required
    and enforced using a sibling exclusive lock file (stale lock needs inspection).
    """
    if limit < 1 or batch_size < 1 or not 0 <= max_retries <= 10 or qc_size < 1:
        raise ValueError("invalid limit/batch_size/max_retries/qc_size")
    if limit > 100 and not allow_bulk:
        raise ValueError(
            "limit above pilot size 100 needs explicit --allow-bulk approval"
        )
    root = Path(root or Path.cwd()).resolve()
    source, output = Path(manifest_path), Path(output_path)
    rows = _input_rows(source, root)
    version = data_version([row for row, _ in rows]) if rows else "2.0.0"
    selected = rows[:limit]
    if dry_run:
        return {
            "mode": "DRY_RUN",
            "eligible": len(rows),
            "selected": len(selected),
            "written": 0,
            "failed": 0,
            "skipped_existing": 0,
        }
    if backend is None:
        if not mock_captioner:
            raise ValueError(
                "choose --mock-captioner, --dry-run, or an explicitly authorized real backend"
            )
        backend = MockCaptioner(version)
    if getattr(backend, "schema_version", "1.0.0") != version:
        raise ValueError("backend/manifest schema version mismatch")
    if not backend.is_mock and any(row["is_mock"] for row, _ in selected):
        raise ValueError("real captioning rejects mock manifest data")
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ValueError(
            "caption output lock exists; inspect other writer/stale lock before retry"
        ) from exc
    os.close(descriptor)
    started = time.perf_counter()
    report = {
        "mode": "CPU_MOCK" if backend.is_mock else "REAL",
        "eligible": len(rows),
        "selected": len(selected),
        "written": 0,
        "failed": 0,
        "skipped_existing": 0,
        "batch_size": batch_size,
        "max_retries": max_retries,
        "model_id": backend.model_id,
        "model_revision": backend.model_revision,
    }
    try:
        existing = _existing(output, repair_tail)
        if any(r["schema_version"] != version for r in existing.values()):
            raise ValueError("existing caption schema mismatch; use a new output path")
        for record in existing.values():
            if (
                record["is_mock"],
                record["model_id"],
                record["model_revision"],
                record["caption_prompt_version"],
            ) != (
                backend.is_mock,
                backend.model_id,
                backend.model_revision,
                PROMPT_VERSION,
            ):
                raise ValueError(
                    "existing output mode/model/revision/prompt differs; use a new output path"
                )
        state_path = output.with_name(output.name + ".state.json")
        state = {
            "manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "model_id": backend.model_id,
            "model_revision": backend.model_revision,
            "caption_prompt_version": (
                "background-style-v2" if version == "2.0.0" else PROMPT_VERSION
            ),
            "is_mock": backend.is_mock,
        }
        if existing and not state_path.exists():
            raise ValueError(
                "existing captions lack source provenance state; use a new output path"
            )
        if state_path.exists() and json.loads(state_path.read_text()) != state:
            raise ValueError("manifest/provenance changed; use a new output path")
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        errors_path = output.with_name(output.name + ".errors.jsonl")
        for start in range(0, len(selected), batch_size):
            for row, image_path in selected[start : start + batch_size]:
                image_id = row["image_id"]
                if image_id in existing and existing[image_id]["status"] == "valid":
                    report["skipped_existing"] += 1
                    continue
                for attempt in range(max_retries + 1):
                    try:
                        record = make_record(
                            image_id, backend, backend.caption(image_path)
                        )
                        validation = validate_caption(record)
                        if validation:
                            raise ValueError("; ".join(validation))
                        break
                    except Exception as exc:
                        reason = f"{type(exc).__name__}: {exc}"
                        _append(
                            errors_path,
                            {
                                "image_id": image_id,
                                "attempt": attempt + 1,
                                "is_mock": backend.is_mock,
                                "model_id": backend.model_id,
                                "model_revision": backend.model_revision,
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                                "error_reason": reason,
                            },
                        )
                        record = make_record(image_id, backend, error_reason=reason)
                replacing_error = image_id in existing
                existing[image_id] = record
                if replacing_error:
                    _write_atomic(output, existing.values())
                else:
                    _append(output, record)
                report["written"] += 1
                report["failed"] += record["status"] == "error"
        if qc_output is not None:
            qc = Path(qc_output)
            qc.parent.mkdir(parents=True, exist_ok=True)
            candidates = sorted(
                key for key, record in existing.items() if record["status"] == "valid"
            )
            sample = sorted(
                random.Random(seed).sample(candidates, min(qc_size, len(candidates)))
            )
            # Never erase a user's completed human annotation sheet on resume.
            if not qc.exists():
                with qc.open("x", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["image_id", "judgment", "error_type", "notes"])
                    writer.writerows([image_id, "", "", ""] for image_id in sample)
            report["qc_sample_size"] = len(sample)
        report["elapsed_seconds"] = time.perf_counter() - started
        output.with_name(output.name + ".report.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        return report
    finally:
        lock.unlink()
