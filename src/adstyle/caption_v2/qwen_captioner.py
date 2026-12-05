"""Resumable CPU mocks and an explicitly gated, local-only frozen Qwen backend.

Real adapter API reference (checked 2026-11-10, re-verified on GPU 2026-11-12):
https://huggingface.co/docs/transformers/model_doc/qwen3_vl
Schema: bg60k-style-v2 (five model-generated fields, bare-stem image_id).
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
import statistics
import time

from .schema import (
    APPROVED_MODEL_ID, MANIFEST_SCHEMA_VERSION, SCHEMA_VERSION, STYLE_FIELDS,
    is_valid_image_id, validate_caption, validate_style_content,
)

MODEL_ID = APPROVED_MODEL_ID
PROMPT_VERSION = "background-style-v2"
STYLE_PROMPT = (
    "You are labeling the visual style of an e-commerce advertising image. Describe ONLY "
    "the background and staging around the product: colors, lighting, backdrop surfaces "
    "and scenery, props, and spatial layout. Never name, describe, or color the product "
    "itself; refer to it only as \"the product\". Do not mention its brand, category, or "
    "any text/logos. Describe only what is clearly visible; do not invent materials, light "
    "sources, or camera details. If a property cannot be determined, write \"unknown\".\n"
    "Return exactly one JSON object, no Markdown, with exactly these five string keys:\n"
    "- \"palette\": the dominant background colors (2-6 words).\n"
    "- \"lighting\": the visible lighting, shadows and contrast (3-8 words).\n"
    "- \"background\": the backdrop scene, surfaces, materials, and props (4-12 words).\n"
    "- \"composition\": where the product sits and how space is used (4-10 words).\n"
    "- \"style_caption_en\": one specific English sentence of 25-35 words describing the "
    "background style, combining palette, lighting, background and composition. Avoid "
    "generic praise such as \"premium\" or \"beautiful\" unless visually justified."
)
SENTENCE_PROMPT = (
    "You are labeling the visual style of an e-commerce advertising image. In one specific "
    "English sentence of 25-35 words, describe ONLY the background and staging around the "
    "product: colors, lighting, backdrop surfaces and scenery, props, and spatial layout. "
    "Never name, describe, or color the product itself; refer to it only as \"the product\". "
    "Do not mention its brand, category, or any text. Describe only what is clearly visible. "
    "Return only the sentence."
)
# Same five-field contract, but the sentence is written first (before the attribute
# fields) so it is grounded in the image rather than summarising the other fields.
STYLE_PROMPT_CAPTION_FIRST = (
    "You are labeling the visual style of an e-commerce advertising image. Describe ONLY "
    "the background and staging around the product: colors, lighting, backdrop surfaces "
    "and scenery, props, and spatial layout. Never name, describe, or color the product "
    "itself; refer to it only as \"the product\". Do not mention its brand, category, or "
    "any text/logos. Describe only what is clearly visible; do not invent materials, light "
    "sources, or camera details. If a property cannot be determined, write \"unknown\".\n"
    "Return exactly one JSON object, no Markdown, with exactly these five string keys in "
    "this order:\n"
    "- \"style_caption_en\": one specific English sentence of 25-35 words describing the "
    "background style: colors, lighting, backdrop scene/surfaces/props, and layout. Avoid "
    "generic praise such as \"premium\" or \"beautiful\" unless visually justified.\n"
    "- \"palette\": the dominant background colors (2-6 words).\n"
    "- \"lighting\": the visible lighting, shadows and contrast (3-8 words).\n"
    "- \"background\": the backdrop scene, surfaces, materials, and props (4-12 words).\n"
    "- \"composition\": where the product sits and how space is used (4-10 words)."
)
PROMPTS = {"fields": STYLE_PROMPT, "fields_caption_first": STYLE_PROMPT_CAPTION_FIRST,
           "sentence": SENTENCE_PROMPT}
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_model_json(text):
    """Parse the model reply into the five style fields or raise ValueError."""
    cleaned = _FENCE.sub("", text.strip()).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in model output: {text[:200]!r}")
    try:
        content = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON from model ({exc.msg}): {text[:200]!r}") from exc
    errors = validate_style_content(content)
    if errors:
        raise ValueError("; ".join(errors))
    return {key: " ".join(content[key].split()) for key in STYLE_FIELDS}


class MockCaptioner:
    is_mock = True
    model_id = "mock/background-style-v2"
    model_revision = "mock-v2"

    def caption(self, image_path, attempt=0):
        return {**{field: "unknown" for field in STYLE_FIELDS},
                "style_caption_en": "MOCK: synthetic background style for pipeline testing only."}

    def stats(self):
        return {}


class QwenCaptioner:
    """No import/load until called; no network fallback under any configuration."""
    is_mock = False
    model_id = MODEL_ID

    def __init__(self, *, revision, allow_real=False, device="cuda", max_new_tokens=200,
                 mode="fields", max_pixels=None):
        if not allow_real:
            raise ValueError("real Qwen requires explicit authorized compute approval (--allow-real)")
        if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
            raise ValueError("revision must be a pinned 40-character commit hash")
        if device not in {"cpu", "cuda", "mps"}:
            raise ValueError("unsupported device")
        if mode not in PROMPTS:
            raise ValueError(f"mode must be one of {sorted(PROMPTS)}")
        self.model_revision = revision
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.mode = mode
        self.max_pixels = max_pixels
        self._model = self._processor = self._torch = None
        self._generated_tokens = []
        self._input_tokens = []

    def compatibility(self):
        report = {"model_id": MODEL_ID, "model_revision": self.model_revision,
                  "status": "BLOCKED", "versions": {}, "reason": None,
                  "weights_loaded": False}
        for package in ("torch", "transformers"):
            try:
                report["versions"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                report["reason"] = f"missing dependency: {package}"
                return report
        try:
            import transformers
            if not hasattr(transformers, "Qwen3VLForConditionalGeneration") or not hasattr(transformers, "AutoProcessor"):
                raise ImportError("required Qwen3VLForConditionalGeneration/AutoProcessor API absent")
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
        kwargs = dict(revision=self.model_revision, local_files_only=True, trust_remote_code=False)
        processor_kwargs = {}
        if self.max_pixels:
            processor_kwargs["max_pixels"] = int(self.max_pixels)
        self._processor = AutoProcessor.from_pretrained(MODEL_ID, **kwargs, **processor_kwargs)
        if not callable(getattr(self._processor, "apply_chat_template", None)):
            raise RuntimeError("processor does not support apply_chat_template")
        # Batched decoder-only generation needs left padding.
        self._processor.tokenizer.padding_side = "left"
        dtype = torch.float32 if self.device == "cpu" else (
            torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16)
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_ID, dtype=dtype, attn_implementation="sdpa", **kwargs,
        ).to(self.device)
        self._model.eval()
        self._model.requires_grad_(False)
        self._torch = torch
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def warmup(self):
        """Load weights/processor eagerly so environment errors abort before any record."""
        self._load()

    def generate_text(self, image_paths, attempt=0):
        """Return raw decoded replies for a batch of images (one prompt each)."""
        self._load()
        from PIL import Image, ImageOps
        images = []
        for path in image_paths:
            with Image.open(path) as raw:
                images.append(ImageOps.exif_transpose(raw).convert("RGB"))
        conversations = [[{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": PROMPTS[self.mode]},
        ]}] for image in images]
        inputs = self._processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", processor_kwargs={"padding": True},
        ).to(self._model.device)
        inputs.pop("token_type_ids", None)
        # Greedy first; retries sample so a deterministic bad reply is not repeated.
        sampling = dict(do_sample=False) if attempt == 0 else dict(
            do_sample=True, temperature=0.7, top_p=0.9)
        with self._torch.inference_mode():
            tokens = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, **sampling)
        width = inputs["input_ids"].shape[1]
        trimmed = tokens[:, width:]
        pad = self._processor.tokenizer.pad_token_id
        for row, mask in zip(trimmed, inputs["attention_mask"]):
            self._generated_tokens.append(int((row != pad).sum()))
            self._input_tokens.append(int(mask.sum()))
        return self._processor.batch_decode(trimmed, skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)

    def caption_batch(self, image_paths, attempt=0):
        """Return per-image parsed dicts or Exception objects (never raises per item)."""
        results = []
        for text in self.generate_text(image_paths, attempt):
            try:
                results.append(parse_model_json(text))
            except ValueError as exc:
                results.append(exc)
        return results

    def caption(self, image_path, attempt=0):
        result = self.caption_batch([image_path], attempt)[0]
        if isinstance(result, Exception):
            raise result
        return result

    def stats(self):
        out = {"generated_tokens_total": sum(self._generated_tokens),
               "generated_tokens_mean": statistics.fmean(self._generated_tokens) if self._generated_tokens else None,
               "input_tokens_mean": statistics.fmean(self._input_tokens) if self._input_tokens else None,
               "max_new_tokens": self.max_new_tokens, "mode": self.mode, "max_pixels": self.max_pixels}
        if self._torch is not None and self.device == "cuda":
            out["peak_vram_gib"] = self._torch.cuda.max_memory_allocated() / 2**30
            out["gpu_name"] = self._torch.cuda.get_device_name(0)
        return out


def make_record(image_id, backend, content=None, error_reason=None):
    if error_reason is not None:
        content = {field: "unknown" for field in STYLE_FIELDS}
    if not isinstance(content, dict) or set(content) != set(STYLE_FIELDS):
        raise ValueError("model output must contain exactly the five style string fields")
    return {"schema_version": SCHEMA_VERSION, "is_mock": backend.is_mock,
            "image_id": image_id, **content, "model_id": backend.model_id,
            "model_revision": backend.model_revision, "caption_prompt_version": PROMPT_VERSION,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "error" if error_reason else "valid", "error_reason": error_reason}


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
                raise ValueError("malformed/partial caption JSONL; inspect or use --repair-tail for unfinished final line") from exc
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
    for line_no, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed manifest line {line_no}") from exc
        if not isinstance(row, dict):
            raise ValueError("manifest rows must be objects")
        if row.get("status") != "valid":
            continue
        image_id = row.get("image_id")
        if not is_valid_image_id(image_id) or image_id in seen:
            raise ValueError(f"missing, non-bare-stem, or duplicate manifest image_id: {image_id!r}")
        seen.add(image_id)
        if row.get("schema_version") != MANIFEST_SCHEMA_VERSION or type(row.get("is_mock")) is not bool:
            raise ValueError("invalid manifest schema_version/is_mock (manifest v2.0.0 required)")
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
    return sorted(rows, key=lambda pair: (not pair[0]["image_id"].isdigit(),
                                          int(pair[0]["image_id"]) if pair[0]["image_id"].isdigit() else 0,
                                          pair[0]["image_id"]))


def _latency_summary(values):
    if not values:
        return None
    ordered = sorted(values)
    p90 = ordered[min(len(ordered) - 1, max(0, round(0.9 * len(ordered)) - 1))]
    return {"count": len(values), "mean": statistics.fmean(values),
            "median": statistics.median(values), "p90": p90, "max": ordered[-1]}


def generate_captions(manifest_path, output_path, *, backend=None, mock_captioner=False,
                      dry_run=False, limit=50, batch_size=1, max_retries=2,
                      repair_tail=False, qc_output=None, qc_size=200, seed=42,
                      allow_bulk=False, root=None, progress_every=0, max_consecutive_failures=20):
    """Caption manifest images in batches, checkpointing every record, never calling networks.

    Backends exposing ``caption_batch`` run real GPU batches; others are called per image.
    Failed items are retried individually (sampling on retries for real Qwen). Failed
    records are replaced atomically on resume; successful records are skipped. A separate
    errors JSONL retains retry history. One writer per output is enforced with a lock file.
    """
    if limit < 1 or batch_size < 1 or not 0 <= max_retries <= 10 or qc_size < 1:
        raise ValueError("invalid limit/batch_size/max_retries/qc_size")
    if limit > 100 and not allow_bulk:
        raise ValueError("limit above pilot size 100 needs explicit --allow-bulk approval")
    root = Path(root or Path.cwd()).resolve()
    source, output = Path(manifest_path), Path(output_path)
    rows = _input_rows(source, root)
    selected = rows[:limit]
    if dry_run:
        return {"mode": "DRY_RUN", "eligible": len(rows), "selected": len(selected),
                "written": 0, "failed": 0, "skipped_existing": 0}
    if backend is None:
        if not mock_captioner:
            raise ValueError("choose --mock-captioner, --dry-run, or an explicitly authorized real backend")
        backend = MockCaptioner()
    if not backend.is_mock and any(row["is_mock"] for row, _ in selected):
        raise ValueError("real captioning rejects mock manifest data")
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ValueError("caption output lock exists; inspect other writer/stale lock before retry") from exc
    os.close(descriptor)
    started = time.perf_counter()
    report = {"mode": "CPU_MOCK" if backend.is_mock else "REAL", "eligible": len(rows),
              "selected": len(selected), "written": 0, "failed": 0, "skipped_existing": 0,
              "retried_items": 0, "batch_size": batch_size, "max_retries": max_retries,
              "schema_version": SCHEMA_VERSION, "caption_prompt_version": PROMPT_VERSION,
              "model_id": backend.model_id, "model_revision": backend.model_revision,
              "manifest": str(source), "seed": seed}
    per_image_seconds = []
    batched = callable(getattr(backend, "caption_batch", None))
    try:
        existing = _existing(output, repair_tail)
        for record in existing.values():
            if (record["is_mock"], record["model_id"], record["model_revision"], record["caption_prompt_version"]) != (
                    backend.is_mock, backend.model_id, backend.model_revision, PROMPT_VERSION):
                raise ValueError("existing output mode/model/revision/prompt differs; use a new output path")
        state_path = output.with_name(output.name + ".state.json")
        state = {"manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                 "schema_version": SCHEMA_VERSION,
                 "model_id": backend.model_id, "model_revision": backend.model_revision,
                 "caption_prompt_version": PROMPT_VERSION, "is_mock": backend.is_mock}
        if existing and not state_path.exists():
            raise ValueError("existing captions lack source provenance state; use a new output path")
        if state_path.exists() and json.loads(state_path.read_text()) != state:
            raise ValueError("manifest/provenance changed; use a new output path")
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        errors_path = output.with_name(output.name + ".errors.jsonl")
        pending = [(row, path) for row, path in selected
                   if not (row["image_id"] in existing and existing[row["image_id"]]["status"] == "valid")]
        report["skipped_existing"] = len(selected) - len(pending)
        if pending and callable(getattr(backend, "warmup", None)):
            backend.warmup()  # environment/model errors raise here, not as error records
        consecutive_failures = 0

        def log_error(image_id, attempt, reason):
            _append(errors_path, {"image_id": image_id, "attempt": attempt + 1,
                    "is_mock": backend.is_mock, "model_id": backend.model_id,
                    "model_revision": backend.model_revision,
                    "caption_prompt_version": PROMPT_VERSION,
                    "timestamp": datetime.now(timezone.utc).isoformat(), "error_reason": reason})

        def checked(image_id, content):
            record = make_record(image_id, backend, content)
            validation = validate_caption(record)
            if validation:
                raise ValueError("; ".join(validation))
            return record

        for start in range(0, len(pending), batch_size):
            chunk = pending[start:start + batch_size]
            tick = time.perf_counter()
            if batched:
                try:
                    first = backend.caption_batch([path for _, path in chunk], 0)
                except Exception as exc:  # whole-batch failure: fall back to per-item retries
                    first = [exc] * len(chunk)
            else:
                first = []
                for _, path in chunk:
                    try:
                        first.append(backend.caption(path, 0))
                    except Exception as exc:
                        first.append(exc)
            for (row, image_path), result in zip(chunk, first):
                image_id = row["image_id"]
                record = None
                for attempt in range(max_retries + 1):
                    try:
                        if attempt > 0:
                            report["retried_items"] += attempt == 1
                            result = backend.caption(image_path, attempt)
                        if isinstance(result, Exception):
                            raise result
                        record = checked(image_id, result)
                        break
                    except Exception as exc:
                        reason = f"{type(exc).__name__}: {exc}"
                        log_error(image_id, attempt, reason)
                        record = make_record(image_id, backend, error_reason=reason)
                replacing_error = image_id in existing
                existing[image_id] = record
                if replacing_error:
                    _write_atomic(output, existing.values())
                else:
                    _append(output, record)
                report["written"] += 1
                report["failed"] += record["status"] == "error"
                consecutive_failures = consecutive_failures + 1 if record["status"] == "error" else 0
                if max_consecutive_failures and consecutive_failures >= max_consecutive_failures:
                    raise RuntimeError(f"aborting: {consecutive_failures} consecutive failed images; "
                                       f"last error: {record['error_reason'][:300]}")
            per_image_seconds.extend([(time.perf_counter() - tick) / len(chunk)] * len(chunk))
            if progress_every and (start // batch_size + 1) % progress_every == 0:
                done = start + len(chunk)
                rate = (time.perf_counter() - started) / done
                print(json.dumps({"progress": done, "of": len(pending), "failed": report["failed"],
                                  "sec_per_image": round(rate, 3),
                                  "eta_min": round(rate * (len(pending) - done) / 60, 1)}), flush=True)
        if qc_output is not None:
            qc = Path(qc_output)
            qc.parent.mkdir(parents=True, exist_ok=True)
            candidates = sorted(key for key, record in existing.items() if record["status"] == "valid")
            sample = sorted(random.Random(seed).sample(candidates, min(qc_size, len(candidates))))
            # Never erase a user's completed human annotation sheet on resume.
            if not qc.exists():
                with qc.open("x", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["image_id", "judgment", "error_type", "notes"])
                    writer.writerows([image_id, "", "", ""] for image_id in sample)
            report["qc_sample_size"] = len(sample)
        report["elapsed_seconds"] = time.perf_counter() - started
        report["per_image_seconds_amortized"] = _latency_summary(per_image_seconds)
        report["json_success_rate_first_pass"] = (
            None if not pending else 1 - report["retried_items"] / len(pending))
        report["backend_stats"] = backend.stats() if callable(getattr(backend, "stats", None)) else {}
        output.with_name(output.name + ".report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        lock.unlink()
