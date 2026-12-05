"""Strict caption contract (bg60k-style-v2); pseudo-label validity is not semantic correctness.

v2 changes from v1 (``1.0.0``):
- Qwen generates exactly five fields: palette, lighting, background, composition,
  style_caption_en. ``setting`` + ``background_material`` merged into ``background``;
  ``mood`` is no longer a separate field.
- ``image_id`` is the bare file stem string (``"4"``), not ``bg60k/4`` or ``4.png``.
- v1 records are rejected, never silently reinterpreted.
"""
from datetime import datetime
import re

SCHEMA_VERSION = "bg60k-style-v2"
# Manifest rows (adstyle.data.build_manifest) use their own contract version.
MANIFEST_SCHEMA_VERSION = "2.0.0"
LEGACY_SCHEMA_VERSIONS = ("1.0.0",)
APPROVED_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
# Fields the vision-language model itself must return (and nothing else).
STYLE_FIELDS = ("palette", "lighting", "background", "composition", "style_caption_en")
LEGACY_STYLE_FIELDS = ("setting", "background_material", "mood")
STRING_FIELDS = STYLE_FIELDS + (
    "image_id", "model_id", "model_revision", "caption_prompt_version", "timestamp",
)
CAPTION_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object", "additionalProperties": False,
    "required": list(STRING_FIELDS) + ["schema_version", "is_mock", "status", "error_reason"],
    "properties": {
        **{key: {"type": "string", "minLength": 1} for key in STRING_FIELDS},
        "schema_version": {"const": SCHEMA_VERSION},
        "is_mock": {"type": "boolean"},
        "status": {"enum": ["valid", "error"]},
        "error_reason": {"type": ["string", "null"]},
    },
}
# Safe bare stem: real BG60K IDs are digits ("4"); synthetic fixtures may use letters.
IMAGE_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_IMAGE_SUFFIX = re.compile(r".*[-_.](png|jpe?g|webp)$", re.IGNORECASE)


def is_valid_image_id(value):
    return (isinstance(value, str) and IMAGE_ID_PATTERN.fullmatch(value) is not None
            and _IMAGE_SUFFIX.fullmatch(value) is None)


def normalize_image_id(value):
    """Map a file name/stem (``4.png``, ``bg60k_imgs_4/4.png``, ``4``) to ``"4"``.

    Rejects namespaced v1 IDs, unsafe names, and non-string input instead of guessing.
    """
    if not isinstance(value, str):
        raise ValueError(f"image_id must be a string, got {type(value).__name__}")
    if value.startswith("bg60k/"):
        raise ValueError(f"legacy v1 image_id {value!r}; use the bare stem")
    if "\\" in value or value.startswith("/") or ".." in value.split("/"):
        raise ValueError(f"unsafe image path/id: {value!r}")
    name = value.rsplit("/", 1)[-1]
    stem, dot, suffix = name.rpartition(".")
    if dot and suffix.lower() in {"png", "jpg", "jpeg", "webp"}:
        name = stem
    if not is_valid_image_id(name):
        raise ValueError(f"unsafe or invalid image_id: {value!r}")
    return name


def validate_style_content(content):
    """Validate the raw model JSON: exactly the five non-empty string fields."""
    if not isinstance(content, dict):
        return ["model output must be a JSON object"]
    errors = []
    missing = [k for k in STYLE_FIELDS if k not in content]
    extra = sorted(set(content) - set(STYLE_FIELDS))
    if missing:
        errors.append(f"missing style fields: {missing}")
    if extra:
        errors.append(f"unexpected style fields: {extra}")
    for key in STYLE_FIELDS:
        if key in content and (not isinstance(content[key], str) or not content[key].strip()):
            errors.append(f"{key} must be a nonempty string")
    return errors


def validate_caption(record):
    """Return field/type/provenance errors. Does not judge visual truth/English quality."""
    if not isinstance(record, dict):
        return ["caption must be an object"]
    if record.get("schema_version") in LEGACY_SCHEMA_VERSIONS or any(
            key in record for key in LEGACY_STYLE_FIELDS):
        return ["legacy v1 seven-field caption; not compatible with bg60k-style-v2"]
    errors = []
    for key in CAPTION_SCHEMA["required"]:
        if key not in record:
            errors.append(f"missing {key}")
    for key in record.keys() - CAPTION_SCHEMA["properties"].keys():
        errors.append(f"unknown field {key}")
    for key in STRING_FIELDS:
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{key} must be a nonempty string")
    if record.get("schema_version") != SCHEMA_VERSION:
        errors.append("unsupported schema_version")
    if type(record.get("is_mock")) is not bool:
        errors.append("is_mock must be boolean")
    if not is_valid_image_id(record.get("image_id")):
        errors.append("image_id must be a bare file stem string such as \"4\"")
    try:
        stamp = datetime.fromisoformat(record.get("timestamp", "").replace("Z", "+00:00"))
        if stamp.utcoffset() is None:
            errors.append("timestamp must include timezone")
    except (ValueError, TypeError, AttributeError):
        errors.append("timestamp must be ISO 8601")
    if not isinstance(record.get("status"), str) or record["status"] not in {"valid", "error"}:
        errors.append("status must be valid or error")
    reason = record.get("error_reason")
    if record.get("status") == "valid" and reason is not None:
        errors.append("valid caption must have null error_reason")
    if record.get("status") == "error" and (not isinstance(reason, str) or not reason.strip()):
        errors.append("error caption must have nonempty error_reason")
    if record.get("is_mock") is False:
        if record.get("model_id") != APPROVED_MODEL_ID:
            errors.append("real caption must use the approved Qwen model")
        if not re.fullmatch(r"[a-f0-9]{40}", str(record.get("model_revision", ""))):
            errors.append("real model_revision must be a pinned 40-character commit hash")
    return errors


def is_trainable(record):
    """Only real, schema-valid, successful captions may reach CLIP training."""
    return (isinstance(record, dict) and not validate_caption(record)
            and record["status"] == "valid" and record["is_mock"] is False)
