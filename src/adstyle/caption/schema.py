"""Strict caption contract; pseudo-label validity is not semantic correctness."""

from datetime import datetime
import re
from adstyle.data.contracts import valid_id, DATA_VERSIONS

# Retained v1 exports for existing callers; validators dispatch by record version.
SCHEMA_VERSION = "1.0.0"
LATEST_SCHEMA_VERSION = "2.0.0"
STYLE_FIELDS = (
    "palette",
    "lighting",
    "setting",
    "background_material",
    "composition",
    "mood",
    "style_caption_en",
)
STYLE_FIELDS_V2 = (
    "palette",
    "lighting",
    "background",
    "composition",
    "style_caption_en",
)
FIELDS_BY_VERSION = {"1.0.0": STYLE_FIELDS, "2.0.0": STYLE_FIELDS_V2}
METADATA_STRINGS = (
    "image_id",
    "model_id",
    "model_revision",
    "caption_prompt_version",
    "timestamp",
)
STRING_FIELDS = STYLE_FIELDS + (
    "image_id",
    "model_id",
    "model_revision",
    "caption_prompt_version",
    "timestamp",
)
CAPTION_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": list(STRING_FIELDS)
    + ["schema_version", "is_mock", "status", "error_reason"],
    "properties": {
        **{key: {"type": "string", "minLength": 1} for key in STRING_FIELDS},
        "schema_version": {"const": SCHEMA_VERSION},
        "is_mock": {"type": "boolean"},
        "status": {"enum": ["valid", "error"]},
        "error_reason": {"type": ["string", "null"]},
    },
}


def validate_caption(record):
    """Return field/type/provenance errors. Does not judge visual truth/English quality."""
    if not isinstance(record, dict):
        return ["caption must be an object"]
    errors = []
    version = record.get("schema_version")
    if not isinstance(version, str):
        version = None
    strings = FIELDS_BY_VERSION.get(version, STYLE_FIELDS_V2) + METADATA_STRINGS
    required = set(strings) | {"schema_version", "is_mock", "status", "error_reason"}
    for key in required:
        if key not in record:
            errors.append(f"missing {key}")
    for key in record.keys() - required:
        errors.append(f"unknown field {key}")
    for key in strings:
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{key} must be a nonempty string")
    if version not in DATA_VERSIONS:
        errors.append("unsupported schema_version")
    if type(record.get("is_mock")) is not bool:
        errors.append("is_mock must be boolean")
    if not valid_id(record.get("image_id"), version):
        errors.append(
            "invalid image_id for schema version (v2 requires extension-free string)"
        )
    try:
        stamp = datetime.fromisoformat(
            record.get("timestamp", "").replace("Z", "+00:00")
        )
        if stamp.utcoffset() is None:
            errors.append("timestamp must include timezone")
    except (ValueError, TypeError, AttributeError):
        errors.append("timestamp must be ISO 8601")
    if not isinstance(record.get("status"), str) or record["status"] not in {
        "valid",
        "error",
    }:
        errors.append("status must be valid or error")
    reason = record.get("error_reason")
    if record.get("status") == "valid" and reason is not None:
        errors.append("valid caption must have null error_reason")
    if record.get("status") == "error" and (
        not isinstance(reason, str) or not reason.strip()
    ):
        errors.append("error caption must have nonempty error_reason")
    if record.get("is_mock") is False:
        if record.get("model_id") != "Qwen/Qwen3-VL-4B-Instruct":
            errors.append("real caption must use the approved Qwen model")
        if not re.fullmatch(r"[a-f0-9]{40}", str(record.get("model_revision", ""))):
            errors.append(
                "real model_revision must be a pinned 40-character commit hash"
            )
    return errors


CAPTION_SCHEMA_V2 = {
    **CAPTION_SCHEMA,
    "required": list(STYLE_FIELDS_V2 + METADATA_STRINGS)
    + ["schema_version", "is_mock", "status", "error_reason"],
    "properties": {
        **{
            key: {"type": "string", "minLength": 1}
            for key in STYLE_FIELDS_V2 + METADATA_STRINGS
        },
        "schema_version": {"const": "2.0.0"},
        "is_mock": {"type": "boolean"},
        "status": {"enum": ["valid", "error"]},
        "error_reason": {"type": ["string", "null"]},
    },
}
