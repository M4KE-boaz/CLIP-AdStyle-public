"""Streaming JSONL checks: duplicate IDs, types, and mock/real mixing."""

import json
from pathlib import Path

from .schema import validate_caption


def validate_file(path):
    report = {
        "rows": 0,
        "valid": 0,
        "error": 0,
        "invalid": 0,
        "duplicate_ids": [],
        "mode": None,
        "errors": [],
    }
    seen = set()
    modes = set()
    versions = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            report["rows"] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                report["invalid"] += 1
                report["errors"].append(
                    {"line": line_no, "errors": [f"malformed JSON: {exc.msg}"]}
                )
                continue
            errors = validate_caption(record)
            if isinstance(record, dict):
                versions.add(record.get("schema_version"))
            if isinstance(record, dict):
                image_id = record.get("image_id")
                if isinstance(image_id, str):
                    if image_id in seen:
                        errors.append("duplicate image_id")
                        report["duplicate_ids"].append(image_id)
                    seen.add(image_id)
                if type(record.get("is_mock")) is bool:
                    modes.add(record["is_mock"])
            if errors:
                report["invalid"] += 1
                report["errors"].append({"line": line_no, "errors": errors})
            else:
                report[record["status"]] += 1
    if len(versions) > 1:
        report["invalid"] += 1
        report["errors"].append(
            {"line": None, "errors": ["mixed caption schema versions"]}
        )
    if len(modes) > 1:
        report["invalid"] += 1
        report["errors"].append(
            {"line": None, "errors": ["mixed mock and real captions"]}
        )
        report["mode"] = "MIXED"
    elif modes:
        report["mode"] = "CPU_MOCK" if True in modes else "REAL"
    report["duplicate_ids"] = sorted(set(report["duplicate_ids"]))
    return report
