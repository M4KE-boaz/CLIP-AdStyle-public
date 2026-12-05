"""Strict small JSON contracts and artifact hashes."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VERSION = "1.0.0"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def read_jsonl(path, key=None):
    rows = []
    seen = set()

    def invalid(value):
        raise ValueError("nonfinite JSON value: " + value)

    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, parse_constant=invalid)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError("JSONL record must be object")
        if key:
            value = row.get(key)
            if not isinstance(value, str) or not value or value in seen:
                raise ValueError(f"invalid/duplicate {key}")
            seen.add(value)
        rows.append(row)
    return rows


def safe_image_path(value, root=ROOT):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("invalid image_path")
    path = Path(value)
    root = Path(root).resolve()
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("unsafe image_path")
    path = (root / path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("missing/unsafe image file: " + value)
    return path
