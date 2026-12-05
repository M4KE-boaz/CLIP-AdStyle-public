"""Data v1 is retained; v2 uses extension-free IDs and five Qwen fields."""

import re

DATA_VERSIONS = ("1.0.0", "2.0.0")
LATEST = "2.0.0"


def valid_id(value, version):
    if not isinstance(value, str):
        return False
    if version == "1.0.0":
        return re.fullmatch(r"bg60k/[^/\\\s]+", value) is not None
    if version == "2.0.0":
        return re.fullmatch(r"[A-Za-z0-9_-]+", value) is not None
    return False


def bare_id(value, version):
    if not valid_id(value, version):
        raise ValueError("invalid image_id/version")
    result = value.removeprefix("bg60k/") if version == "1.0.0" else value
    if not valid_id(result, LATEST):
        raise ValueError("legacy stem cannot be migrated to extension-free v2 ID")
    return result


def data_version(rows):
    if any(not isinstance(r.get("schema_version"), str) for r in rows):
        raise ValueError("schema_version must be string")
    versions = {r.get("schema_version") for r in rows}
    if len(versions) != 1 or not versions <= set(DATA_VERSIONS):
        raise ValueError("empty/mixed/unsupported data schema versions")
    return versions.pop()
