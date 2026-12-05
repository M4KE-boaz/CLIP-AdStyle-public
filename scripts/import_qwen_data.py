#!/usr/bin/env python3
"""Import a Qwen delivery as NEW canonical v2 files. Never alters inputs."""

import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.data.readiness import import_delivery
from adstyle.utils.artifacts import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "captions", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--provenance",
        type=Path,
        help="Python run metadata sidecar for raw image_id + five-field rows",
    )
    p.add_argument(
        "--source-format", choices=["canonical", "qwen-v2"], default="canonical",
        help="Explicit bg60k-style-v2 -> 2.0.0 schema-tag bridge; preserve all fields",
    )
    p.add_argument(
        "--migrate-legacy",
        action="store_true",
        help="Explicit v1 ID/background mapping; original files remain unchanged",
    )
    a = p.parse_args()
    if not a.output_dir.resolve().is_relative_to(ROOT):
        p.error("output must remain in project")
    try:
        report = import_delivery(
            a.manifest,
            a.captions,
            a.output_dir,
            provenance=json.loads(a.provenance.read_text()) if a.provenance else None,
            migrate_legacy=a.migrate_legacy,
            source_format=a.source_format,
        )
    except (OSError, ValueError) as exc:
        p.exit(2, f"BLOCKED: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
