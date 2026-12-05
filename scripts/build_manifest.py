#!/usr/bin/env python3
"""Build a manifest from ZIPs or existing project PNG directories; preserve source files."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.data.build_manifest import build_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images",
        type=Path,
        action="append",
        required=True,
        help="Image ZIP or existing project PNG directory",
    )
    parser.add_argument("--masks", type=Path, action="append")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument(
        "--metadata-format",
        choices=["csv", "json"],
        help="Explicit normalized format only; real bg60k_info.txt is unverified",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extract-dir", type=Path, required=True)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--phash-threshold", type=int, default=4)
    parser.add_argument(
        "--exclude-ids", type=Path, help="JSON object image_id -> exclusion reason"
    )
    parser.add_argument(
        "--series-groups",
        type=Path,
        help="Reviewed JSON object image_id -> series group",
    )
    parser.add_argument("--schema-version", choices=["1.0.0", "2.0.0"], default="2.0.0")
    args = parser.parse_args()
    try:
        rows = build_manifest(
            args.images,
            args.output,
            args.extract_dir,
            args.masks,
            args.metadata,
            args.metadata_format,
            args.mock,
            phash_threshold=args.phash_threshold,
            schema_version=args.schema_version,
            exclusions=(
                json.loads(args.exclude_ids.read_text()) if args.exclude_ids else None
            ),
            series_groups=(
                json.loads(args.series_groups.read_text())
                if args.series_groups
                else None
            ),
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")
    print(
        json.dumps(
            {
                "rows": len(rows),
                "valid": sum(r["status"] == "valid" for r in rows),
                "is_mock": args.mock,
                "output": str(args.output),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
