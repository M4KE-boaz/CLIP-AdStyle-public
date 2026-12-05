#!/usr/bin/env python3
"""Offline mock/dry-run by choice; real Qwen requires explicit local setup."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.caption.qwen_captioner import QwenCaptioner, generate_captions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock-captioner", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument(
        "--allow-real",
        action="store_true",
        help="Use only after explicit compute approval; no download",
    )
    parser.add_argument(
        "--revision", help="Pinned 40-character Qwen commit hash already cached locally"
    )
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cuda")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Serial micro-batch size, not parallel GPU batch",
    )
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--repair-tail", action="store_true")
    parser.add_argument(
        "--allow-bulk",
        action="store_true",
        help="Only with separate approval for more than 100 images",
    )
    parser.add_argument("--qc-output", type=Path)
    parser.add_argument("--qc-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--schema-version",
        choices=["1.0.0", "2.0.0"],
        default="2.0.0",
        help="Real Qwen output version; mock/dry-run follows manifest",
    )
    args = parser.parse_args()
    try:
        backend = None
        if args.allow_real:
            backend = QwenCaptioner(
                revision=args.revision,
                allow_real=True,
                device=args.device,
                schema_version=args.schema_version,
            )
            compatibility = backend.compatibility()
            if compatibility["status"] == "BLOCKED":
                print(json.dumps(compatibility, indent=2))
                return 2
        report = generate_captions(
            args.manifest,
            args.output,
            backend=backend,
            mock_captioner=args.mock_captioner,
            dry_run=args.dry_run,
            limit=args.limit,
            batch_size=args.batch_size,
            max_retries=args.max_retries,
            repair_tail=args.repair_tail,
            qc_output=args.qc_output,
            qc_size=args.qc_size,
            seed=args.seed,
            allow_bulk=args.allow_bulk,
        )
        print(json.dumps(report, indent=2))
        return 1 if report["failed"] else 0
    except (ValueError, OSError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
