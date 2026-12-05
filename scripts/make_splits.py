#!/usr/bin/env python3
"""Create deterministic group-isolated train/val/test JSONL files."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.data.split import make_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--allow-mock", action="store_true", help="Explicitly allow synthetic fixtures; never use for real training")
    args = parser.parse_args()
    try:
        report = make_splits(args.manifest, args.captions, args.output_dir, seed=args.seed,
                             ratios=args.ratios, allow_mock=args.allow_mock)
    except (ValueError, OSError) as error:
        parser.exit(2, f"ERROR: {error}\n")
    print(json.dumps({key: report[key] for key in ("status", "mode", "counts", "exclusions", "group_count")}, indent=2))
    return 0 if report["eligible_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
