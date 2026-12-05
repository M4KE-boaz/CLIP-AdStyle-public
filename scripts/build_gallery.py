#!/usr/bin/env python3
"""Re-embed a complete held-out gallery with the selected adapter; NumPy only."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adstyle.clip.cli import model_arguments, data_arguments, get_bundle, get_dataset
from adstyle.search.embed_gallery import build_gallery


def main():
    p = argparse.ArgumentParser(description=__doc__)
    model_arguments(p)
    data_arguments(p)
    p.add_argument("--split", choices=["val", "test", "train"], default="test")
    p.add_argument("--role", choices=["evaluation", "demo"], default="evaluation")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = get_dataset(args, args.split)
    bundle = get_bundle(args)
    print(
        build_gallery(
            bundle, data, args.output, batch_size=args.batch_size, role=args.role
        )
    )


if __name__ == "__main__":
    main()
