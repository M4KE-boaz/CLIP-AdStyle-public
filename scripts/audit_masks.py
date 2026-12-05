#!/usr/bin/env python3
"""Create mask review overlays; unknown polarity renders both candidates."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from adstyle.data.masks import audit_masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=40)
    parser.add_argument('--polarity', choices=['unknown', 'white_product', 'black_product'], default='unknown',
                        help='Set known polarity only after human review; does not modify manifest')
    args = parser.parse_args()
    try:
        report = audit_masks(args.manifest, args.output_dir, args.limit, args.polarity)
    except (OSError, ValueError) as exc:
        parser.exit(2, f'ERROR: {exc}\n')
    print(json.dumps({'counts': report['counts'], 'review_required': report['review_required'], 'output_dir': str(args.output_dir)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
