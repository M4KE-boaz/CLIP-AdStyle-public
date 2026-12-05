#!/usr/bin/env python3
"""Audit local ZIPs without extracting or downloading."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from adstyle.data.inspect_archives import inspect_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--skip-crc', action='store_true', help='Inventory only; marks CRC as unchecked')
    args = parser.parse_args()
    reports = [inspect_archive(path, check_crc=not args.skip_crc) for path in args.images]
    result = {'archives': reports, 'png_count': sum(r['png_count'] for r in reports),
              'status': 'valid' if all(r['status'] == 'valid' for r in reports) else 'invalid'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'archives': len(reports), 'png_count': result['png_count'], 'output': str(args.output)}))
    return 0 if result['status'] == 'valid' else 1


if __name__ == '__main__':
    raise SystemExit(main())
