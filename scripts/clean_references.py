"""A1: precompute product-erased references for the whole search gallery (cache).

Run on the GPU server (sd) or anywhere (blur). Results go to
<reference_clean_dir>/<config_key>/ and are reused by DemoService.generate(
reference_cleaning='sd'|'blur'). Already-cached files are skipped, so the
script can be stopped and resumed.

  .venv/bin/python scripts/clean_references.py --config configs/school-gpu.json \
      --method sd --gpu-approved --limit 20 --sheet results/reference-clean/sheet_sd.jpg
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from adstyle.demo.service import DemoConfig  # noqa: E402
from adstyle.generation.masks import LocalRembg  # noqa: E402
from adstyle.generation.reference_clean import (  # noqa: E402
    CLEANED, CleanConfig, ReferenceCleanCache, clean_reference)
from adstyle.search.retrieve import load_index  # noqa: E402
from adstyle.utils.artifacts import sha256  # noqa: E402


def contact_sheet(pairs, path, tile=192):
    """Rows of [original | mask | cleaned] for quick human review."""
    sheet = Image.new('RGB', (tile * 3, tile * len(pairs) + 0), 'white')
    for row, (image_id, original, mask, cleaned, status) in enumerate(pairs):
        y = row * tile
        cells = [original, mask.convert('RGB') if mask else None, cleaned]
        for col, cell in enumerate(cells):
            if cell is not None:
                sheet.paste(ImageOps.fit(cell.convert('RGB'), (tile, tile)), (col * tile, y))
        ImageDraw.Draw(sheet).text((4, y + 4), f'{image_id} {status}', fill='red')
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True, help='demo config JSON (e.g. configs/school-gpu.json)')
    parser.add_argument('--method', choices=['sd', 'blur', 'crop'], required=True)
    parser.add_argument('--version', help='search_versions name (default: first/fixed index)')
    parser.add_argument('--gpu-approved', action='store_true', help='required for --method sd')
    parser.add_argument('--limit', type=int, help='only the first N gallery rows (pilot)')
    parser.add_argument('--ids', nargs='*', help='only these image_ids')
    parser.add_argument('--sheet', type=Path, help='save original|mask|cleaned contact sheet (<=40 rows)')
    args = parser.parse_args()

    config = DemoConfig.from_file(args.config, gpu_approved=args.gpu_approved)
    index_path = config.index_path
    if args.version:
        chosen = next((v for v in config.search_versions if v.name == args.version), None)
        if chosen is None:
            parser.error('unknown --version')
        index_path = chosen.index_path
    if config.rembg_model is None or not config.rembg_model.is_file():
        parser.error('config rembg_model (local .onnx) is required')
    _, _, rows, _ = load_index(index_path, root=config.root)
    if args.ids:
        wanted = set(args.ids)
        rows = [r for r in rows if r['image_id'] in wanted]
    if args.limit:
        rows = rows[:args.limit]

    backend = None
    if args.method == 'sd':
        if not args.gpu_approved:
            parser.error('--method sd needs --gpu-approved')
        from adstyle.generation.sd_inpaint import SDInpaintBackend
        backend = SDInpaintBackend(config.sd_dir, revision=config.sd_revision, allow_real=True)
    clean_config = CleanConfig(method=args.method)
    cache = ReferenceCleanCache(config.reference_clean_dir, clean_config)
    remover = LocalRembg(config.rembg_model)
    print(f'{len(rows)} references -> {cache.directory}', flush=True)

    counts, sheet_rows, started = Counter(), [], time.perf_counter()
    for number, row in enumerate(rows, 1):
        path = (config.root / row['image_path']).resolve()
        if not path.is_relative_to(config.root.resolve()) or not path.is_file():
            counts['MISSING_FILE'] += 1
            continue
        file_sha = sha256(path)
        result = cache.get(row['image_id'], file_sha)
        with Image.open(path) as source:
            original = ImageOps.exif_transpose(source).convert('RGB')
        if result is not None:
            counts['cached'] += 1
        else:
            try:
                result = clean_reference(original, remover=remover, config=clean_config, backend=backend)
            except Exception as exc:  # keep going; report at the end
                counts['ERROR'] += 1
                print(f'  ERROR {row["image_id"]}: {exc}', flush=True)
                continue
            cache.put(row['image_id'], file_sha, result)
        counts[result.status] += 1
        if args.sheet and len(sheet_rows) < 40:
            sheet_rows.append((row['image_id'], original, result.mask,
                               result.image if result.status == CLEANED else None, result.status))
        if number % 25 == 0 or number == len(rows):
            rate = (time.perf_counter() - started) / number
            print(f'  {number}/{len(rows)} {dict(counts)} ~{rate:.1f}s/img', flush=True)
    summary = {'method': args.method, 'config_key': clean_config.key(), 'directory': str(cache.directory),
               'rows': len(rows), 'counts': dict(counts), 'seconds': round(time.perf_counter() - started, 1)}
    (cache.directory).mkdir(parents=True, exist_ok=True)
    (cache.directory / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    if args.sheet and sheet_rows:
        contact_sheet(sheet_rows, args.sheet)
        print('sheet ->', args.sheet)
    print(json.dumps(summary, ensure_ascii=False))
    if backend is not None:
        backend.close()


if __name__ == '__main__':
    main()
