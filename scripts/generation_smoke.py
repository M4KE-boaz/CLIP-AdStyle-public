#!/usr/bin/env python3
"""CPU product geometry + mock diffusion, or one explicitly approved CUDA smoke.

--dry-run never loads SD/IP-Adapter. --rembg-model opts into local CPU segmentation.
All model directories are local; this command does not download models.
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from PIL import Image, ImageDraw
from adstyle.generation.composite import prepare_product
from adstyle.generation.masks import extract_foreground, LocalRembg
from adstyle.generation.pipeline import generate_ad, MockDiffusionBackend, save_result
from adstyle.generation.sd_inpaint import SDInpaintBackend, compatibility_report
from adstyle.generation.ip_adapter import IPAdapterConfig, load_reference, file_sha256
from adstyle.generation.types import CanvasConfig, GenerationOptions

ROOT = Path(__file__).resolve().parents[1]


def synthetic_product():
    image = Image.new('RGBA', (256, 320))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((68, 70, 188, 280), radius=22, fill=(125, 50, 30, 255))
    draw.rectangle((95, 35, 160, 85), fill=(35, 35, 35, 255))
    draw.rectangle((88, 140, 168, 205), fill=(220, 200, 160, 255))
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--real', action='store_true', help='Only after explicit GPU approval; generates exactly one image')
    parser.add_argument('--gpu-approved', action='store_true', help='Record prior explicit user approval; not approval by itself')
    parser.add_argument('--product', type=Path, help='User-authorized local product image')
    parser.add_argument('--mask', type=Path, help='Optional white-product L mask in EXIF-normalized coordinates')
    parser.add_argument('--reference', type=Path, help='Actual local reference photo, not an embedding')
    parser.add_argument('--rembg-model', type=Path, help='Existing local u2net/u2netp ONNX; CPU only')
    parser.add_argument('--sd-dir', type=Path)
    parser.add_argument('--sd-revision')
    parser.add_argument('--ip-dir', type=Path)
    parser.add_argument('--ip-revision')
    parser.add_argument('--mode', choices=('text_only', 'reference'), default='reference', help='Real run condition; dry-run compares both')
    parser.add_argument('--explicit-fallback', action='store_true')
    parser.add_argument('--prompt', default='Elegant dark studio background, soft warm golden lighting, clean composition')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--output-dir', type=Path, default=Path('results/generation'))
    args = parser.parse_args()
    if args.real and (not args.gpu_approved or not args.product or not args.sd_dir or not args.sd_revision):
        parser.error('real mode requires prior GPU approval, --gpu-approved, --product, --sd-dir, --sd-revision')
    if args.real and args.mode == 'reference' and (not args.reference or not args.ip_dir or not args.ip_revision):
        parser.error('real reference mode requires --reference, --ip-dir and --ip-revision')
    # A smoke is bounded to one real diffusion invocation; no automatic fallback run.
    if args.real and args.explicit_fallback:
        parser.error('one-image real smoke forbids automatic fallback; request a separate text-only smoke')
    base = (ROOT / args.output_dir).resolve()
    if not base.is_relative_to(ROOT):
        parser.error('output must remain inside this repository')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    run = base / run_id
    run.mkdir(parents=True, exist_ok=False)
    report = {'schema_version': '1.0.0', 'run_id': run_id, 'run_path': str(run.relative_to(ROOT)),
              'diffusion_mode': 'CPU_MOCK' if args.dry_run else 'REAL',
              'technical_status': 'NOT_TESTED', 'cpu_checks': 'FAIL', 'cases': [],
              'compatibility': compatibility_report(), 'source_command': sys.argv,
              'python': sys.version.split()[0], 'device': 'cpu' if args.dry_run else 'cuda',
              'user_product_test': 'NOT_RUN' if not args.product else 'REQUESTED',
              'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'code_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT))}
    started = time.perf_counter()
    try:
        reference = load_reference(args.reference) if args.reference else Image.new('RGB', (256, 256), (90, 100, 145))
        report['reference'] = ({'path': str(args.reference), 'sha256': file_sha256(args.reference), 'is_mock': False}
                               if args.reference else {'is_mock': True, 'source': 'constant-color fixture'})
        remover = LocalRembg(args.rembg_model) if args.rembg_model else None
        backend = MockDiffusionBackend() if args.dry_run else SDInpaintBackend(
            args.sd_dir, revision=args.sd_revision, allow_real=True,
            ip_config=IPAdapterConfig(args.ip_dir, args.ip_revision) if args.ip_dir else None)
        cases = [('synthetic', synthetic_product(), None)] if args.dry_run else []
        if args.product:
            with Image.open(args.product) as source:
                photo = source.copy()
                photo.info = source.info.copy()
            mask = None
            if args.mask:
                with Image.open(args.mask) as source:
                    mask = source.copy()
            cases.append(('user_product', photo, mask))
        for name, image, mask in cases:
            case_dir = run / name
            case_dir.mkdir()
            stage_start = time.perf_counter()
            cutout, source = extract_foreground(image, user_mask=mask, remover=remover)
            segmentation_seconds = time.perf_counter() - stage_start
            cutout.save(case_dir / 'product_cutout.png')
            prepared = prepare_product(cutout, CanvasConfig())
            prepared.alpha_source = source
            prepared.placement["rembg_alpha_cleanup"] = {"low":5,"high":250} if source=="rembg" else None
            options = GenerationOptions(seed=args.seed, steps=args.steps,
                device='cpu' if args.dry_run else 'cuda', dtype='float32' if args.dry_run else 'float16',
                explicit_fallback=args.explicit_fallback)
            case = {'name': name, 'product_is_synthetic': name == 'synthetic', 'alpha_source': source,
                    'segmentation_seconds': segmentation_seconds, 'results': []}
            if name == 'user_product':
                case.update(product_path=str(args.product), product_sha256=file_sha256(args.product))
                report['user_product_test'] = 'CPU_REAL_SEGMENTATION' if source == 'rembg' else 'CPU_USER_MASK_OR_ALPHA'
            modes = ('text_only', 'reference') if args.dry_run else (args.mode,)
            previews = []
            for condition in modes:
                result = generate_ad(prepared, reference if condition == 'reference' else None,
                                     args.prompt, replace(options, mode=condition), backend=backend)
                destination = case_dir / condition
                save_result(result, prepared, destination)
                case['results'].append({'condition': condition, 'status': result.status,
                    'technical_status': result.metadata['technical_status'],
                    'opaque_product_max_abs_diff': result.metadata.get('opaque_product_max_abs_diff'),
                    'opaque_product_pixel_count': result.metadata.get('opaque_product_pixel_count'),
                    'error': result.metadata.get('error'), 'path': str(destination.relative_to(ROOT))})
                if result.image:
                    previews.append((condition, result.image))
            if previews:
                # Diagnostic panel is clearly labeled; never present mock as AI-generated advertising.
                panel = Image.new('RGB', (512 * len(previews), 554), 'white')
                draw = ImageDraw.Draw(panel)
                for i, (condition, picture) in enumerate(previews):
                    draw.text((i*512+12, 12), f'{"CPU MOCK" if args.dry_run else "REAL"} - {condition}', fill='black')
                    panel.paste(picture, (i*512, 42))
                panel.save(case_dir / 'comparison.png')
            report['cases'].append(case)
        successful = all(item['status'] in ('CPU_MOCK', 'REAL') and item['opaque_product_max_abs_diff'] in (0, None)
                         for case in report['cases'] for item in case['results'])
        report['cpu_checks'] = 'PASS' if successful else 'FAIL'
        if args.real:
            statuses = [item['technical_status'] for case in report['cases'] for item in case['results']]
            report['technical_status'] = statuses[0] if len(statuses) == 1 else 'NO-GO'
        if remover and remover.model_sha256:
            report['rembg'] = {'model_path': str(args.rembg_model), 'sha256': remover.model_sha256,
                               'providers': remover._session.inner_session.get_providers()}
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        report['wall_seconds'] = time.perf_counter() - started
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report['peak_process_rss_bytes'] = int(rss if sys.platform == 'darwin' else rss * 1024)
        report['memory_note'] = 'process peak RSS, not GPU VRAM; includes rembg when requested'
        payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        (run / 'report.json').write_text(payload)
        (base / 'latest.json').write_text(payload)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report['cpu_checks'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
