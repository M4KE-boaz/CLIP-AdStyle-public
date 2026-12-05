"""Human-audited mask polarity and non-destructive overlay generation."""
import csv
import io
import json
from pathlib import Path

from PIL import Image, ImageOps

from .build_manifest import REPO_ROOT, repo_path

ANNOTATION_FIELDS = ['image_id', 'judgment', 'error_type', 'mask_polarity', 'notes']


def _annotation_ids(path):
    """Validate an existing review file without rewriting human judgments."""
    repo_path(path)
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ANNOTATION_FIELDS:
            raise ValueError('existing annotation CSV header does not match expected fields')
        ids = set()
        for row in reader:
            image_id = row.get('image_id')
            if None in row or any(value is None for value in row.values()) or not image_id:
                raise ValueError('malformed existing annotation row')
            if image_id in ids:
                raise ValueError(f'duplicate annotation image_id: {image_id}')
            ids.add(image_id)
    return ids


def binary_product_mask(mask, size, polarity):
    """Return L/0-or-255 keep mask; never infer product polarity."""
    if polarity not in {'white_product', 'black_product'}:
        raise ValueError('mask polarity requires human confirmation')
    resized = mask.convert('L').resize(size, Image.Resampling.NEAREST)
    binary = resized.point(lambda pixel: 255 if pixel >= 128 else 0)
    return binary if polarity == 'white_product' else ImageOps.invert(binary)


def _overlay(image, mask):
    tint = Image.new('RGB', image.size, (255, 30, 30))
    tinted = Image.blend(image.convert('RGB'), tint, 0.45)
    return Image.composite(tinted, image.convert('RGB'), mask)


def audit_masks(manifest_path, output_dir, limit=40, polarity='unknown'):
    if limit < 1:
        raise ValueError('limit must be positive')
    if polarity not in {'unknown', 'white_product', 'black_product'}:
        raise ValueError('invalid mask polarity')
    rows = [json.loads(line) for line in Path(manifest_path).read_text().splitlines() if line.strip()]
    output_dir = Path(output_dir)
    repo_path(output_dir)
    annotation_path = output_dir / 'annotation_template.csv'
    report_path = output_dir / 'mask_audit.json'
    repo_path(annotation_path)
    repo_path(report_path)
    annotation_ids = _annotation_ids(annotation_path) if annotation_path.exists() else None
    output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(schema_version='1.0.0', review_required=polarity == 'unknown',
                  requested_polarity=polarity, is_mock=all(r['is_mock'] for r in rows),
                  counts=dict(missing_mask=0, size_mismatch=0, invalid_mask=0, overlays=0), samples=[],
                  preprocessing='full_image', alpha_policy='binary QC only; compositing alpha is separate')
    with io.StringIO(newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(ANNOTATION_FIELDS)
        selected = sorted((r for r in rows if r['status'] == 'valid'), key=lambda r: r['image_id'])[:limit]
        for row in selected:
            sample = dict(image_id=row['image_id'], status='missing_mask', overlay_path=None)
            if not row['mask_path']:
                report['counts']['missing_mask'] += 1
            else:
                try:
                    repo_path(row['image_path'])
                    repo_path(row['mask_path'])
                    with Image.open(REPO_ROOT / row['image_path']) as source:
                        image = ImageOps.exif_transpose(source).convert('RGB')
                    with Image.open(REPO_ROOT / row['mask_path']) as source:
                        mask = source.convert('L')
                    mismatch = image.size != mask.size
                    report['counts']['size_mismatch'] += int(mismatch)
                    polarities = ('white_product', 'black_product') if polarity == 'unknown' else (polarity,)
                    canvas = Image.new('RGB', (image.width * (1 + len(polarities)), image.height))
                    canvas.paste(image, (0, 0))
                    for offset, candidate in enumerate(polarities, 1):
                        binary = binary_product_mask(mask, image.size, candidate)
                        canvas.paste(_overlay(image, binary), (image.width * offset, 0))
                    name = row['image_id'].replace('/', '_') + '_overlay.png'
                    output = output_dir / name
                    repo_path(output)
                    canvas.save(output)
                    sample.update(status='size_mismatch' if mismatch else 'needs_review',
                                  overlay_path=repo_path(output), panel_order=['original', *polarities])
                    report['counts']['overlays'] += 1
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    sample.update(status='invalid_mask', error=str(exc))
                    report['counts']['invalid_mask'] += 1
            report['samples'].append(sample)
            writer.writerow([row['image_id'], '', sample['status'] if sample['status'] != 'needs_review' else '', '', ''])
        selected_ids = {row['image_id'] for row in selected}
        annotation_status = 'preserved'
        if annotation_ids is None:
            try:
                with annotation_path.open('x', newline='', encoding='utf-8') as output:
                    output.write(handle.getvalue())
                annotation_status = 'created'
                annotation_ids = selected_ids
            except FileExistsError:
                annotation_ids = _annotation_ids(annotation_path)
    report['annotation_template'] = dict(
        path=repo_path(annotation_path), status=annotation_status,
        missing_image_ids=sorted(selected_ids - annotation_ids),
        extra_image_ids=sorted(annotation_ids - selected_ids),
        policy='preserve existing human edits; use a new output directory for a different sample',
    )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report
