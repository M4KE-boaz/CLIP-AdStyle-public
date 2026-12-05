"""CPU-only synthetic data ingestion and mask contracts."""
import io
import json
import stat
import zipfile
from pathlib import Path

import pytest
import numpy as np
from PIL import Image

from adstyle.data.inspect_archives import inspect_archive, safe_member_path
from adstyle.data.build_manifest import build_manifest, load_metadata
from adstyle.data.masks import audit_masks, binary_product_mask


def png(mode='RGB', size=(32, 24), color=100):
    stream = io.BytesIO()
    Image.new(mode, size, color).save(stream, format='PNG')
    return stream.getvalue()


def archive(path, entries):
    with zipfile.ZipFile(path, 'w') as handle:
        for name, data in entries:
            handle.writestr(name, data)
    return path


def build(tmp_path, entries, **kwargs):
    images = archive(tmp_path / 'images.zip', entries)
    return build_manifest([images], tmp_path / 'manifest.jsonl', tmp_path / 'extracted', is_mock=True, **kwargs)


def test_inventory_reports_paths_ids_counts_and_duplicate_ids(tmp_path):
    path = archive(tmp_path / 'images.zip', [('nested/1.png', png()), ('other/1.PNG', png()), ('README.txt', b'note')])
    report = inspect_archive(path)
    assert report['png_count'] == 2
    assert report['duplicate_ids'] == ['bg60k/1']
    assert report['crc_checked'] is True
    assert report['entries'][0]['path'] == 'nested/1.png'


def test_corrupt_zip_is_reported(tmp_path):
    path = tmp_path / 'bad.zip'
    path.write_bytes(b'not a zip')
    report = inspect_archive(path)
    assert report['status'] == 'invalid'
    assert report['errors']


@pytest.mark.parametrize('name', ['../x.png', '/x.png', 'C:/x.png', 'a\\x.png', 'a/../../x.png'])
def test_unsafe_paths_rejected(name):
    with pytest.raises(ValueError):
        safe_member_path(name)


def test_symlink_archive_member_rejected(tmp_path):
    path = tmp_path / 'link.zip'
    item = zipfile.ZipInfo('link.png')
    item.create_system = 3
    item.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(path, 'w') as handle:
        handle.writestr(item, b'outside')
    assert inspect_archive(path)['status'] == 'invalid'
    with pytest.raises(ValueError):
        build_manifest([path], tmp_path / 'm.jsonl', tmp_path / 'extracted', is_mock=True)


def test_existing_directory_symlink_cannot_escape(tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    target = tmp_path / 'extracted'
    target.symlink_to(outside, target_is_directory=True)
    path = archive(tmp_path / 'a.zip', [('1.png', png())])
    with pytest.raises(ValueError):
        build_manifest([path], tmp_path / 'm.jsonl', target, is_mock=True)
    assert list(outside.iterdir()) == []


def test_grayscale_missing_metadata_and_invalid_png(tmp_path):
    rows = build(tmp_path, [('gray.png', png('L')), ('bad.png', b'not an image')])
    by_id = {r['image_id']: r for r in rows}
    assert by_id['bg60k/gray']['status'] == 'valid'
    assert by_id['bg60k/gray']['category'] is None
    assert by_id['bg60k/gray']['width'] == 32
    assert by_id['bg60k/gray']['is_mock'] is True
    assert by_id['bg60k/bad']['status'] == 'excluded'
    assert by_id['bg60k/bad']['exclusion_reason'].startswith('invalid_image')


def test_id_collisions_excluded_not_silently_overwritten(tmp_path):
    rows = build(tmp_path, [('one/a.png', png(color=10)), ('two/a.png', png(color=250))])
    assert len(rows) == 1
    assert rows[0]['status'] == 'excluded'
    assert rows[0]['exclusion_reason'] == 'duplicate_image_id'


def test_sha_duplicate_groups_preserved(tmp_path):
    content = png()
    rows = build(tmp_path, [('a.png', content), ('b.png', content)])
    assert rows[0]['duplicate_group_id'] == rows[1]['duplicate_group_id']
    assert all(row['status'] == 'valid' for row in rows)
    assert len(rows[0]['phash']) == 16


def test_metadata_explicit_csv_and_unknown_format_blocked(tmp_path):
    metadata = tmp_path / 'info.txt'
    metadata.write_text('image_id,category\nbg60k/a,cosmetics\n')
    rows = build(tmp_path, [('a.png', png())], metadata_path=metadata, metadata_format='csv')
    assert rows[0]['category'] == 'cosmetics'
    with pytest.raises(ValueError, match='metadata'):
        build_manifest([tmp_path / 'images.zip'], tmp_path / 'other.jsonl', tmp_path / 'other', metadata_path=metadata)


def test_metadata_duplicate_key_fails(tmp_path):
    metadata = tmp_path / 'info.csv'
    metadata.write_text('image_id,category\nbg60k/a,x\nbg60k/a,y\n')
    with pytest.raises(ValueError, match='duplicate'):
        build(tmp_path, [('a.png', png())], metadata_path=metadata, metadata_format='csv')


def test_repeated_build_preserves_bytes_and_refuses_conflicting_content(tmp_path):
    rows = build(tmp_path, [('a.png', png())])
    image_path = Path(rows[0]['image_path'])
    original = image_path.read_bytes()
    again = build_manifest([tmp_path / 'images.zip'], tmp_path / 'm2.jsonl', tmp_path / 'extracted', is_mock=True)
    assert image_path.read_bytes() == original
    assert again == rows
    image_path.write_bytes(b'local edit')
    with pytest.raises(FileExistsError):
        build_manifest([tmp_path / 'images.zip'], tmp_path / 'm3.jsonl', tmp_path / 'extracted', is_mock=True)
    assert image_path.read_bytes() == b'local edit'


def test_mask_polarity_nearest_resize_and_unknown_rejection():
    source = Image.new('L', (2, 1), 0)
    source.putpixel((0, 0), 255)
    white = binary_product_mask(source, (4, 2), 'white_product')
    black = binary_product_mask(source, (4, 2), 'black_product')
    assert set(np.asarray(white).flatten()) == {0, 255}
    assert np.all(np.asarray(white).astype(int) + np.asarray(black) == 255)
    with pytest.raises(ValueError, match='polarity'):
        binary_product_mask(source, (4, 2), 'unknown')


def test_mask_audit_saves_both_candidates_for_unknown_polarity(tmp_path):
    masks = archive(tmp_path / 'masks.zip', [('a.png', png('L', (16, 12)))])
    build(tmp_path, [('a.png', png()), ('b.png', png())], mask_zips=[masks])
    report = audit_masks(tmp_path / 'manifest.jsonl', tmp_path / 'qc', limit=40)
    assert report['review_required'] is True
    assert report['counts']['missing_mask'] == 1
    assert report['counts']['size_mismatch'] == 1
    assert len(list((tmp_path / 'qc').glob('*overlay.png'))) == 1
    assert (tmp_path / 'qc' / 'annotation_template.csv').exists()


def test_oversize_archive_limit_before_read(tmp_path):
    path = archive(tmp_path / 'a.zip', [('a.png', png())])
    assert inspect_archive(path, max_member_bytes=10)['status'] == 'invalid'


def test_manual_series_and_exclusion(tmp_path):
    exclusions = {'bg60k/b': 'license_review'}
    rows = build(tmp_path, [('a.png', png()), ('b.png', png(color=30))], exclusions=exclusions)
    assert rows[1]['status'] == 'excluded'
    assert rows[1]['exclusion_reason'] == 'license_review'


def test_unsafe_archive_never_extracts(tmp_path):
    path = archive(tmp_path / 'unsafe.zip', [('../escaped.png', png())])
    with pytest.raises(ValueError, match='archive rejected'):
        build_manifest([path], tmp_path / 'm.jsonl', tmp_path / 'extracted', is_mock=True)
    assert not (tmp_path / 'escaped.png').exists()


def test_crc_corruption_is_reported(tmp_path):
    path = archive(tmp_path / 'crc.zip', [('a.png', png())])
    blob = bytearray(path.read_bytes())
    name_size = int.from_bytes(blob[26:28], 'little')
    extra_size = int.from_bytes(blob[28:30], 'little')
    blob[30 + name_size + extra_size + 10] ^= 255
    path.write_bytes(blob)
    report = inspect_archive(path)
    assert report['status'] == 'invalid'
    assert report['errors']


def test_extreme_image_size_excluded(tmp_path):
    rows = build(tmp_path, [('tiny.png', png(size=(1, 100)))])
    assert rows[0]['status'] == 'excluded'
    assert 'image_size_out_of_bounds' in rows[0]['exclusion_reason']


def test_input_cannot_be_output(tmp_path):
    path = archive(tmp_path / 'images.zip', [('a.png', png())])
    before = path.read_bytes()
    with pytest.raises(ValueError, match='overwrite an input'):
        build_manifest([path], path, tmp_path / 'extracted', is_mock=True)
    assert path.read_bytes() == before


@pytest.mark.parametrize('content', ['[]', '{"bg60k/a": ["category"]}', '{"bg60k/a":"x","bg60k/a":"y"}'])
def test_invalid_json_metadata_is_rejected(tmp_path, content):
    path = tmp_path / 'meta.json'
    path.write_text(content)
    with pytest.raises(ValueError):
        load_metadata(path, 'json')


def test_mask_audit_rerun_preserves_human_annotations(tmp_path):
    build(tmp_path, [('a.png', png())])
    output = tmp_path / 'qc'
    audit_masks(tmp_path / 'manifest.jsonl', output)
    annotations = output / 'annotation_template.csv'
    edited = ('image_id,judgment,error_type,mask_polarity,notes\n'
              'bg60k/a,accept,,white_product,Reviewed by a human\n')
    annotations.write_text(edited)
    report = audit_masks(tmp_path / 'manifest.jsonl', output)
    assert annotations.read_text() == edited
    assert report['annotation_template']['status'] == 'preserved'
    assert report['annotation_template']['missing_image_ids'] == []


def test_mask_audit_duplicate_annotations_rejected_without_overwrite(tmp_path):
    build(tmp_path, [('a.png', png())])
    output = tmp_path / 'qc'
    audit_masks(tmp_path / 'manifest.jsonl', output)
    annotations = output / 'annotation_template.csv'
    edited = ('image_id,judgment,error_type,mask_polarity,notes\n'
              'bg60k/a,accept,,,\nbg60k/a,reject,,,\n')
    annotations.write_text(edited)
    with pytest.raises(ValueError, match='duplicate annotation'):
        audit_masks(tmp_path / 'manifest.jsonl', output)
    assert annotations.read_text() == edited


def test_mask_audit_output_symlink_never_overwrites_target(tmp_path):
    build(tmp_path, [('a.png', png())])
    output = tmp_path / 'qc'
    output.mkdir()
    original = tmp_path / 'review.csv'
    original.write_text('human work')
    (output / 'annotation_template.csv').symlink_to(original)
    with pytest.raises(ValueError, match='symlink'):
        audit_masks(tmp_path / 'manifest.jsonl', output)
    assert original.read_text() == 'human work'


def test_manifest_sidecar_cannot_overwrite_metadata_input(tmp_path):
    path = archive(tmp_path / 'images.zip', [('a.png', png())])
    output = tmp_path / 'manifest.jsonl'
    metadata = tmp_path / 'manifest.jsonl.report.json'
    original = '{"bg60k/a": "cosmetics"}\n'
    metadata.write_text(original)
    with pytest.raises(ValueError, match='overwrite an input'):
        build_manifest([path], output, tmp_path / 'extracted', metadata_path=metadata,
                       metadata_format='json', is_mock=True)
    assert metadata.read_text() == original
    assert not output.exists()


def test_manifest_sidecar_symlink_rejected_before_writes(tmp_path):
    path = archive(tmp_path / 'images.zip', [('a.png', png())])
    output = tmp_path / 'manifest.jsonl'
    original = tmp_path / 'human-notes.txt'
    original.write_text('preserve me')
    (tmp_path / 'manifest.jsonl.report.json').symlink_to(original)
    with pytest.raises(ValueError, match='symlink'):
        build_manifest([path], output, tmp_path / 'extracted', is_mock=True)
    assert original.read_text() == 'preserve me'
    assert not output.exists()
