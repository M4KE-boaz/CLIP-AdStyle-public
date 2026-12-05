"""Focused contract regressions; all images here are synthetic, no model downloads."""
import json
from pathlib import Path

import pytest

from adstyle.clip.dataset import StyleDataset
from adstyle.clip.fixtures import make_fixture
from adstyle.data.readiness import import_delivery, write_jsonl
from adstyle.data.split import make_splits
from adstyle.utils.artifacts import read_jsonl, sha256


@pytest.fixture
def delivery(tmp_path):
    manifest, captions, _ = make_fixture(tmp_path / 'source', Path.cwd())
    target = tmp_path / 'v2'
    import_delivery(manifest, captions, target, migrate_legacy=True)
    make_splits(target / 'manifest.jsonl', target / 'captions.jsonl',
                target / 'splits', allow_mock=True, ratios=(0.6, 0.1, 0.3))
    return target


def dataset(folder, allow_mock=True):
    return StyleDataset(folder / 'manifest.jsonl', folder / 'captions.jsonl',
                        folder / 'splits', 'train', allow_mock=allow_mock)


def refresh_split_hashes(folder):
    for name in ('train', 'val', 'test'):
        path = folder / 'splits' / f'{name}.jsonl'
        rows = read_jsonl(path)
        for row in rows:
            row['manifest_sha256'] = sha256(folder / 'manifest.jsonl')
            row['captions_sha256'] = sha256(folder / 'captions.jsonl')
        write_jsonl(path, rows)


def test_dataset_rejects_incomplete_split_coverage(delivery):
    path = delivery / 'splits/test.jsonl'
    write_jsonl(path, read_jsonl(path)[1:])
    with pytest.raises(ValueError, match='split coverage'):
        dataset(delivery)


def test_dataset_rejects_unmatched_caption(delivery):
    path = delivery / 'captions.jsonl'
    rows = read_jsonl(path)
    rows.append({**rows[0], 'image_id': 'unknown-extra'})
    write_jsonl(path, rows)
    refresh_split_hashes(delivery)
    with pytest.raises(ValueError, match='caption/valid-manifest IDs'):
        dataset(delivery)


def test_real_path_stem_enforced_at_training_entry(delivery):
    # Simulate a mislabeled delivery entirely in temporary synthetic fixtures.
    path = delivery / 'manifest.jsonl'
    rows = read_jsonl(path)
    for row in rows:
        row['is_mock'] = False
    write_jsonl(path, rows)
    path = delivery / 'captions.jsonl'
    rows = read_jsonl(path)
    for row in rows:
        row.update(is_mock=False, model_id='Qwen/Qwen3-VL-4B-Instruct', model_revision='a' * 40)
    write_jsonl(path, rows)
    for name in ('train', 'val', 'test'):
        path = delivery / 'splits' / f'{name}.jsonl'
        rows = read_jsonl(path)
        for row in rows:
            row['is_mock'] = False
        write_jsonl(path, rows)
    refresh_split_hashes(delivery)
    with pytest.raises(ValueError, match='filename stem'):
        dataset(delivery, allow_mock=False)


def test_real_processor_branch_at_77_tokens_with_synthetic_vocab(tmp_path):
    """Exercise installed CLIP BPE/processor APIs, NOT the pretrained vocabulary."""
    from PIL import Image
    from transformers import CLIPTokenizerFast, CLIPImageProcessor, CLIPProcessor
    from adstyle.clip.model import make_mock_bundle

    (tmp_path / 'vocab.json').write_text(json.dumps({
        '<|startoftext|>': 0, '<|endoftext|>': 1, 'a</w>': 2,
    }))
    (tmp_path / 'merges.txt').write_text('#version: 0.2\n')
    tokenizer = CLIPTokenizerFast(vocab_file=str(tmp_path / 'vocab.json'),
                                  merges_file=str(tmp_path / 'merges.txt'), model_max_length=77)
    bundle = make_mock_bundle()
    bundle.provenance['is_mock'] = False  # Only select the real processor code path.
    bundle.processor = CLIPProcessor(tokenizer=tokenizer, image_processor=CLIPImageProcessor())
    captions = [' '.join(['a'] * n) for n in (75, 76)]
    encoded = bundle.encode_batch([Image.new('RGB', (32, 32))] * 2, captions)
    assert [len(tokenizer(text)['input_ids']) for text in captions] == [77, 78]
    assert encoded['input_ids'].shape == (2, 77)
    assert encoded['truncated'] == [False, True]
    assert encoded['input_ids'][:, -1].tolist() == [tokenizer.eos_token_id] * 2
    with pytest.raises(ValueError, match='77 tokens'):
        bundle.encode_query(captions[1])


def test_both_archives_share_duplicate_groups_and_id_collisions_fail_closed(tmp_path):
    from PIL import Image
    from adstyle.data.build_manifest import build_manifest
    from adstyle.data.split import validate_splits

    four, nine = tmp_path / 'imgs_4', tmp_path / 'imgs_9'
    four.mkdir()
    nine.mkdir()
    Image.new('RGB', (20, 20), 'red').save(four / '4.png')
    (nine / '14.png').write_bytes((four / '4.png').read_bytes())
    rows = build_manifest([four, nine], tmp_path / 'combined.jsonl', tmp_path / 'unused',
                          is_mock=True, schema_version='2.0.0')
    assert {r['image_id'] for r in rows} == {'4', '14'}
    assert rows[0]['duplicate_group_id'] == rows[1]['duplicate_group_id']
    split = [{'image_id': r['image_id'], 'duplicate_group_id': r['duplicate_group_id'],
              'split': name} for r, name in zip(rows, ('train', 'test'))]
    assert any('group leakage' in e for e in validate_splits(split, rows))
    assert any('SHA leakage' in e for e in validate_splits(split, rows))
    Image.new('RGB', (20, 20), 'blue').save(nine / '4.png')
    rows = build_manifest([four, nine], tmp_path / 'collision.jsonl', tmp_path / 'unused',
                          is_mock=True, schema_version='2.0.0')
    collision = next(r for r in rows if r['image_id'] == '4')
    assert collision['status'] == 'excluded'
    assert collision['exclusion_reason'] == 'duplicate_image_id'
