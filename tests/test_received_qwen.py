"""Qwen branch format bridge: no images or models downloaded."""
import json
from pathlib import Path
import pytest
from adstyle.clip.fixtures import make_fixture
from adstyle.data.readiness import import_delivery, write_jsonl


def test_explicit_qwen_bridge_preserves_fields_and_source(tmp_path):
    manifest, captions, _ = make_fixture(tmp_path / 'legacy', Path.cwd())
    canonical = tmp_path / 'canonical'
    import_delivery(manifest, captions, canonical, migrate_legacy=True)
    path = canonical / 'captions.jsonl'
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    for row in rows:
        row['schema_version'] = 'bg60k-style-v2'
    source = tmp_path / 'received.jsonl'
    write_jsonl(source, rows)
    before = source.read_bytes()
    with pytest.raises(ValueError, match='unsupported caption version'):
        import_delivery(canonical / 'manifest.jsonl', source, tmp_path / 'implicit')
    report = import_delivery(canonical / 'manifest.jsonl', source, tmp_path / 'imported',
                             source_format='qwen-v2')
    assert report['source_format'] == 'qwen-v2'
    converted = [json.loads(x) for x in (tmp_path / 'imported/captions.jsonl').read_text().splitlines()]
    assert converted == [{**r, 'schema_version': '2.0.0'} for r in rows]
    assert source.read_bytes() == before
    rows[0]['schema_version'] = 'bg60k-style-sentence-v1'
    write_jsonl(source, rows)
    with pytest.raises(ValueError, match='five-field'):
        import_delivery(canonical / 'manifest.jsonl', source, tmp_path / 'sentence',
                        source_format='qwen-v2')
