"""Setup contracts only: no models, dataset, or network access."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_repository_setup_contract():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/validate_setup.py")],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_skill_frontmatter_rejects_empty_description(tmp_path):
    from scripts.validate_setup import skill_metadata
    import pytest
    directory = tmp_path / 'example'
    directory.mkdir()
    skill = directory / 'SKILL.md'
    skill.write_text('---\nname: example\ndescription: ""\n---\nBody\n')
    with pytest.raises(ValueError, match='description'):
        skill_metadata(skill)


def test_local_links_detect_missing_and_escaping_paths(tmp_path):
    from scripts.validate_setup import broken_links
    page = tmp_path / 'test.md'
    page.write_text('[missing](absent.md)\n[escape](../outside.md)\n[web](https://example.com)\n')
    errors = broken_links(page, tmp_path)
    assert len(errors) == 2
    assert any('absent.md' in error for error in errors)
    assert any('outside.md' in error for error in errors)


def test_documented_mock_examples_obey_live_contracts():
    import json
    from adstyle.caption.schema import validate_caption
    from adstyle.data.split import validate_splits

    examples = json.loads((ROOT / 'tests/fixtures/contract_examples.json').read_text())
    assert examples['artifact_state'] == 'example_only'
    ids = {row['image_id'] for row in examples['manifest']}
    assert ids == {row['image_id'] for row in examples['captions']}
    for row in examples['captions']:
        assert row['is_mock'] is True
        assert validate_caption(row) == []
    assert validate_splits(examples['splits'], examples['manifest']) == []
