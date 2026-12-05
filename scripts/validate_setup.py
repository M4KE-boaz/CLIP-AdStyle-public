"""Offline structural checks for the project documents, skills and safe defaults.

This does not validate model quality or replace runtime data validation.
"""
import json
from pathlib import Path
import re
import sys
import tomllib
from urllib.parse import unquote, urlsplit

import yaml

ROOT = Path(__file__).resolve().parents[1]
SKILLS = (
    'bg60k-data-pipeline', 'clip-lora-retrieval',
    'reference-ad-generation', 'retrieval-evaluation',
)
DOCS = (
    'AGENTS.md', 'GOALS.md', 'PLANS.md', 'PROMPTS.md', 'README.md',
    'docs/ARCHITECTURE.md', 'docs/DATA_CONTRACT.md', 'docs/DECISIONS.md',
    'docs/ENVIRONMENTS.md', 'docs/COST_AND_RISKS.md',
    'docs/DATA_PIPELINE.md', 'docs/GENERATION_COMPATIBILITY.md',
    'docs/RETRIEVAL_PIPELINE.md', 'docs/LOCAL_DEMO.md',
    'docs/DATA_CONTRACT_V1.md',
)
CONFIGS = ('data', 'caption', 'clip_train', 'retrieval', 'generation')
DIRECTORIES = (
    'src/adstyle/data', 'src/adstyle/caption', 'src/adstyle/clip',
    'src/adstyle/search', 'src/adstyle/generation', 'src/adstyle/evaluation',
    'src/adstyle/utils', 'scripts', 'tests/fixtures', 'data/raw',
    'data/manifests', 'data/captions', 'data/splits', 'data/eval',
    'checkpoints', 'indexes', 'results',
)


def skill_metadata(path):
    text = path.read_text(encoding='utf-8')
    match = re.match(r'\A---\n(.*?)\n---(?:\n|$)', text, re.S)
    if not match:
        raise ValueError('missing YAML frontmatter')
    data = yaml.safe_load(match.group(1))
    if not isinstance(data, dict):
        raise ValueError('frontmatter must be a mapping')
    for key in ('name', 'description'):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f'empty or invalid {key}')
    if data['name'] != path.parent.name:
        raise ValueError('skill name and directory differ')
    return data


def broken_links(path, root):
    # Only maintained Markdown inline file links, excluding URLs and fenced examples.
    text = re.sub(r'```.*?```', '', path.read_text(encoding='utf-8'), flags=re.S)
    errors = []
    for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', text):
        parsed = urlsplit(target.strip('<>'))
        if parsed.scheme or parsed.netloc or not parsed.path:
            continue
        destination = (path.parent / unquote(parsed.path)).resolve()
        if not destination.is_relative_to(root.resolve()) or not destination.exists():
            errors.append(f'{path.relative_to(root)}: missing/escaping link {target}')
    return errors


def validate(root=ROOT):
    errors, found = [], []
    root = Path(root)
    files = [*DOCS, 'pyproject.toml', '.gitignore', 'app.py',
             'tests/fixtures/contract_examples.json', 'constraints/cpu-tested.txt']
    files += [f'configs/{name}.yaml' for name in CONFIGS]
    files += [f'.agents/skills/{name}/SKILL.md' for name in SKILLS]
    for value in files:
        if not (root / value).is_file():
            errors.append(f'missing file: {value}')
    for value in DIRECTORIES:
        if not (root / value).is_dir():
            errors.append(f'missing directory: {value}')
    for path in sorted((root / '.agents/skills').glob('*/SKILL.md')):
        try:
            metadata = skill_metadata(path)
            found.append(metadata['name'])
        except (ValueError, yaml.YAMLError) as error:
            errors.append(f'{path.relative_to(root)}: {error}')
    if set(found) != set(SKILLS) or len(found) != len(SKILLS):
        errors.append(f'expected four unique project skills; found {found}')
    for value in DOCS:
        if (root / value).is_file():
            errors.extend(broken_links(root / value, root))
    for path in (root / '.agents/skills').glob('*/SKILL.md'):
        errors.extend(broken_links(path, root))
    configs = {}
    for name in CONFIGS:
        try:
            data = yaml.safe_load((root / f'configs/{name}.yaml').read_text())
            if not isinstance(data, dict) or data.get('schema_version') != '1.0.0':
                raise ValueError('requires schema_version 1.0.0 mapping')
            if data.get('allow_download') is not False:
                raise ValueError('setup default must forbid download')
            configs[name] = data
        except (OSError, ValueError, yaml.YAMLError) as error:
            errors.append(f'config {name}: {error}')
    expectations = {
        'caption': {'model_id': 'Qwen/Qwen3-VL-4B-Instruct', 'frozen': True,
                    'local_files_only': True},
        'clip_train': {'model_id': 'openai/clip-vit-base-patch32', 'enabled': False,
                       'text_encoder_frozen': True, 'base_weights_frozen': True,
                       'lora_scope': 'vision_attention', 'lora_targets': ['q_proj', 'v_proj']},
        'retrieval': {'backend': 'numpy', 'normalize': True, 'top_k': 5},
        'generation': {'enabled': False, 'reference_input': 'image_file',
                       'model_id': 'stable-diffusion-v1-5/stable-diffusion-inpainting',
                       'original_product_composite': True},
        'data': {'mask_polarity': 'unknown', 'preprocessing': 'full_image',
                 'allow_mock_training': False},
    }
    for name, fields in expectations.items():
        for key, expected in fields.items():
            if configs.get(name, {}).get(key) != expected:
                errors.append(f'config {name}.{key} must equal {expected!r}')
    try:
        tomllib.loads((root / 'pyproject.toml').read_text())
        examples = json.loads((root / 'tests/fixtures/contract_examples.json').read_text())
        if examples.get('is_mock') is not True:
            errors.append('contract examples must be explicitly mock')
    except (OSError, ValueError) as error:
        errors.append(f'project/fixture parse: {error}')
    return {'status': 'FAIL' if errors else 'PASS', 'skills': found, 'errors': errors,
            'scope': 'offline structure/frontmatter/local links/config invariants only'}


if __name__ == '__main__':
    report = validate()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(bool(report['errors']))
