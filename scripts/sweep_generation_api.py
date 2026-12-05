"""Sequential 3x3 API sweep; requires an already running demo server (httpx)."""
import argparse
import itertools
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True,
                        help='JSON array: name, product (relative to cases file), query, selected (0..4)')
    parser.add_argument('--server', default='http://127.0.0.1:8000')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true', help='Actually request 9 images per case')
    parser.add_argument('--enhance-prompt', action='store_true')
    parser.add_argument('--feather-radius', type=float, default=0)
    parser.add_argument('--mode', choices=['reference', 'text_only'], default='reference')
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    if not isinstance(cases, list) or not cases:
        parser.error('cases must be a nonempty array')
    if not 0 <= args.feather_radius <= 4:
        parser.error('feather-radius must be 0..4')
    jobs = []
    for i, case in enumerate(cases):
        product = (args.cases.resolve().parent / case['product']).resolve()
        if not product.is_file() or not case['query'].strip():
            parser.error(f'invalid product/query for case {i}')
        selected = case.get('selected', 0)
        if type(selected) is not int or not 0 <= selected < 5:
            parser.error('selected must be an integer 0..4')
        for adapter, scale in itertools.product((0.3, 0.45, 0.6), (0.45, 0.55, 0.65)):
            jobs.append({'case': i, 'name': case.get('name', str(i)), 'product': str(product),
                         'query': case['query'], 'selected': selected, 'mode': args.mode,
                         'adapter_scale': adapter, 'product_scale': scale, 'center_y': 0.58,
                         'seed': 42, 'steps': 20, 'enhance_prompt': args.enhance_prompt,
                         'feather_radius': args.feather_radius})
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'plan.json').write_text(json.dumps(jobs, indent=2, ensure_ascii=False))
    if not args.execute:
        print(f'NOT_RUN: {len(jobs)} jobs planned; inspect plan.json before --execute with a new output path')
        return
    import httpx
    with httpx.Client(base_url=args.server.rstrip('/'), timeout=600) as client:
        for i, case in enumerate(cases):
            session = None
            if args.mode == 'reference':
                response = client.post('/api/search', json={'query': case['query']})
                response.raise_for_status()
                session = response.json()['session_id']
            grid = Image.new('RGB', (3 * 512, 3 * 584), 'white')
            for j, job in enumerate(x for x in jobs if x['case'] == i):
                data = {k: str(v).lower() if isinstance(v, bool) else str(v)
                        for k, v in job.items() if k not in ('case', 'name', 'product')}
                if session:
                    data['session_id'] = session
                with Path(job['product']).open('rb') as product:
                    response = client.post('/api/generate', data=data,
                                           files={'product': ('product.png', product)})
                response.raise_for_status()
                result = response.json()
                run = args.output / f'case-{i:02d}-cell-{j:02d}'
                run.mkdir()
                (run / 'response.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
                response = client.get(result['result_url'])
                response.raise_for_status()
                (run / 'result.png').write_bytes(response.content)
                with Image.open(run / 'result.png') as image:
                    image.thumbnail((512, 544))
                    x, y = (j % 3) * 512, (j // 3) * 584
                    grid.paste(image, (x, y))
                ImageDraw.Draw(grid).text((x + 8, y + 548),
                    f"{result['status']} | adapter={job['adapter_scale']} product={job['product_scale']}\nseed=42 center_y=.58 enhance={args.enhance_prompt} feather={args.feather_radius}", fill='black')
                grid.save(args.output / f'case-{i:02d}-grid.png')
    print('Completed; inspect response metadata and grids. Quality remains NOT_REVIEWED.')


if __name__ == '__main__':
    main()
