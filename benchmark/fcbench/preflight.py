from __future__ import annotations

import argparse
import io
import json
import os
import re
import uuid
from pathlib import Path

from . import backends, data, searchstore
from .budget import BudgetedBackend, SpendBudget, backend_reserve, valid_cost
from .images import ImageRegistry
from .paths import FCBENCH_ROOT as ROOT
from .tools import TOOL_NAMES, ToolBox

CALLS = [
    ('resize', {'width': 400, 'height': 300}),
    ('rotate', {'angle': 90}),
    ('flip', {'direction': 'horizontal'}),
    ('zoom_in', {'box': [0.25, 0.25, 0.5, 0.5]}),
    ('threshold', {'mode': 'otsu'}),
    ('read_text', {}),
    ('describe_image', {}),
    ('describe_region', {'box': [0.2, 0.2, 0.6, 0.6]}),
    ('count_objects', {'object_description': 'object'}),
    ('phrase_grounding', {'phrase': 'object'}),
    ('draw_line', {'x1': 0.1, 'y1': 0.1, 'x2': 0.9, 'y2': 0.9}),
    ('draw_rectangle', {'box': [0.1, 0.1, 0.4, 0.4]}),
    ('add_text', {'text': 'PREFLIGHT', 'coord': [0.1, 0.1]}),
    ('get_today_date', {}),
    ('web_search', {'query': 'Hugging Face official website'}),
    ('image_search', {}),
]
SEARCH = {'web_search', 'image_search'}
IMAGE_OUTPUT = {'resize', 'rotate', 'flip', 'zoom_in', 'threshold', 'draw_line', 'draw_rectangle', 'add_text'}
PUBLIC_IMAGE = 'https://upload.wikimedia.org/wikipedia/commons/7/73/Lion_waiting_in_Namibia.jpg'


def check_tool(box, name, arguments):
    result = box.invoke(name, arguments)
    if result.error or not isinstance(result.text, str) or not result.text.strip():
        raise ValueError(f'{name}: tool failed or returned empty output')
    if name in IMAGE_OUTPUT | {'image_search'}:
        if not result.images or any(min(image.size) < 1 for _, image in result.images):
            raise ValueError(f'{name}: no usable output image')
    if name == 'count_objects' and not re.match(r'^count:\s*\d+', result.text):
        raise ValueError('count_objects: missing structured count')
    if name in SEARCH:
        if 'http' not in result.text or not valid_cost(result.cost):
            raise ValueError(f'{name}: no linked results or known billing')
    print(f'PASS {name}', flush=True)
    return {'name': name, 'passed': True, 'images': len(result.images or []), 'cost': result.cost}


def write_report(path, results):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'tools': results}, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def local_checks(report, row=6):
    box = ToolBox(registry=ImageRegistry(), search=None, read=backends.RapidOcrReader(),
                  count=backends.MoondreamCounter(), describe=backends.MoondreamDescriber())
    box.registry.seed('input_image', data.load()[row]['input_image'], origin='preflight')
    results = []
    for name, arguments in CALLS:
        if name in SEARCH:
            continue
        if name != 'get_today_date':
            arguments = {'image_id': 'input_image', **arguments}
        results.append(check_tool(box, name, arguments))
    assert {r['name'] for r in results} == set(TOOL_NAMES) - SEARCH
    write_report(report, results)


def search_checks(report):
    from PIL import Image
    from urllib.request import Request, urlopen
    from .config import load

    cfg = load(ROOT / 'benchmark/configs/evalset_gpt-5.6-sol_refuted_claim.json')
    cfg = {**cfg, 'image_host_port': 8899}
    directory = ROOT / 'results/preflight/search'
    budget = SpendBudget(directory, 220, {'backend': backend_reserve(cfg)}, settle_pending=True)
    with urlopen(Request(PUBLIC_IMAGE, headers={'User-Agent': 'fcbench-preflight'}), timeout=30) as response:
        raw = response.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        raise ValueError('preflight image exceeds download limit')
    image = Image.open(io.BytesIO(raw)).convert('RGB')
    search = searchstore.build_serper_lens(directory / ('attempt-' + uuid.uuid4().hex), cfg, live=True)
    try:
        search.inner = BudgetedBackend(search.inner, budget)
        box = ToolBox(registry=ImageRegistry(), search=search)
        box.registry.seed('input_image', image, origin='preflight')
        results = []
        for name, arguments in CALLS:
            if name not in SEARCH:
                continue
            if name == 'image_search':
                arguments = {'image_id': 'input_image'}
            results.append(check_tool(box, name, arguments))
        if budget.snapshot()['pending_requests'] or budget.snapshot()['stop_reason']:
            raise ValueError('preflight search billing is unresolved')
        write_report(report, results)
    finally:
        search.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-search', action='store_true')
    parser.add_argument('--search-only', action='store_true')
    parser.add_argument('--row', type=int, default=6)
    parser.add_argument('--report')
    args = parser.parse_args()
    if args.no_search == args.search_only:
        parser.error('choose --no-search or --search-only')
    report = args.report or str(ROOT / 'results/preflight' / ('search.json' if args.search_only else 'local.json'))
    Path(report).unlink(missing_ok=True)
    if args.search_only:
        search_checks(report)
    else:
        local_checks(report, args.row)


if __name__ == '__main__':
    main()
