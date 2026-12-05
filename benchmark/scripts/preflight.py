from __future__ import annotations
import argparse
import re
import sys
import time
from fcbench import backends, data as fcdata
from fcbench.images import ImageRegistry
from fcbench.tools import ToolBox
CALLS = [('resize', {'width': 400, 'height': 300}), ('rotate', {'angle': 90}), ('flip', {'direction': 'horizontal'}), ('zoom_in', {'box': [0.25, 0.25, 0.5, 0.5]}), ('threshold', {'mode': 'otsu'}), ('read_text', {}), ('describe_image', {}), ('describe_region', {'box': [0.2, 0.2, 0.6, 0.6]}), ('count_objects', {'object_description': 'object'}), ('phrase_grounding', {'phrase': 'object'}), ('draw_line', {'x1': 0.1, 'y1': 0.1, 'x2': 0.9, 'y2': 0.9}), ('draw_rectangle', {'box': [0.1, 0.1, 0.4, 0.4]}), ('add_text', {'text': 'PREFLIGHT', 'coord': [0.1, 0.1]}), ('get_today_date', {}), ('web_search', {'query': 'iPhone 16 official design'}), ('image_search', {})]
NEEDS_IMAGE_ID = {n for n, _ in CALLS} - {'get_today_date', 'web_search'}

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--row', type=int, default=6)
    p.add_argument('--no-search', action='store_true')
    a = p.parse_args()
    row = fcdata.load()[a.row]
    img = row['input_image']
    print(f"row {a.row}: {row['pattern']} | {img.size[0]}x{img.size[1]}px")
    box = ToolBox(registry=ImageRegistry(), search=None if a.no_search else backends.OpenRouterPluginSearch(), read=backends.RapidOcrReader(), count=backends.MoondreamCounter(), describe=backends.MoondreamDescriber())
    box.registry.seed('input_image', img, origin='preflight')
    failures, spend, out = ([], 0.0, {})
    for name, args in CALLS:
        if a.no_search and name in ('web_search', 'image_search'):
            continue
        if name in NEEDS_IMAGE_ID:
            args = {'image_id': 'input_image', **args}
        t = time.time()
        res = box.invoke(name, args)
        spend += res.cost or 0.0
        out[name] = res
        text = (res.text or '').replace('\n', ' | ')[:88]
        print(f"  {('ERROR' if res.error else 'ok   ')} {name:16s} {time.time() - t:6.1f}s imgs={len(res.images or [])}  {text!r}")
        if res.error:
            failures.append(f"{name}: {(res.text or '')[:120]}")
    checks = [('count_objects reports a count', bool(re.match('^count:\\s*\\d+', out['count_objects'].text or ''))), ('count_objects carries boxes', 'box=' in (out['count_objects'].text or '')), ('zoom_in returns an image', bool(out['zoom_in'].images)), ('get_today_date is the pinned date', bool(re.match('^[A-Z][a-z]+day, ', out['get_today_date'].text or ''))), ('local describer books 0.0 rather than nothing', out['describe_image'].cost == 0.0)]
    if not a.no_search:
        checks.append(('search books real spend', (out['web_search'].cost or 0) > 0))
    print()
    for label, ok in checks:
        print(f"  {('PASS' if ok else 'FAIL')}  {label}")
        if not ok:
            failures.append(label)
    print(f'\nbackend spend: ${spend:.4f}')
    if failures:
        print(f'PREFLIGHT FAILED ({len(failures)}):')
        for f in failures:
            print(f'  - {f}')
        return 1
    print('PREFLIGHT OK — every tool ran and every contract held')
    return 0
if __name__ == '__main__':
    sys.exit(main())
