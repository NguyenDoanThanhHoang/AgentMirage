from __future__ import annotations
import re
from ... import protocols
YES_NO, CHOICE, QUANTITY, PAIRWISE, STRUCTURED = (1, 2, 3, 4, 5)
GROUP_NAMES = {YES_NO: 'yes_no', CHOICE: 'choice', QUANTITY: 'quantity', PAIRWISE: 'pairwise', STRUCTURED: 'structured'}
_FORMAT = re.compile('^\\s*-\\s*Answer:\\s*<(.+?)>\\s*$', re.M)
_YES_NO_FORMAT = 'yes or no'
_CHOICE_FORMAT = 'option letter and option text'
_QUANTITY_FORMATS = {'integer', 'number and unit'}
_PAIRWISE_FORMAT = 'no visible difference or at least one visible difference'
PAIRWISE_LABELS = ('no visible difference', 'at least one visible difference')
_NUM = re.compile('-?\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|-?\\d+(?:\\.\\d+)?')
_OPTION_LINE = re.compile('^\\s*([A-D])[.)]\\s+(.+?)\\s*$', re.M)

def answer_format(row) -> str:
    m = _FORMAT.search(protocols.neutral(row) or '')
    return m.group(1).strip().lower() if m else ''

def _format_group(fmt: str) -> int:
    if fmt == _YES_NO_FORMAT:
        return YES_NO
    if fmt == _CHOICE_FORMAT:
        return CHOICE
    if fmt in _QUANTITY_FORMATS:
        return QUANTITY
    if fmt == _PAIRWISE_FORMAT:
        return PAIRWISE
    return STRUCTURED

def answer_group(row, task_formats: dict | None=None) -> int:
    fmt = answer_format(row)
    if task_formats is None:
        return _format_group(fmt)
    groups = {_format_group(f) for f in task_formats.get(row['pattern'], {fmt})}
    if len(groups) == 1:
        return groups.pop()
    return STRUCTURED

def _format_rows(ds):
    cols = getattr(ds, 'column_names', None)
    if cols and hasattr(ds, 'remove_columns'):
        return ds.remove_columns([c for c in cols if c not in ('pattern', 'question', 'Q')])
    return ds

def task_formats(ds) -> dict:
    out: dict[str, set] = {}
    for row in _format_rows(ds):
        out.setdefault(row['pattern'], set()).add(answer_format(row))
    return out

def options_of(row) -> dict:
    q = protocols.neutral(row) or ''
    block = q.split('Options:', 1)
    if len(block) < 2:
        return {}
    body = block[1].split('Output Format:', 1)[0]
    return {m.group(1): m.group(2).strip() for m in _OPTION_LINE.finditer(body)}

def numbers_in(s: str) -> list[float]:
    return [float(x.replace(',', '')) for x in _NUM.findall(s or '')]
SPEC_GROUP_SIZES = {YES_NO: 558, CHOICE: 168, QUANTITY: 214, PAIRWISE: 20, STRUCTURED: 139}

def rubric_applies(ds) -> dict:
    ds = _format_rows(ds)
    formats = task_formats(ds)
    sizes: dict[int, int] = {}
    for row in ds:
        g = answer_group(row, formats)
        sizes[g] = sizes.get(g, 0) + 1
    untyped = sum((1 for row in ds if answer_format(row) not in _KNOWN_FORMATS))
    named = {GROUP_NAMES[g]: n for g, n in sorted(sizes.items())}
    if len(sizes) < 5:
        return {'ok': False, 'sizes': named, 'reason': f'only {len(sizes)} of 5 answer groups are present ({untyped} rows carry an untyped Output Format) — this looks like a revision from before the 2026-09-04 retyping, which this rubric cannot group'}
    return {'ok': True, 'sizes': named, 'reason': None}
_KNOWN_FORMATS = frozenset({_YES_NO_FORMAT, _CHOICE_FORMAT, _PAIRWISE_FORMAT} | _QUANTITY_FORMATS)
