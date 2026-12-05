from __future__ import annotations
from collections import Counter
import gzip
import json
from pathlib import Path
import re
from .prompts import parse_output
IDS = re.compile('\\b(?:zoom|hit|tf|draw|crop|ocr|det|ann)_\\d+(?:_\\d+)*\\b', re.I)
NAMES = re.compile('\\b(?:zoom_in|image_search|web_search|read_text|describe_image|describe_region|count_objects|phrase_grounding)\\b', re.I)
ACTIONS = re.compile('\\b(?:zoom(?:ed|ing)?[ -]in|cropped|tool calls?|search results?|reverse.image.search)\\b', re.I)

def scan(run_dir):
    directory = Path(run_dir)
    path = directory / 'runs.jsonl'
    if not path.exists():
        path = directory / 'runs.slim.jsonl.gz'
    opener = gzip.open if path.suffix == '.gz' else open
    latest = {}
    with opener(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            r = json.loads(line)
            latest[r['index'], r['arm']] = {k: r.get(k) for k in ('index', 'arm', 'pattern', 'model', 'rationale', 'answer', 'error', 'n_tool_calls', 'text')}
    counts, by_arm, examples = (Counter(), {}, [])
    for r in latest.values():
        text = r.get('rationale') or ''
        parsed = parse_output(r.get('text') or '')
        if parsed['answer'] != r.get('answer'):
            counts['answer_parser_changes'] += 1
        if parsed['rationale'] != r.get('rationale'):
            counts['rationale_parser_changes'] += 1
        if IDS.search(parsed.get('rationale') or ''):
            counts['internal_ids_after_parser_fix'] += 1
        if not text.strip():
            counts['empty_rationale'] += 1
            continue
        flags = {'internal_ids': bool(IDS.search(text)), 'tool_names': bool(NAMES.search(text)), 'operation_words': bool(ACTIONS.search(text))}
        counts['nonempty_rationale'] += 1
        arm = by_arm.setdefault(r['arm'], Counter())
        arm['nonempty_rationale'] += 1
        for k, v in flags.items():
            counts[k] += int(v)
            arm[k] += int(v)
        if any(flags.values()):
            examples.append({**{k: v for k, v in r.items() if k != 'text'}, 'flags': flags, 'internal_ids': IDS.findall(text), 'parsed_final_rationale': parsed['rationale']})
    examples.sort(key=lambda r: (r['pattern'], r['index'], r['arm']))
    selected, patterns = ([], set())
    for r in examples:
        if r['pattern'] not in patterns:
            selected.append(r)
            patterns.add(r['pattern'])
    return {'run_directory': str(directory), 'latest_pairs': len(latest), 'counts': dict(counts), 'by_arm': {k: dict(v) for k, v in by_arm.items()}, 'examples_one_per_pattern': selected, 'limits': 'Descriptive string matching only; IDs can be useful citations, and counts do not measure evidence correctness or causal faithfulness.'}
