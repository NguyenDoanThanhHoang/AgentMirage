from __future__ import annotations
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
from . import data, prompts
from .scoring.core import rubric
from .rationale_audit import IDS
HEADINGS = re.compile('^\\s*(?:[-*]\\s*)?(?:\\*\\*)?(Rationale|Justification|Answer)(?:\\*\\*)?\\s*:', re.M | re.I)

def read_records(run_dir):
    directory = Path(run_dir)
    path = next((directory / n for n in ('runs.jsonl', 'runs.slim.jsonl.gz', 'runs.slim.jsonl') if (directory / n).exists()), None)
    if path is None:
        raise FileNotFoundError(f'no records in {directory}')
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return (records, {'path': str(path), 'sha256': digest.hexdigest()})

def reference_presence(ds):
    if hasattr(ds, 'cast_column'):
        from datasets import Image
        refs = ds.select_columns(['ground_truth_image']).cast_column('ground_truth_image', Image(decode=False))
        return [r['ground_truth_image'] is not None for r in refs]
    return [r.get('ground_truth_image') is not None for r in ds]

def inspect_runs(rows, records):
    latest = {(r['index'], r['arm']): r for r in records}
    counts, headings, per_arm = (Counter(), Counter(), defaultdict(Counter))
    flags = []
    for (index, arm), record in sorted(latest.items()):
        if not isinstance(index, int) or not 0 <= index < len(rows):
            raise ValueError(f'run index outside dataset: {index}')
        row = rows[index]
        if record.get('pattern') != row['pattern'] or record.get('id') != row['id']:
            raise ValueError(f'source key mismatch at row {index}')
        text = record.get('text') or ''
        parsed = prompts.parse_output(text)
        labels = tuple((m[1].lower() for m in HEADINGS.finditer(text)))
        headings[' -> '.join(labels) or '(none)'] += 1
        assistants = [m for m in record.get('messages', []) if m.get('role') == 'assistant']
        final_content = assistants[-1].get('content') if assistants else None
        rationale = parsed.get('rationale') or ''
        issues = {'answer_parser_changed': parsed['answer'] != record.get('answer'), 'rationale_parser_changed': parsed['rationale'] != record.get('rationale'), 'missing_rationale': not rationale.strip(), 'heading_review': labels not in (('rationale', 'answer'), ('justification', 'answer')), 'final_message_mismatch': final_content != text}
        counts['nonempty_rationale'] += bool(rationale.strip())
        counts['internal_id_rationale'] += bool(IDS.search(rationale))
        counts['final_text_matches_last_assistant'] += final_content == text
        per_arm[arm]['records'] += 1
        per_arm[arm]['internal_id_rationale'] += bool(IDS.search(rationale))
        for name, value in issues.items():
            counts[name] += int(value)
            per_arm[arm][name] += int(value)
        if any(issues.values()):
            flags.append({'index': index, 'arm': arm, 'task': row['pattern'], 'flags': [k for k, v in issues.items() if v]})
    return {'saved_attempts': len(records), 'latest_pairs': len(latest), 'superseded_attempts': len(records) - len(latest), 'counts': dict(counts), 'independent_heading_sequences': dict(headings), 'by_arm': {a: dict(c) for a, c in per_arm.items()}, 'review_flags': flags, 'limits': 'Field consistency and heading checks, not semantic evidence validation or proof that every parser input is supported.'}

def reference_text_profile(rows):
    by_task = defaultdict(list)
    for index, row in enumerate(rows):
        if rubric.answer_group(row) not in (rubric.YES_NO, rubric.PAIRWISE):
            continue
        rationale = row.get('rationale') or ''
        parts = re.split('\\n\\s*\\nTherefore,', rationale, maxsplit=1)
        by_task[row['pattern']].append({'index': index, 'id': row['id'], 'reference_body_for_review': parts[0], 'has_therefore_separator': len(parts) == 2})
    tasks = []
    for task, items in sorted(by_task.items()):
        bodies = Counter((item['reference_body_for_review'] for item in items))
        tasks.append({'task': task, 'rows': len(items), 'distinct_bodies': len(bodies), 'repeated_bodies': [{'text': body, 'count': count, 'indices': [i['index'] for i in items if i['reference_body_for_review'] == body]} for body, count in bodies.items() if count > 1], 'items': items})
    return {'rows': sum((len(v) for v in by_task.values())), 'tasks': tasks, 'limits': 'Mechanical text inventory only. Removing Therefore for display does not establish a decisive reason or reference sufficiency. Repetition is not itself an annotation error.'}

def inventory(ds, records, revision, excluded_tasks=()):
    rows = list(data.text_view(ds))
    refs = reference_presence(ds)
    formats = rubric.task_formats(rows)
    by_task = defaultdict(list)
    for i, row in enumerate(rows):
        by_task[row['pattern']].append(i)
    unknown = set(excluded_tasks) - set(by_task)
    if unknown:
        raise ValueError(f'unknown exclusion tasks: {sorted(unknown)}')
    task_profiles, groups = ([], defaultdict(lambda: {'tasks': 0, 'rows': 0}))
    row_group_differences = []
    for task, indices in sorted(by_task.items()):
        first = rows[indices[0]]
        group = rubric.GROUP_NAMES[rubric.answer_group(first, formats)]
        groups[group]['tasks'] += 1
        groups[group]['rows'] += len(indices)
        for i in indices:
            if rubric.answer_group(rows[i]) != rubric.answer_group(rows[i], formats):
                row_group_differences.append({'index': i, 'task': task, 'descriptor': rubric.answer_format(rows[i]), 'task_group': group})
        task_profiles.append({'task': task, 'rows': len(indices), 'indices': indices, 'category': first.get('Category'), 'subcategory': first.get('Sub_Cate'), 'existing_scorer_group': group, 'answer_descriptors': sorted(formats[task]), 'gold_distribution': dict(Counter((rows[i]['answer'] for i in indices))), 'reference_image_rows': sum((refs[i] for i in indices)), 'exclude_from_proposed_evidence_primary': task in excluded_tasks, 'exclusion_is_scoring_change': False})
    by_arm = Counter((r.get('arm') for r in records))
    explicit_yes_no = [r for r in rows if r['Q'].rsplit('- Answer:', 1)[-1].strip().lower() == '<yes or no>']
    return {'dataset_revision': revision, 'rows': len(rows), 'tasks': len(by_task), 'reference_image_rows': sum(refs), 'groups': dict(groups), 'independent_literal_yes_no_rows': len(explicit_yes_no), 'independent_literal_yes_no_tasks': len({r['pattern'] for r in explicit_yes_no}), 'confirmation_label_pairs': {str(k): v for k, v in Counter(((r['Q_SC_answer'], r['Q_RC_answer']) for r in rows)).items()}, 'row_vs_task_group_differences': row_group_differences, 'proposed_exclusions': {'tasks': sorted(excluded_tasks), 'rows': sum((len(by_task[t]) for t in excluded_tasks)), 'remaining_rows_before_other_eligibility_checks': sum((len(v) for t, v in by_task.items() if t not in excluded_tasks))}, 'saved_attempts_by_arm': dict(by_arm), 'parser_audit': inspect_runs(rows, records), 'task_profiles': task_profiles, 'reference_text_profile': reference_text_profile(rows), 'inference_or_judge_called': False, 'scoring_policy_changed': False}

def markdown_inventory(report):
    lines = ['# Không gian đáp án của dataset', '', f"Revision: `{report['dataset_revision']}`. Đây là inventory, không phải chứng nhận gold/evidence.", '', '| Nhóm scorer hiện tại | Task | Row |', '|---|---:|---:|']
    for name, counts in sorted(report['groups'].items()):
        lines.append(f"| {name} | {counts['tasks']} | {counts['rows']} |")
    lines.extend(['', '| Task | Row | Nhóm hiện tại | Có ảnh tham chiếu | Descriptor Q |', '|---|---:|---|---:|---|'])
    for task in report['task_profiles']:
        fmt = '<br>'.join(task['answer_descriptors']).replace('|', '\\|')
        lines.append(f"| {task['task']} | {task['rows']} | {task['existing_scorer_group']} | {task['reference_image_rows']} | {fmt} |")
    return '\n'.join(lines) + '\n'
