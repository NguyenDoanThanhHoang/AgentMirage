from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import config, data, hpc, integrity, provenance, runlog, sampling
from .budget import valid_cost
from .paths import FCBENCH_ROOT as ROOT
from .tools import TOOL_NAMES

KEYS = ('HF_TOKEN', 'SERPER_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'OPENROUTER_API_KEY')
SAMPLES = 3


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def fingerprint():
    if provenance.git_state()['dirty']:
        raise ValueError('Runtime changed; restore the checked version before running.')
    versions = {}
    for package in ('openai', 'anthropic', 'datasets', 'torch', 'transformers', 'pillow', 'onnxruntime'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    state = {
        'runtime': digest(ROOT / 'runtime.json'),
        'settings': digest(ROOT / 'hpc/settings.env'),
        'root': str(ROOT.resolve()),
        'python': [sys.executable, sys.version],
        'versions': versions,
        'keys': {key: os.environ.get(key, '') for key in KEYS},
        'hf_home': os.environ.get('HF_HOME', ''),
        'endpoints': {key: os.environ.get(key, '') for key in (
            'OPENAI_BASE_URL', 'ANTHROPIC_BASE_URL', 'HF_ENDPOINT', 'HF_HUB_CACHE',
            'HF_DATASETS_CACHE', 'HTTP_PROXY', 'HTTPS_PROXY')},
    }
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def profiles():
    groups = {}
    for job, tag, kind in hpc.jobs():
        cfg = config.load(ROOT / 'benchmark/configs' / (tag + '.json'))
        identity = json.dumps({k: v for k, v in cfg.items() if k not in ('tag', 'image_host_port')}, sort_keys=True)
        if identity not in groups:
            groups[identity] = {'job': job, 'tag': tag, 'kind': kind, 'aliases': []}
        groups[identity]['aliases'].append(job)
    return list(groups.values())


def records(tag):
    path = ROOT / 'results/runs' / tag / 'runs.jsonl'
    return {(r['index'], r['arm']): r for r in runlog.read_jsonl(path)} if path.exists() else {}


def usable(record):
    return (record is not None and record.get('stop_reason') not in (None, 'api_error')
            and (not record.get('error') or record.get('stop_reason') == 'refused')
            and not record.get('billing_error') and not record.get('cache_error')
            and valid_cost(record.get('cost')) and valid_cost(record.get('backend_cost')))


def plan():
    context = fingerprint()
    destination = ROOT / 'results/preflight/pilot-plan.json'
    if destination.exists():
        previous = json.loads(destination.read_text())
        if previous.get('fingerprint') == context:
            return previous
    ds = data.load()
    entries = profiles()
    for entry in entries:
        cfg = config.load(ROOT / 'benchmark/configs' / (entry['tag'] + '.json'))
        cohort = sampling.stratified_indices(ds, n=cfg['n'], seed=cfg['seed'], exclude=cfg['exclude_patterns'] or ())
        saved = records(entry['tag'])
        todo = [i for i in cohort if not usable(saved.get((i, cfg['arms'][0])))]
        entry['indices'] = (todo or cohort)[:SAMPLES]
    result = {'fingerprint': context, 'profiles': entries}
    write_json(destination, result)
    return result


def entry_for(tag):
    saved = json.loads((ROOT / 'results/preflight/pilot-plan.json').read_text())
    if saved['fingerprint'] != fingerprint():
        raise ValueError('Check context changed during preflight.')
    entry = next(entry for entry in saved['profiles'] if entry['tag'] == tag)
    validate_indices(entry)
    return entry


def validate_indices(entry):
    values = entry['indices']
    if (not 1 <= len(values) <= SAMPLES or len(set(values)) != len(values)
            or any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in values)):
        raise ValueError('Pilot must contain one to three distinct valid row indices.')


def pilot_check(entry, ds):
    validate_indices(entry)
    tag = entry['tag']
    cfg = config.load(ROOT / 'benchmark/configs' / (tag + '.json'))
    saved = records(tag)
    selected = [saved.get((i, cfg['arms'][0])) for i in entry['indices']]
    if not selected or not all(usable(record) for record in selected):
        raise ValueError(f'{tag}: pilot incomplete, failed, or has unknown billing')
    manifest = json.loads((ROOT / 'results/runs' / tag / 'manifest.json').read_text())
    expected_contract = provenance.contract(cfg)['sha']
    if manifest.get('contract', {}).get('sha') != expected_contract:
        raise ValueError(f'{tag}: pilot contract differs from current config')
    if any(record.get('contract_sha') != expected_contract for record in selected):
        raise ValueError(f'{tag}: a pilot record has the wrong contract')
    issues = integrity.check_records(selected, ds, cfg)
    if issues:
        raise ValueError(f'{tag}: pilot transcript integrity failed: {json.dumps(issues)}')
    receipt = {'tag': tag, 'indices': entry['indices'], 'passed': True, 'records': [
        {'index': record['index'], 'arm': record['arm'],
         'sha256': hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()}
        for record in selected]}
    path = ROOT / 'results/preflight/receipts' / (tag + '.json')
    write_json(path, receipt)
    return path


def mark_ready():
    before = fingerprint()
    session = ROOT / 'results/preflight/session.json'
    if json.loads(session.read_text())['fingerprint'] != before:
        raise ValueError('Check context changed after preflight started.')
    checked = []
    proof = [session]
    for name in ('local', 'search'):
        path = ROOT / 'results/preflight' / (name + '.json')
        report = json.loads(path.read_text())
        if not all(tool.get('passed') is True for tool in report['tools']):
            raise ValueError(f'{name}: a tool check failed')
        checked.extend(tool['name'] for tool in report['tools'])
        proof.append(path)
    if len(checked) != len(TOOL_NAMES) or set(checked) != set(TOOL_NAMES):
        raise ValueError('Preflight must exercise all 16 tools exactly once.')
    saved = json.loads((ROOT / 'results/preflight/pilot-plan.json').read_text())
    if saved['fingerprint'] != before or [e['tag'] for e in saved['profiles']] != [e['tag'] for e in profiles()]:
        raise ValueError('Pilot plan does not cover the current configs.')
    ds = data.load()
    for entry in saved['profiles']:
        proof.append(pilot_check(entry, ds))
    proof.append(ROOT / 'results/preflight/pilot-plan.json')
    if fingerprint() != before:
        raise ValueError('Check context changed during validation.')
    write_json(ROOT / 'hpc/status/ready.json', {
        'schema': 1, 'fingerprint': before, 'written_utc': datetime.now(timezone.utc).isoformat(),
        'tools': sorted(checked), 'profiles': len(saved['profiles']),
        'evidence': {p.relative_to(ROOT).as_posix(): digest(p) for p in proof},
    })
    print('READY: all 16 tools and every distinct experiment condition passed operational checks.')


def require_ready():
    try:
        stamp = json.loads((ROOT / 'hpc/status/ready.json').read_text())
        if stamp.get('schema') != 1 or stamp.get('fingerprint') != fingerprint():
            raise ValueError('checked code, config, credentials, or environment changed')
        if stamp.get('tools') != sorted(TOOL_NAMES) or not stamp.get('evidence'):
            raise ValueError('incomplete check evidence')
        for relative, expected in stamp['evidence'].items():
            path = (ROOT / relative).resolve()
            if not path.is_relative_to((ROOT / 'results/preflight').resolve()) or digest(path) != expected:
                raise ValueError('check evidence changed')
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(f'NOT READY: {error}. Run bash hpc/check.sh --paid and wait for READY.') from error
    print('PASS readiness gate')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('verify', 'invalidate', 'begin', 'plan', 'needed', 'pilot-check', 'mark'))
    parser.add_argument('tag', nargs='?')
    args = parser.parse_args()
    try:
        if args.action == 'verify':
            require_ready()
        elif args.action == 'invalidate':
            (ROOT / 'hpc/status/ready.json').unlink(missing_ok=True)
        elif args.action == 'begin':
            (ROOT / 'hpc/status/ready.json').unlink(missing_ok=True)
            write_json(ROOT / 'results/preflight/session.json', {'fingerprint': fingerprint()})
        elif args.action == 'plan':
            for entry in plan()['profiles']:
                print(entry['job'], entry['tag'], entry['kind'])
        elif args.action == 'needed':
            entry = entry_for(args.tag)
            cfg = config.load(ROOT / 'benchmark/configs' / (args.tag + '.json'))
            saved = records(args.tag)
            print(sum(not usable(saved.get((i, cfg['arms'][0]))) for i in entry['indices']))
        elif args.action == 'pilot-check':
            pilot_check(entry_for(args.tag), data.load())
            print('PASS pilot', args.tag)
        else:
            mark_ready()
    except (ValueError, OSError, KeyError, StopIteration) as error:
        parser.exit(1, str(error) + '\n')


if __name__ == '__main__':
    main()
