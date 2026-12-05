from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import time
from .paths import FCBENCH_ROOT as ROOT

def jobs():
    return [line.split()[:3] for line in (ROOT / 'hpc/jobs.txt').read_text().splitlines() if line.strip()]

def counts(directory):
    cfg_path = ROOT / 'benchmark/configs' / (directory.name + '.json')
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else None
    records = {}
    spent = 0.0
    path = directory / 'runs.jsonl'
    malformed = 0
    if path.exists():
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                records[row.get('index'), row.get('arm')] = row
                spent += (row.get('cost') or 0) + (row.get('backend_cost') or 0)
    errors = [k for k, row in records.items() if row.get('stop_reason') == 'api_error' or (row.get('error') and row.get('stop_reason') != 'refused')]
    finished = set(records) - set(errors)
    expected = {(i, a) for i in range(cfg['n']) for a in cfg['arms']} if cfg else set()
    valid = bool(cfg) and finished == expected and (not errors) and (not malformed)
    return (len(finished), len(errors), spent, valid)

def finalize(directory):
    from .transcript_export import write
    from . import config, data, integrity, runlog
    cfg = config.load(ROOT / 'benchmark/configs' / (directory.name + '.json'))
    if not counts(directory)[3]:
        raise ValueError('not all expected items completed')
    latest = {}
    for record in runlog.read_run_records(directory):
        latest[record.get('index'), record.get('arm')] = record
    issues = integrity.check_records(list(latest.values()), data.load(revision=cfg['dataset_revision']), cfg)
    if issues:
        raise ValueError('integrity check failed: ' + json.dumps(issues))
    result = write(directory)
    if result.get('malformed_lines'):
        raise ValueError('malformed transcript export')
    hashes = {}
    for name in ('manifest.json', 'spend.jsonl', 'runs.slim.jsonl.gz'):
        digest = hashlib.sha256()
        with (directory / name).open('rb') as stream:
            for part in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(part)
        hashes[name] = digest.hexdigest()
    (directory / 'checksums.sha256').write_text(''.join((f'{digest}  {name}\n' for name, digest in hashes.items())), encoding='utf-8')
    return hashes

def pack():
    paths = [ROOT / 'hpc/status', ROOT / 'results/api-budget.json']
    paths += [ROOT / 'results/preflight-budget.json']
    paths += [ROOT / 'results/preflight' / name for name in (
        'local.json', 'search.json', 'session.json', 'pilot-plan.json', 'receipts')]
    for job, tag, _ in jobs():
        status = ROOT / 'hpc/status' / job
        if not status.exists() or ' DONE:' not in status.read_text():
            raise ValueError(f'{job}: completion has not been verified')
        directory = ROOT / 'results/runs' / tag
        hashes = finalize(directory)
        paths += [directory / name for name in (*hashes, 'checksums.sha256')]
        if (directory / 'search').exists():
            paths.append(directory / 'search')
    destination = ROOT / time.strftime('results_%Y%m%d_%H%M%S.tar.gz')
    with tarfile.open(destination, 'w:gz') as archive:
        for path in paths:
            if path.exists():
                archive.add(path, arcname=str(path.relative_to(ROOT)))
    print(destination)

def budget_status():
    path = ROOT / 'results/api-budget.json'
    if not path.exists():
        return 'API $0.00 / $220.00'
    data = json.loads(path.read_text())
    spent = sum((v['spent'] for v in data['owners'].values()))
    held = sum((sum(v['pending'].values()) for v in data['owners'].values()))
    result = 'API $%.2f + reserved $%.2f / $%.2f' % (spent, held, data['limit'])
    phase = ROOT / 'results/preflight-budget.json'
    if phase.exists():
        check = json.loads(phase.read_text())
        check_spent = sum(owner['spent'] for owner in check['owners'].values())
        check_held = sum(sum(owner['pending'].values()) for owner in check['owners'].values())
        result += '\nPreflight $%.2f + reserved $%.2f / $%.2f (included above)' % (check_spent, check_held, check['limit'])
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('counts', 'finalize', 'pack', 'budget'))
    parser.add_argument('directory', nargs='?')
    args = parser.parse_args()
    if args.action == 'budget':
        print(budget_status())
    elif args.action == 'pack':
        pack()
    elif args.action == 'counts':
        done, errors, spent, valid = counts(Path(args.directory))
        print(done, errors, f'{spent:.2f}', int(valid))
    else:
        finalize(Path(args.directory))
if __name__ == '__main__':
    main()
