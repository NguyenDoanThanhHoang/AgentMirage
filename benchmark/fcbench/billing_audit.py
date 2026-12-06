"""Read-only billing investigation. Never alters spending journals or calls a model."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import shlex
import time
import urllib.error
import urllib.parse
import urllib.request


def dollars(value):
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError('invalid journal amount') from None
    if not result.is_finite() or result < 0:
        raise ValueError('invalid journal amount')
    return result


def openrouter_key(root):
    key = os.environ.get('OPENROUTER_API_KEY', '').strip()
    if key:
        return key
    path = Path(root) / '.env'
    if path.exists():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            line = line.strip().removeprefix('export ')
            if '=' not in line:
                continue
            name, value = line.split('=', 1)
            if name.strip() == 'OPENROUTER_API_KEY':
                parsed = shlex.split(value.strip(), comments=True)
                if len(parsed) == 1 and '$' not in parsed[0]:
                    return parsed[0]
    return None


def identify(root, directory, kind, generation_id):
    if kind == 'backend':
        return 'openrouter' if str(generation_id or '').startswith('gen-') else 'search_backend_unidentified'
    cfg = {}
    manifest = directory / 'manifest.json'
    config = root / 'benchmark/configs' / (directory.name + '.json')
    if manifest.exists():
        cfg = json.loads(manifest.read_text()).get('config', {})
    elif config.exists():
        cfg = json.loads(config.read_text())
    return cfg.get('api', 'openrouter') if cfg.get('model') else 'unidentified'


def scan(root):
    root = Path(root).resolve()
    totals = defaultdict(lambda: {'non_assumed_usd': Decimal(0), 'assumed_usd': Decimal(0),
                                  'pending_ceiling_usd': Decimal(0), 'assumed_requests': 0})
    outstanding = []
    errors = []
    times = []
    journals = sorted((root / 'results').rglob('spend.jsonl'))
    for path in journals:
        relative = path.relative_to(root).as_posix()
        if not path.resolve().is_relative_to(root):
            errors.append({'journal': relative, 'error': 'symlink outside project'})
            continue
        try:
            stamp = path.stat()
            payload = path.read_bytes()
            entries = [json.loads(line) for line in payload.decode('utf-8').splitlines() if line.strip()]
            after = path.stat()
            if stamp.st_size != after.st_size or stamp.st_mtime_ns != after.st_mtime_ns:
                raise ValueError('journal changed during read; rerun after jobs stop')
            pending = {}
            journal_totals = defaultdict(lambda: Decimal(0))
            settlements = []
            for event in entries:
                if isinstance(event.get('utc'), str):
                    times.append(event['utc'])
                action = event['event']
                if action == 'seed':
                    journal_totals[identify(root, path.parent, 'model', None)] += dollars(event['usd'])
                elif action == 'reserve':
                    if event['ticket'] in pending:
                        raise ValueError('duplicate reservation ticket')
                    pending[event['ticket']] = dict(event)
                elif action == 'unknown':
                    if event.get('generation_id'):
                        pending[event['ticket']]['generation_id'] = event['generation_id']
                elif action == 'settle':
                    reserve = pending.pop(event['ticket'])
                    generation = event.get('generation_id') or reserve.get('generation_id')
                    provider = identify(root, path.parent, reserve['kind'], generation)
                    if event.get('assumed'):
                        settlements.append({'journal': relative, 'tag': path.parent.name,
                            'ticket': event['ticket'], 'provider': provider, 'kind': reserve['kind'],
                            'assumed_usd': str(dollars(event['usd'])), 'generation_id': generation,
                            'utc': event.get('utc'), 'context': reserve.get('context', {}),
                            'status': 'assumed_not_verified'})
                    else:
                        journal_totals[provider] += dollars(event['usd'])
                elif action != 'limit':
                    raise ValueError('unsupported journal event; do not infer totals')
            for provider, amount in journal_totals.items():
                totals[provider]['non_assumed_usd'] += amount
            for record in settlements:
                totals[record['provider']]['assumed_usd'] += dollars(record['assumed_usd'])
                totals[record['provider']]['assumed_requests'] += 1
            outstanding.extend(settlements)
            for ticket, reserve in pending.items():
                provider = identify(root, path.parent, reserve['kind'], reserve.get('generation_id'))
                amount = dollars(reserve['ceiling_usd'])
                totals[provider]['pending_ceiling_usd'] += amount
                outstanding.append({'journal': relative, 'tag': path.parent.name,
                    'ticket': ticket, 'provider': provider, 'kind': reserve['kind'],
                    'pending_ceiling_usd': str(amount), 'generation_id': reserve.get('generation_id'),
                    'utc': reserve.get('utc'), 'context': reserve.get('context', {}),
                    'status': 'pending_not_verified'})
        except (OSError, ValueError, KeyError, TypeError):
            errors.append({'journal': relative, 'error': 'journal incomplete, changing, or invalid; inspect locally'})
    result = {'written_utc': datetime.now(timezone.utc).isoformat(), 'journal_count': len(journals),
        'journal_time_range_utc': {'first': min(times) if times else None, 'last': max(times) if times else None},
        'providers': {provider: {key: str(value) if isinstance(value, Decimal) else value
                                for key, value in row.items()} for provider, row in totals.items()},
        'unverified_requests': outstanding, 'errors': errors,
        'notes': [
            'Read-only report. No model calls; no edits to journals, budgets, configs, or transcripts.',
            'Non-assumed local charges may be usage-based price calculations, not provider invoices.',
            'A missing generation ID or a 404 does not establish that a request cost zero.',
            'A seed can mix earlier model/backend charges; inspect its manifest before assigning it to a provider.',
            'OpenRouter key usage can include other activity and is not automatically this experiment\'s total.',
            'Direct OpenAI/Anthropic billing reports require suitable organization permissions; a normal model key may not suffice.',
        ]}
    ledger = root / 'results/api-budget.json'
    if ledger.exists():
        try:
            state = json.loads(ledger.read_text())
            result['shared_ledger'] = {'limit_usd': state['limit'],
                'booked_usd': str(sum((dollars(owner['spent']) for owner in state['owners'].values()), Decimal(0))),
                'pending_ceiling_usd': str(sum((dollars(value) for owner in state['owners'].values()
                    for value in owner['pending'].values()), Decimal(0)))}
        except (OSError, ValueError, KeyError, TypeError):
            errors.append({'journal': 'results/api-budget.json', 'error': 'shared ledger unreadable'})
    return result


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def get_metadata(key, endpoint):
    if endpoint != '/key' and not endpoint.startswith('/generation?id='):
        raise ValueError('only read-only OpenRouter metadata endpoints are allowed')
    request = urllib.request.Request('https://openrouter.ai/api/v1' + endpoint,
        headers={'Authorization': 'Bearer ' + key, 'User-Agent': 'AgentMirage-billing-audit'}, method='GET')
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=20) as response:
            return {'http_status': response.status, 'data': json.load(response).get('data', {})}
    except urllib.error.HTTPError as error:
        return {'http_status': error.code}
    except (OSError, ValueError):
        return {'http_status': None, 'error': 'metadata request failed; do not interpret as zero cost'}


def online(report, key, query=get_metadata, max_requests=100):
    if not key:
        report['openrouter'] = {'status': 'OPENROUTER_API_KEY missing in environment and .env'}
        return
    response = query(key, '/key')
    data = response.get('data', {})
    allowed = ('usage', 'usage_daily', 'usage_weekly', 'usage_monthly', 'byok_usage',
               'byok_usage_daily', 'byok_usage_weekly', 'byok_usage_monthly',
               'limit', 'limit_remaining', 'limit_reset', 'include_byok_in_limit')
    report['openrouter'] = {'http_status': response.get('http_status'),
                           'key_usage': {name: data[name] for name in allowed if name in data}}
    cache = {}
    for record in report['unverified_requests']:
        generation = record.get('generation_id')
        if record['provider'] != 'openrouter' or not isinstance(generation, str) or not generation.startswith('gen-'):
            continue
        if generation not in cache:
            if len(cache) >= max_requests:
                record['lookup'] = 'request_limit_reached'
                continue
            endpoint = '/generation?id=' + urllib.parse.quote(generation, safe='')
            cache[generation] = query(key, endpoint)
            if query is get_metadata:
                time.sleep(.1)
        metadata = cache[generation]
        record['lookup_http_status'] = metadata.get('http_status')
        info = metadata.get('data', {})
        value = info.get('total_cost')
        if metadata.get('http_status') == 200 and info.get('id') == generation and value is not None:
            try:
                value = dollars(value)
            except ValueError:
                continue
            record['provider_reported_usd'] = str(value)
            record['status'] = 'provider_cost_found_review_before_adjustment'
    report['openrouter']['generation_queries'] = len(cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--online', action='store_true', help='GET OpenRouter key usage and metadata only; no inference')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / 'benchmark/configs').is_dir() or not (root / 'results').is_dir():
        parser.error('--root must be the experiment directory with benchmark/configs and results')
    report = scan(root)
    if args.online:
        online(report, openrouter_key(root))
    destination = args.out or root / 'results' / ('billing-audit-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
    destination = destination.resolve()
    if destination.exists() or destination.name in ('spend.jsonl', 'api-budget.json', 'preflight-budget.json', 'runs.jsonl', 'manifest.json'):
        parser.error('report path already exists or is a protected run file; choose a new --out')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(report, indent=2, ensure_ascii=False))
    print('READ-ONLY AUDIT: no model calls; budget and result files unchanged.')
    for provider, totals in sorted(report['providers'].items()):
        print(provider, json.dumps(totals))
    if args.online:
        print('OpenRouter:', json.dumps(report.get('openrouter', {})))
    print('Unverified requests:', len(report['unverified_requests']), '| Journal errors:', len(report['errors']))
    print('Report:', destination)


if __name__ == '__main__':
    main()
