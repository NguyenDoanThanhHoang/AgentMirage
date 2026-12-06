"""Probe billing access with existing credentials; GET requests only, no inference."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shlex
import urllib.error
import urllib.parse
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def settings(root):
    names = {'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'OPENROUTER_API_KEY',
             'OPENAI_BASE_URL', 'ANTHROPIC_BASE_URL'}
    result = {}
    path = Path(root) / '.env'
    if path.exists():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            line = line.strip().removeprefix('export ')
            if '=' not in line:
                continue
            name, raw = line.split('=', 1)
            if name.strip() not in names:
                continue
            try:
                values = shlex.split(raw.strip(), comments=True)
            except ValueError:
                continue
            if len(values) == 1 and '$' not in values[0]:
                result[name.strip()] = values[0]
    result.update({name: os.environ[name] for name in names if os.environ.get(name)})
    return result


def get(url, headers):
    try:
        req = urllib.request.Request(url, headers=headers, method='GET')
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=25) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, None
    except (OSError, ValueError):
        return None, None


def probe(config, start, end, fetch=get):
    endpoints = [
        ('openai', 'OPENAI_API_KEY', 'OPENAI_BASE_URL', 'api.openai.com',
         'https://api.openai.com/v1/organization/costs?' + urllib.parse.urlencode({
             'start_time': int(start.timestamp()), 'end_time': int(end.timestamp()), 'limit': 31}),
         'Authorization'),
        ('anthropic', 'ANTHROPIC_API_KEY', 'ANTHROPIC_BASE_URL', 'api.anthropic.com',
         'https://api.anthropic.com/v1/organizations/cost_report?' + urllib.parse.urlencode({
             'starting_at': start.isoformat().replace('+00:00', 'Z'),
             'ending_at': end.isoformat().replace('+00:00', 'Z'), 'limit': 31}),
         'x-api-key'),
        ('openrouter', 'OPENROUTER_API_KEY', None, 'openrouter.ai',
         'https://openrouter.ai/api/v1/key', 'Authorization'),
    ]
    result = {'start_utc': start.isoformat(), 'end_utc': end.isoformat(), 'providers': {},
              'notes': ['GET billing metadata only; no model calls and no writes to experiment files.',
                        'Organization billing reports are not automatically attributable to this experiment.',
                        'No report or HTTP 401/403/404 means unresolved, never zero cost.',
                        'Amounts in the Anthropic raw report follow provider units; do not assume dollars.',
                        'Only the first response page is captured; check has_more/next_page before computing totals.']}
    for provider, key_name, base_name, host, url, header in endpoints:
        if not config.get(key_name):
            result['providers'][provider] = {'status': 'missing_key'}
            continue
        base_host = urllib.parse.urlparse(config.get(base_name, '')).hostname if base_name else None
        if base_host and base_host != host:
            result['providers'][provider] = {'status': 'custom_gateway_requires_its_billing_api', 'hostname': base_host}
            continue
        headers = {header: ('Bearer ' if header == 'Authorization' else '') + config[key_name],
                   'User-Agent': 'AgentMirage-billing-access'}
        if provider == 'anthropic':
            headers['anthropic-version'] = '2023-06-01'
        status, body = fetch(url, headers)
        row = {'http_status': status, 'status': 'billing_report_accessible' if status == 200 else 'unresolved'}
        if status == 200 and isinstance(body, dict):
            if provider == 'openrouter':
                data = body.get('data') or {}
                allowed = ('usage', 'usage_daily', 'usage_weekly', 'usage_monthly',
                           'byok_usage', 'limit', 'limit_remaining', 'limit_reset')
                row['key_usage'] = {name: data[name] for name in allowed if name in data}
            else:
                row['scope'] = 'organization_period_report_NOT_an_experiment_total'
                row['provider_report'] = {name: body[name] for name in ('data', 'has_more', 'next_page', 'next_page_id') if name in body}
        result['providers'][provider] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--start', type=datetime.fromisoformat, required=True, help='UTC date, e.g. 2026-12-05')
    parser.add_argument('--end', type=datetime.fromisoformat, help='exclusive UTC date; default now')
    args = parser.parse_args()
    start = args.start.replace(tzinfo=timezone.utc) if args.start.tzinfo is None else args.start.astimezone(timezone.utc)
    end = args.end or datetime.now(timezone.utc)
    end = end.replace(tzinfo=timezone.utc) if end.tzinfo is None else end.astimezone(timezone.utc)
    if not timedelta(0) < end - start <= timedelta(days=31):
        parser.error('request a positive date range no longer than 31 days')
    result = probe(settings(args.root), start, end)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
