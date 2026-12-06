import hashlib
import json
from pathlib import Path

import pytest

from fcbench import billing_audit as audit


def journal(root, tag, api='openai', extra=()):
    config = root / 'benchmark/configs'
    config.mkdir(parents=True, exist_ok=True)
    (config / (tag + '.json')).write_text(json.dumps({'model': 'org/model', 'api': api}))
    path = root / 'results/runs' / tag / 'spend.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = [{'event': 'seed', 'usd': 0, 'utc': '2026-12-05T00:00:00Z'},
               {'event': 'reserve', 'ticket': 'known', 'kind': 'model', 'ceiling_usd': 13.85},
               {'event': 'settle', 'ticket': 'known', 'usd': .2},
               *extra]
    path.write_text(''.join(json.dumps(event) + '\n' for event in entries))
    return path


def test_separates_recorded_assumed_and_pending_without_altering_files(tmp_path):
    path = journal(tmp_path, 'sol', extra=[
        {'event': 'reserve', 'ticket': 'assumed', 'kind': 'model', 'ceiling_usd': 13.85},
        {'event': 'settle', 'ticket': 'assumed', 'usd': 13.85, 'assumed': True},
        {'event': 'reserve', 'ticket': 'pending', 'kind': 'model', 'ceiling_usd': 13.85}])
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    report = audit.scan(tmp_path)
    assert report['providers']['openai'] == {'non_assumed_usd': '0.2', 'assumed_usd': '13.85',
        'assumed_requests': 1, 'pending_ceiling_usd': '13.85'}
    assert len(report['unverified_requests']) == 2
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_recovers_id_from_unknown_event_even_if_settle_dropped_it(tmp_path):
    journal(tmp_path, 'kimi', 'openrouter', [
        {'event': 'reserve', 'ticket': 'x', 'kind': 'model', 'ceiling_usd': 1},
        {'event': 'unknown', 'ticket': 'x', 'generation_id': 'gen-example'},
        {'event': 'settle', 'ticket': 'x', 'usd': 1, 'generation_id': None, 'assumed': True}])
    report = audit.scan(tmp_path)
    assert report['unverified_requests'][0]['generation_id'] == 'gen-example'


@pytest.mark.parametrize('status', [401, 403, 404, 429, 500])
def test_failed_lookup_never_turns_an_estimate_into_zero(status):
    report = {'unverified_requests': [{'provider': 'openrouter', 'generation_id': 'gen-test',
                                     'status': 'assumed_not_verified', 'assumed_usd': '2'}]}
    audit.online(report, 'test-placeholder', query=lambda *a: {'http_status': status})
    record = report['unverified_requests'][0]
    assert record['status'] == 'assumed_not_verified'
    assert 'provider_reported_usd' not in record


def test_only_metadata_get_endpoints_are_queried_and_key_is_not_saved():
    calls = []
    def fetch(key, endpoint):
        calls.append(endpoint)
        if endpoint == '/key':
            return {'http_status': 200, 'data': {'usage': 12.5, 'usage_daily': 3,
                'label': 'secret-label', 'creator_user_id': 'private-user'}}
        return {'http_status': 200, 'data': {'id': 'gen-test', 'total_cost': .03}}
    report = {'unverified_requests': [{'provider': 'openrouter', 'generation_id': 'gen-test',
                                     'status': 'assumed_not_verified', 'assumed_usd': '2'}]}
    audit.online(report, 'test-placeholder-key', query=fetch)
    assert calls == ['/key', '/generation?id=gen-test']
    assert report['unverified_requests'][0]['provider_reported_usd'] == '0.03'
    assert 'test-placeholder-key' not in json.dumps(report)
    assert 'secret-label' not in json.dumps(report)


def test_missing_id_is_left_unresolved():
    calls = []
    report = {'unverified_requests': [{'provider': 'openrouter', 'generation_id': None,
                                     'status': 'assumed_not_verified'}]}
    audit.online(report, 'test-placeholder', query=lambda key, endpoint: calls.append(endpoint) or {'http_status': 200, 'data': {}})
    assert calls == ['/key']
    assert report['unverified_requests'][0]['status'] == 'assumed_not_verified'


def test_malformed_journal_is_not_reported_as_complete_zero(tmp_path):
    path = journal(tmp_path, 'sol')
    with path.open('a') as stream:
        stream.write('{broken')
    report = audit.scan(tmp_path)
    assert report['errors'] and not report['providers']


def test_backend_provider_is_not_guessed_without_id(tmp_path):
    journal(tmp_path, 'sol', extra=[
        {'event': 'reserve', 'ticket': 'search', 'kind': 'backend', 'ceiling_usd': .25},
        {'event': 'settle', 'ticket': 'search', 'usd': .25, 'assumed': True}])
    report = audit.scan(tmp_path)
    assert 'search_backend_unidentified' in report['providers']


def test_reads_literal_key_without_executing_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv('OPENROUTER_API_KEY', raising=False)
    (tmp_path / '.env').write_text('export OPENROUTER_API_KEY="test-placeholder" # comment\n')
    assert audit.openrouter_key(tmp_path) == 'test-placeholder'
    (tmp_path / '.env').write_text('OPENROUTER_API_KEY=$(malicious-command)\n')
    assert audit.openrouter_key(tmp_path) is None


def test_lookup_rejects_inference_or_arbitrary_url_before_network_call():
    with pytest.raises(ValueError, match='only read-only'):
        audit.get_metadata('test-placeholder', '/chat/completions')


def test_disagreeing_generation_id_is_not_accepted_as_evidence():
    report = {'unverified_requests': [{'provider': 'openrouter', 'generation_id': 'gen-test',
                                     'status': 'assumed_not_verified'}]}
    audit.online(report, 'test-placeholder', query=lambda *a: {'http_status': 200,
        'data': {'id': 'gen-other', 'total_cost': .03}})
    assert 'provider_reported_usd' not in report['unverified_requests'][0]
