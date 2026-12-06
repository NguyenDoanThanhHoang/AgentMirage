from datetime import datetime, timezone
import json

import pytest

from fcbench import billing_access as access

START = datetime(2026, 12, 5, tzinfo=timezone.utc)
END = datetime(2026, 12, 7, tzinfo=timezone.utc)


def test_probes_each_official_billing_api_with_existing_key_only():
    calls = []
    def fetch(url, headers):
        calls.append((url, headers))
        return 200, {'data': [], 'has_more': False}
    config = {key: 'test-placeholder' for key in ('OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'OPENROUTER_API_KEY')}
    report = access.probe(config, START, END, fetch)
    assert len(calls) == 3
    assert all('/messages' not in url and '/responses' not in url and '/chat/completions' not in url for url, _ in calls)
    assert 'test-placeholder' not in json.dumps(report)
    assert report['providers']['openai']['scope'].endswith('NOT_an_experiment_total')


@pytest.mark.parametrize('status', [401, 403, 404, 429, 500])
def test_denied_access_is_not_reported_as_free(status):
    report = access.probe({'OPENAI_API_KEY': 'test-placeholder'}, START, END, lambda *args: (status, None))
    row = report['providers']['openai']
    assert row['status'] == 'unresolved' and 'provider_report' not in row


def test_custom_gateway_is_reported_and_key_not_sent_to_wrong_vendor():
    calls = []
    report = access.probe({'OPENAI_API_KEY': 'test-placeholder', 'OPENAI_BASE_URL': 'https://gateway.example/v1'},
                          START, END, lambda *args: calls.append(args))
    assert not calls
    assert report['providers']['openai']['hostname'] == 'gateway.example'


def test_reads_credentials_without_executing_shell_code(tmp_path, monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    (tmp_path / '.env').write_text('OPENAI_API_KEY="test-placeholder"\nANTHROPIC_API_KEY=$(command)\n')
    result = access.settings(tmp_path)
    assert result['OPENAI_API_KEY'] == 'test-placeholder'
    assert 'ANTHROPIC_API_KEY' not in result
