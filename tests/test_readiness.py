import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from fcbench import hpc, preflight, provenance, readiness
from fcbench.tools import TOOL_NAMES


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    project = Path(__file__).resolve().parents[1]
    shutil.copytree(project / 'benchmark/configs', tmp_path / 'benchmark/configs')
    (tmp_path / 'hpc').mkdir()
    shutil.copyfile(project / 'hpc/jobs.txt', tmp_path / 'hpc/jobs.txt')
    (tmp_path / 'hpc/settings.env').write_text('GPU_GRES=gpu:1\n')
    (tmp_path / 'runtime.json').write_text('{"sha":"test","files":{}}')
    monkeypatch.setattr(readiness, 'ROOT', tmp_path)
    monkeypatch.setattr(hpc, 'ROOT', tmp_path)
    monkeypatch.setattr(provenance, 'git_state', lambda: {'sha': 'test', 'dirty': False})
    monkeypatch.setattr(readiness.data, 'load', lambda: [])
    monkeypatch.setattr(readiness.sampling, 'stratified_indices', lambda *a, **k: list(range(6)))
    monkeypatch.setattr(readiness.integrity, 'check_records', lambda *a: [])
    for key in readiness.KEYS:
        monkeypatch.setenv(key, 'test-placeholder')
    return tmp_path


def evidence(workspace):
    readiness.write_json(workspace / 'results/preflight/session.json', {'fingerprint': readiness.fingerprint()})
    selected = readiness.plan()
    for label, names in [('local', set(TOOL_NAMES) - preflight.SEARCH), ('search', preflight.SEARCH)]:
        readiness.write_json(workspace / 'results/preflight' / (label + '.json'),
                             {'tools': [{'name': name, 'passed': True} for name in sorted(names)]})
    for entry in selected['profiles']:
        cfg = readiness.config.load(workspace / 'benchmark/configs' / (entry['tag'] + '.json'))
        contract = provenance.contract(cfg)
        directory = workspace / 'results/runs' / entry['tag']
        directory.mkdir(parents=True)
        (directory / 'manifest.json').write_text(json.dumps({'contract': contract}))
        with (directory / 'runs.jsonl').open('w') as stream:
            for index in entry['indices']:
                # A scientifically wrong verdict is still an operationally valid response.
                stream.write(json.dumps({'index': index, 'arm': cfg['arms'][0], 'model': cfg['model'],
                    'contract_sha': contract['sha'], 'stop_reason': 'answered', 'cost': .01,
                    'backend_cost': 0., 'verdict': True, 'gold': False}) + '\n')
    return selected


def test_plan_covers_all_conditions_without_duplicate_repeats(workspace):
    plan = readiness.plan()
    assert len(plan['profiles']) == 9
    assert sum(len(entry['aliases']) for entry in plan['profiles']) == 12
    assert sum(len(entry['indices']) for entry in plan['profiles']) == 27
    assert {entry['kind'] for entry in plan['profiles']} == {'cpu', 'gpu'}
    assert readiness.plan() == plan


def test_gate_requires_actual_complete_evidence(workspace):
    with pytest.raises(ValueError, match='NOT READY'):
        readiness.require_ready()
    evidence(workspace)
    readiness.mark_ready()
    readiness.require_ready()


@pytest.mark.parametrize('change', ['key', 'settings', 'runtime', 'proof', 'receipt'])
def test_gate_rejects_changes_after_pass(workspace, monkeypatch, change):
    plan = evidence(workspace)
    readiness.mark_ready()
    if change == 'key':
        monkeypatch.setenv('OPENAI_API_KEY', 'changed-placeholder')
    else:
        file = {'settings': workspace / 'hpc/settings.env',
                'runtime': workspace / 'runtime.json',
                'proof': workspace / 'results/preflight/search.json',
                'receipt': workspace / 'results/preflight/receipts' / (plan['profiles'][0]['tag'] + '.json')}[change]
        with file.open('a') as stream:
            stream.write('\nchanged')
    with pytest.raises(ValueError, match='NOT READY'):
        readiness.require_ready()


def test_production_progress_does_not_invalidate_pilot_receipt(workspace):
    plan = evidence(workspace)
    readiness.mark_ready()
    path = workspace / 'results/runs' / plan['profiles'][0]['tag'] / 'runs.jsonl'
    with path.open('a') as stream:
        stream.write('{"index": 99}\n')
    readiness.require_ready()


@pytest.mark.parametrize('problem', ['missing_search', 'duplicate_tool', 'missing_pilot', 'unknown_cost', 'wrong_contract', 'api_error'])
def test_mark_refuses_incomplete_or_broken_checks(workspace, problem):
    plan = evidence(workspace)
    if problem in ('missing_search', 'duplicate_tool'):
        path = workspace / 'results/preflight/search.json'
        report = json.loads(path.read_text())
        report['tools'] = report['tools'][:1] if problem == 'missing_search' else report['tools'] * 2
        path.write_text(json.dumps(report))
    else:
        path = workspace / 'results/runs' / plan['profiles'][0]['tag'] / 'runs.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if problem == 'missing_pilot':
            rows.pop()
        elif problem == 'unknown_cost':
            rows[0]['cost'] = None
        elif problem == 'wrong_contract':
            rows[0]['contract_sha'] = 'wrong'
        else:
            rows[0]['stop_reason'] = 'api_error'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError):
        readiness.mark_ready()
    assert not (workspace / 'hpc/status/ready.json').exists()


@pytest.mark.parametrize('name', ['image_search', 'web_search'])
def test_search_must_return_usable_results_and_known_billing(name):
    result = SimpleNamespace(error=False, text='no results', cost=.001, images=[])
    box = SimpleNamespace(invoke=lambda *args: result)
    with pytest.raises(ValueError):
        preflight.check_tool(box, name, {})
    result.text = 'https://example.com/result'
    result.images = [('hit', Image.new('RGB', (10, 10)))]
    result.cost = None
    with pytest.raises(ValueError):
        preflight.check_tool(box, name, {})
    result.cost = .003
    assert preflight.check_tool(box, name, {})['passed']


def test_all_tool_schemas_are_covered_once():
    names = [name for name, _ in preflight.CALLS]
    assert len(names) == 16 and set(names) == set(TOOL_NAMES)


def test_zero_detections_is_not_an_infrastructure_failure():
    box = SimpleNamespace(invoke=lambda *args: SimpleNamespace(error=False, text='count: 0', images=[], cost=0.))
    assert preflight.check_tool(box, 'count_objects', {})['passed']


@pytest.mark.parametrize('indices', [[], [0, 0], [0, 1, 2, 3], [-1], [True]])
def test_corrupted_pilot_plan_cannot_expand_paid_sample_count(indices):
    with pytest.raises(ValueError, match='Pilot must contain'):
        readiness.validate_indices({'indices': indices})
