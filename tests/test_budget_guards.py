import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from fcbench.budget import BudgetStop, SpendBudget, _quoted_ceiling


@pytest.fixture
def guards(tmp_path, monkeypatch):
    monkeypatch.setenv('FCBENCH_SHARED_BUDGET', str(tmp_path / 'global.json'))
    monkeypatch.setenv('FCBENCH_TOTAL_USD', '100')
    monkeypatch.setenv('FCBENCH_PREFLIGHT_BUDGET', str(tmp_path / 'preflight.json'))
    return tmp_path


def spent(path):
    return sum(account['spent'] for account in json.loads(path.read_text())['owners'].values())


def pending(path):
    return sum(sum(account['pending'].values()) for account in json.loads(path.read_text())['owners'].values())


def test_pilot_costs_are_also_counted_in_global_budget(guards):
    budget = SpendBudget(guards / 'run', 220, {'model': 1, 'backend': 1}, prior=0)
    budget.settle(budget.reserve('model'), .3)
    budget.settle(budget.reserve('backend'), .1)
    assert spent(guards / 'global.json') == pytest.approx(.4)
    assert spent(guards / 'preflight.json') == pytest.approx(.4)


def test_phase_limit_stops_before_dispatch_and_releases_reservations(guards):
    budget = SpendBudget(guards / 'run', 220, {'model': 26}, prior=0)
    with pytest.raises(BudgetStop):
        budget.reserve('model')
    assert pending(guards / 'global.json') == 0
    assert pending(guards / 'preflight.json') == 0


def test_global_rejection_releases_phase_reservation(guards, monkeypatch):
    monkeypatch.setenv('FCBENCH_TOTAL_USD', '1')
    budget = SpendBudget(guards / 'run', 220, {'model': .8}, prior=0)
    budget.settle(budget.reserve('model'), .7)
    with pytest.raises(BudgetStop):
        budget.reserve('model')
    assert pending(guards / 'preflight.json') == 0


def test_guard_contention_does_not_leak_phase_reservations(guards, monkeypatch):
    monkeypatch.setenv('FCBENCH_TOTAL_USD', '1')
    a = SpendBudget(guards / 'a', 220, {'model': .6}, prior=0)
    b = SpendBudget(guards / 'b', 220, {'model': .6}, prior=0)
    first = a.reserve('model')
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(b.reserve, 'model')
        a.settle(first, .1)
        b.settle(future.result(timeout=5), .2)
    assert pending(guards / 'preflight.json') == 0
    assert spent(guards / 'preflight.json') == pytest.approx(.3)


def test_unknown_billing_retains_both_reservations(guards):
    budget = SpendBudget(guards / 'run', 220, {'model': .8}, prior=0)
    budget.settle(budget.reserve('model'), None)
    assert pending(guards / 'global.json') == pytest.approx(.8)
    assert pending(guards / 'preflight.json') == pytest.approx(.8)
    with pytest.raises(BudgetStop):
        budget.reserve('model')


def test_production_reuses_pilot_ledger_without_reset_or_double_charge(guards, monkeypatch):
    directory = guards / 'run'
    pilot = SpendBudget(directory, 220, {'model': 1}, prior=0)
    pilot.settle(pilot.reserve('model'), .3)
    monkeypatch.delenv('FCBENCH_PREFLIGHT_BUDGET')
    production = SpendBudget(directory, 220, {'model': 1})
    production.settle(production.reserve('model'), .2)
    assert spent(guards / 'global.json') == pytest.approx(.5)
    assert spent(guards / 'preflight.json') == pytest.approx(.3)


def test_quote_covers_long_context_and_cache_write_tiers():
    endpoint = {'context_length': 1000, 'pricing': {'prompt': '.001', 'completion': '.002',
                'overrides': [{'prompt': '.003', 'completion': '.004'}]}}
    assert _quoted_ceiling(endpoint, 100, False) == pytest.approx(3.4)
    assert _quoted_ceiling(endpoint, 100, True) == pytest.approx(4.15)


def test_recheck_does_not_charge_production_history_to_preflight(guards, monkeypatch):
    directory = guards / 'run'
    pilot = SpendBudget(directory, 220, {'model': 1}, prior=0)
    pilot.settle(pilot.reserve('model'), .3)
    monkeypatch.delenv('FCBENCH_PREFLIGHT_BUDGET')
    production = SpendBudget(directory, 220, {'model': 50})
    production.settle(production.reserve('model'), 40)
    monkeypatch.setenv('FCBENCH_PREFLIGHT_BUDGET', str(guards / 'preflight.json'))
    recheck = SpendBudget(directory, 220, {'model': 1})
    recheck.settle(recheck.reserve('model'), .1)
    assert spent(guards / 'preflight.json') == pytest.approx(.4)
    assert spent(guards / 'global.json') == pytest.approx(40.4)


def test_usage_fallback_applies_long_context_threshold():
    from fcbench.providers import openrouter_pricer
    endpoint = {'tag': 'pinned', 'pricing': {'prompt': '.001', 'completion': '.002',
        'overrides': [{'min_prompt_tokens': 100, 'prompt': '.003', 'completion': '.004'}]}}
    quote = lambda _: {'data': {'endpoints': [endpoint]}}
    price = openrouter_pricer('org/model', {'order': ['pinned']}, quote)
    assert price(SimpleNamespace(prompt_tokens=100, completion_tokens=10)) == pytest.approx(.34)
    assert price(SimpleNamespace(prompt_tokens=99, completion_tokens=10)) == pytest.approx(.119)
