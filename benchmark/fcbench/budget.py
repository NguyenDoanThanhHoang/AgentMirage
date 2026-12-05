from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import uuid
RESERVE_PROMPT_TOKENS = 200000
BACKEND_RESERVE_FLOOR = 0.25

class BudgetStop(RuntimeError):
    pass

def _money(value):
    if isinstance(value, bool):
        raise ValueError('cost must be numeric, not a boolean')
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('cost must be finite and non-negative')
    return value

def valid_cost(value):
    try:
        return value is not None and _money(value) >= 0
    except (TypeError, ValueError):
        return False

def historical_spend(run_dir: Path) -> float:
    from . import runlog
    path = run_dir / 'runs.jsonl'
    runlog.require_metered_spend(path)
    if not path.exists() and any(((run_dir / n).exists() for n in ('runs.slim.jsonl.gz', 'runs.slim.jsonl'))):
        raise ValueError('restore runs.jsonl before resuming; a slim export is analysis-only')
    model = backend = 0.0
    if path.exists():
        with path.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError('reconcile the malformed paid log before creating a budget') from exc
                if r.get('cost') is None or r.get('backend_cost') is None:
                    raise ValueError('a prior record has unknown model/backend cost')
                model += _money(r['cost'])
                backend += _money(r['backend_cost'])
    manifest = run_dir / 'manifest.json'
    ledger = 0.0
    if manifest.exists():
        for item in json.loads(manifest.read_text(encoding='utf-8')).get('invocations', []):
            ledger += _money(item.get('backend_usd_ledger', 0))
    return model + max(backend, ledger)

def _model_info(model, fetch=None):
    if fetch is None:
        from urllib.request import Request, urlopen

        def fetch(url):
            with urlopen(Request(url, headers={'User-Agent': 'fcbench-budget'}), timeout=30) as r:
                return json.load(r)
    from urllib.parse import quote
    return fetch('https://openrouter.ai/api/v1/models/' + quote(model, safe='/') + '/endpoints')

def _quoted_ceiling(endpoint, completion, cache, prompt_tokens=None):
    pricing = endpoint['pricing']
    tiers = [pricing, *[v for v in pricing.get('overrides', []) if isinstance(v, dict)]]
    prompt = max(_money(t.get('prompt', pricing['prompt'])) for t in tiers)
    if cache:
        prompt = max(prompt * 1.25, *[_money(t.get('input_cache_write') or 0) for t in tiers])
    context, completion = (int(endpoint['context_length']), int(completion))
    if prompt_tokens:
        context = min(context, int(prompt_tokens))
    if context <= 0 or completion <= 0:
        raise ValueError('positive context and completion limits are required for reservation')
    output = max(_money(t.get('completion', pricing['completion'])) for t in tiers)
    return context * prompt + completion * output

def quoted_model_reserve(cfg, fetch=None) -> float:
    if cfg.get('api', 'openrouter') != 'openrouter':
        from .providers import direct_reserve
        return direct_reserve(cfg)
    info = _model_info(cfg['model'], fetch)
    order = (cfg.get('provider') or {}).get('order')
    if not order or (cfg.get('provider') or {}).get('allow_fallbacks', True):
        raise ValueError('budgeted inference requires an explicit provider order and fallbacks disabled')
    endpoints = [e for e in info['data']['endpoints'] if e.get('tag') in order]
    if not endpoints:
        raise ValueError('cannot establish a request reserve for the pinned provider')
    ceilings = [_quoted_ceiling(e, cfg['max_tokens'], cfg.get('prompt_cache') == 'anthropic_auto' or e.get('supports_implicit_caching', cfg['model'].startswith('openai/')), None if os.environ.get('FCBENCH_SHARED_BUDGET') else RESERVE_PROMPT_TOKENS) for e in endpoints]
    return math.ceil(max(ceilings) * 100) / 100

def backend_reserve(cfg, fetch=None) -> float:
    from .backends import EMPTY_RETRIES, TRANSIENT_RETRIES, SEARCH_PLUGIN_MODEL, DESCRIBE_MODEL
    if cfg.get('search') == 'serpapi':
        raise ValueError('serpapi has no metered USD contract for the cumulative budget')
    lens = (1 + EMPTY_RETRIES) * (1 + TRANSIENT_RETRIES) * 3 * cfg.get('serper_usd_per_credit', 0.001)
    ceilings = [BACKEND_RESERVE_FLOOR, lens]
    cache = {}

    def ceiling(model, tokens):
        if model not in cache:
            cache[model] = _model_info(model, fetch)
        endpoints = cache[model]['data']['endpoints']
        if not endpoints:
            raise ValueError('no pricing quote for the tool backend')
        return max((_quoted_ceiling(e, tokens, True, None if os.environ.get('FCBENCH_SHARED_BUDGET') else RESERVE_PROMPT_TOKENS) for e in endpoints))
    if cfg.get('search') not in (None, 'null', 'fixture'):
        ceilings.append(2 * (ceiling(SEARCH_PLUGIN_MODEL, 500) + 0.1))
    if cfg.get('describe') == 'openrouter' and cfg.get('tool_profile') != 'no_perception':
        ceilings.append(ceiling(DESCRIBE_MODEL, 700))
    return math.ceil(max(ceilings) * 100) / 100

class SpendBudget:

    def __init__(self, run_dir, limit, reserves, prior=None, settle_pending=False):
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / 'spend.jsonl'
        self.limit = _money(limit)
        if self.limit <= 0:
            raise ValueError('budget must be positive')
        self.reserves = {k: _money(v) for k, v in reserves.items()}
        self._condition = threading.Condition()
        self._local = threading.local()
        self._pending = {}
        self._largest = {}
        self._spent = 0.0
        self._phase_spent = 0.0
        self._stop = None
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            events = [json.loads(line) for line in self.path.read_text(encoding='utf-8').splitlines() if line]
            if not events or events[0].get('event') != 'seed':
                raise ValueError('budget journal has no valid seed')
            seed = events[0]
            self._spent = _money(seed['usd'])
            previous_limit = _money(seed['limit'])
            source = self.run_dir / 'runs.jsonl'
            if seed['source_bytes']:
                with source.open('rb') as f:
                    digest = hashlib.sha256(f.read(seed['source_bytes'])).hexdigest()
                if digest != seed['source_sha256']:
                    raise ValueError('the paid log used to seed the budget changed; reconcile before resuming')
            for e in events[1:]:
                if e['event'] == 'reserve':
                    self._pending[e['ticket']] = e
                elif e['event'] == 'settle':
                    self._pending.pop(e['ticket'])
                    self._spent += _money(e['usd'])
                elif e['event'] == 'unknown':
                    self._pending[e['ticket']]['unknown'] = True
                elif e['event'] == 'limit':
                    previous_limit = _money(e['usd'])
            phase_tickets = {e['ticket'] for e in events[1:] if e['event'] == 'reserve' and e.get('preflight')}
            self._phase_spent = sum(_money(e['usd']) for e in events[1:]
                                    if e['event'] == 'settle' and e['ticket'] in phase_tickets)
            kinds = {e['ticket']: e['kind'] for e in events[1:] if e['event'] == 'reserve'}
            for e in events[1:]:
                if e['event'] == 'settle' and (not e.get('assumed')) and (e['ticket'] in kinds):
                    self._observe(kinds[e['ticket']], _money(e['usd']))
            if self._pending and settle_pending:
                for ticket, pending in list(self._pending.items()):
                    usd = self._assumed(pending)
                    self._write({'event': 'settle', 'ticket': ticket, 'usd': usd, 'generation_id': pending.get('generation_id'), 'assumed': True})
                    self._spent += usd
                    if pending.get('preflight'):
                        self._phase_spent += usd
                    self._pending.pop(ticket)
            if self._pending:
                raise ValueError('unsettled request reservations remain; reconcile spend.jsonl before resuming')
            if self.limit > previous_limit:
                raise ValueError('refusing to raise the saved run budget; record a separate budget decision first')
            if historical_spend(self.run_dir) > self._spent + 0.01:
                raise ValueError('saved records contain unjournaled spend; reconcile before resuming')
            if self.limit < previous_limit:
                self._write({'event': 'limit', 'usd': self.limit})
        else:
            self._spent = historical_spend(self.run_dir) if prior is None else _money(prior)
            source = self.run_dir / 'runs.jsonl'
            payload = source.read_bytes() if source.exists() else b''
            self._write({'event': 'seed', 'usd': self._spent, 'limit': self.limit, 'source_bytes': len(payload), 'source_sha256': hashlib.sha256(payload).hexdigest()})
        if self._spent >= self.limit:
            self._stop = 'cumulative budget reached'
        self.shared = None
        self.phase = None
        self.shared_owner = str(self.path.resolve())
        if os.environ.get('FCBENCH_SHARED_BUDGET'):
            from .shared_budget import SharedBudget
            self.shared = SharedBudget(os.environ['FCBENCH_SHARED_BUDGET'], os.environ.get('FCBENCH_TOTAL_USD', '220'))
            self.shared.sync(self.shared_owner, self._spent, self._pending)
        if os.environ.get('FCBENCH_PREFLIGHT_BUDGET'):
            from .shared_budget import SharedBudget
            self.phase = SharedBudget(os.environ['FCBENCH_PREFLIGHT_BUDGET'], 25)
            self.phase.sync(self.shared_owner, self._phase_spent,
                            {ticket: item for ticket, item in self._pending.items() if item.get('preflight')})

    def set_context(self, **context):
        self._local.context = context

    def _write(self, event):
        from datetime import datetime, timezone
        event = {**event, 'utc': datetime.now(timezone.utc).isoformat()}
        with self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(event, allow_nan=False) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def reserve(self, kind):
        amount = self.reserves[kind]
        with self._condition:
            while True:
                if self._stop:
                    raise BudgetStop(self._stop)
                held = sum((r['ceiling_usd'] for r in self._pending.values()))
                if self._spent + held + amount <= self.limit + 1e-09:
                    ticket = uuid.uuid4().hex
                    event = {'event': 'reserve', 'ticket': ticket, 'kind': kind, 'ceiling_usd': amount, 'context': getattr(self._local, 'context', {})}
                    if self.phase:
                        event['preflight'] = True
                    acquired = []
                    try:
                        for guard in (self.phase, self.shared):
                            if guard:
                                try:
                                    available = guard.reserve(self.shared_owner, ticket, amount)
                                except BudgetStop as error:
                                    label = 'preflight $25' if guard is self.phase else 'overall $220'
                                    raise BudgetStop(f'{label}: {error}') from error
                                if not available:
                                    break
                                acquired.append(guard)
                        else:
                            self._write(event)
                            self._pending[ticket] = event
                            return ticket
                    except BaseException:
                        for guard in reversed(acquired):
                            guard.settle(self.shared_owner, ticket, 0)
                        raise
                    for guard in reversed(acquired):
                        guard.settle(self.shared_owner, ticket, 0)
                    if acquired or self.shared or self.phase:
                        self._condition.wait(timeout=1)
                        continue
                if not self._pending:
                    self._stop = 'remaining cumulative budget cannot cover the next request reservation'
                    raise BudgetStop(self._stop)
                self._condition.wait(timeout=1)

    def settle(self, ticket, cost, generation_id=None, assumed=False):
        with self._condition:
            pending = self._pending[ticket]
            try:
                amount = _money(cost) if cost is not None else None
            except (TypeError, ValueError):
                amount = None
            if amount is None:
                self._write({'event': 'unknown', 'ticket': ticket, 'generation_id': generation_id})
                pending['unknown'] = True
                self._stop = 'request price is unknown; reconcile the retained reservation'
            else:
                self._write({'event': 'settle', 'ticket': ticket, 'usd': amount, 'generation_id': generation_id, **({'assumed': True} if assumed else {})})
                self._spent += amount
                self._pending.pop(ticket)
                if self.shared:
                    self.shared.settle(self.shared_owner, ticket, amount)
                if self.phase:
                    self.phase.settle(self.shared_owner, ticket, amount)
                if pending.get('preflight'):
                    self._phase_spent += amount
                if not assumed:
                    self._observe(pending['kind'], amount)
                if amount > pending['ceiling_usd'] + 1e-09:
                    self._stop = 'provider charge exceeded its request reservation; review pricing before resuming'
            self._condition.notify_all()

    def _observe(self, kind, usd):
        self._largest[kind] = max(self._largest.get(kind, 0.0), usd)

    def _assumed(self, pending):
        return _money(pending['ceiling_usd'])

    def settle_at_reserve(self, ticket):
        with self._condition:
            amount = self._assumed(self._pending[ticket])
        self.settle(ticket, amount, assumed=True)

    def stop(self, reason):
        with self._condition:
            self._stop = reason
            self._condition.notify_all()

    def snapshot(self):
        with self._condition:
            return {'limit_usd': self.limit, 'spent_usd': self._spent, 'reserved_usd': sum((r['ceiling_usd'] for r in self._pending.values())), 'stop_reason': self._stop, 'pending_requests': len(self._pending)}

class BudgetedBackend:

    def __init__(self, inner, budget):
        self.inner, self.budget = (inner, budget)
        client = getattr(inner, '_client', None)
        if client is not None and hasattr(client, 'max_retries'):
            client.max_retries = 0
        web = getattr(inner, 'web_backend', None)
        if web is not None and getattr(web, '_client', None) is not None:
            web._client.max_retries = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _call(self, name, *args):
        from .tools import FatalToolError, _metered
        try:
            ticket = self.budget.reserve('backend')
        except BudgetStop as e:
            raise FatalToolError(f'budget: {e}') from e
        try:
            result = _metered(getattr(self.inner, name)(*args))
        except Exception as e:
            self.budget.settle(ticket, None, generation_id=getattr(e, 'generation_id', None))
            error = FatalToolError(f'backend call ended without reconciled billing: {e}')
            error.billing_error = str(error)
            raise error from e
        self.budget.settle(ticket, None if result.error else result.cost)
        if result.error or result.cost is None:
            error = FatalToolError('backend billing is uncertain; reservation retained for reconciliation')
            error.billing_error = str(error)
            raise error
        return result

    def web(self, query):
        return self._call('web', query)

    def image(self, image, query):
        return self._call('image', image, query)

    def scene(self, image):
        return self._call('scene', image)

    def region(self, *args):
        return self._call('region', *args)
