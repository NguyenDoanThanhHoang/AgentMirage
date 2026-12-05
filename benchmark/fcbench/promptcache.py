from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
import threading
from .budget import BudgetStop

class CacheNotObserved(RuntimeError):
    reply = None

def system_content(text: str, mode: str):
    if mode == 'anthropic_auto':
        return [{'type': 'text', 'text': text, 'cache_control': {'type': 'ephemeral'}}]
    return text

def content_text(content) -> str:
    if isinstance(content, str):
        return content
    return '\n'.join((p.get('text', '') for p in content or [] if p.get('type') == 'text'))

def prefix_key(model, messages, tools, provider, reasoning, temperature, max_tokens):
    systems = [m for m in messages if m.get('role') == 'system']
    value = [model, provider, reasoning, temperature, max_tokens, tools, systems]
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()

class CacheStartup:

    def __init__(self):
        self._condition = threading.Condition()
        self._states = {}

    @contextmanager
    def attempt(self, key, stopped=None, on_error=None):
        with self._condition:
            state = self._states.setdefault(key, {'busy': False, 'released': False, 'leader_attempts': 0, 'waiting_attempts': 0, 'first_cache_usage': None, 'failure': None})
            counted_wait = False
            while True:
                reason = stopped() if stopped is not None else None
                if reason:
                    raise BudgetStop(reason)
                if state['failure']:
                    raise BudgetStop(state['failure'])
                if state['released']:
                    leader = False
                    break
                if not state['busy']:
                    state['busy'] = True
                    state['leader_attempts'] += 1
                    leader = True
                    break
                if not counted_wait:
                    state['waiting_attempts'] += 1
                    counted_wait = True
                self._condition.wait(timeout=0.25)
        received = None

        def successful_response(cache_usage):
            nonlocal received
            if leader and (not any((v > 0 for v in cache_usage.values()))):
                reason = 'prompt cache startup has no positive read/write usage; inspect the saved response before resuming'
                with self._condition:
                    state['first_cache_usage'] = dict(cache_usage)
                    state['failure'] = reason
                raise CacheNotObserved(reason)
            received = dict(cache_usage)
        try:
            yield successful_response
        except BaseException:
            if on_error is not None:
                on_error()
            raise
        finally:
            if leader:
                with self._condition:
                    state['busy'] = False
                    if received is not None:
                        state['released'] = True
                        state['first_cache_usage'] = received
                    self._condition.notify_all()

    def snapshot(self):
        with self._condition:
            return {'strategy': 'first_successful_response_per_prefix', 'prefixes': [{'key': key, **{k: v for k, v in state.items() if k != 'busy'}, 'cache_observed': any((v > 0 for v in state['first_cache_usage'].values())) if state['first_cache_usage'] is not None else None} for key, state in self._states.items()]}
