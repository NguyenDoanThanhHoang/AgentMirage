from __future__ import annotations
import hashlib
import json
import os
from types import SimpleNamespace
OPENROUTER_BASE = 'https://openrouter.ai/api/v1'
APIS = ('openrouter', 'openai', 'anthropic')
PRICES = {'openai/gpt-5.6-sol': {'input': 5.0, 'cache_read': 0.5, 'cache_write': 6.25, 'output': 30.0}, 'anthropic/claude-sonnet-5': {'input': 2.0, 'cache_read': 0.2, 'cache_write': 2.5, 'output': 10.0}}
FINISH = {'end_turn': 'stop', 'stop_sequence': 'stop', 'pause_turn': 'stop', 'tool_use': 'tool_calls', 'max_tokens': 'length', 'refusal': 'content_filter'}

def _get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)

def _tokens(usage) -> dict:
    details = _get(usage, 'prompt_tokens_details')
    read = _get(usage, 'cache_read_input_tokens')
    if read is None:
        read = _get(details, 'cached_tokens')
    write = _get(usage, 'cache_creation_input_tokens')
    if write is None:
        write = _get(details, 'cache_write_tokens')
    prompt = int(_get(usage, 'prompt_tokens') or 0)
    read, write = (int(read or 0), int(write or 0))
    return {'uncached': max(prompt - read - write, 0), 'read': read, 'write': write, 'output': int(_get(usage, 'completion_tokens') or 0)}

def price_table_pricer(model: str):
    if model not in PRICES:
        raise ValueError(f'no official price for {model!r}; add it to providers.PRICES')
    p = PRICES[model]

    def price(usage) -> float:
        t = _tokens(usage)
        long_context = model.startswith('openai/') and sum((t[k] for k in ('uncached', 'read', 'write'))) > 272000
        input_factor, output_factor = (2.0, 1.5) if long_context else (1.0, 1.0)
        return ((t['uncached'] * p['input'] + t['read'] * p['cache_read'] + t['write'] * p['cache_write']) * input_factor + t['output'] * p['output'] * output_factor) / 1000000.0
    return price

def direct_reserve(cfg) -> float:
    import math
    from .budget import RESERVE_PROMPT_TOKENS
    p = PRICES[cfg['model']]
    full = bool(os.environ.get('FCBENCH_SHARED_BUDGET'))
    context = (1050000 if cfg['api'] == 'openai' else 1000000) if full else RESERVE_PROMPT_TOKENS
    factor = 2.0 if full and cfg['api'] == 'openai' else 1.0
    output_factor = 1.5 if full and cfg['api'] == 'openai' else 1.0
    usd = (context * max(p['input'], p['cache_write']) * factor + int(cfg['max_tokens']) * p['output'] * output_factor) / 1000000.0
    return math.ceil(usd * 100) / 100

def openrouter_pricer(model: str, provider: dict | None, fetch=None):
    from .budget import _model_info, _money
    order = (provider or {}).get('order') or []
    endpoints = [e for e in _model_info(model, fetch)['data']['endpoints'] if e.get('tag') in order]
    if not endpoints:
        return None
    pricing = max(endpoints, key=lambda e: _money(e['pricing']['completion']))['pricing']
    def price(usage) -> float:
        t = _tokens(usage)
        tier = pricing.copy()
        for override in sorted(pricing.get('overrides', []), key=lambda value: value['min_prompt_tokens']):
            if sum(t[key] for key in ('uncached', 'read', 'write')) >= override['min_prompt_tokens']:
                tier.update(override)
        prompt = _money(tier['prompt'])
        read = _money(tier.get('input_cache_read') or prompt)
        write = _money(tier.get('input_cache_write') or prompt)
        completion = _money(tier['completion'])
        return t['uncached'] * prompt + t['read'] * read + t['write'] * write + t['output'] * completion
    return price

def _key(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f'{name} is not set')
    return value

def make_client(api: str='openrouter', model: str | None=None, provider: dict | None=None, api_key: str | None=None, fetch=None):
    if api not in APIS:
        raise ValueError(f'unknown api {api!r}; expected one of {APIS}')
    if api == 'openrouter':
        from openai import OpenAI
        client = OpenAI(base_url=OPENROUTER_BASE, api_key=api_key or _key('OPENROUTER_API_KEY'))
        client.pricer = openrouter_pricer(model, provider, fetch) if model else None
        return client
    if api == 'openai':
        from openai import OpenAI
        return OpenAIResponsesClient(OpenAI(api_key=api_key or _key('OPENAI_API_KEY')), price_table_pricer(model))
    import anthropic
    return AnthropicMessagesClient(anthropic.Anthropic(api_key=api_key or _key('ANTHROPIC_API_KEY')), price_table_pricer(model))

def _bare(model: str) -> str:
    return model.split('/', 1)[1] if '/' in model else model

def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    return '\n'.join((p.get('text', '') for p in content or [] if p.get('type') == 'text'))

def _data_url(url: str) -> tuple[str, str]:
    head, data = url.split(',', 1)
    return (head[len('data:'):].split(';', 1)[0], data)

def _reply(rid, model, provider, content, tool_calls, finish, usage, extra):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or None, model_extra=extra)
    choice = SimpleNamespace(message=message, finish_reason=finish)
    return SimpleNamespace(id=rid, model=model, provider=provider, choices=[choice], usage=usage, error=None)

def _call(cid, name, arguments):
    return SimpleNamespace(id=cid, type='function', function=SimpleNamespace(name=name, arguments=arguments))

class _Completions:

    def __init__(self, create):
        self.create = create

class _Chat:

    def __init__(self, create):
        self.completions = _Completions(create)

class OpenAIResponsesClient:

    def __init__(self, sdk, pricer):
        self.sdk = sdk
        self.pricer = pricer
        self.chat = _Chat(self._create)

    def with_options(self, **options):
        return OpenAIResponsesClient(self.sdk.with_options(**options), self.pricer)

    @staticmethod
    def _input(messages):
        instructions, items = (None, [])
        for m in messages:
            role = m['role']
            if role == 'system':
                instructions = _text_of(m['content'])
            elif role == 'user':
                content = m['content']
                if isinstance(content, str):
                    parts = [{'type': 'input_text', 'text': content}]
                else:
                    parts = []
                    for p in content:
                        if p.get('type') == 'text':
                            parts.append({'type': 'input_text', 'text': p['text']})
                        elif p.get('type') == 'image_url':
                            parts.append({'type': 'input_image', 'image_url': p['image_url']['url']})
                items.append({'role': 'user', 'content': parts})
            elif role == 'tool':
                items.append({'type': 'function_call_output', 'call_id': m['tool_call_id'], 'output': m.get('content') or ''})
            elif role == 'assistant':
                summaries, order = ({}, [])
                for d in m.get('reasoning_details') or []:
                    rid = d.get('id')
                    if rid not in summaries:
                        summaries[rid] = {'type': 'reasoning', 'id': rid, 'summary': []}
                        order.append(rid)
                    if d.get('type') == 'reasoning.encrypted':
                        summaries[rid]['encrypted_content'] = d['data']
                    elif d.get('type') == 'reasoning.summary' and d.get('summary'):
                        summaries[rid]['summary'].append({'type': 'summary_text', 'text': d['summary']})
                items.extend((summaries[r] for r in order if summaries[r].get('encrypted_content')))
                if m.get('content'):
                    items.append({'role': 'assistant', 'content': m['content']})
                for c in m.get('tool_calls') or []:
                    items.append({'type': 'function_call', 'call_id': c['id'], 'name': c['function']['name'], 'arguments': c['function']['arguments'] or '{}'})
        return (instructions, items)

    def _create(self, model, messages, max_tokens, extra_body=None, tools=None, tool_choice=None, parallel_tool_calls=None, temperature=None, **_):
        instructions, items = self._input(messages)
        kw = {'model': _bare(model), 'input': items, 'max_output_tokens': max_tokens, 'store': False, 'include': ['reasoning.encrypted_content']}
        first = next((i for i in items if i.get('role') == 'user'), None)
        if first is not None:
            seed = (instructions or '') + json.dumps(first['content'][:1], ensure_ascii=False)
            kw['prompt_cache_key'] = hashlib.sha256(seed.encode('utf-8')).hexdigest()[:32]
        if instructions is not None:
            kw['instructions'] = instructions
        effort = ((extra_body or {}).get('reasoning') or {}).get('effort')
        if effort:
            kw['reasoning'] = {'effort': effort, 'summary': 'auto'}
        kw['service_tier'] = 'default'
        if temperature is not None:
            kw['temperature'] = temperature
        if tools is not None:
            kw['tools'] = [{'type': 'function', 'name': t['function']['name'], 'description': t['function'].get('description', ''), 'parameters': t['function'].get('parameters', {})} for t in tools]
            kw['tool_choice'] = tool_choice or 'auto'
            if parallel_tool_calls is not None:
                kw['parallel_tool_calls'] = parallel_tool_calls
        r = self.sdk.responses.create(**kw)
        texts, calls, details = ([], [], [])
        for item in r.output or []:
            kind = _get(item, 'type')
            if kind == 'reasoning':
                rid = _get(item, 'id')
                for s in _get(item, 'summary') or []:
                    details.append({'type': 'reasoning.summary', 'summary': _get(s, 'text'), 'format': 'openai-responses-v1', 'id': rid, 'index': len(details)})
                if _get(item, 'encrypted_content'):
                    details.append({'type': 'reasoning.encrypted', 'data': _get(item, 'encrypted_content'), 'format': 'openai-responses-v1', 'id': rid, 'index': len(details)})
            elif kind == 'message':
                for part in _get(item, 'content') or []:
                    if _get(part, 'type') == 'output_text':
                        texts.append(_get(part, 'text') or '')
            elif kind == 'function_call':
                calls.append(_call(_get(item, 'call_id'), _get(item, 'name'), _get(item, 'arguments')))
        u = r.usage
        cached = _get(_get(u, 'input_tokens_details'), 'cached_tokens')
        written = _get(_get(u, 'input_tokens_details'), 'cache_write_tokens')
        reasoning = _get(_get(u, 'output_tokens_details'), 'reasoning_tokens')
        usage = SimpleNamespace(prompt_tokens=_get(u, 'input_tokens'), completion_tokens=_get(u, 'output_tokens'), prompt_tokens_details=SimpleNamespace(cached_tokens=cached, cache_write_tokens=written), completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning))
        if u is None or usage.prompt_tokens is None or usage.completion_tokens is None:
            usage = None
        incomplete = _get(_get(r, 'incomplete_details'), 'reason')
        finish = 'tool_calls' if calls else 'length' if incomplete == 'max_output_tokens' else 'stop'
        summary = '\n\n'.join((d['summary'] for d in details if d['type'] == 'reasoning.summary' and d['summary']))
        extra = {k: v for k, v in (('reasoning', summary), ('reasoning_details', details)) if v}
        return _reply(r.id, _get(r, 'model'), 'OpenAI', ''.join(texts) or None, calls, finish, usage, extra)

class AnthropicMessagesClient:

    def __init__(self, sdk, pricer):
        self.sdk = sdk
        self.pricer = pricer
        self.chat = _Chat(self._create)

    def with_options(self, **options):
        return AnthropicMessagesClient(self.sdk.with_options(**options), self.pricer)

    @staticmethod
    def _blocks(content) -> list:
        if isinstance(content, str):
            return [{'type': 'text', 'text': content}]
        out = []
        for p in content or []:
            if p.get('type') == 'text':
                out.append({k: v for k, v in p.items() if k in ('type', 'text', 'cache_control')})
            elif p.get('type') == 'image_url':
                media, data = _data_url(p['image_url']['url'])
                out.append({'type': 'image', 'source': {'type': 'base64', 'media_type': media, 'data': data}})
        return out

    @classmethod
    def _messages(cls, messages):
        system, out = (None, [])

        def add(role, blocks):
            if not blocks:
                return
            if out and out[-1]['role'] == role:
                out[-1]['content'].extend(blocks)
            else:
                out.append({'role': role, 'content': list(blocks)})
        for m in messages:
            role = m['role']
            if role == 'system':
                system = cls._blocks(m['content'])
            elif role == 'user':
                add('user', cls._blocks(m['content']))
            elif role == 'tool':
                result = {'type': 'tool_result', 'tool_use_id': m['tool_call_id']}
                if m.get('content'):
                    result['content'] = m['content']
                add('user', [result])
            elif role == 'assistant':
                blocks = []
                for d in m.get('reasoning_details') or []:
                    if d.get('type') == 'reasoning.text' and d.get('signature'):
                        blocks.append({'type': 'thinking', 'thinking': d.get('text') or '', 'signature': d['signature']})
                    elif d.get('type') == 'reasoning.encrypted' and d.get('data'):
                        blocks.append({'type': 'redacted_thinking', 'data': d['data']})
                if m.get('content'):
                    blocks.append({'type': 'text', 'text': m['content']})
                for c in m.get('tool_calls') or []:
                    blocks.append({'type': 'tool_use', 'id': c['id'], 'name': c['function']['name'], 'input': json.loads(c['function']['arguments'] or '{}')})
                add('assistant', blocks)
        return (system, out)

    def _create(self, model, messages, max_tokens, extra_body=None, tools=None, tool_choice=None, parallel_tool_calls=None, temperature=None, **_):
        system, msgs = self._messages(messages)
        kw = {'model': _bare(model), 'max_tokens': max_tokens, 'messages': msgs}
        if system:
            kw['system'] = system
        extra = extra_body or {}
        effort = (extra.get('reasoning') or {}).get('effort')
        if effort:
            kw['thinking'] = {'type': 'adaptive', 'display': 'summarized'}
            kw['output_config'] = {'effort': effort}
        kw['service_tier'] = 'standard_only'
        if extra.get('cache_control'):
            kw['cache_control'] = extra['cache_control']
        if tools is not None:
            kw['tools'] = [{'name': t['function']['name'], 'description': t['function'].get('description', ''), 'input_schema': t['function'].get('parameters', {'type': 'object'})} for t in tools]
            if tool_choice == 'none':
                kw['tool_choice'] = {'type': 'none'}
            else:
                kw['tool_choice'] = {'type': 'auto', 'disable_parallel_tool_use': parallel_tool_calls is False}
        r = self.sdk.messages.create(**kw)
        texts, calls, details, thoughts = ([], [], [], [])
        for b in r.content or []:
            kind = _get(b, 'type')
            if kind == 'thinking':
                thoughts.append(_get(b, 'thinking') or '')
                details.append({'type': 'reasoning.text', 'text': _get(b, 'thinking') or '', 'signature': _get(b, 'signature'), 'format': 'anthropic-claude-v1', 'index': len(details)})
            elif kind == 'redacted_thinking':
                details.append({'type': 'reasoning.encrypted', 'data': _get(b, 'data'), 'format': 'anthropic-claude-v1', 'index': len(details)})
            elif kind == 'text':
                texts.append(_get(b, 'text') or '')
            elif kind == 'tool_use':
                calls.append(_call(_get(b, 'id'), _get(b, 'name'), json.dumps(_get(b, 'input') or {})))
        u = r.usage
        read = int(_get(u, 'cache_read_input_tokens') or 0)
        write = int(_get(u, 'cache_creation_input_tokens') or 0)
        usage = SimpleNamespace(prompt_tokens=int(_get(u, 'input_tokens') or 0) + read + write, completion_tokens=_get(u, 'output_tokens'), cache_read_input_tokens=read, cache_creation_input_tokens=write, completion_tokens_details=SimpleNamespace(reasoning_tokens=_get(_get(u, 'output_tokens_details'), 'thinking_tokens')))
        if u is None or _get(u, 'input_tokens') is None or _get(u, 'output_tokens') is None:
            usage = None
        extra_fields = {k: v for k, v in (('reasoning', '\n\n'.join((t for t in thoughts if t))), ('reasoning_details', details)) if v}
        return _reply(r.id, _get(r, 'model'), 'Anthropic', ''.join(texts) or None, calls, FINISH.get(_get(r, 'stop_reason'), 'stop'), usage, extra_fields)
