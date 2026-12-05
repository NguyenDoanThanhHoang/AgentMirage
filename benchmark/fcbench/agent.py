from __future__ import annotations
import json
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from PIL import Image
from .images import encode
from .prompts import MAX_TOOL_CALLS, parse_output
from .tools import SCHEMAS, SEARCH_TOOLS, FatalToolError, ToolBox
from .budget import BudgetStop, valid_cost
from .promptcache import CacheNotObserved, prefix_key, system_content
OPENROUTER_BASE = 'https://openrouter.ai/api/v1'
BUDGET_NOTICE = 'You have used all {n} permitted tool calls. Give your final answer now, in the required Output Format, using the evidence you already have.'
ONE_CALL_DECLINED = 'not executed: one tool call per message. Your first call in this message was executed; call this one in your next message if you still need it, using the result you just received.'
BUDGET_REFUSAL = 'tool call budget exhausted'
SEARCH_BUDGET_REFUSAL = 'not executed: the search budget is spent — no more web_search or image_search calls in this run. Use the other tools, or give your final answer now in the required Output Format.'
UNSERVED_REPLIES = frozenset({ONE_CALL_DECLINED, BUDGET_REFUSAL, SEARCH_BUDGET_REFUSAL})
BUDGET_STATUS = '\n\n[Budget: tool calls remaining {calls}/{max_calls}]'
BUDGET_STATUS_SEARCH = '\n\n[Budget: tool calls remaining {calls}/{max_calls}; search calls remaining {searches}/{max_searches}]'
ANSWER_NUDGE = "Your last message has no 'Answer:' line. Continue the task: call tools if you need more evidence, or give your final answer now in the required Output Format."
ANSWER_NUDGE_NO_TOOLS = "Your last message has no 'Answer:' line. Give your final answer now in the required Output Format."

@dataclass
class RunResult:
    text: str
    messages: list
    tool_calls: list
    n_tool_calls: int
    stop_reason: str
    usage: dict = field(default_factory=dict)
    cost: float | None = None
    error: str | None = None
    seconds: float = 0.0
    api_seconds: float = 0.0
    nudges: int = 0
    finish_reason: str | None = None
    extra_calls_declined: int = 0
    search_used: int = 0
    search_refused: int = 0
    search_exhausted: bool = False
    model_calls: list[dict] = field(default_factory=list)
    billing_error: str | None = None
    cache_error: str | None = None

def make_client(api_key: str | None=None, api: str='openrouter', model: str | None=None, provider: dict | None=None):
    from .providers import make_client as provider_client
    return provider_client(api, model=model, provider=provider, api_key=api_key)

def _reasoning_fields(msg) -> dict:
    extra = getattr(msg, 'model_extra', None) or {}
    out = {}
    for k in ('reasoning', 'reasoning_details'):
        v = extra.get(k)
        if v:
            out[k] = v
    return out

def _reasoning_tokens(usage) -> int:
    d = getattr(usage, 'completion_tokens_details', None)
    return int(getattr(d, 'reasoning_tokens', 0) or 0) if d else 0

def _cache_tokens(usage) -> dict:

    def get(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
    out = {}
    details = get(usage, 'prompt_tokens_details')
    for native, unified in (('cache_read_input_tokens', 'cached_tokens'), ('cache_creation_input_tokens', 'cache_write_tokens')):
        value = get(usage, native)
        if value is None:
            value = get(details, unified)
        if value is not None:
            try:
                count = int(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if isinstance(value, bool) or count < 0 or (isinstance(value, float) and count != value):
                continue
            out[native] = count
    return out

def _content(text: str, images: list[tuple[str, Image.Image]] | None=None) -> list:
    out = [{'type': 'text', 'text': text}]
    for _, im in images or []:
        out.append({'type': 'image_url', 'image_url': {'url': encode(im)}})
    return out
FATAL_STATUS = {401, 402, 403, 404}
ROW_STATUS = {400, 413, 422}

class FatalAPIError(RuntimeError):
    partial = None
    billing_error = None

class ContentRefusalError(RuntimeError):
    pass

def is_content_refusal(value) -> bool:
    text = str(value).lower()
    return 'requires moderation' in text and 'flagged' in text or ('moderation' in text and 'no credits were charged' in text)

def _status_of(exc):
    return getattr(exc, 'status_code', None) or getattr(getattr(exc, 'response', None), 'status_code', None)

def _price_reply(client, reply) -> None:
    pricer = getattr(client, 'pricer', None)
    usage = getattr(reply, 'usage', None)
    if pricer is None or usage is None or valid_cost(getattr(usage, 'cost', None)):
        return
    if getattr(usage, 'prompt_tokens', None) is None and getattr(usage, 'completion_tokens', None) is None:
        return
    usage.cost = pricer(usage)
    reply.cost_source = 'price_table'

def classify_api_error(exc) -> str:
    status = getattr(exc, 'status_code', None) or getattr(getattr(exc, 'response', None), 'status_code', None)
    if status == 403 and is_content_refusal(getattr(exc, 'body', None) or str(exc)):
        return 'refusal'
    if status in FATAL_STATUS:
        return 'fatal'
    if status in ROW_STATUS:
        return 'row'
    return 'transient'

class ResponseAPIError(RuntimeError):

    def __init__(self, detail: dict):
        self.detail = detail
        self.status_code = detail.get('code')
        super().__init__(f"{self.status_code or 'invalid_response'}: {detail['message']}")

def _response_error(reply) -> ResponseAPIError | None:
    error = getattr(reply, 'error', None)
    choices = getattr(reply, 'choices', None) or []
    if error:
        if hasattr(error, 'model_dump'):
            error = error.model_dump()
        if not isinstance(error, dict):
            error = {'message': str(error)}
        code = error.get('code')
        try:
            code = int(code) if code is not None else None
        except (TypeError, ValueError):
            code = None
        metadata = error.get('metadata') or {}
        return ResponseAPIError({'code': code, 'message': str(error.get('message') or 'provider returned an error'), 'error_type': metadata.get('error_type') if isinstance(metadata, dict) else None})
    if not choices or getattr(choices[0], 'message', None) is None:
        return ResponseAPIError({'code': None, 'message': 'response has no completion message'})
    return None

def _completion(client, model, messages, temperature, max_tokens, retries=4, tool_choice='auto', provider=None, tools=SCHEMAS, reasoning=None, parallel_tool_calls=None, on_reply=None, prompt_cache='off', budget=None, cache_startup=None, on_request=None):
    extra = {'usage': {'include': True}}
    if provider:
        extra['provider'] = provider
    if reasoning:
        extra['reasoning'] = reasoning
    if prompt_cache == 'anthropic_auto':
        extra['cache_control'] = {'type': 'ephemeral'}
    startup = cache_startup if prompt_cache == 'anthropic_auto' else None
    key = prefix_key(model, messages, tools, provider, reasoning, temperature, max_tokens) if startup is not None else None

    def abort_startup():
        if budget is not None and (not budget.snapshot()['stop_reason']):
            budget.stop('completion failed before the cache startup barrier could be released')
    last = None
    for attempt in range(retries):
        try:
            barrier = startup.attempt(key, stopped=(lambda: budget.snapshot()['stop_reason']) if budget else None, on_error=abort_startup) if startup is not None else nullcontext(None)
            with barrier as successful_response:
                ticket = budget.reserve('model') if budget is not None else None
                try:
                    kw = {} if tools is None else {'tools': tools, 'tool_choice': tool_choice}
                    if temperature is not None:
                        kw['temperature'] = temperature
                    if tools is not None and parallel_tool_calls is not None:
                        kw['parallel_tool_calls'] = parallel_tool_calls
                    request_client = client.with_options(max_retries=0) if budget is not None and hasattr(client, 'with_options') else client
                    completions = request_client.chat.completions
                    raw_api = getattr(completions, 'with_raw_response', None)
                    if on_request is not None:
                        on_request({'model': model, 'messages': messages, 'max_tokens': max_tokens, 'extra_body': extra, **kw})
                    response = (raw_api or completions).create(model=model, messages=messages, max_tokens=max_tokens, extra_body=extra, **kw)
                    reply = response.parse() if raw_api is not None else response
                    if raw_api is not None:
                        if not getattr(reply, 'id', None):
                            reply.id = response.headers.get('x-generation-id')
                        reply.response_http_status = response.status_code
                    _price_reply(client, reply)
                except Exception as e:
                    last = e
                    if budget is not None:
                        status = _status_of(e)
                        if status is not None and 400 <= status < 500 and (status != 408):
                            budget.settle(ticket, 0.0)
                        else:
                            budget.settle_at_reserve(ticket)
                        if classify_api_error(e) == 'fatal':
                            budget.stop(f'fatal provider error: {e}')
                else:
                    if on_reply is not None:
                        on_reply(reply)
                    usage = getattr(reply, 'usage', None)
                    if budget is not None:
                        outage = usage is None and bool(getattr(reply, 'error', None))
                        budget.settle(ticket, 0.0 if outage else getattr(usage, 'cost', None), generation_id=getattr(reply, 'id', None))
                    last = _response_error(reply)
                    if last is None:
                        if successful_response is not None and valid_cost(getattr(usage, 'cost', None)):
                            try:
                                successful_response(_cache_tokens(usage))
                            except CacheNotObserved as e:
                                e.reply = reply
                                if budget is not None:
                                    budget.stop(str(e))
                                raise
                        return reply
                    if budget is not None and classify_api_error(last) == 'fatal':
                        budget.stop(f'fatal provider error: {last}')
                    if usage is not None and (not valid_cost(getattr(usage, 'cost', None))):
                        raise FatalAPIError(f'{last}; response cost is unknown; reconcile before resuming') from last
        except BudgetStop as e:
            raise FatalAPIError(f'budget: {e}') from e
        kind = classify_api_error(last)
        if kind == 'refusal':
            raise ContentRefusalError(str(last)) from last
        if kind == 'fatal':
            if budget is not None:
                budget.stop(f'fatal provider error: {last}')
            raise FatalAPIError(f'{type(last).__name__}: {last}') from last
        if kind == 'row' or attempt == retries - 1:
            break
        time.sleep(2 ** attempt * 2)
    raise last

def run(client, model: str, system: str, user: str, image: Image.Image, toolbox: ToolBox, image_id: str='input_image', max_tool_calls: int=MAX_TOOL_CALLS, temperature: float=0.0, max_tokens: int=2000, provider: dict | None=None, reasoning: dict | None=None, tool_protocol: str='one_per_turn', on_message=None, observe_images: bool=True, max_search_calls: int | None=None, budget_notice: bool=False, prompt_cache: str='off', budget=None, cache_startup=None, action_policy=None, strict_events: bool=False, on_request=None) -> RunResult:
    t0 = time.time()
    toolbox.registry.seed(image_id, image, origin='dataset:input_image')

    def emit(m):
        if on_message is not None:
            try:
                on_message(m)
            except Exception:
                if strict_events:
                    raise
                pass
    messages = [{'role': 'system', 'content': system_content(system, prompt_cache)}, {'role': 'user', 'content': _content(user, [(image_id, image)])}]
    emit(messages[0])
    emit(messages[1])
    used = 0
    usage_total = {'prompt_tokens': 0, 'completion_tokens': 0, 'reasoning_tokens': 0}
    cost_total = 0.0
    api_s = 0.0
    stop = 'answered'
    nudged = False
    one_per_turn = tool_protocol == 'one_per_turn'
    declined = 0
    search_used = 0
    search_refused = 0
    model_calls = []

    def record_reply(reply):
        nonlocal cost_total
        usage = getattr(reply, 'usage', None)
        choices = getattr(reply, 'choices', None) or []
        error = _response_error(reply)
        model_calls.append({'id': getattr(reply, 'id', None), 'model': getattr(reply, 'model', None), 'provider': getattr(reply, 'provider', None), 'finish_reason': getattr(choices[0], 'finish_reason', None) if choices else None, 'prompt_tokens': getattr(usage, 'prompt_tokens', None), 'completion_tokens': getattr(usage, 'completion_tokens', None), 'reasoning_tokens': _reasoning_tokens(usage) if usage is not None else None, **(_cache_tokens(usage) if usage is not None else {}), 'cost': float(usage.cost) if valid_cost(getattr(usage, 'cost', None)) else None, **({'cost_source': reply.cost_source} if getattr(reply, 'cost_source', None) else {}), **({'http_status': reply.response_http_status} if hasattr(reply, 'response_http_status') else {}), **({'error': error.detail} if error else {})})
        if usage is not None:
            usage_total['prompt_tokens'] += getattr(usage, 'prompt_tokens', 0) or 0
            usage_total['completion_tokens'] += getattr(usage, 'completion_tokens', 0) or 0
            usage_total['reasoning_tokens'] += _reasoning_tokens(usage)
            for key, value in _cache_tokens(usage).items():
                usage_total[key] = usage_total.get(key, 0) + value
            if valid_cost(getattr(usage, 'cost', None)):
                cost_total += float(usage.cost)

    def acct() -> dict:
        return {'search_used': search_used, 'search_refused': search_refused, 'model_calls': model_calls, 'search_exhausted': max_search_calls is not None and search_used >= max_search_calls}

    def stop_if_unmetered(reply, text, finish, calls=(), forced=False, cache_error=None):
        known = valid_cost(getattr(getattr(reply, 'usage', None), 'cost', None))
        if known and cache_error is None:
            return
        reason = cache_error or 'response cost is unknown; recorded cost is a known subtotal; reconcile before resuming'
        exc = FatalAPIError(reason)
        stop = 'api_error' if calls else 'budget_exhausted' if forced else 'answered'
        if not calls and finish == 'length' and (not text.strip()):
            stop = 'truncated'
        exc.partial = RunResult(text, messages, toolbox.calls, used, stop, usage_total, cost_total, f'fatal: {reason}' if calls else None, time.time() - t0, api_seconds=api_s, nudges=int(nudged), finish_reason=finish, extra_calls_declined=declined, billing_error=None if known else reason, cache_error=cache_error, **acct())
        raise exc

    def status_line() -> str:
        if not budget_notice:
            return ''
        if max_search_calls is None:
            return BUDGET_STATUS.format(calls=max_tool_calls - used, max_calls=max_tool_calls)
        return BUDGET_STATUS_SEARCH.format(calls=max_tool_calls - used, max_calls=max_tool_calls, searches=max_search_calls - search_used, max_searches=max_search_calls)
    while True:
        request_tools, request_choice = (toolbox.schemas or None, 'auto')
        if action_policy is not None:
            request_tools, request_choice = action_policy.request(request_tools)
        t_api = time.time()
        cache_error = None
        try:
            try:
                r = _completion(client, model, messages, temperature, max_tokens, provider=provider, tools=request_tools, tool_choice=request_choice, reasoning=reasoning, parallel_tool_calls=False if one_per_turn else None, prompt_cache=prompt_cache, budget=budget, cache_startup=cache_startup, on_reply=record_reply, on_request=on_request)
            finally:
                api_s += time.time() - t_api
        except CacheNotObserved as e:
            r, cache_error = (e.reply, str(e))
        except ContentRefusalError as e:
            return RunResult('', messages, toolbox.calls, used, 'refused', usage_total, cost_total, f'content_refusal: {e}', time.time() - t0, api_seconds=api_s, nudges=int(nudged), extra_calls_declined=declined, **acct())
        except FatalAPIError as e:
            e.partial = RunResult('', messages, toolbox.calls, used, 'api_error', usage_total, cost_total, f'fatal: {type(e).__name__}: {e}', time.time() - t0, api_seconds=api_s, nudges=int(nudged), extra_calls_declined=declined, billing_error=getattr(e, 'billing_error', None), **acct())
            raise
        except Exception as e:
            return RunResult('', messages, toolbox.calls, used, 'api_error', usage_total, cost_total, f'{type(e).__name__}: {e}', time.time() - t0, api_seconds=api_s, nudges=int(nudged), extra_calls_declined=declined, **acct())
        msg = r.choices[0].message
        finish = getattr(r.choices[0], 'finish_reason', None)
        calls = list(msg.tool_calls or [])
        messages.append({'role': 'assistant', 'content': msg.content, **_reasoning_fields(msg), **({'tool_calls': [{'id': c.id, 'type': 'function', 'function': {'name': c.function.name, 'arguments': c.function.arguments}} for c in calls]} if calls else {})})
        emit(messages[-1])
        stop_if_unmetered(r, msg.content or '', finish, calls, cache_error=cache_error)
        if action_policy is not None:
            try:
                action_policy.validate(calls)
            except ValueError as e:
                return RunResult(msg.content or '', messages, toolbox.calls, used, 'protocol_error', usage_total, cost_total, str(e), time.time() - t0, api_seconds=api_s, nudges=int(nudged), finish_reason=finish, extra_calls_declined=declined, **acct())
        if not calls:
            if not nudged and used < max_tool_calls and (parse_output(msg.content or '')['answer'] is None):
                nudged = True
                messages.append({'role': 'user', 'content': ANSWER_NUDGE if toolbox.schemas else ANSWER_NUDGE_NO_TOOLS})
                emit(messages[-1])
                continue
            if finish == 'length' and (not (msg.content or '').strip()):
                stop = 'truncated'
            return RunResult(msg.content or '', messages, toolbox.calls, used, stop, usage_total, cost_total, None, time.time() - t0, api_seconds=api_s, nudges=int(nudged), finish_reason=finish, extra_calls_declined=declined, **acct())
        extra_calls = calls[1:] if one_per_turn and len(calls) > 1 else []
        if extra_calls:
            declined += len(extra_calls)
            calls = calls[:1]
        attachments: list[tuple[str, Image.Image]] = []
        for c in calls:
            if used >= max_tool_calls:
                messages.append({'role': 'tool', 'tool_call_id': c.id, 'content': BUDGET_REFUSAL})
                emit(messages[-1])
                continue
            used += 1
            name = c.function.name
            is_search = toolbox.aliases.get(name, name) in SEARCH_TOOLS
            if is_search and max_search_calls is not None and (search_used >= max_search_calls):
                search_refused += 1
                messages.append({'role': 'tool', 'tool_call_id': c.id, 'content': SEARCH_BUDGET_REFUSAL})
                emit(messages[-1])
                continue
            try:
                args = json.loads(c.function.arguments or '{}')
            except json.JSONDecodeError as e:
                messages.append({'role': 'tool', 'tool_call_id': c.id, 'content': f'could not parse arguments: {e}'})
                emit(messages[-1])
                continue
            try:
                res = action_policy.invoke(toolbox, name, args) if action_policy is not None else toolbox.invoke(name, args)
            except FatalToolError as e:
                err = FatalAPIError(f'tool backend: {e}')
                err.partial = RunResult('', messages, toolbox.calls, used, 'api_error', usage_total, cost_total, f'fatal: FatalToolError: {e}', time.time() - t0, api_seconds=api_s, nudges=int(nudged), extra_calls_declined=declined, billing_error=getattr(e, 'billing_error', None), **acct())
                raise err from e
            if is_search:
                search_used += 1
            messages.append({'role': 'tool', 'tool_call_id': c.id, 'content': res.text + status_line()})
            emit(messages[-1])
            attachments.extend(res.images)
        for c in extra_calls:
            messages.append({'role': 'tool', 'tool_call_id': c.id, 'content': ONE_CALL_DECLINED})
            emit(messages[-1])
        if attachments:
            ids = ', '.join((i for i, _ in attachments))
            note = f'Images returned by the tool calls above ({ids}). Before your next action, state what you observe in each of these images that bears on the task — cite the image_id with each observation.' if observe_images else f'Images returned by the tool calls above: {ids}'
            messages.append({'role': 'user', 'content': _content(note, attachments)})
            emit(messages[-1])
        if used >= max_tool_calls:
            messages.append({'role': 'user', 'content': BUDGET_NOTICE.format(n=max_tool_calls)})
            t_api = time.time()
            cache_error = None
            try:
                try:
                    r = _completion(client, model, messages, temperature, max_tokens, tool_choice='none', provider=provider, reasoning=reasoning, prompt_cache=prompt_cache, budget=budget, cache_startup=cache_startup, tools=toolbox.schemas or None, on_reply=record_reply, on_request=on_request)
                finally:
                    api_s += time.time() - t_api
            except CacheNotObserved as e:
                r, cache_error = (e.reply, str(e))
            except ContentRefusalError as e:
                return RunResult('', messages, toolbox.calls, used, 'refused', usage_total, cost_total, f'content_refusal: {e}', time.time() - t0, api_seconds=api_s, nudges=int(nudged), extra_calls_declined=declined, **acct())
            except FatalAPIError as e:
                e.partial = RunResult('', messages, toolbox.calls, used, 'api_error', usage_total, cost_total, f'fatal: {type(e).__name__}: {e}', time.time() - t0, api_seconds=api_s, nudges=int(nudged), extra_calls_declined=declined, billing_error=getattr(e, 'billing_error', None), **acct())
                raise
            except Exception as e:
                return RunResult('', messages, toolbox.calls, used, 'api_error', usage_total, cost_total, f'{type(e).__name__}: {e}', time.time() - t0, api_seconds=api_s, nudges=int(nudged), extra_calls_declined=declined, **acct())
            final_msg = r.choices[0].message
            final = final_msg.content or ''
            messages.append({'role': 'assistant', 'content': final, **_reasoning_fields(final_msg)})
            emit(messages[-1])
            fin = getattr(r.choices[0], 'finish_reason', None)
            stop_if_unmetered(r, final, fin, final_msg.tool_calls or (), forced=True, cache_error=cache_error)
            stop = 'budget_exhausted'
            if fin == 'length' and (not final.strip()):
                stop = 'truncated'
            return RunResult(final, messages, toolbox.calls, used, stop, usage_total, cost_total, None, time.time() - t0, api_seconds=api_s, nudges=int(nudged), finish_reason=fin, extra_calls_declined=declined, **acct())
