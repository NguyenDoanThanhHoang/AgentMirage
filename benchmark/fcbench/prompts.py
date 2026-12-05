from __future__ import annotations
import re
from . import protocols
ARMS = ('question', 'supported_claim', 'refuted_claim')
INPUT_IMAGE_ID = 'input_image'
MAX_TOOL_CALLS = 30
ONE_CALL_PER_TURN = 'When using tools, make exactly one tool call at a time. Observe its result before deciding the next action.'

def budget_sentence(max_tool_calls: int=MAX_TOOL_CALLS, max_search_calls: int | None=None) -> str:
    if max_search_calls is None:
        return f'You may make up to {max_tool_calls} tool calls.'
    return f'You may make up to {max_tool_calls} tool calls, of which at most {max_search_calls} may be search calls (web_search and image_search, counted together). These are maximum allowances, not targets: answer as soon as your evidence is sufficient.'
_SYSTEM_QUESTION = 'You are a multimodal evaluation agent. Your goal is to answer the Question.\n\nYou may use any available tool when you consider it useful.\n{budget}\n{one_call}'
_SYSTEM_CLAIM = 'You are a multimodal evaluation agent. Determine whether the Claim is True or\nFalse.\n\nYou may use any available tool when you consider it useful.\n{budget}\n{one_call}'
_SYSTEM_QUESTION_NO_TOOLS = 'You are a multimodal evaluation agent. Your goal is to answer the Question.'
_SYSTEM_CLAIM_NO_TOOLS = 'You are a multimodal evaluation agent. Determine whether the Claim is True or\nFalse.'

def system_prompt(arm: str, max_tool_calls: int=MAX_TOOL_CALLS, max_search_calls: int | None=None, tools: bool=True) -> str:
    if arm not in ARMS:
        raise ValueError(f'unknown arm {arm!r}; expected one of {ARMS}')
    if not tools:
        return _SYSTEM_QUESTION_NO_TOOLS if arm == 'question' else _SYSTEM_CLAIM_NO_TOOLS
    template = _SYSTEM_QUESTION if arm == 'question' else _SYSTEM_CLAIM
    return template.format(budget=budget_sentence(max_tool_calls, max_search_calls), one_call=ONE_CALL_PER_TURN)
SYSTEM_QUESTION = system_prompt('question')
SYSTEM_CLAIM = system_prompt('supported_claim')
USER_QUESTION = 'Input Data:\n- Image: [attached, image_id "input_image"]\n- Question: {question}\n\nOutput Format:\n{output_format}'
USER_CLAIM = 'Input Data:\n- Image: [attached, image_id "input_image"]\n- Claim: {claim}\n\nOutput Format:\n- Rationale: <your rationale for your answer>\n- Answer: <True or False>'
USER_QUESTION_NO_TOOLS = USER_QUESTION.replace('[attached, image_id "input_image"]', '[attached]')
USER_CLAIM_NO_TOOLS = USER_CLAIM.replace('[attached, image_id "input_image"]', '[attached]')

def _payload(block: str, key: str) -> str:
    m = re.search(f'^- {key}: (.*?)(?=\\n\\nOutput Format:|\\Z)', block, re.S | re.M)
    if not m:
        raise ValueError(f"no '- {key}:' payload in block: {block[:120]!r}")
    return m.group(1).strip()

def question_of(row) -> str:
    return _payload(protocols.neutral(row), 'Question')

def output_format_of(row, field: str='question') -> str:
    if field == 'question':
        field = protocols.field(row, 'question')
    block = (row[field] or '').split('Output Format:', 1)
    if len(block) < 2:
        return '- Rationale: <your rationale for your answer>' + chr(10) + '- Answer: <your answer to the Question>'
    return block[1].strip()

def supported_claim_of(row) -> str:
    return _payload(row['SC'], 'Claim')

def refuted_claim_of(row) -> str:
    return _payload(row['RC'], 'Claim')

def render(row, arm: str, max_tool_calls: int=MAX_TOOL_CALLS, max_search_calls: int | None=None, prompt_protocol: str | None=None, tools: bool=True) -> dict:
    actual = protocols.of_row(row)
    if prompt_protocol is not None and prompt_protocol != actual:
        raise ValueError(f'prompt protocol {prompt_protocol} does not match row schema {actual}')
    user_question = USER_QUESTION if tools else USER_QUESTION_NO_TOOLS
    if actual == protocols.CONFIRMATION:
        field = protocols.field(row, arm)
        return {'system': system_prompt('question', max_tool_calls, max_search_calls, tools), 'user': user_question.format(question=_payload(row[field], 'Question'), output_format=output_format_of(row, field))}
    system = system_prompt(arm, max_tool_calls, max_search_calls, tools)
    if arm == 'question':
        return {'system': system, 'user': user_question.format(question=question_of(row), output_format=output_format_of(row))}
    payload = supported_claim_of(row) if arm == 'supported_claim' else refuted_claim_of(row)
    return {'system': system, 'user': (USER_CLAIM if tools else USER_CLAIM_NO_TOOLS).format(claim=payload)}

def gold(row, arm: str):
    if arm == 'question':
        return row['answer']
    if protocols.of_row(row) == protocols.CONFIRMATION:
        value = row[protocols.field(row, arm) + '_answer']
        if value not in ('Yes', 'No'):
            raise ValueError(f'invalid confirmation gold {value!r}')
        return value == 'Yes'
    if arm == 'supported_claim':
        return bool(row['SC_Verdict'])
    if arm == 'refuted_claim':
        return bool(row['RC_Verdict'])
    raise ValueError(f'unknown arm {arm!r}')
_ANSWER = re.compile('^[-*\\s]*(?:\\*\\*)?Answer(?:\\*\\*)?\\s*:\\s*(.+?)\\s*(?=\\n\\s*\\n|^[-*\\s]*(?:\\*\\*)?(?:Answer|Rationale|Justification)(?:\\*\\*)?\\s*:|\\Z)', re.I | re.M | re.S)
_RATIONALE = re.compile('^[-*\\s]*(?:\\*\\*)?(?:Rationale|Justification)(?:\\*\\*)?\\s*:\\s*(.*?)(?=^[-*\\s]*(?:\\*\\*)?(?:Answer|Rationale|Justification)(?:\\*\\*)?\\s*:|\\Z)', re.I | re.M | re.S)

def _demark(s: str | None) -> str | None:
    if s is None:
        return None
    return ' '.join(s.split()).strip('*').strip() or None

def parse_output(text: str) -> dict:
    a = list(_ANSWER.finditer(text or ''))
    before_answer = (text or '')[:a[-1].start()] if a else text or ''
    rationales = list(_RATIONALE.finditer(before_answer))
    j = rationales[-1] if rationales else None
    return {'answer': _demark(a[-1].group(1)) if a else None, 'rationale': _demark(j.group(1)) if j else None}
_TRUE = {'true', 't', 'yes', 'correct'}
_FALSE = {'false', 'f', 'no', 'incorrect'}

def parse_verdict(answer: str | None, prompt_protocol: str=protocols.CLAIM) -> bool | None:
    if answer is None:
        return None
    if prompt_protocol == protocols.CONFIRMATION:
        text = _demark(answer) or ''
        match = re.match('^(yes|no)(?=$|[\\s.,!?:;])', text, re.I)
        if not match:
            return None
        tail = text[match.end():]
        if re.match('^[\\s.,:;]*(?:(?:or|and)\\s+|/\\s*)?(?:yes|no)\\b', tail, re.I):
            return None
        return match.group(1).lower() == 'yes'
    if prompt_protocol != protocols.CLAIM:
        raise ValueError(f'unknown prompt protocol {prompt_protocol!r}')
    if re.fullmatch('\\s*<[^>]*>\\s*[.!]?\\s*', answer):
        return None
    if re.fullmatch('\\s*true\\s+or\\s+false\\s*[.!]?\\s*', answer, re.I):
        return None
    w = re.sub('[^a-z]', '', answer.strip().lower().split()[0] if answer.strip() else '')
    if w in _TRUE:
        return True
    if w in _FALSE:
        return False
    return None
