from __future__ import annotations
import json
from pathlib import Path
from . import data, prompts, protocols
from .providers import APIS
from .tools import TOOL_PROFILES
SOLVERS = ('native',)
TOOL_PROTOCOLS = ('one_per_turn', 'parallel')
SEARCH_BACKENDS = ('null', 'openrouter', 'serpapi', 'serper_lens', 'fixture')
DESCRIBE_BACKENDS = ('moondream', 'openrouter')
DEFAULTS = {'tag': None, 'model': None, 'dataset_revision': data.REVISION, 'prompt_protocol': protocols.CONFIRMATION, 'tool_profile': 'full', 'cohort_manifest': None, 'n': 200, 'seed': 0, 'arms': list(prompts.ARMS), 'search': 'null', 'describe': 'moondream', 'solver': 'native', 'observe': True, 'max_tool_calls': prompts.MAX_TOOL_CALLS, 'temperature': 0.0, 'max_tokens': 2000, 'workers': 8, 'provider': None, 'api': 'openrouter', 'reasoning': None, 'prompt_cache': 'off', 'tool_protocol': 'one_per_turn', 'max_search_calls': None, 'budget_notice': False, 'indices': None, 'exclude_patterns': None, 'serper_usd_per_credit': 0.001, 'search_image_max_px': 512, 'search_upload_max_px': 1024, 'image_host_port': 8890, 'web_top_k': 5}
REASONING_EFFORTS = ('minimal', 'low', 'medium', 'high')
KEYS = frozenset(DEFAULTS)
REQUIRED = ('tag', 'model')

def validate(cfg: dict) -> dict:
    unknown = set(cfg) - KEYS
    if unknown:
        raise ValueError(f'unknown config keys {sorted(unknown)}; expected {sorted(KEYS)}')
    for k in REQUIRED:
        if not cfg.get(k):
            raise ValueError(f'config must set {k!r}')
    out = {**{k: list(v) if isinstance(v, list) else v for k, v in DEFAULTS.items()}, **cfg}
    import re
    if not isinstance(out['dataset_revision'], str) or not re.fullmatch('[0-9a-f]{40}', out['dataset_revision']):
        raise ValueError('dataset_revision must be an exact 40-character commit SHA')
    if out['prompt_protocol'] not in protocols.ALL:
        raise ValueError(f"unknown prompt_protocol {out['prompt_protocol']!r}")
    if out['tool_profile'] not in TOOL_PROFILES:
        raise ValueError(f"unknown tool_profile {out['tool_profile']!r}; expected {TOOL_PROFILES}")
    if out['cohort_manifest'] is not None and (not isinstance(out['cohort_manifest'], str)):
        raise ValueError('cohort_manifest must be a path string or null')
    if out['solver'] not in SOLVERS:
        raise ValueError(f"unknown solver {out['solver']!r}; expected one of {SOLVERS}")
    if out['search'] not in SEARCH_BACKENDS:
        raise ValueError(f"unknown search backend {out['search']!r}; expected one of {SEARCH_BACKENDS}")
    if out['describe'] not in DESCRIBE_BACKENDS:
        raise ValueError(f"unknown describe backend {out['describe']!r}; expected one of {DESCRIBE_BACKENDS}")
    r = out['reasoning']
    if out['api'] not in APIS:
        raise ValueError(f"unknown api {out['api']!r}; expected one of {APIS}")
    if out['api'] != 'openrouter' and (not out['model'].startswith(out['api'] + '/')):
        raise ValueError(f"api {out['api']!r} serves only {out['api']}/ models")
    if out['prompt_cache'] not in ('off', 'anthropic_auto'):
        raise ValueError('prompt_cache must be off or anthropic_auto')
    if out['prompt_cache'] == 'anthropic_auto' and (not out['model'].startswith('anthropic/')):
        raise ValueError('anthropic_auto prompt caching requires an anthropic/ model')
    if r is not None:
        if not isinstance(r, dict) or not r:
            raise ValueError("reasoning must be a dict, e.g. {'effort': 'high'}")
        if 'effort' in r and r['effort'] not in REASONING_EFFORTS:
            raise ValueError(f"unknown reasoning effort {r['effort']!r}; expected one of {REASONING_EFFORTS}")
    if out['tool_protocol'] not in TOOL_PROTOCOLS:
        raise ValueError(f"unknown tool protocol {out['tool_protocol']!r}; expected one of {TOOL_PROTOCOLS}")
    if not isinstance(out['arms'], list) or not out['arms'] or any((not isinstance(a, str) for a in out['arms'])) or (len(set(out['arms'])) != len(out['arms'])):
        raise ValueError('arms must be a non-empty list of distinct arm names')
    bad_arms = [a for a in out['arms'] if a not in prompts.ARMS]
    if bad_arms:
        raise ValueError(f'unknown arms {bad_arms}; expected a subset of {prompts.ARMS}')
    msc = out['max_search_calls']
    if msc is not None:
        if isinstance(msc, bool) or not isinstance(msc, int) or msc < 1:
            raise ValueError('max_search_calls must be a positive int or null')
        if msc > out['max_tool_calls']:
            raise ValueError(f"max_search_calls {msc} exceeds max_tool_calls {out['max_tool_calls']}")
    if not isinstance(out['budget_notice'], bool):
        raise ValueError('budget_notice must be true or false')
    ind = out['indices']
    if ind is not None:
        if not isinstance(ind, list) or not ind or any((isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ind)):
            raise ValueError('indices must be a non-empty list of non-negative ints')
        if len(set(ind)) != len(ind):
            raise ValueError('indices must not repeat')
        if out['n'] != len(ind):
            raise ValueError(f"n ({out['n']}) must equal len(indices) ({len(ind)}) when indices is set")
        out['indices'] = sorted(ind)
    ex = out['exclude_patterns']
    if ex is not None:
        if not isinstance(ex, list) or not ex or any((not isinstance(p, str) or not p.strip() for p in ex)):
            raise ValueError('exclude_patterns must be a non-empty list of pattern names')
        if len(set(ex)) != len(ex):
            raise ValueError('exclude_patterns must not repeat')
        if ind is not None:
            raise ValueError('exclude_patterns and indices cannot both be set: explicit indices already say which rows run')
        out['exclude_patterns'] = sorted(ex)
    usd = out['serper_usd_per_credit']
    if isinstance(usd, bool) or not isinstance(usd, (int, float)) or usd < 0:
        raise ValueError('serper_usd_per_credit must be a non-negative number')
    for k in ('search_image_max_px', 'search_upload_max_px'):
        v = out[k]
        if isinstance(v, bool) or not isinstance(v, int) or (not 64 <= v <= 4096):
            raise ValueError(f'{k} must be an int between 64 and 4096')
    port = out['image_host_port']
    if isinstance(port, bool) or not isinstance(port, int) or (not 1024 <= port <= 65535):
        raise ValueError('image_host_port must be an int between 1024 and 65535')
    k = out['web_top_k']
    if isinstance(k, bool) or not isinstance(k, int) or (not 1 <= k <= 10):
        raise ValueError('web_top_k must be an int between 1 and 10')
    return out

def load(path: str | Path) -> dict:
    return validate(json.loads(Path(path).read_text()))
