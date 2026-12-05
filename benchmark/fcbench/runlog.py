from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
from . import prompts, protocols

def record(res, row, index: int, arm: str, model: str, solver: str, toolbox, contract_sha: str | None=None, dataset_revision: str | None=None, tool_profile: str | None=None) -> dict:
    parsed = prompts.parse_output(res.text)
    protocol = protocols.of_row(row)
    return {'written_utc': datetime.now(timezone.utc).isoformat(), 'index': index, 'pattern': row['pattern'], 'id': row['id'], 'arm': arm, 'source_arm': protocols.field(row, arm), 'prompt_protocol': protocol, 'dataset_revision': dataset_revision, 'tool_profile': tool_profile, 'category': row.get('Category'), 'subcategory': row.get('Sub_Cate'), 'model': model, 'solver': solver, 'contract_sha': contract_sha, 'tools_available': list(toolbox.available()), 'gold': prompts.gold(row, arm), 'text': res.text, **parsed, 'verdict': prompts.parse_verdict(parsed['answer'], protocol) if arm != 'question' else None, 'n_tool_calls': res.n_tool_calls, 'n_turns': sum((1 for m in res.messages if m.get('role') == 'assistant')), 'search_calls': getattr(res, 'search_used', 0), 'search_refused': getattr(res, 'search_refused', 0), 'search_exhausted': getattr(res, 'search_exhausted', False), 'tool_calls': res.tool_calls, 'stop_reason': res.stop_reason, 'usage': res.usage, 'model_calls': getattr(res, 'model_calls', []), 'cost': res.cost, **({'billing_error': res.billing_error} if getattr(res, 'billing_error', None) else {}), **({'cache_error': res.cache_error} if getattr(res, 'cache_error', None) else {}), 'backend_cost': round(sum((c.get('backend_cost') or 0 for c in res.tool_calls)), 6), 'seconds': res.seconds, 'api_seconds': round(getattr(res, 'api_seconds', 0.0), 3), 'nudges': getattr(res, 'nudges', 0), 'extra_calls_declined': getattr(res, 'extra_calls_declined', 0), 'finish_reason': getattr(res, 'finish_reason', None), 'error': res.error, **({'terminal_error': True} if res.stop_reason == 'refused' else {}), 'images': toolbox.registry.manifest(), 'messages': res.messages}

def search_calls_of(rec: dict) -> int:
    if rec.get('search_calls') is not None:
        return int(rec['search_calls'])
    from .tools import SEARCH_TOOLS
    return sum((1 for c in rec.get('tool_calls') or [] if (c.get('canonical') or c.get('name')) in SEARCH_TOOLS))

def terminal_record(rec: dict) -> bool:
    from .agent import is_content_refusal
    return rec.get('stop_reason') == 'refused' or bool(rec.get('terminal_error')) or ('403' in str(rec.get('error')) and is_content_refusal(rec.get('error')))

def require_metered_spend(path: Path | str) -> None:
    path = Path(path)
    if not path.exists():
        return
    with path.open(encoding='utf-8', errors='replace') as handle:
        for line in handle:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get('cache_error'):
                raise ValueError(f"unconfirmed prompt cache in {path} at row {rec.get('index')}, arm {rec.get('arm')}; inspect usage and resolve cache_error before resuming")
            unknown = [c for c in rec.get('model_calls') or [] if c.get('cost') is None and (not c.get('error') or c.get('prompt_tokens') is not None or c.get('completion_tokens') is not None)]
            if rec.get('billing_error') or unknown:
                ids = ', '.join((str(c.get('id') or 'no generation id') for c in unknown))
                raise ValueError(f"unreconciled model cost in {path} at row {rec.get('index')}, arm {rec.get('arm')} ({ids or rec['billing_error']}); reconcile the saved model_calls and cost, then clear billing_error before resuming; do not regenerate a saved answer to obtain its price")

def open_jsonl_append(path: Path | str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('ab+') as raw:
        size = raw.tell()
        if size:
            raw.seek(size - 1)
            if raw.read(1) != b'\n':
                raw.write(b'\n')
    return path.open('a', encoding='utf-8')

def append(run_dir: Path | str, rec: dict, filename: str='runs.jsonl') -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / filename
    with open_jsonl_append(out) as f:
        f.write(json.dumps(rec, default=str) + '\n')
    return out

def read_jsonl(path: Path | str, warn=print) -> list[dict]:
    out = []
    bad = 0
    for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    if bad and warn:
        warn(f'  skipped {bad} malformed line(s) in {Path(path).name} (interrupted write); those runs will be redone')
    return out

def read_run_records(run_dir: Path | str, warn=print) -> list[dict]:
    run_dir = Path(run_dir)
    plain = run_dir / 'runs.jsonl'
    if plain.exists():
        return read_jsonl(plain, warn=warn)
    for name in ('runs.slim.jsonl.gz', 'runs.slim.jsonl'):
        p = run_dir / name
        if not p.exists():
            continue
        if p.suffix == '.gz':
            import gzip
            text = gzip.decompress(p.read_bytes()).decode('utf-8', 'replace')
        else:
            text = p.read_text(encoding='utf-8')
        out, bad = ([], 0)
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
        if bad and warn:
            warn(f'  skipped {bad} malformed line(s) in {name}')
        return out
    raise FileNotFoundError(f'{run_dir} has no runs.jsonl and no runs.slim.jsonl[.gz]')
