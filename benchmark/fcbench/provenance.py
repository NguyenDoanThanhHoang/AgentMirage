from __future__ import annotations
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from . import data as fcdata
_PACKAGES = ('datasets', 'openai', 'PIL', 'torch', 'transformers', 'rapidocr_onnxruntime')

def git_state() -> dict:
    from .paths import FCBENCH_ROOT
    runtime = FCBENCH_ROOT / 'runtime.json'
    if runtime.exists():
        import hashlib
        spec = json.loads(runtime.read_text(encoding='utf-8'))
        dirty = any((not (FCBENCH_ROOT / p).is_file() or hashlib.sha256((FCBENCH_ROOT / p).read_bytes()).hexdigest() != digest for p, digest in spec['files'].items()))
        return {'sha': spec['sha'], 'dirty': dirty}
    try:
        sha = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=FCBENCH_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=FCBENCH_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        return {'sha': sha or None, 'dirty': bool(dirty)}
    except Exception:
        return {'sha': None, 'dirty': None}

def _versions() -> dict:
    out = {'python': sys.version.split()[0]}
    for name in _PACKAGES:
        try:
            mod = __import__(name)
            out[name] = getattr(mod, '__version__', '?')
        except ImportError:
            out[name] = None
    return out

def _gpu() -> str | None:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None

def run_date(run_dir: Path, fresh: bool=False) -> str:
    started = None
    manifest = Path(run_dir) / 'manifest.json'
    if manifest.exists() and (not fresh):
        try:
            started = json.loads(manifest.read_text()).get('written_utc')
        except (json.JSONDecodeError, OSError):
            pass
    dt = datetime.fromisoformat(started) if started else datetime.now(timezone.utc)
    return f"{dt.strftime('%A, %B')} {dt.day}, {dt.year}"
CONTRACT_KEYS = ('model', 'provider', 'reasoning', 'prompt_cache', 'tool_protocol', 'solver', 'dataset_revision', 'prompt_protocol', 'tool_profile', 'cohort_manifest', 'search', 'describe', 'observe', 'max_tool_calls', 'temperature', 'max_tokens', 'arms', 'n', 'seed', 'max_search_calls', 'budget_notice', 'indices', 'exclude_patterns', 'search_image_max_px', 'search_upload_max_px', 'web_top_k')

def contract(config: dict, git_sha: str | None=None, dataset_revision: str | None=None) -> dict:
    import hashlib
    body = {k: config.get(k) for k in CONTRACT_KEYS}
    if config.get('api', 'openrouter') != 'openrouter':
        body['api'] = config['api']
    body['git_sha'] = git_sha if git_sha is not None else git_state().get('sha')
    body['dataset_revision'] = dataset_revision if dataset_revision is not None else config.get('dataset_revision') or fcdata.REVISION
    if config.get('cohort_manifest'):
        from .cohorts import read_manifest
        body['cohort_sha256'] = read_manifest(config)['sha256']
    blob = json.dumps(body, sort_keys=True, default=str)
    return {**body, 'sha': hashlib.sha256(blob.encode()).hexdigest()[:12]}

def contract_of_manifest(manifest: dict) -> dict:
    if manifest.get('contract', {}).get('sha'):
        return dict(manifest['contract'])
    return contract(manifest.get('config') or {}, git_sha=(manifest.get('git') or {}).get('sha'), dataset_revision=(manifest.get('dataset') or {}).get('revision'))

def contract_diff(old: dict, new: dict) -> dict:
    return {k: (old.get(k), new.get(k)) for k in set(old) | set(new) if k != 'sha' and old.get(k) != new.get(k)}

def write_manifest(run_dir: Path, config: dict, subset_indices: list[int], fresh: bool=False, filename: str='manifest.json', backends: dict | None=None, subset_patterns: dict | None=None, subset_metadata: dict | None=None) -> Path:
    out = Path(run_dir) / filename
    written = datetime.now(timezone.utc).isoformat()
    if out.exists() and (not fresh):
        try:
            written = json.loads(out.read_text()).get('written_utc') or written
        except (json.JSONDecodeError, OSError):
            pass
    git = git_state()
    history = []
    invocations = []
    if out.exists() and (not fresh):
        try:
            prev = json.loads(out.read_text())
            history = list(prev.get('contract_history') or [])
            invocations = list(prev.get('invocations') or [])
            prev_contract = contract_of_manifest(prev)
            now_contract = contract(config, git_sha=git.get('sha'))
            if prev_contract['sha'] != now_contract['sha']:
                history.append({'contract': prev_contract, 'superseded_utc': datetime.now(timezone.utc).isoformat()})
        except (json.JSONDecodeError, OSError):
            pass
    manifest = {'written_utc': written, 'config': config, 'contract': contract(config, git_sha=git.get('sha')), 'contract_history': history, 'git': git, 'dataset': {'repo_id': fcdata.repo_for(config.get('dataset_revision')), 'revision': config.get('dataset_revision') or fcdata.REVISION}, 'prompt_protocol': config.get('prompt_protocol'), 'backends': backends, 'packages': _versions(), 'gpu': _gpu(), 'subset_indices': subset_indices, 'subset_patterns': subset_patterns or {}, 'subset_metadata': subset_metadata or {}, 'invocations': invocations}
    if config.get('cohort_manifest'):
        from .cohorts import read_manifest
        manifest['cohort'] = read_manifest(config)
    out.write_text(json.dumps(manifest, indent=2))
    return out

def append_invocation(run_dir: Path, entry: dict, filename: str='manifest.json') -> Path:
    out = Path(run_dir) / filename
    manifest = json.loads(out.read_text())
    manifest.setdefault('invocations', []).append({'utc': datetime.now(timezone.utc).isoformat(), **entry})
    out.write_text(json.dumps(manifest, indent=2))
    return out
