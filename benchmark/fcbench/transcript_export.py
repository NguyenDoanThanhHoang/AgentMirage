from __future__ import annotations
import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path

def slim_part(part: dict) -> dict:
    if part.get('type') != 'image_url':
        return part
    url = (part.get('image_url') or {}).get('url', '')
    return {'type': 'image_ref', 'sha1': hashlib.sha1(url.encode()).hexdigest()[:16], 'encoded_bytes': len(url), 'note': "image omitted for size; reconstruct from the dataset row and the run's `images` manifest / tool args"}

def slim_record(rec: dict) -> dict:
    out = dict(rec)
    msgs = []
    for m in rec.get('messages', []):
        content = m.get('content')
        if isinstance(content, list):
            m = {**m, 'content': [slim_part(part) for part in content]}
        msgs.append(m)
    out['messages'] = msgs
    return out

def write(run_dir: Path | str) -> dict:
    directory = Path(run_dir)
    source = directory / 'runs.jsonl'
    destination = directory / 'runs.slim.jsonl.gz'
    count = 0
    malformed = []
    digest = hashlib.sha256()
    descriptor, temporary = tempfile.mkstemp(prefix='.runs-export-', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(descriptor, 'wb') as raw_out:
            with source.open('rb') as src, gzip.GzipFile(fileobj=raw_out, mode='wb', filename='', mtime=0) as output:
                for number, raw in enumerate(src, 1):
                    digest.update(raw)
                    if not raw.strip():
                        continue
                    try:
                        record = json.loads(raw)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        malformed.append(number)
                        continue
                    output.write((json.dumps(slim_record(record), default=str) + '\n').encode('utf-8'))
                    count += 1
            raw_out.flush()
            os.fsync(raw_out.fileno())
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {'records': count, 'malformed_lines': malformed, 'source_sha256': digest.hexdigest(), 'source_bytes': source.stat().st_size, 'export_bytes': destination.stat().st_size, 'path': str(destination)}

def write_subset(run_dir: Path | str, subset: Path | str, out_dir: Path | str) -> dict:
    from collections import Counter
    from datetime import datetime, timezone
    from . import answer_space_audit
    run_dir, subset, out = (Path(run_dir), Path(subset), Path(out_dir))
    if any(((out / name).exists() for name in ('runs.jsonl', 'runs.slim.jsonl.gz', 'runs.slim.jsonl'))):
        raise ValueError(f'{out} already holds records; choose an empty directory')
    spec_bytes = subset.read_bytes()
    spec = json.loads(spec_bytes.decode('utf-8'))
    wanted = {(r['task'], r['id']) for r in spec['rows']}
    manifest_bytes = (run_dir / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes.decode('utf-8'))
    records, source = answer_space_audit.read_records(run_dir)
    kept = [r for r in records if (r.get('pattern'), r.get('id')) in wanted]
    arms = list(manifest.get('config', {}).get('arms') or [])
    seen = {(r['pattern'], r['id'], r['arm']) for r in kept}
    missing = sorted(([t, i, a] for t, i in wanted for a in arms if (t, i, a) not in seen))
    out.mkdir(parents=True, exist_ok=True)
    destination = out / 'runs.slim.jsonl.gz'
    with destination.open('wb') as raw_out:
        with gzip.GzipFile(fileobj=raw_out, mode='wb', filename='', mtime=0) as output:
            for record in kept:
                output.write((json.dumps(slim_record(record), default=str) + '\n').encode('utf-8'))
        raw_out.flush()
        os.fsync(raw_out.fileno())
    pattern_of = {r['index']: r['pattern'] for r in kept}
    indices = sorted(pattern_of)
    export = {'rule': 'every attempt of every row listed in the subset spec; nothing else', 'written_utc': datetime.now(timezone.utc).isoformat(), 'spec': {'path': subset.as_posix(), 'sha256': hashlib.sha256(spec_bytes).hexdigest(), 'rows': len(wanted)}, 'source': {'run': run_dir.name, 'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(), 'records_path': Path(source['path']).name, 'records_sha256': source['sha256']}, 'rows': len(indices), 'records': len(kept), 'missing_pairs': missing}
    metadata = manifest.get('subset_metadata') or {}
    (out / 'manifest.json').write_text(json.dumps({**manifest, 'written_utc': export['written_utc'], 'contract_history': [], 'invocations': [], 'subset_indices': indices, 'subset_patterns': dict(sorted(Counter(pattern_of.values()).items())), 'subset_metadata': {str(i): metadata[str(i)] for i in indices if str(i) in metadata}, 'export': export}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    sums = ''.join((f'{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n' for name in ('runs.slim.jsonl.gz', 'manifest.json')))
    (out / 'SHA256SUMS').write_text(sums, encoding='utf-8', newline='\n')
    return export
