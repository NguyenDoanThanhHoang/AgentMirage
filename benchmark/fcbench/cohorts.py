from __future__ import annotations
import hashlib
import json
from pathlib import Path
from . import paths

def read_manifest(cfg: dict) -> dict:
    path = Path(cfg['cohort_manifest'])
    if not path.is_absolute():
        path = paths.FCBENCH_ROOT / path
    raw = path.read_bytes()
    content = json.loads(raw)
    if content['dataset_revision'] != cfg['dataset_revision']:
        raise ValueError('cohort dataset revision differs from config')
    if content['prompt_protocol'] != cfg['prompt_protocol'] or content['arms'] != cfg['arms']:
        raise ValueError('cohort prompt protocol or arms differ from config')
    if sorted((r['index'] for r in content['rows'])) != cfg['indices']:
        raise ValueError('cohort indices differ from config')
    canonical = json.dumps(content, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    return {'sha256': hashlib.sha256(canonical).hexdigest(), 'content': content}

def validate_dataset(cfg: dict, ds) -> None:
    from datasets import Image as HFImage
    selection = read_manifest(cfg)['content']
    raw = ds.cast_column('input_image', HFImage(decode=False))
    if 'ground_truth_image' in raw.column_names:
        raw = raw.remove_columns(['ground_truth_image'])
    for chosen in selection['rows']:
        row = raw[chosen['index']]
        if (row['pattern'], row['id']) != (chosen['task'], chosen['id']):
            raise ValueError(f"cohort source key mismatch at {chosen['index']}")
        value = row['input_image']
        content = value.get('bytes')
        if content is None:
            content = Path(value['path']).read_bytes()
        if hashlib.sha256(content).hexdigest() != chosen['image_sha256']:
            raise ValueError(f"cohort image changed at {chosen['index']}")
