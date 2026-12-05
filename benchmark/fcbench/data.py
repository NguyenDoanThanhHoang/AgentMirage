from __future__ import annotations
REPO_ID = 'VietMedTeam/EvalSet'
EXP_MAIN_REPO_ID = 'VietMedTeam/Exp_Main'
MAIN_REPO_ID = 'VietMedTeam/Main'
REVISION = 'c6a3d089e602150e610cb109e68fa0b64949c37f'
EVALSET_REVISIONS = frozenset({'1dbe78607a89017b1f1f18e1442456ea54b9ebba', '916ce4d8d6b10d609e2e835b204df68d46b2f0b7', 'fea7fed3da4ae8986e355b9c9d388cd29bf60a19'})
EXP_MAIN_REVISIONS = frozenset({'6a3bec3eff7d5551b2d712c6dc6607c46dd643cb', '32892576cdb2ef2bed6d7461fd9b0777133da5bf', '9ff7c2b913d6f1ad68d5c422db8478342707af3f', 'd4c26d797dbddfe207d022e5906486e736635f94'})
MAIN_REVISION = 'df59a750455a5bb9103b254d1e417e1e5efd1236'
CLAIM_REVISION = '8ea526314d91f27ebd7a4a549913a7414e960a39'
TASK_COLUMN = 'task'
PATTERN_COLUMN = 'pattern'
SPLIT = 'train'
N_ROWS = 450
N_PATTERNS = 58
TEXT_FIELDS = ('Q', 'Q_SC', 'Q_RC', 'answer', 'rationale')
VERDICT_FIELDS = ('Q_SC_answer', 'Q_RC_answer')
OPTIONAL_FIELDS = ('ground_truth_image',)

def repo_for(revision: str | None=None) -> str:
    revision = revision or REVISION
    if revision == REVISION or revision in EVALSET_REVISIONS:
        return REPO_ID
    return EXP_MAIN_REPO_ID if revision in EXP_MAIN_REVISIONS else MAIN_REPO_ID

def load(streaming: bool=False, revision: str | None=None, local_fixes: bool=True):
    from datasets import load_dataset
    wanted = revision or REVISION
    repo = repo_for(wanted)
    ds = load_dataset(repo, split=SPLIT, revision=wanted, streaming=streaming)
    if not streaming and any((wanted not in f['filename'] for f in ds.cache_files)):
        from pathlib import Path
        from datasets import Dataset, concatenate_datasets
        candidates = {Path(f['filename']).parent.parent / wanted for f in ds.cache_files}
        exact = [p for p in candidates if (p / 'dataset_info.json').is_file()]
        if len(exact) != 1:
            raise RuntimeError(f'cached dataset does not match requested revision {wanted}; load it online first')
        import json
        info = json.loads((exact[0] / 'dataset_info.json').read_text(encoding='utf-8'))
        from datasets.naming import camelcase_to_snakecase
        name = repo.split('/')[-1]
        shards = sorted({p for stem in (name.lower(), camelcase_to_snakecase(name)) for p in exact[0].glob(f'{stem}-{SPLIT}*.arrow')})
        if not shards:
            raise RuntimeError(f'requested revision {wanted} has no cached {SPLIT} shards')
        ds = concatenate_datasets([Dataset.from_file(str(p)) for p in shards])
        if len(ds) != info['splits'][SPLIT]['num_examples']:
            raise RuntimeError(f'requested revision {wanted} has incomplete cached shards')
    if TASK_COLUMN in ds.column_names and PATTERN_COLUMN not in ds.column_names:
        ds = ds.rename_column(TASK_COLUMN, PATTERN_COLUMN)
    return apply_local_fixes(ds, wanted) if local_fixes else ds
LOCAL_FIXES = 'benchmark/spec/dataset-fixes-2026-09-13.json'

def apply_local_fixes(ds, revision: str):
    from pathlib import Path
    import json
    file = Path(__file__).resolve().parents[2] / LOCAL_FIXES
    if not file.exists() or 'rationale' not in (getattr(ds, 'column_names', None) or []):
        return ds
    spec = json.loads(file.read_text(encoding='utf-8'))
    if spec['revision'] != revision:
        return ds
    values = list(ds['rationale'])
    changed = 0
    for fix in spec['fixes']:
        if fix['field'] == 'rationale' and fix['index'] < len(values) and (values[fix['index']] == fix['current']):
            values[fix['index']] = fix['proposed']
            changed += 1
    if not changed:
        return ds
    return ds.remove_columns('rationale').add_column('rationale', values)

def patterns(ds) -> dict[str, int]:
    from collections import Counter
    return dict(sorted(Counter(ds['pattern']).items()))

def text_view(ds):
    columns = getattr(ds, 'column_names', None)
    if columns is not None:
        return ds.remove_columns([c for c in ('input_image', 'ground_truth_image') if c in columns])
    return ds

def row_metadata(row) -> dict:
    import json
    payload = set(TEXT_FIELDS) | set(VERDICT_FIELDS) | set(OPTIONAL_FIELDS)
    payload |= {'input_image', 'id', 'task', 'pattern', 'question', 'SC', 'RC', 'SC_Verdict', 'RC_Verdict'}
    metadata = {'task': row.get('task', row.get('pattern'))}
    metadata.update({k: v for k, v in row.items() if k not in payload})
    json.dumps(metadata, allow_nan=False)
    return metadata
