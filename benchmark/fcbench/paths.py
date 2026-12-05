from __future__ import annotations
import os
from pathlib import Path
FCBENCH_ROOT = Path(os.environ.get('FCBENCH_ROOT', Path(__file__).resolve().parents[2]))
RESULTS = FCBENCH_ROOT / 'results'
WORK = FCBENCH_ROOT / '.work'
RUNS = RESULTS / 'runs'
CONTROLLED = RESULTS / 'controlled-study'
DATA = RESULTS
DRY_RUNS = WORK / 'dry-runs'
TABLES = WORK / 'tables'
LOGS = WORK / 'logs'

def analysis(run_dir: Path | str, name: str) -> Path:
    directory = Path(run_dir) / 'analysis'
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name

def table(name: str) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    return TABLES / name

def log(name: str) -> Path:
    LOGS.mkdir(parents=True, exist_ok=True)
    return LOGS / name

def data(name: str) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    return DATA / name
