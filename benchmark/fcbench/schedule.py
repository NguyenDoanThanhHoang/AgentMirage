from __future__ import annotations
from collections import defaultdict
from statistics import mean

def task_seconds(records) -> dict[str, float]:
    times = defaultdict(list)
    for r in records:
        if r.get('pattern') and isinstance(r.get('seconds'), (int, float)):
            times[r['pattern']].append(r['seconds'])
    return {task: mean(values) for task, values in times.items()}

def longest_first(rows, task_of, seconds):
    return sorted(rows, key=lambda i: -seconds.get(task_of[i], float('inf')))
