from __future__ import annotations
from collections import Counter, defaultdict

def _largest_remainder(weights: dict, total: int) -> dict:
    s = sum(weights.values())
    if s == 0:
        return {k: 0 for k in weights}
    exact = {k: total * v / s for k, v in weights.items()}
    out = {k: int(v) for k, v in exact.items()}
    short = total - sum(out.values())
    for k in sorted(exact, key=lambda k: (-(exact[k] - out[k]), k))[:short]:
        out[k] += 1
    return out

def _even_quota(patterns: dict[str, list], n: int) -> dict[str, int]:
    capacities = {p: len(v) for p, v in patterns.items()}
    total = min(n, sum(capacities.values()))
    low, high = (0, max(capacities.values(), default=0))
    while low < high:
        level = (low + high + 1) // 2
        if sum((min(c, level) for c in capacities.values())) <= total:
            low = level
        else:
            high = level - 1
    quota = {p: min(c, low) for p, c in capacities.items()}
    remaining = total - sum(quota.values())
    for p in sorted((p for p, c in capacities.items() if quota[p] < c))[:remaining]:
        quota[p] += 1
    return quota

def stratified_indices(ds, n: int=200, seed: int=0, exclude: tuple[str, ...] | list[str]=()) -> list[int]:
    import random
    excluded = set(exclude or ())
    rng = random.Random(seed)
    by_pattern = defaultdict(list)
    for i, p in enumerate(ds['pattern']):
        by_pattern[p].append(i)
    unknown = excluded - set(by_pattern)
    if unknown:
        raise ValueError(f'exclude_patterns not in the dataset: {sorted(unknown)}')
    included = {p: v for p, v in by_pattern.items() if p not in excluded}
    quota = _even_quota(included, n)
    picked: list[int] = []
    for p in sorted(by_pattern):
        idx = list(by_pattern[p])
        k = quota.get(p, 0)
        rng.shuffle(idx)
        if p not in excluded:
            picked.extend(idx[:k])
    want = min(n, sum((len(v) for v in included.values())))
    assert len(picked) == want, f'apportioned {len(picked)} rows, wanted {want}'
    return sorted(picked)

def describe(ds, indices) -> dict:
    per = Counter((ds['pattern'][i] for i in indices))
    return {'n': len(indices), 'patterns': len(per), 'rows_per_pattern': {'min': min(per.values(), default=0), 'max': max(per.values(), default=0)}}
