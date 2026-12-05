from __future__ import annotations
import argparse
import contextlib
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from fcbench import agent, answer_space_audit, backends, config as fcconfig, data as fcdata, prompts, protocols, provenance, runlog, sampling, schedule, searchstore
from fcbench.budget import SpendBudget, BudgetedBackend, quoted_model_reserve, backend_reserve
from fcbench.promptcache import CacheStartup
from collections import Counter
from fcbench.images import ImageRegistry
from fcbench.paths import DRY_RUNS, RUNS, WORK
from fcbench.tools import ToolBox, schemas_for

def build_search(kind: str, run_dir: Path, cfg: dict | None=None, live: bool=True):
    if kind == 'serper_lens':
        return searchstore.build_serper_lens(run_dir, cfg or {}, live)
    if kind == 'null':
        return backends.NullSearch()
    if kind == 'fixture':
        return backends.FixtureSearch(path=WORK / 'data' / 'search_fixtures.json', miss_log=run_dir / 'search_misses.jsonl')
    if kind == 'openrouter':
        return backends.OpenRouterPluginSearch(top_k=int((cfg or {}).get('web_top_k', backends.MAX_SEARCH_HITS)), enabled=live)
    if kind == 'serpapi':
        return backends.SerpApiSearch()
    raise ValueError(f'unknown search backend {kind!r}')

def build_describe(kind: str):
    if kind == 'moondream':
        return backends.MoondreamDescriber()
    if kind == 'openrouter':
        return backends.OpenRouterDescriber()
    raise ValueError(f'unknown describe backend {kind!r}')

def build_perception(cfg: dict, dry_run: bool):
    if cfg.get('tool_profile', 'full') in ('no_perception', 'none'):
        return (None, None, None)
    return (backends.RapidOcrReader(), backends.MoondreamCounter(), None if dry_run else build_describe(cfg['describe']))

def one_run(client, cfg, ds, i, arm, search, reader, counter, describer, dry_run, run_date, contract_sha=None, budget=None, cache_startup=None):
    if budget is not None:
        budget.set_context(index=i, arm=arm)
    row = ds[i]
    rendered = prompts.render(row, arm, max_tool_calls=cfg['max_tool_calls'], max_search_calls=cfg['max_search_calls'], prompt_protocol=cfg.get('prompt_protocol'), tools=cfg.get('tool_profile', 'full') != 'none')
    box = ToolBox(registry=ImageRegistry(), search=search, read=reader, count=counter, describe=describer, today=run_date, schemas=schemas_for(cfg['search'], cfg.get('tool_profile', 'full')), web_hits=cfg['web_top_k'])
    if dry_run:
        box.registry.seed(prompts.INPUT_IMAGE_ID, row['input_image'])
        probe = box.invoke('zoom_in', {'image_id': 'input_image', 'box': [0.25, 0.25, 0.5, 0.5]})
        return {'index': i, 'pattern': row['pattern'], 'id': row['id'], 'arm': arm, 'source_arm': protocols.field(row, arm), 'prompt_protocol': protocols.of_row(row), 'tool_profile': cfg.get('tool_profile', 'full'), 'tools_available': list(box.available()), 'system': rendered['system'], 'user': rendered['user'], 'gold': prompts.gold(row, arm), 'dry_run_tool_probe': probe.text, 'input_image_size': list(row['input_image'].size)}
    try:
        res = agent.run(client, cfg['model'], rendered['system'], rendered['user'], row['input_image'], box, max_tool_calls=cfg['max_tool_calls'], temperature=cfg['temperature'], max_tokens=cfg['max_tokens'], provider=cfg['provider'], reasoning=cfg['reasoning'], tool_protocol=cfg['tool_protocol'], observe_images=cfg['observe'], max_search_calls=cfg['max_search_calls'], budget_notice=cfg['budget_notice'], prompt_cache=cfg.get('prompt_cache', 'off'), budget=budget, cache_startup=cache_startup)
    except agent.FatalAPIError as e:
        if getattr(e, 'partial', None) is not None:
            e.record = runlog.record(e.partial, row, i, arm, cfg['model'], cfg['solver'], box, contract_sha=contract_sha, dataset_revision=cfg.get('dataset_revision'), tool_profile=cfg.get('tool_profile', 'full'))
        raise
    return runlog.record(res, row, i, arm, cfg['model'], cfg['solver'], box, contract_sha=contract_sha, dataset_revision=cfg.get('dataset_revision'), tool_profile=cfg.get('tool_profile', 'full'))

def check_resume_contract(run_dir: Path, cfg: dict, allow: bool=False) -> None:
    manifest_path = run_dir / 'manifest.json'
    runs_path = run_dir / 'runs.jsonl'
    try:
        runlog.require_metered_spend(runs_path)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if not manifest_path.exists() or not runs_path.exists():
        return
    try:
        previous = json.loads(manifest_path.read_text())
    except json.JSONDecodeError:
        return
    n_done = sum((1 for line in runs_path.read_text().splitlines() if line.strip()))
    if not n_done:
        return
    old = provenance.contract_of_manifest(previous)
    new = provenance.contract(cfg)
    diff = provenance.contract_diff(old, new)
    if not diff:
        return
    lines = '\n'.join((f'    {k}: {o!r} -> {n!r}' for k, (o, n) in sorted(diff.items())))
    message = f"\nRESUME REFUSED — the contract changed since the {n_done} finished run(s) on tag {cfg['tag']!r}:\n{lines}\n  previous contract {old['sha']}, this one {new['sha']}\n"
    if not allow or any((k in diff for k in ('dataset_revision', 'prompt_protocol', 'tool_profile', 'cohort_sha256'))):
        raise SystemExit(message + "  Those runs are valid data, but mixing contracts in one directory\n  makes the tag's numbers uninterpretable. Either:\n    - restore the previous state (git checkout the SHA, same config), or\n    - use a new tag, or --fresh to start this one over, or\n    Dataset, prompt/tool-profile and frozen-cohort changes always require a new tag.\n    Other deliberate changes may use --allow-contract-change and are recorded.")
    print(message + '  proceeding: --allow-contract-change was given; the previous contract is recorded in manifest.contract_history')

def reconcile_backend_spend(run_dir: Path, records: list[dict], failed: list, search, describer, cache_startup=None) -> dict:
    ledger_len = sum((len(getattr(b, 'ledger', ()) or ()) for b in (search, describer)))
    ledger_usd = sum((float(getattr(b, 'cost_usd', 0.0) or 0.0) for b in (search, describer)))
    records_usd = sum((float(r.get('backend_cost') or 0.0) for r in records))
    entry = {'runs_written': len(records), 'runs_failed': len(failed), 'backend_requests': ledger_len, 'backend_usd_ledger': round(ledger_usd, 6), 'backend_usd_records': round(records_usd, 6), 'backend_usd_delta': round(ledger_usd - records_usd, 6), **(getattr(search, 'stats', None) or {}), **({'cache_startup': cache_startup.snapshot()} if cache_startup is not None else {})}
    provenance.append_invocation(run_dir, entry)
    if abs(entry['backend_usd_delta']) > 1e-06 * (len(records) + 1):
        print(f'  BACKEND SPEND MISMATCH: ledger ${ledger_usd:.6f} vs records ${records_usd:.6f} ({len(failed)} failed run(s) this invocation) — recorded in manifest.invocations')
    else:
        print(f'  backend spend reconciled: ${ledger_usd:.4f} over {ledger_len} request(s)')
    return entry

def completed_keys(out_path: Path, cfg: dict, dry_run: bool) -> set:
    latest = {}
    if not out_path.exists():
        return set()
    for r in runlog.read_jsonl(out_path):
        if not dry_run and r.get('model') != cfg['model']:
            raise SystemExit(f"{out_path} holds runs for model {r.get('model')!r}, config says {cfg['model']!r} — refusing to mix; use a new tag or --fresh")
        latest[r['index'], r['arm']] = r
    errored = sum((bool(r.get('error')) and (not runlog.terminal_record(r)) for r in latest.values()))
    if errored:
        print(f'  {errored} earlier runs ended in an error and will be retried')
    return {key for key, r in latest.items() if not r.get('error') or runlog.terminal_record(r)}

def sweep(ex, futs: dict, out_path: Path, progress=None, budget_usd: float | None=None, records: list | None=None, budget=None):
    written, failed, interrupted = (set(), [], False)
    handled = set()
    done = records if records is not None else []
    n = len(futs)

    def spent():
        return sum(((r.get('cost') or 0) + (r.get('backend_cost') or 0) for r in done))

    def store(f, key, rec):
        f.write(json.dumps(rec, default=str) + '\n')
        f.flush()
        written.add(key)
        done.append(rec)

    def receive(f, fut):
        nonlocal interrupted
        key = futs[fut]
        handled.add(fut)
        try:
            rec = fut.result()
        except agent.FatalAPIError as exc:
            interrupted = True
            partial = getattr(exc, 'record', None)
            if partial is None or partial.get('error'):
                failed.append(key)
            if partial is not None:
                store(f, key, partial)
                subtotal = 'known subtotal ' if partial.get('billing_error') else ''
                print(f"  banked run (row {key[0]}, arm {key[1]}): {subtotal}${(partial.get('cost') or 0) + (partial.get('backend_cost') or 0):.4f}")
            print(f'  FATAL API ERROR (row {key[0]}, arm {key[1]}): {exc}')
            return False
        except Exception as exc:
            failed.append(key)
            print(f'  FAILED run (row {key[0]}, arm {key[1]}): {type(exc).__name__}: {exc}')
            return False
        store(f, key, rec)
        return True
    try:
        with runlog.open_jsonl_append(out_path) as f:
            for k, fut in enumerate(as_completed(futs), 1):
                received = receive(f, fut)
                if interrupted:
                    print('  stopping the sweep; fix the fatal cause before resuming')
                    break
                if not received:
                    continue
                if progress:
                    progress(k, n, done)
                if budget is not None and budget.snapshot()['stop_reason']:
                    interrupted = True
                    break
                if budget_usd is not None and spent() >= budget_usd:
                    interrupted = True
                    print(f'\nBUDGET CAP reached (${spent():.2f} >= ${budget_usd:.2f}) — cancelling queued runs; finished runs are kept')
                    break
    except KeyboardInterrupt:
        interrupted = True
        if budget is not None:
            budget.stop('operator interrupted the sweep')
        print('\ninterrupted — cancelling queued runs, waiting for in-flight ones, and keeping every run already paid for...')
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        with runlog.open_jsonl_append(out_path) as f:
            for fut, key in futs.items():
                if fut in handled or fut.cancelled() or (not fut.done()):
                    continue
                receive(f, fut)
    return (written, failed, interrupted)

@contextlib.contextmanager
def tag_lock(run_dir: Path, force: bool):
    lock = run_dir / 'run.lock'
    if force:
        lock.unlink(missing_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 384)
    except FileExistsError:
        raise SystemExit(f'{lock} exists — another run may be using this tag.\n  held by: {lock.read_text().strip()}\nIf that process is gone (crash, pod eviction), rerun with --force-unlock.')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(f"pid {os.getpid()} on {socket.gethostname()} since {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)

def main():
    with contextlib.ExitStack() as stack:
        _run(stack)

def _run(stack):
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--allow-dirty', action='store_true', help="run a PAID run from a dirty git tree (manifest sha won't match the code)")
    p.add_argument('--allow-contract-change', action='store_true', help='resume a tag whose code/config contract has changed; the previous contract is kept in manifest.contract_history')
    p.add_argument('--allow-unpinned-provider', action='store_true', help='run a PAID run without an OpenRouter provider pin')
    p.add_argument('--fresh', action='store_true', help='discard an existing output file instead of resuming past it')
    p.add_argument('--force-unlock', action='store_true', help='clear a stale run.lock left by a crashed run on this tag')
    p.add_argument('--settle-pending', action='store_true', help='book requests left unsettled by a killed process at their reservation and resume')
    p.add_argument('--max-usd', type=float, default=None, help='cumulative model+backend budget for this tag, including earlier attempts')
    p.add_argument('--longest-first', type=Path, default=None, metavar='RUN_DIR', help="start the rows of slower tasks first, by each task's mean duration in this earlier run (order only; what each run records is unchanged)")
    args = p.parse_args()
    task_seconds = None
    if args.longest_first:
        task_seconds = schedule.task_seconds(answer_space_audit.read_records(args.longest_first)[0])
        if not task_seconds:
            raise SystemExit(f'--longest-first: no run durations in {args.longest_first}')
    try:
        cfg = fcconfig.load(args.config)
    except ValueError as e:
        raise SystemExit(str(e))
    if not args.dry_run:
        holds = Path(__file__).resolve().parents[1] / 'configs' / 'holds'
        for hold in holds.glob('*.json'):
            policy = json.loads(hold.read_text(encoding='utf-8'))
            if hold.stem == cfg['tag'] or policy.get('model') == cfg['model']:
                raise SystemExit(f'paid run is on hold: {hold}; owner decision required before inference')
        if provenance.git_state()['dirty'] and (not args.allow_dirty):
            raise SystemExit('refusing paid run from a dirty git tree (commit first, or pass --allow-dirty)')
        if cfg['provider'] is None and (not args.allow_unpinned_provider):
            raise SystemExit('refusing paid run without a provider pin in the config (set "provider", or pass --allow-unpinned-provider)')
        if args.max_usd is None or not 0 < args.max_usd < float('inf'):
            raise SystemExit('paid inference requires a finite positive --max-usd cumulative budget')
    run_dir = (DRY_RUNS if args.dry_run else RUNS) / cfg['tag']
    run_dir.mkdir(parents=True, exist_ok=True)
    stack.enter_context(tag_lock(run_dir, args.force_unlock))
    if not args.dry_run and args.fresh and ((run_dir / 'runs.jsonl').exists() or (run_dir / 'spend.jsonl').exists()):
        raise SystemExit('--fresh cannot erase paid history; preserve it and choose a new tag')
    run_date = provenance.run_date(run_dir, fresh=args.fresh)
    ds = fcdata.load(revision=cfg['dataset_revision'])
    protocols.validate_columns(ds.column_names, cfg['prompt_protocol'])
    metadata_rows = fcdata.text_view(ds)
    if cfg.get('cohort_manifest'):
        from fcbench.cohorts import validate_dataset
        validate_dataset(cfg, ds)
    if cfg['indices'] is not None:
        idx = list(cfg['indices'])
        out_of_range = [i for i in idx if i >= len(ds)]
        if out_of_range:
            raise SystemExit(f'indices {out_of_range} are outside the dataset ({len(ds)} rows)')
    else:
        try:
            idx = sampling.stratified_indices(ds, n=cfg['n'], seed=cfg['seed'], exclude=cfg['exclude_patterns'] or ())
        except ValueError as e:
            raise SystemExit(str(e))
    if not args.dry_run and (not args.fresh):
        check_resume_contract(run_dir, cfg, allow=args.allow_contract_change)
    budget = None
    if not args.dry_run:
        reserve = quoted_model_reserve(cfg)
        budget = SpendBudget(run_dir, args.max_usd, {'model': reserve, 'backend': backend_reserve(cfg)}, settle_pending=args.settle_pending)
        print(json.dumps({'budget': budget.snapshot(), 'request_reserve_usd': reserve}))
    search = build_search(cfg['search'], run_dir, cfg, live=not args.dry_run)
    reader, counter, describer = build_perception(cfg, args.dry_run)
    if budget is not None:
        if cfg['search'] not in ('null', 'fixture'):
            if isinstance(search, searchstore.RecordedSearch):
                search.inner = BudgetedBackend(search.inner, budget)
            else:
                search = BudgetedBackend(search, budget)
        if cfg['describe'] == 'openrouter' and describer is not None:
            describer = BudgetedBackend(describer, budget)
    client = None if args.dry_run else agent.make_client(api=cfg['api'], model=cfg['model'], provider=cfg['provider'])
    provenance.write_manifest(run_dir, {**cfg, 'dry_run': args.dry_run, 'limit': args.limit, 'fresh': args.fresh, 'max_usd': args.max_usd, 'longest_first': args.longest_first and args.longest_first.as_posix()}, idx, fresh=args.fresh, filename='manifest.dry_run.json' if args.dry_run else 'manifest.json', backends=backends.pins(search=search, read=reader, count=counter, describe=describer), subset_patterns=dict(Counter((ds['pattern'][i] for i in idx))), subset_metadata={str(i): fcdata.row_metadata(metadata_rows[i]) for i in idx})
    print(json.dumps({'run': cfg['tag'], 'subset': sampling.describe(ds, idx), 'revision': cfg['dataset_revision'], 'dry_run': args.dry_run}, indent=2))
    out_path = run_dir / ('dry_run.jsonl' if args.dry_run else 'runs.jsonl')
    if args.fresh:
        out_path.unlink(missing_ok=True)
    done_keys = completed_keys(out_path, cfg, args.dry_run)
    rows = idx
    if task_seconds is not None:
        patterns = ds['pattern']
        rows = schedule.longest_first(idx, {i: patterns[i] for i in idx}, task_seconds)
    jobs = [(i, arm) for i in rows for arm in cfg['arms']]
    jobs = [j for j in jobs if j not in done_keys]
    if args.limit:
        jobs = jobs[:args.limit]
    if done_keys:
        print(f'resuming: {len(done_keys)} runs already in {out_path.name}, {len(jobs)} to go')
    if not jobs:
        print('nothing to do — all requested runs are already recorded')
        return
    t0 = time.time()

    def progress(k, n, done):
        if k % 10 == 0 or k == n:
            spent = sum((x.get('cost') or 0 for x in done))
            print(f'  {k}/{n} runs  {time.time() - t0:.0f}s  ${spent:.2f}')
    ex = ThreadPoolExecutor(max_workers=cfg['workers'])
    cache_startup = CacheStartup() if not args.dry_run and cfg.get('prompt_cache') == 'anthropic_auto' else None
    contract_sha = provenance.contract(cfg)['sha']
    futs = {ex.submit(one_run, client, cfg, ds, i, arm, search, reader, counter, describer, args.dry_run, run_date, contract_sha, budget, cache_startup): (i, arm) for i, arm in jobs}
    records: list[dict] = []
    written, failed, interrupted = sweep(ex, futs, out_path, progress, records=records, budget=budget)
    print(f'-> {out_path}  ({len(written)} runs recorded this invocation)')
    if not args.dry_run:
        reconcile_backend_spend(run_dir, records, failed, search, describer, cache_startup)
        print(json.dumps({'cumulative_budget': budget.snapshot()}))
    close = getattr(search, 'close', None)
    if close:
        close()
    if not args.dry_run:
        pass
    if interrupted:
        raise SystemExit('interrupted; rerun the same config to resume where it stopped')
    if failed:
        raise SystemExit(f'{len(failed)} of {len(jobs)} runs failed and are not in {out_path.name}; rerun the same config to retry them')
if __name__ == '__main__':
    main()
