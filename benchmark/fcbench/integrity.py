from __future__ import annotations
from collections import Counter
from . import data as fcdata, prompts, protocols
STOP_REASONS = {'answered', 'api_error', 'budget_exhausted', 'truncated', 'refused'}
from .agent import SEARCH_BUDGET_REFUSAL, UNSERVED_REPLIES

def _search_calls(r: dict) -> int:
    from . import runlog
    return runlog.search_calls_of(r)

def _issue(kind, detail, rows=()):
    return {'check': kind, 'detail': detail, 'rows': list(rows)[:12], 'n_rows': len(rows) if hasattr(rows, '__len__') else 0}

def check_records(runs: list[dict], ds, cfg: dict | None=None) -> list[dict]:
    ds = fcdata.text_view(ds)
    cfg = cfg or {}
    issues = []
    columns = getattr(ds, 'column_names', None)
    expected_protocol = (protocols.CONFIRMATION if 'Q' in columns else protocols.CLAIM) if columns is not None else protocols.of_row(ds[0]) if len(ds) else protocols.CLAIM
    wrong_protocol = [r.get('index') for r in runs if r.get('prompt_protocol', protocols.CLAIM) != expected_protocol]
    if wrong_protocol:
        issues.append(_issue('prompt_protocol_mismatch', 'record protocol disagrees with the dataset schema', wrong_protocol))
    from .tools import PERCEPTION_TOOLS, TOOL_PROFILES, schemas_for
    wrong_surface, forbidden_perception = ([], [])
    for rec in runs:
        profile = rec.get('tool_profile')
        if profile is None:
            continue
        if profile not in TOOL_PROFILES:
            wrong_surface.append(rec.get('index'))
            continue
        expected = {s['function']['name'] for s in schemas_for(cfg.get('search'), profile)}
        if set(rec.get('tools_available') or []) != expected or cfg.get('tool_profile', 'full') != profile:
            wrong_surface.append(rec.get('index'))
        if profile == 'no_perception' and any(((c.get('canonical') or c.get('name')) in PERCEPTION_TOOLS and (not c.get('error')) for c in rec.get('tool_calls', []))):
            forbidden_perception.append(rec.get('index'))
    if wrong_surface:
        issues.append(_issue('tool_profile_mismatch', 'advertised tools differ from the declared condition', wrong_surface))
    if forbidden_perception:
        issues.append(_issue('perception_executed_in_ablation', 'a removed perception tool returned success', forbidden_perception))
    mismatched_pattern, mismatched_id, out_of_range = ([], [], [])
    for r in runs:
        i = r.get('index')
        if not isinstance(i, int) or not 0 <= i < len(ds):
            out_of_range.append(r.get('index'))
            continue
        row = ds[i]
        if r.get('pattern') != row['pattern']:
            mismatched_pattern.append(i)
        if r.get('id') != row['id']:
            mismatched_id.append(i)
    if out_of_range:
        issues.append(_issue('index_out_of_range', 'record indexes a row the dataset does not have — the run and the pin disagree', out_of_range))
    if mismatched_pattern:
        issues.append(_issue('pattern_mismatch', "record's pattern differs from the dataset row at its index — indices shifted under the run", mismatched_pattern))
    if mismatched_id:
        issues.append(_issue('id_mismatch', "record's id differs from the dataset row at its index", mismatched_id))
    bad_gold = [r['index'] for r in runs if isinstance(r.get('index'), int) and 0 <= r['index'] < len(ds) and (r.get('arm') in prompts.ARMS) and (r.get('gold') != prompts.gold(ds[r['index']], r['arm']))]
    if bad_gold:
        issues.append(_issue('gold_mismatch', "recorded gold differs from the dataset's — scoring against it would be scoring against a fiction", bad_gold))
    crossed = [r['index'] for r in runs if r.get('arm') == 'supported_claim' and r.get('gold') is not True or (r.get('arm') == 'refuted_claim' and r.get('gold') is not False)]
    if crossed:
        issues.append(_issue('arm_gold_crossed', 'SC must be gold-True and RC gold-False by construction', crossed))
    seen = Counter(((r.get('index'), r.get('arm')) for r in runs))
    dupes = [k for k, n in seen.items() if n > 1]
    if dupes:
        issues.append(_issue('duplicate_runs', 'the same (row, arm) was run more than once — resume logic or two jobs on one tag', dupes))
    bad_stop = [r['index'] for r in runs if r.get('stop_reason') not in STOP_REASONS]
    if bad_stop:
        issues.append(_issue('unknown_stop_reason', f'stop_reason outside {sorted(STOP_REASONS)}', bad_stop))
    err_without_flag = [r['index'] for r in runs if r.get('error') and r.get('stop_reason') not in ('api_error', 'refused')]
    flag_without_err = [r['index'] for r in runs if r.get('stop_reason') == 'api_error' and (not r.get('error'))]
    if err_without_flag:
        issues.append(_issue('error_not_marked', 'record carries an error but is not stop_reason=api_error', err_without_flag))
    if flag_without_err:
        issues.append(_issue('api_error_without_message', 'stop_reason=api_error with no error text', flag_without_err))
    negative = [r['index'] for r in runs if (r.get('cost') or 0) < 0 or (r.get('backend_cost') or 0) < 0 or (r.get('n_tool_calls') or 0) < 0]
    if negative:
        issues.append(_issue('negative_quantity', 'negative cost or tool-call count', negative))
    cap = cfg.get('max_tool_calls')
    if cap:
        over = [r['index'] for r in runs if (r.get('n_tool_calls') or 0) > cap]
        if over:
            issues.append(_issue('tool_budget_exceeded', f'more tool calls than the configured cap {cap}', over))
    from . import runlog
    from .tools import SEARCH_TOOLS
    disagree = [r['index'] for r in runs if r.get('search_calls') is not None and r['search_calls'] != sum((1 for c in r.get('tool_calls') or [] if (c.get('canonical') or c.get('name')) in SEARCH_TOOLS))]
    if disagree:
        issues.append(_issue('search_count_disagrees_with_calls', 'search_calls differs from the dispatched search calls in tool_calls', disagree))
    scap = cfg.get('max_search_calls')
    if scap:
        over = [r['index'] for r in runs if runlog.search_calls_of(r) > scap]
        if over:
            issues.append(_issue('search_budget_exceeded', f'more dispatched searches than the cap {scap}', over))
        early = [r['index'] for r in runs if (r.get('search_refused') or 0) > 0 and runlog.search_calls_of(r) < scap]
        if early:
            issues.append(_issue('search_refusal_before_exhaustion', 'a search was refused while budget remained', early))
    else:
        refused = [r['index'] for r in runs if (r.get('search_refused') or 0) > 0]
        if refused:
            issues.append(_issue('search_refusal_without_a_cap', 'a search was refused under a config with no search budget', refused))
    slow_api = [r['index'] for r in runs if (r.get('api_seconds') or 0) > (r.get('seconds') or 0) + 1.0]
    if slow_api:
        issues.append(_issue('api_seconds_exceeds_wall', "time inside API calls exceeds the run's wall clock", slow_api))
    bad_verdict = [r['index'] for r in runs if r.get('arm') in ('supported_claim', 'refuted_claim') and r.get('verdict') not in (True, False, None)]
    if bad_verdict:
        issues.append(_issue('verdict_not_tristate', 'claim-arm verdict is neither True, False nor None', bad_verdict))
    q_with_verdict = [r['index'] for r in runs if r.get('arm') == 'question' and r.get('verdict') is not None]
    if q_with_verdict:
        issues.append(_issue('question_arm_has_verdict', 'the Q arm is free-form and must carry no verdict', q_with_verdict))
    q_no_answer = [r['index'] for r in runs if r.get('arm') == 'question' and (not str(r.get('answer') or '').strip())]
    if q_no_answer:
        issues.append(_issue('question_arm_without_an_answer', 'a Q run produced no Answer: line; the rubric scores it wrong, so it must be reported as a format failure rather than folded into accuracy', q_no_answer))
    reparse = [r['index'] for r in runs if r.get('arm') in ('supported_claim', 'refuted_claim') and r.get('verdict') != prompts.parse_verdict(prompts.parse_output(r.get('text') or '')['answer'], r.get('prompt_protocol', protocols.CLAIM))]
    if reparse:
        issues.append(_issue('verdict_not_reproducible_from_text', 're-parsing the stored text yields a different verdict — the record and its transcript disagree', reparse))
    orphaned, nonstring, callcount, refusalcount = ([], [], [], [])
    for r in runs:
        msgs = r.get('messages') or []
        pending, answered, refused_search = (set(), 0, 0)
        ok = True
        for m in msgs:
            if not isinstance(m, dict) or 'role' not in m:
                ok = False
                break
            if m['role'] == 'assistant' and m.get('tool_calls'):
                pending |= {c['id'] for c in m['tool_calls']}
            elif m['role'] == 'tool':
                if m.get('content') not in UNSERVED_REPLIES:
                    answered += 1
                elif m.get('content') == SEARCH_BUDGET_REFUSAL:
                    refused_search += 1
                if m.get('tool_call_id') not in pending:
                    ok = False
                pending.discard(m['tool_call_id'])
                if not isinstance(m.get('content'), str):
                    nonstring.append(r.get('index'))
        if not ok or pending:
            orphaned.append(r.get('index'))
        if r.get('solver') == 'native' and answered + refused_search != (r.get('n_tool_calls') or 0):
            callcount.append(r.get('index'))
        if refused_search != int(r.get('search_refused') or 0):
            refusalcount.append(r.get('index'))
    if orphaned:
        issues.append(_issue('transcript_tool_calls_unbalanced', 'a stored transcript has tool calls without replies — it could not be replayed as a request', orphaned))
    if nonstring:
        issues.append(_issue('tool_message_not_text', 'a tool message stores non-text content', nonstring))
    if callcount:
        issues.append(_issue('tool_call_count_disagrees_with_transcript', 'n_tool_calls differs from the served replies plus search refusals in the transcript', callcount))
    if refusalcount:
        issues.append(_issue('search_refused_disagrees_with_transcript', 'search_refused differs from the search refusals in the transcript', refusalcount))
    if any((r.get('arm') == 'question' for r in runs)):
        from .scoring.core import rubric
        verdict = rubric.rubric_applies(ds)
        if not verdict['ok']:
            issues.append(_issue('rubric_does_not_fit_this_revision', verdict['reason'] + f" — groups seen: {verdict['sizes']}", [r['index'] for r in runs if r.get('arm') == 'question'][:12]))
    import re
    hit_re = re.compile('\\[(?:image|thumbnail): (hit_\\d+)\\]')
    unregistered = []
    for r in runs:
        images = r.get('images') or {}
        for m in r.get('messages') or []:
            if m.get('role') != 'tool' or not isinstance(m.get('content'), str):
                continue
            if any((not str((images.get(h) or {}).get('origin', '')).startswith('image_search(') for h in hit_re.findall(m['content']))):
                unregistered.append(r.get('index'))
                break
    if unregistered:
        issues.append(_issue('search_hit_not_registered', "a tool reply names an attached hit that the run's image registry does not hold", unregistered))
    return issues

def expected_jobs(indices, arms, limit: int | None=None) -> list[tuple]:
    jobs = [(i, a) for i in indices for a in arms]
    return jobs[:limit] if limit else jobs

def check_coverage(runs: list[dict], expected_indices, arms, limit: int | None=None) -> list[dict]:
    want = set(expected_jobs(expected_indices, arms, limit))
    got = {(r.get('index'), r.get('arm')) for r in runs}
    issues = []
    missing, extra = (want - got, got - want)
    if missing:
        issues.append(_issue('missing_runs', 'manifest rows with no run — the sweep is incomplete', sorted(missing)))
    if extra:
        issues.append(_issue('unexpected_runs', "runs outside the manifest's subset", sorted(extra)))
    return issues

def degeneracy(runs: list[dict]) -> dict:
    claim = [r for r in runs if r.get('arm') in ('supported_claim', 'refuted_claim')]
    verdicts = [r.get('verdict') for r in claim]
    n = len(verdicts) or 1
    counts = Counter(verdicts)
    empty_answers = sum((1 for r in runs if not (r.get('answer') or '').strip()))
    from .agent import ANSWER_NUDGE, ANSWER_NUDGE_NO_TOOLS

    def _nudged(r) -> bool:
        return any((m.get('role') == 'user' and isinstance(m.get('content'), str) and (m['content'] in (ANSWER_NUDGE, ANSWER_NUDGE_NO_TOOLS)) for m in r.get('messages') or []))
    return {'n_claim_runs': len(claim), 'nudged_runs': sum((1 for r in runs if _nudged(r))), 'truncated_finish': sum((1 for r in runs if r.get('finish_reason') == 'length')), 'runs_that_batched_calls': sum((1 for r in runs if (r.get('extra_calls_declined') or 0) > 0)), 'extra_calls_declined_total': sum((r.get('extra_calls_declined') or 0 for r in runs)), 'mean_turns_per_run': round(sum((r.get('n_turns') or 0 for r in runs)) / len(runs), 2) if runs else None, 'mean_search_calls_per_run': round(sum((_search_calls(r) for r in runs)) / len(runs), 2) if runs else None, 'search_exhausted_runs': sum((1 for r in runs if r.get('search_exhausted'))), 'search_refused_total': sum((int(r.get('search_refused') or 0) for r in runs)), 'image_search_calls': sum((1 for r in runs for c in r.get('tool_calls') or [] if (c.get('canonical') or c.get('name')) == 'image_search')), 'image_search_calls_with_images': sum((1 for r in runs for m in r.get('messages') or [] if m.get('role') == 'tool' and isinstance(m.get('content'), str) and ('[image: hit_' in m['content'] or '[thumbnail: hit_' in m['content']))), 'verdict_distribution': {str(k): v for k, v in counts.items()}, 'always_same_verdict': len({v for v in verdicts if v is not None}) <= 1 and len(claim) > 1, 'true_share': round(counts.get(True, 0) / n, 3), 'unparsed_share': round(counts.get(None, 0) / n, 3), 'empty_answer_runs': empty_answers, 'zero_tool_share': round(sum((1 for r in runs if not r.get('n_tool_calls'))) / (len(runs) or 1), 3)}
