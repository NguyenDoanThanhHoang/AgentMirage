#!/usr/bin/env bash
set -uo pipefail
source "$(dirname "$0")/common.sh"
job="${1:?job required}"
config="$(job_field "$job" 2)"
kind="$(job_field "$job" 3)"
[ -n "$config" ] || exit 2
if [ "${SLURM_RESTART_COUNT:-0}" -gt 8 ]; then
    set_status "$job" "STOP: scheduler restart limit exceeded"
    exit 1
fi
exec 9>"hpc/status/$job.runner.lock"
flock -n 9 || exit 1
log="hpc/logs/$job.log"
rundir="results/runs/$config"
mkdir -p "$rundir"
if ! "$PY" -m fcbench.readiness verify >>"$log" 2>&1; then
    set_status "$job" "STOP: preflight missing or changed; run bash hpc/check.sh --paid"
    exit 1
fi
timeup=0; child=""; result="retries"
done_n=0; err_n=0; spent=0; valid=0
trap 'timeup=1; [ -z "$child" ] || kill -INT -- "-$child" 2>/dev/null || true' INT TERM
trap '[ -z "$child" ] || kill -TERM -- "-$child" 2>/dev/null || true; if [ "$kind" = gpu ]; then stop_tunnel; fi' EXIT
if [ "$kind" = gpu ]; then
    source hpc/gpu.sh
    if ! gpu_ready >>"$log" 2>&1 || ! start_tunnel "$(config_port "$config")" "$job"; then
        set_status "$job" "STOP: GPU/tunnel failed; send hpc/logs/$job.log and tunnel-$job.log"
        exit 1
    fi
fi
holder="$(cat "$rundir/slurm_job" 2>/dev/null || true)"
if [ -n "$holder" ] && [ "$holder" != "${SLURM_JOB_ID:-local}" ] && job_alive "$holder"; then
    set_status "$job" "STOP: prior SLURM job $holder is still alive"
    exit 1
fi
echo "${SLURM_JOB_ID:-local}" > "$rundir/slurm_job"
for attempt in $(seq 1 6); do
    if [ "$timeup" = 1 ]; then result="timeup"; break; fi
    set_status "$job" "RUNNING: attempt $attempt"
    setsid --wait "$PY" benchmark/scripts/run_experiment.py --config "benchmark/configs/$config.json" \
        --max-usd 220 --settle-pending --force-unlock >>"$log" 2>&1 &
    child=$!; code=0
    while true; do
        wait "$child"; code=$?
        kill -0 "$child" 2>/dev/null || break
        if [ "$timeup" = 1 ]; then
            for _ in $(seq 1 60); do kill -0 "$child" 2>/dev/null || break; sleep 1; done
            kill -TERM -- "-$child" 2>/dev/null || true
            sleep 2
            kill -KILL -- "-$child" 2>/dev/null || true
            wait "$child" 2>/dev/null || true
            break
        fi
    done
    child=""
    read -r done_n err_n spent valid < <(run_counts "$rundir") || true
    if [ "$timeup" = 1 ]; then result="timeup"; break; fi
    if [ "$code" = 0 ] && [ "$valid" = 1 ]; then result="done"; break; fi
    if tail -n 100 "$log" | grep -qE 'shared API budget|cumulative budget|request reservation|unreconciled|reconcile|fatal provider|_API_KEY is not set|RESUME REFUSED|dirty git|FatalToolError|quoted reserve'; then
        result="stop"; break
    fi
    sleep 30
done
if [ "$result" = done ]; then
    if "$PY" -m fcbench.hpc finalize "$rundir" >>"$log" 2>&1; then
        set_status "$job" "DONE: $done_n items, model+tool log USD $spent"
    else
        set_status "$job" "STOP: final integrity/export failed; send hpc/logs/$job.log"
        exit 1
    fi
elif [ "$result" = timeup ]; then
    count=$(( $(cat "hpc/status/$job.resubmits" 2>/dev/null || echo 0) + 1 ))
    echo "$count" > "hpc/status/$job.resubmits"
    if [ "$count" -gt 8 ]; then
        set_status "$job" "STOP: time limit repeated 8 times; send hpc/logs/$job.log"
    else
        rm -f "hpc/status/$job.id"
        set_status "$job" "RESUME: bash hpc/submit.sh $job"
        FCBENCH_AFTER_JOB="${SLURM_JOB_ID:-}" bash hpc/submit.sh "$job" >>"$log" 2>&1 || true
    fi
else
    set_status "$job" "STOP: $done_n completed, $err_n errors; send hpc/logs/$job.log. After fixing: bash hpc/submit.sh $job"
    exit 1
fi
