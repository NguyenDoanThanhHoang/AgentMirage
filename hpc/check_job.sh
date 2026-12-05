#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
source hpc/gpu.sh
exec 7>hpc/status/check.runner.lock
flock -n 7 || { echo "Another check is active"; exit 1; }
out=hpc/logs/check.txt
detail=hpc/logs/check-detail.log
: > "$out"
: > "$detail"
child=""
cleanup() {
    local code=$?
    if [ -n "$child" ]; then
        kill -TERM -- "-$child" 2>/dev/null || true
    fi
    stop_tunnel
    if [ "$code" != 0 ]; then echo 'STOP preflight; inspect hpc/logs/check-detail.log. Full submission is blocked.' | tee -a "$out"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
"$PY" -m fcbench.readiness begin
test_step() {
    local description="$1"; shift
    if "$@" >>"$detail" 2>&1; then
        echo "PASS $description" | tee -a "$out"
    else
        echo "FAIL $description" | tee -a "$out"
        exit 1
    fi
}
paid_step() {
    local description="$1"; shift
    setsid --wait "$@" >>"$detail" 2>&1 &
    child=$!
    if wait "$child"; then
        child=""
        echo "PASS $description" | tee -a "$out"
    else
        child=""
        echo "FAIL $description" | tee -a "$out"
        exit 1
    fi
}
test_step "runtime integrity" "$PY" -c 'from fcbench.provenance import git_state; assert not git_state()["dirty"]'
test_step "keys" require_keys "HF_TOKEN OPENAI_API_KEY ANTHROPIC_API_KEY OPENROUTER_API_KEY SERPER_API_KEY"
test_step "GPU" gpu_ready
test_step "14 local tools" "$PY" benchmark/scripts/preflight.py --no-search
for job in $(all_jobs); do
    config="$(job_field "$job" 2)"
    test_step "dry-run $job" "$PY" benchmark/scripts/run_experiment.py --config "benchmark/configs/$config.json" --dry-run --limit 2
done
if [ "${1:-}" != --paid ]; then
    echo 'PASS free checks. Full submission remains blocked until bash hpc/check.sh --paid reaches READY.' | tee -a "$out"
    exit 0
fi
export FCBENCH_PREFLIGHT_BUDGET="$ROOT/results/preflight-budget.json"
test_step "public image tunnel" start_tunnel 8899 check
paid_step "2 live search tools" "$PY" benchmark/scripts/preflight.py --search-only
stop_tunnel
"$PY" -m fcbench.readiness plan > hpc/status/pilot-plan.txt
while read -r job config kind; do
    needed="$("$PY" -m fcbench.readiness needed "$config")"
    if [ "$needed" -gt 0 ]; then
        if [ "$kind" = gpu ]; then
            test_step "pilot tunnel $job" start_tunnel "$(config_port "$config")" "pilot-$job"
        fi
        paid_step "pilot $job ($needed items)" "$PY" benchmark/scripts/run_experiment.py \
            --config "benchmark/configs/$config.json" --limit "$needed" --max-usd 220 --settle-pending --force-unlock
        stop_tunnel
    fi
    test_step "pilot transcript $job" "$PY" -m fcbench.readiness pilot-check "$config"
done < hpc/status/pilot-plan.txt
test_step "all 16 tools and pilot integrity" "$PY" -m fcbench.readiness mark
echo 'READY: preflight passed. Run bash hpc/submit.sh all.' | tee -a "$out"
