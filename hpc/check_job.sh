#!/usr/bin/env bash
set -uo pipefail
source "$(dirname "$0")/common.sh"
source hpc/gpu.sh
exec 7>hpc/status/check.runner.lock
flock -n 7 || { echo "Another check is active"; exit 1; }
out=hpc/logs/check.txt
detail=hpc/logs/check-detail.log
: > "$out"
: > "$detail"
trap stop_tunnel EXIT
test_step() {
    local description="$1"; shift
    if "$@" >>"$detail" 2>&1; then echo "PASS $description" | tee -a "$out"; else echo "FAIL $description" | tee -a "$out"; fi
}
test_step "runtime integrity" "$PY" -c 'from fcbench.provenance import git_state; assert not git_state()["dirty"]'
test_step "keys" require_keys "HF_TOKEN OPENAI_API_KEY ANTHROPIC_API_KEY OPENROUTER_API_KEY SERPER_API_KEY"
test_step "GPU" gpu_ready
test_step "local tools" "$PY" benchmark/scripts/preflight.py --no-search
for job in $(all_jobs); do
    config="$(job_field "$job" 2)"
    test_step "dry-run $job" "$PY" benchmark/scripts/run_experiment.py --config "benchmark/configs/$config.json" --dry-run --limit 2
done
if [ "${1:-}" = --paid ] && ! grep -q '^FAIL' "$out"; then
    if start_tunnel 8899 check; then
        for job in sol sonnet_a kimi_a grok_a; do
            config="$(job_field "$job" 2)"
            "$PY" - "$config" <<'PYEOF'
import json, sys
from pathlib import Path
cfg = json.loads(Path("benchmark/configs", sys.argv[1] + ".json").read_text())
cfg["tag"] += "_smoke"
cfg["image_host_port"] = 8899
cfg["workers"] = 1
Path("results", cfg["tag"] + ".json").write_text(json.dumps(cfg))
PYEOF
            test_step "live $job" "$PY" benchmark/scripts/run_experiment.py --config "results/$config"_smoke.json --limit 1 --max-usd 220 --settle-pending --force-unlock
        done
    else
        echo "FAIL public image tunnel" | tee -a "$out"
    fi
fi
if grep -q '^FAIL' "$out"; then exit 1; fi
if [ "${1:-}" = --paid ]; then echo 'PASS all checks; run bash hpc/submit.sh all'; else echo 'PASS offline checks; run bash hpc/check.sh --paid to test live providers'; fi
