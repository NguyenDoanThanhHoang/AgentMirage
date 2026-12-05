#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
require_keys "HF_TOKEN"
[ -x "$PY" ] || { echo "Run bash hpc/setup.sh first"; exit 1; }
"$PY" -c 'from fcbench.provenance import git_state; assert git_state()["dirty"] is False, "Runtime files changed; restore the delivered package."'
"$PY" -m fcbench.readiness verify
if [ $# -eq 0 ] || [ "$1" = all ]; then set -- $(all_jobs); fi
exec 8>hpc/status/submit.lock
flock -w 30 8
for job in "$@"; do
    config="$(job_field "$job" 2)"
    kind="$(job_field "$job" 3)"
    [ -n "$config" ] || { echo "Unknown job: $job"; exit 2; }
    keys="$("$PY" -c 'import json,sys; c=json.load(open(sys.argv[1])); print({"openai":"OPENAI_API_KEY","anthropic":"ANTHROPIC_API_KEY","openrouter":"OPENROUTER_API_KEY"}[c["api"]])' "benchmark/configs/$config.json")"
    [ "$kind" != gpu ] || keys="$keys OPENROUTER_API_KEY SERPER_API_KEY"
    require_keys "$keys"
    if [ -f "hpc/status/$job.id" ] && job_alive "$(cat "hpc/status/$job.id")"; then
        echo "$job: already queued/running"; continue
    fi
    if [ -f "hpc/status/$job" ] && grep -q ' DONE:' "hpc/status/$job"; then
        read -r done_n errors spent valid < <(run_counts "results/runs/$config")
        if [ "$valid" = 1 ]; then echo "$job: complete"; continue; fi
    fi
    slurm_args "$kind"
    if [ -n "${FCBENCH_AFTER_JOB:-}" ]; then
        SLURM_ARGS+=(--dependency="afterany:$FCBENCH_AFTER_JOB")
    fi
    SLURM_ARGS+=(--job-name="fc_$job" --output="$ROOT/hpc/logs/slurm-$job-%j.out" --signal=B:INT@600 --requeue)
    if [ "$kind" = gpu ]; then
        SLURM_ARGS+=(--gres="$GPU_GRES" --time="$GPU_TIME")
    else
        SLURM_ARGS+=(--time="$CPU_TIME")
    fi
    printf -v command 'exec bash %q %q' "$ROOT/hpc/run_job.sh" "$job"
    id="$(sbatch "${SLURM_ARGS[@]}" --wrap="$command")"
    id="${id%%;*}"
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "Invalid sbatch response"; exit 1; }
    echo "$id" > "hpc/status/$job.id"
    if [ ! -f "hpc/status/$job" ] || ! grep -q 'RUNNING' "hpc/status/$job"; then
        set_status "$job" "QUEUED: SLURM $id"
    fi
    echo "$job: SLURM $id"
done
