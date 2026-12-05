#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$PY" -m fcbench.hpc budget
"$PY" -m fcbench.readiness verify || true
printf '%-14s %-9s %-7s %s\n' JOB COMPLETE ERRORS STATE
for job in $(all_jobs); do
    config="$(job_field "$job" 2)"
    read -r done_n err_n spent valid < <(run_counts "results/runs/$config")
    state="$(cat "hpc/status/$job" 2>/dev/null || echo 'not submitted')"
    id="$(cat "hpc/status/$job.id" 2>/dev/null || true)"
    if [ -n "$id" ] && job_alive "$id"; then
        state="QUEUED/RUNNING: SLURM $id"
    elif [[ "$state" == *RUNNING* || "$state" == *QUEUED* ]]; then
        state="STOP: job disappeared; bash hpc/submit.sh $job"
    elif [[ "$state" == *DONE:* ]] && [ "$valid" != 1 ]; then
        state="STOP: output changed; bash hpc/submit.sh $job"
    fi
    printf '%-14s %-9s %-7s %s\n' "$job" "$done_n/450" "$err_n" "$state"
done
