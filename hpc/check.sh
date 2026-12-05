#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
mode="${1:-}"
[[ "$mode" = "" || "$mode" = --paid ]] || { echo "Usage: bash hpc/check.sh [--paid]"; exit 2; }
[ -x "$PY" ] || { echo "Run bash hpc/setup.sh first"; exit 1; }
exec 8>hpc/status/submit.lock
flock -n 8 || { echo "Another check submission is active"; exit 1; }
if [ -f hpc/status/check.id ] && job_alive "$(cat hpc/status/check.id)"; then
    echo "A preflight job is already queued/running"; exit 1
fi
for job in $(all_jobs); do
    if [ -f "hpc/status/$job.id" ] && job_alive "$(cat "hpc/status/$job.id")"; then
        echo "Wait for active experiment jobs before rechecking"; exit 1
    fi
done
if [ "$mode" = --paid ] && "$PY" -m fcbench.readiness verify >/dev/null 2>&1; then
    echo "READY already matches this code, config, credentials, and environment; no paid check repeated."
    exit 0
fi
"$PY" -m fcbench.readiness invalidate
slurm_args gpu
SLURM_ARGS+=(--job-name=fc_check --output="$ROOT/hpc/logs/check-slurm-%j.out" --time=02:00:00 --signal=B:INT@120 --gres="$GPU_GRES")
printf -v command 'exec bash %q %q' "$ROOT/hpc/check_job.sh" "$mode"
id="$(sbatch "${SLURM_ARGS[@]}" --wrap="$command")"
id="${id%%;*}"
[[ "$id" =~ ^[0-9]+$ ]] || { echo "Invalid sbatch response"; exit 1; }
echo "$id" > hpc/status/check.id
echo "Check submitted: $id. Read hpc/logs/check.txt when it exits."
