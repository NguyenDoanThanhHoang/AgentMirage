#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
mode="${1:-}"
[[ "$mode" = "" || "$mode" = --paid ]] || { echo "Usage: bash hpc/check.sh [--paid]"; exit 2; }
[ -x "$PY" ] || { echo "Run bash hpc/setup.sh first"; exit 1; }
slurm_args gpu
SLURM_ARGS+=(--job-name=fc_check --output="$ROOT/hpc/logs/check-slurm-%j.out" --time=02:00:00 --gres="$GPU_GRES")
printf -v command 'exec bash %q %q' "$ROOT/hpc/check_job.sh" "$mode"
id="$(sbatch "${SLURM_ARGS[@]}" --wrap="$command")"
echo "Check submitted: $id. Read hpc/logs/check.txt when it exits."
