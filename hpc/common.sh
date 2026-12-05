ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p hpc/logs hpc/status results
[ -f hpc/settings.env ] || cp hpc/settings.env.example hpc/settings.env
set -a
source hpc/settings.env
[ ! -f .env ] || source .env
set +a
export HF_HOME="${HF_HOME:-$ROOT/.hf}"
export PYTHONUNBUFFERED=1
export FCBENCH_ROOT="$ROOT"
export FCBENCH_SHARED_BUDGET="$ROOT/results/api-budget.json"
export FCBENCH_TOTAL_USD=220
export FCBENCH_TRANSCRIPTS_ONLY=1
unset FCBENCH_PREFLIGHT_BUDGET
PY="$ROOT/.venv/bin/python"
all_jobs() { awk 'NF {print $1}' hpc/jobs.txt; }
job_field() { awk -v j="$1" -v f="$2" '$1 == j {print $f}' hpc/jobs.txt; }
job_alive() { [ -n "$1" ] && squeue -h -j "$1" 2>/dev/null | grep -q .; }
slurm_args() {
    SLURM_ARGS=(--parsable --chdir="$ROOT" --cpus-per-task="$CPUS" --mem="$MEM")
    local partition="$CPU_PARTITION"
    [ "${1:-cpu}" != gpu ] || partition="$GPU_PARTITION"
    [ -z "$partition" ] || SLURM_ARGS+=(--partition="$partition")
    [ -z "${SLURM_ACCOUNT:-}" ] || SLURM_ARGS+=(--account="$SLURM_ACCOUNT")
    return 0
}
require_keys() {
    local keys="$1" missing=""
    for k in $keys; do [ -n "${!k:-}" ] || missing="$missing $k"; done
    [ -z "$missing" ] && return 0
    echo "Missing keys in .env:$missing"
    return 1
}
config_port() {
    "$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["image_host_port"])' "benchmark/configs/$1.json"
}
run_counts() { "$PY" -m fcbench.hpc counts "$1"; }
set_status() {
    printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M')" "$2" > "hpc/status/$1.tmp"
    mv "hpc/status/$1.tmp" "hpc/status/$1"
}
