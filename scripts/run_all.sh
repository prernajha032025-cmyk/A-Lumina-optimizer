#!/usr/bin/env bash
# Reproducible A-Lumina pipeline: --smoke | --cpu-full | --gpu-full
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="cpu-full"
PROFILE="cpu-laptop"
SEEDS="0,1,2"
THREADS="${ALUMINA_THREADS:-4}"

for arg in "$@"; do
  case "$arg" in
    --smoke) MODE="smoke"; PROFILE="smoke"; SEEDS="0" ;;
    --cpu-full) MODE="cpu-full"; PROFILE="cpu-laptop"; SEEDS="${SEEDS_OVERRIDE:-0,1,2}" ;;
    --gpu-full) MODE="gpu-full"; PROFILE="gpu-full"; SEEDS="${SEEDS_OVERRIDE:-0,1,2}" ;;
    --seeds=*) SEEDS="${arg#--seeds=}" ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
export ALUMINA_THREADS="$THREADS"
export PYTHONUNBUFFERED=1

PYTHON="${PYTHON:-python}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$ROOT/results/logs"
LOG="$ROOT/results/logs/run_all_${MODE}_${STAMP}.log"

GIT_HASH="uncommitted"
if git rev-parse HEAD >/dev/null 2>&1; then
  GIT_HASH="$(git rev-parse HEAD)"
fi

CPU_BACKUP_DIR="$ROOT/results/cpu_backup"
if [[ "$MODE" == "gpu-full" ]]; then
  mkdir -p "$ROOT/results/gpu_summary" "$CPU_BACKUP_DIR"
  for name in stats_summary.json env_manifest.json integrity_report.json; do
    if [[ -f "$ROOT/results/$name" ]]; then
      cp "$ROOT/results/$name" "$CPU_BACKUP_DIR/$name"
    fi
  done
fi

{
  echo "=== A-Lumina pipeline ==="
  echo "mode=$MODE profile=$PROFILE seeds=$SEEDS threads=$THREADS"
  echo "python=$($PYTHON -c 'import sys; print(sys.executable)')"
  echo "git=$GIT_HASH"
  echo "log=$LOG"
  echo "utc=$STAMP"
} | tee "$LOG"

stage() {
  local name="$1"
  shift
  echo "--- $name ---" | tee -a "$LOG"
  local start end
  start="$(date +%s)"
  "$@" 2>&1 | tee -a "$LOG"
  end="$(date +%s)"
  echo "stage_${name}_sec=$((end-start))" | tee -a "$LOG"
}

stage env "$PYTHON" -m src.utils.write_env_manifest --profile "$PROFILE"
stage integrity "$PYTHON" -m src.integrity.verify_integrity

if [[ "$MODE" != "smoke" ]]; then
  stage lr_synth "$PYTHON" -m src.benchmarks.run_synthetic --profile "$PROFILE" --seeds 0 --search-lr
  stage lr_vision "$PYTHON" -m src.benchmarks.run_vision --profile "$PROFILE" --seeds 0 --search-lr
  stage lr_nlp "$PYTHON" -m src.benchmarks.run_nlp --profile "$PROFILE" --seeds 0 --search-lr
fi

stage synthetic "$PYTHON" -m src.benchmarks.run_synthetic --profile "$PROFILE" --seeds "$SEEDS"
stage vision "$PYTHON" -m src.benchmarks.run_vision --profile "$PROFILE" --seeds "$SEEDS"
stage nlp "$PYTHON" -m src.benchmarks.run_nlp --profile "$PROFILE" --seeds "$SEEDS"
stage finetune "$PYTHON" -m src.benchmarks.run_vision --profile "$PROFILE" --seeds "$SEEDS" --case-study
stage ablations "$PYTHON" -m src.experiments.run_ablations --profile "$PROFILE" --seeds "$SEEDS"
stage sensitivity "$PYTHON" -m src.experiments.run_sensitivity --profile "$PROFILE" --seeds 0
stage stats "$PYTHON" -m src.analysis.stats_and_plots --profile "$PROFILE"
if [[ "$MODE" == "gpu-full" ]]; then
  mkdir -p "$ROOT/results/gpu_summary"
  cp "$ROOT/results/stats_summary.json" "$ROOT/results/gpu_summary/stats_summary.json"
  if [[ -f "$ROOT/results/env_manifest.json" ]]; then
    cp "$ROOT/results/env_manifest.json" "$ROOT/results/gpu_summary/env_manifest.json"
  fi
  if [[ -f "$ROOT/results/integrity_report.json" ]]; then
    cp "$ROOT/results/integrity_report.json" "$ROOT/results/gpu_summary/integrity_report.json"
  fi
  restored_cpu=0
  for name in stats_summary.json env_manifest.json integrity_report.json; do
    if [[ -f "$CPU_BACKUP_DIR/$name" ]]; then
      cp "$CPU_BACKUP_DIR/$name" "$ROOT/results/$name"
      restored_cpu=1
    fi
  done
  if [[ "$restored_cpu" -eq 1 ]]; then
    "$PYTHON" -m src.analysis.stats_and_plots --profile cpu-laptop
  fi
fi
stage checksums "$PYTHON" "$ROOT/scripts/checksums.py"

echo "Pipeline complete. Log: $LOG" | tee -a "$LOG"
