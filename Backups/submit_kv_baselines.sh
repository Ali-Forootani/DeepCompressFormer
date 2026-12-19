#!/usr/bin/env bash
##To run it use: bash submit_kv_baselines.sh
set -euo pipefail
# Run from a login node. SLURM needs the log folder before jobs start.
RESULT_ROOT="/geany/fs/scratch/alfo/DeepQDEIMFormer/results_kv_ratio_baselines_v1"
mkdir -p "${RESULT_ROOT}/logs"
# BUDGET_RATIO defaults to 0.25; override with: BUDGET_RATIO=0.50 bash submit_kv_baselines.sh
BUDGET_RATIO="${BUDGET_RATIO:-0.25}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "Submitting CPU and GPU jobs for retention ratio $BUDGET_RATIO"
sbatch --export="ALL,BUDGET_RATIO=${BUDGET_RATIO}" "${ROOT}/kv_baselines_cpu.sh"
sbatch --export="ALL,BUDGET_RATIO=${BUDGET_RATIO}" "${ROOT}/kv_qdeim_gpu.sh"
