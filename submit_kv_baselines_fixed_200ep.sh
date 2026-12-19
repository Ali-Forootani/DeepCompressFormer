#!/usr/bin/env bash
set -euo pipefail
# Execute on login node: bash submit_kv_baselines_fixed_200ep.sh
WORKDIR="/u/alfo/cross_hybrid_deepkoopformer/source"
RESULT_ROOT="/geany/fs/scratch/alfo/DeepQDEIMFormer/results_kv_ratio_baselines_corrected_200ep"
BUDGET_RATIO="${BUDGET_RATIO:-0.25}"
mkdir -p "${RESULT_ROOT}/logs"
echo "Submitting corrected 200-epoch arrays (ratio ${BUDGET_RATIO})"
sbatch --export="ALL,BUDGET_RATIO=${BUDGET_RATIO}" "${WORKDIR}/kv_baselines_cpu_fixed_200ep.sh"
sbatch --export="ALL,BUDGET_RATIO=${BUDGET_RATIO}" "${WORKDIR}/kv_qdeim_gpu_fixed_200ep.sh"
