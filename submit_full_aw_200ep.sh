#!/usr/bin/env bash
set -euo pipefail
WORKDIR="/u/alfo/cross_hybrid_deepkoopformer/source"
RESULT_ROOT="/geany/fs/scratch/alfo/DeepQDEIMFormer/results_full_aw_hqdeim_fixed_200ep"
mkdir -p "$RESULT_ROOT/logs"
cd "$WORKDIR"
# Pass ratio to the array. Full attention ignores the budget for selection.
sbatch --export=ALL,BUDGET_RATIO="${BUDGET_RATIO:-0.25}" "$WORKDIR/kv_full_aw_hqdeim_gpu_200ep.sh"
