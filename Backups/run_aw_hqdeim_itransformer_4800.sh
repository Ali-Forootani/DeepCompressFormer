#!/bin/bash -l
#SBATCH -J aw_wm_compare
#SBATCH -p s.geany.gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --array=0-4799%6
#SBATCH -D /u/alfo/cross_hybrid_deepkoopformer/source
#SBATCH -o /geany/fs/scratch/alfo/DeepQDEIMFormer/results/logs/%x-%A_%a.out
#SBATCH -e /geany/fs/scratch/alfo/DeepQDEIMFormer/results/logs/%x-%A_%a.err

set -euo pipefail

# =============================================================
# 5 datasets x 4 dynamics heads x 3 seeds x 4 horizons
# x (5 backbones x 4 attention modes) = 4,800 runs.
# Every 4 adjacent task IDs share all settings except KV mode:
# FULL, LANDMARKS, SLIDING, HYBRID.
# iTransformer retains its FULL variable-attention encoder and
# activates a separate causal temporal-attention branch on which
# the requested KV mode operates.
#
# Before submitting (SLURM opens logs before executing script):
# mkdir -p /geany/fs/scratch/alfo/DeepQDEIMFormer/results/logs
# =============================================================

module purge
module load cuda/12.2 || module load cuda || true
module load gcc/14 || true
source /u/alfo/dnn_env/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1

WORKDIR="/u/alfo/cross_hybrid_deepkoopformer/source"
PYTHON_SCRIPT="${WORKDIR}/aw_hqdeim_window_landmarks_itransformer_hybrid.py"
DATA_DIR="$WORKDIR"
RESULT_ROOT="/geany/fs/scratch/alfo/DeepQDEIMFormer/results/window_landmark_comparison"
mkdir -p "$RESULT_ROOT"
[[ -f "$PYTHON_SCRIPT" ]] || { echo "Missing Python script: $PYTHON_SCRIPT" >&2; exit 1; }

DATASETS=(
  pressure_surface_2020.npy
  crypto_coins.npy
  t2m_2016_2d.npy
  wind_speeds_2020.npy
  df_cleaned_numeric_2.npy
)
BACKBONES=(transformer patchtst informer autoformer itransformer)
MODES=(full landmarks sliding hybrid)
DYNAMICS=(standard koopman node liquid)
SEEDS=(12 122 1254)
HORIZONS=(4 8 16 24)

ND=${#DATASETS[@]}
NB=${#BACKBONES[@]}
NM=${#MODES[@]}
NK=${#DYNAMICS[@]}
NS=${#SEEDS[@]}
NH=${#HORIZONS[@]}
NC=$((NB * NM))
TOTAL=$((ND * NK * NS * NH * NC))
IDX=${SLURM_ARRAY_TASK_ID:?Launch as a SLURM array}

if (( IDX < 0 || IDX >= TOTAL )); then
  echo "Invalid array task: $IDX (expected 0..$((TOTAL-1)))" >&2
  exit 1
fi

# Modes vary fastest, then backbones, horizon, seed, head, dataset.
tmp=$IDX
mode_idx=$((tmp % NM)); tmp=$((tmp / NM))
backbone_idx=$((tmp % NB)); tmp=$((tmp / NB))
horizon_idx=$((tmp % NH)); tmp=$((tmp / NH))
seed_idx=$((tmp % NS)); tmp=$((tmp / NS))
dynamics_idx=$((tmp % NK)); tmp=$((tmp / NK))
dataset_idx=$((tmp % ND))

DATASET=${DATASETS[$dataset_idx]}
BACKBONE=${BACKBONES[$backbone_idx]}
MODE=${MODES[$mode_idx]}
HEAD=${DYNAMICS[$dynamics_idx]}
SEED=${SEEDS[$seed_idx]}
HORIZON=${HORIZONS[$horizon_idx]}
DATA_PATH="${DATA_DIR}/${DATASET}"
[[ -f "$DATA_PATH" ]] || { echo "Missing dataset: $DATA_PATH" >&2; exit 1; }

case "$DATASET" in
  pressure_surface_2020.npy|t2m_2016_2d.npy|wind_speeds_2020.npy)
    FEATURES="0,1,2,3,4"; FEATURE_COUNT=5 ;;
  crypto_coins.npy)
    FEATURES="0,1"; FEATURE_COUNT=2 ;;
  df_cleaned_numeric_2.npy)
    FEATURES="0,1,2,3,4,5"; FEATURE_COUNT=6 ;;
  *) echo "Unsupported dataset: $DATASET" >&2; exit 1 ;;
esac

SEQ_LEN=256
PATCH_LEN=8
D_MODEL=64
NUM_HEADS=4
NUM_LAYERS=2
DROPOUT=0.0

# W and M refer to ATTENTION tokens:
# PatchTST: patches (256/8 = 32 tokens).
# iTransformer hybrid: the new temporal branch (256 time tokens).
# Original iTransformer's feature-attention branch remains FULL.
case "$BACKBONE" in
  patchtst)
    TOKEN_COUNT=$(((SEQ_LEN + PATCH_LEN - 1) / PATCH_LEN))
    W=8; M=4; MIN_BUDGET=2; QDEIM_RANK=4; ATTENTION_CHUNK=4 ;;
  *)
    TOKEN_COUNT=$SEQ_LEN
    W=64; M=16; MIN_BUDGET=4; QDEIM_RANK=8; ATTENTION_CHUNK=16 ;;
esac

SALIENCY_QUERIES=16
SALIENCY_POWER=1.0
SELECTION_GRAD=st
TEMPERATURE=0.25
COMPRESSION_LAMBDA=0.001
EPOCHS=150
BATCH_SIZE=32
LEARNING_RATE=0.0003
WEIGHT_DECAY=0.0001
GRAD_CLIP=1.0
EVAL_EVERY=5
TRAIN_FRAC=0.70
VAL_FRAC=0.15
MAX_ROWS=0
DT=0.1
ODE_STEPS=4
RHO_MIN=0.05
RHO_MAX=0.99

DATASET_NAME="${DATASET%.npy}"
RUN_DIR="${RESULT_ROOT}/${MODE}/${DATASET_NAME}/${BACKBONE}/${HEAD}/horizon_${HORIZON}/seed_${SEED}"
mkdir -p "$RUN_DIR"

ARGS=(
  --data "$DATA_PATH"
  --output "$RUN_DIR"
  --features "$FEATURES"
  --backbone "$BACKBONE"
  --head "$HEAD"
  --attention-mode "$MODE"
  --W "$W"
  --M "$M"
  --attention-chunk "$ATTENTION_CHUNK"
  --min-budget "$MIN_BUDGET"
  --rank "$QDEIM_RANK"
  --saliency-queries "$SALIENCY_QUERIES"
  --saliency-power "$SALIENCY_POWER"
  --selection-grad "$SELECTION_GRAD"
  --temperature "$TEMPERATURE"
  --compression-lambda "$COMPRESSION_LAMBDA"
  --seq-len "$SEQ_LEN"
  --horizon "$HORIZON"
  --patch-len "$PATCH_LEN"
  --d-model "$D_MODEL"
  --heads "$NUM_HEADS"
  --layers "$NUM_LAYERS"
  --dropout "$DROPOUT"
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --lr "$LEARNING_RATE"
  --weight-decay "$WEIGHT_DECAY"
  --clip "$GRAD_CLIP"
  --eval-every "$EVAL_EVERY"
  --train-frac "$TRAIN_FRAC"
  --val-frac "$VAL_FRAC"
  --max-rows "$MAX_ROWS"
  --dt "$DT"
  --ode-steps "$ODE_STEPS"
  --rho "$RHO_MAX"
  --rho-min "$RHO_MIN"
  --seed "$SEED"
)

if [[ "$BACKBONE" == itransformer ]]; then
  ARGS+=(--itransformer-temporal-branch)
fi

if [[ "$MODE" == landmarks || "$MODE" == hybrid ]]; then
  ARGS+=(--qd --adaptive-budget --inference-crop)
else
  ARGS+=(--no-adaptive-budget)
fi

printf '\n==========================================================\n'
printf 'SLURM task:     %s / %s (job %s)\n' "$IDX" "$TOTAL" "${SLURM_JOB_ID:-none}"
printf 'Comparison set: %s (20 configs per dataset/head/seed/horizon)\n' "$((IDX / NC))"
printf 'Backbone:       %s\n' "$BACKBONE"
printf 'Attention mode: %s\n' "$MODE"
printf 'Attention tokens: %s\n' "$TOKEN_COUNT"
printf 'iTransformer temporal branch: %s\n' "$([[ "$BACKBONE" == itransformer ]] && echo enabled || echo not_applicable)"
printf 'Dataset:        %s (%s variables)\n' "$DATASET" "$FEATURE_COUNT"
printf 'Dynamics:       %s\nSeed:           %s\nHorizon:        %s\n' "$HEAD" "$SEED" "$HORIZON"
printf 'W=%s M=%s min_M=%s rank=%s chunk=%s\n' "$W" "$M" "$MIN_BUDGET" "$QDEIM_RANK" "$ATTENTION_CHUNK"
printf 'Epochs:         %s\nOutput:         %s\n' "$EPOCHS" "$RUN_DIR"
printf '==========================================================\n'
nvidia-smi || true

srun python -u "$PYTHON_SCRIPT" "${ARGS[@]}"
echo "COMPLETED: $MODE / $DATASET_NAME / $BACKBONE / $HEAD / H=$HORIZON / seed=$SEED"
echo "Results: $RUN_DIR"
