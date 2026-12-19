#!/bin/bash -l
#SBATCH -J aw_kv_compare
#SBATCH -p s.geany.gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --array=0-2399%6
#SBATCH -D /u/alfo/cross_hybrid_deepkoopformer/source
#SBATCH -o /geany/fs/scratch/alfo/DeepQDEIMFormer/results/logs/%x-%A_%a.out
#SBATCH -e /geany/fs/scratch/alfo/DeepQDEIMFormer/results/logs/%x-%A_%a.err

set -euo pipefail

# =============================================================
# FULL KV vs AW-HQDEIM, paired experiment grid
# 5 datasets x 5 backbones x 4 dynamics x 3 seeds x 4 horizons
# x 2 methods = 2,400 jobs (1,200 controlled pairs).
# Adjacent task IDs are paired: even=full_kv, odd=aw_hqdeim.
# Create logs directory BEFORE sbatch submission:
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
PYTHON_SCRIPT="${WORKDIR}/aw_hqdeim_forecasting_advanced.py"
DATA_DIR="${WORKDIR}"
RESULT_ROOT="/geany/fs/scratch/alfo/DeepQDEIMFormer/results"
mkdir -p "${RESULT_ROOT}" "${RESULT_ROOT}/logs"
[[ -f "${PYTHON_SCRIPT}" ]] || { echo "Missing Python script: ${PYTHON_SCRIPT}" >&2; exit 1; }

DATASETS=(
  pressure_surface_2020.npy
  crypto_coins.npy
  t2m_2016_2d.npy
  wind_speeds_2020.npy
  df_cleaned_numeric_2.npy
)
BACKBONES=(transformer patchtst informer autoformer itransformer)
DYNAMICS=(standard koopman node liquid)
SEEDS=(12 122 1254)
HORIZONS=(4 8 16 24)
METHODS=(full_kv aw_hqdeim)

ND=${#DATASETS[@]}; NB=${#BACKBONES[@]}; NK=${#DYNAMICS[@]}
NS=${#SEEDS[@]}; NH=${#HORIZONS[@]}; NM=${#METHODS[@]}
TOTAL=$((ND * NB * NK * NS * NH * NM))
IDX=${SLURM_ARRAY_TASK_ID:?This script must be launched as a SLURM array}
if (( IDX < 0 || IDX >= TOTAL )); then
  echo "Invalid array index ${IDX}; expected 0..$((TOTAL-1))" >&2; exit 1
fi

# Rightmost index varies fastest: paired experiments share all other settings.
tmp=$IDX
method_idx=$((tmp % NM)); tmp=$((tmp / NM))
horizon_idx=$((tmp % NH)); tmp=$((tmp / NH))
seed_idx=$((tmp % NS)); tmp=$((tmp / NS))
dynamics_idx=$((tmp % NK)); tmp=$((tmp / NK))
backbone_idx=$((tmp % NB)); tmp=$((tmp / NB))
dataset_idx=$((tmp % ND))

METHOD=${METHODS[$method_idx]}
HORIZON=${HORIZONS[$horizon_idx]}
SEED=${SEEDS[$seed_idx]}
HEAD=${DYNAMICS[$dynamics_idx]}
BACKBONE=${BACKBONES[$backbone_idx]}
DATASET=${DATASETS[$dataset_idx]}
DATA_PATH="${DATA_DIR}/${DATASET}"
[[ -f "${DATA_PATH}" ]] || { echo "Missing dataset: ${DATA_PATH}" >&2; exit 1; }

# Original channel selections, unchanged.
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

# For full_kv, these are harmless because --qd is not passed.
# For aw_hqdeim, cap the budget at < token count so real token
# selection occurs. The sequence length entering iTransformer
# attention is FEATURE_COUNT; PatchTST uses SEQ_LEN/PATCH_LEN patches.
# The effective token length for Informer shrinks in later layers.
case "$BACKBONE" in
  patchtst)
    TOKEN_COUNT=$(((SEQ_LEN + PATCH_LEN - 1) / PATCH_LEN))
    BUDGET=$((TOKEN_COUNT / 4))        # 8 / 32 patches = 25%
    MIN_BUDGET=2
    QDEIM_RANK=4
    ;;
  itransformer)
    TOKEN_COUNT=$FEATURE_COUNT
    BUDGET=$((TOKEN_COUNT - 1))       # 1/2, 4/5, or 5/6 variables
    MIN_BUDGET=1
    QDEIM_RANK=$((BUDGET < 4 ? BUDGET : 4))
    ;;
  *)
    TOKEN_COUNT=$SEQ_LEN
    BUDGET=16
    MIN_BUDGET=4
    QDEIM_RANK=8
    ;;
esac

SALIENCY_QUERIES=16
SALIENCY_POWER=1.0
SELECTION_GRAD=st
TEMPERATURE=0.25
COMPRESSION_LAMBDA=0.001

# Keep epochs identical for paired experiments; no early stopping
# exists in the supplied Python implementation. Adjust jointly only.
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
RUN_DIR="${RESULT_ROOT}/${METHOD}/${DATASET_NAME}/${BACKBONE}/${HEAD}/horizon_${HORIZON}/seed_${SEED}"
mkdir -p "$RUN_DIR"

# Use identical arguments in both arms except --qd-related options.
ARGS=(
  --data "$DATA_PATH"
  --output "$RUN_DIR"
  --features "$FEATURES"
  --backbone "$BACKBONE"
  --head "$HEAD"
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

if [[ "$METHOD" == aw_hqdeim ]]; then
  ARGS+=(
    --qd
    --budget "$BUDGET"
    --min-budget "$MIN_BUDGET"
    --rank "$QDEIM_RANK"
    --saliency-queries "$SALIENCY_QUERIES"
    --saliency-power "$SALIENCY_POWER"
    --selection-grad "$SELECTION_GRAD"
    --temperature "$TEMPERATURE"
    --adaptive-budget
    --inference-crop
    --compression-lambda "$COMPRESSION_LAMBDA"
  )
fi

printf '\n==========================================================\n'
printf 'Experiment:  %s / %s\n' "$IDX" "$TOTAL"
printf 'Paired ID:   %s\n' "$((IDX / 2))"
printf 'Method:      %s\n' "$METHOD"
printf 'Dataset:     %s (features=%s)\n' "$DATASET" "$FEATURES"
printf 'Backbone:    %s (attention tokens=%s)\n' "$BACKBONE" "$TOKEN_COUNT"
printf 'Dynamics:    %s\n' "$HEAD"
printf 'Seed:        %s\n' "$SEED"
printf 'Horizon:     %s\n' "$HORIZON"
printf 'AW budget:   %s..%s; rank=%s\n' "$MIN_BUDGET" "$BUDGET" "$QDEIM_RANK"
printf 'Epochs:      %s\n' "$EPOCHS"
printf 'Output:      %s\n' "$RUN_DIR"
printf '==========================================================\n'
nvidia-smi || true

srun python -u "$PYTHON_SCRIPT" "${ARGS[@]}"

echo "COMPLETED: ${METHOD} / ${DATASET_NAME} / ${BACKBONE} / ${HEAD} / H=${HORIZON} / seed=${SEED}"
echo "Results: ${RUN_DIR}"
