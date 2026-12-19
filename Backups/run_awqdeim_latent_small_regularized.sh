#!/bin/bash -l
#SBATCH -J awqdeim_small
#SBATCH -p s.geany.gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --array=0-7199%6
#SBATCH -D /u/alfo/cross_hybrid_deepkoopformer/source
#SBATCH -o /geany/fs/scratch/alfo/DeepQDEIMFormer/results/logs/%x-%A_%a.out
#SBATCH -e /geany/fs/scratch/alfo/DeepQDEIMFormer/results/logs/%x-%A_%a.err

set -euo pipefail

# 5 datasets x 4 heads x 3 seeds x 4 horizons x 5 backbones x 6 methods = 7200.
# Run a six-method Transformer pilot FIRST:
# sbatch --array=0-5%3 run_awqdeim_latent_small_regularized.sh
# Full study (only after pilot evaluation):
# sbatch run_awqdeim_latent_small_regularized.sh
# IMPORTANT: create the log directory BEFORE submitting:
# mkdir -p /geany/fs/scratch/alfo/DeepQDEIMFormer/results/logs
# Requires NO changes to awqdeim_latent_forecasting.py.

module purge
module load cuda/12.2 || module load cuda || true
module load gcc/14 || true
source /u/alfo/dnn_env/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1

WORKDIR="/u/alfo/cross_hybrid_deepkoopformer/source"
PYTHON_SCRIPT="${WORKDIR}/awqdeim_latent_forecasting.py"
DATA_DIR="${WORKDIR}"
RESULT_ROOT="/geany/fs/scratch/alfo/DeepQDEIMFormer/results/latent_landmark_comparison_small_regularized"
mkdir -p "$RESULT_ROOT"
[[ -f "$PYTHON_SCRIPT" ]] || { echo "Missing Python script: $PYTHON_SCRIPT" >&2; exit 1; }

DATASETS=(pressure_surface_2020.npy crypto_coins.npy t2m_2016_2d.npy wind_speeds_2020.npy df_cleaned_numeric_2.npy)
BACKBONES=(transformer patchtst informer autoformer itransformer)
METHODS=(baseline uniform random topk qdeim awqdeim)
DYNAMICS=(standard koopman node liquid)
SEEDS=(12 122 1254)
HORIZONS=(4 8 16 24)

ND=${#DATASETS[@]}; NB=${#BACKBONES[@]}; NM=${#METHODS[@]}
NK=${#DYNAMICS[@]}; NS=${#SEEDS[@]}; NH=${#HORIZONS[@]}
NC=$((NB * NM))
TOTAL=$((ND * NK * NS * NH * NC))
IDX=${SLURM_ARRAY_TASK_ID:?Submit as a SLURM array}
(( IDX >= 0 && IDX < TOTAL )) || { echo "Invalid array index: $IDX; expected 0..$((TOTAL - 1))" >&2; exit 1; }

tmp=$IDX
method_idx=$((tmp % NM)); tmp=$((tmp / NM))
backbone_idx=$((tmp % NB)); tmp=$((tmp / NB))
horizon_idx=$((tmp % NH)); tmp=$((tmp / NH))
seed_idx=$((tmp % NS)); tmp=$((tmp / NS))
dynamics_idx=$((tmp % NK)); tmp=$((tmp / NK))
dataset_idx=$((tmp % ND))

DATASET=${DATASETS[$dataset_idx]}
BACKBONE=${BACKBONES[$backbone_idx]}
METHOD=${METHODS[$method_idx]}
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

# Smaller, more regularized architecture; Python implementation unchanged.
SEQ_LEN=256
PATCH_LEN=8
D_MODEL=32
NUM_HEADS=4
NUM_LAYERS=1
DROPOUT=0.1

# Keep M and rank from the original study to isolate model-capacity effects.
case "$BACKBONE" in
  patchtst)
    EXPECTED_TOKENS=$(((SEQ_LEN + PATCH_LEN - 1) / PATCH_LEN))
    M=4; QDEIM_RANK=4 ;;
  informer)
    EXPECTED_TOKENS="up to ${SEQ_LEN} (distilled if layers > 1)"
    M=16; QDEIM_RANK=8 ;;
  *)
    EXPECTED_TOKENS="$SEQ_LEN"
    M=16; QDEIM_RANK=8 ;;
esac

SALIENCY_QUERIES=16
SALIENCY_POWER=1.0
SELECTION_GRAD=st
TEMPERATURE=0.25
CONSISTENCY_LAMBDA=0.0

# The existing Python script saves best validation checkpoint but has NO
# early-stopping or LR scheduler. 100 epochs is a fixed maximum, not early stop.
EPOCHS=100
BATCH_SIZE=32
LEARNING_RATE=0.0003
WEIGHT_DECAY=0.001
GRAD_CLIP=1.0
EVAL_EVERY=1
TRAIN_FRAC=0.70
VAL_FRAC=0.15
MAX_ROWS=0
DT=0.1
ODE_STEPS=4
RHO_MIN=0.05
RHO_MAX=0.99
MOVING_AVG=25
AUTOCORR_FACTOR=2.0

DATASET_NAME="${DATASET%.npy}"
RUN_DIR="${RESULT_ROOT}/${METHOD}/${DATASET_NAME}/${BACKBONE}/${HEAD}/horizon_${HORIZON}/seed_${SEED}"
mkdir -p "$RUN_DIR"

ARGS=(
  --data "$DATA_PATH"
  --output "$RUN_DIR"
  --features "$FEATURES"
  --backbone "$BACKBONE"
  --head "$HEAD"
  --selection-method "$METHOD"
  --budget "$M"
  --rank "$QDEIM_RANK"
  --saliency-queries "$SALIENCY_QUERIES"
  --saliency-power "$SALIENCY_POWER"
  --selection-grad "$SELECTION_GRAD"
  --temperature "$TEMPERATURE"
  --consistency-lambda "$CONSISTENCY_LAMBDA"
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
  --autocorr-factor "$AUTOCORR_FACTOR"
  --moving-avg "$MOVING_AVG"
  --dt "$DT"
  --ode-steps "$ODE_STEPS"
  --rho "$RHO_MAX"
  --rho-min "$RHO_MIN"
  --seed "$SEED"
)

printf '\n==========================================================\n'
printf 'SLURM task:       %s / %s (job %s)\n' "$IDX" "$TOTAL" "${SLURM_JOB_ID:-none}"
printf 'Paired set:       %s (5 backbones x 6 methods)\n' "$((IDX / NC))"
printf 'Dataset:          %s (%s variables)\n' "$DATASET" "$FEATURE_COUNT"
printf 'Backbone:         %s\nSelection:        %s\n' "$BACKBONE" "$METHOD"
printf 'Temporal tokens:  %s\n' "$EXPECTED_TOKENS"
printf 'Dynamics:         %s\nSeed:             %s\nHorizon:          %s\n' "$HEAD" "$SEED" "$HORIZON"
printf 'd_model/heads/layers/dropout: %s/%s/%s/%s\n' "$D_MODEL" "$NUM_HEADS" "$NUM_LAYERS" "$DROPOUT"
printf 'Landmarks M/rank: %s/%s\n' "$M" "$QDEIM_RANK"
printf 'Epochs:           %s (no early stopping in Python)\n' "$EPOCHS"
printf 'LR/weight decay:  %s/%s\n' "$LEARNING_RATE" "$WEIGHT_DECAY"
printf 'Consistency lambda: %s\nOutput:           %s\n' "$CONSISTENCY_LAMBDA" "$RUN_DIR"
printf '==========================================================\n'
nvidia-smi || true

srun python -u "$PYTHON_SCRIPT" "${ARGS[@]}"
echo "COMPLETED: $METHOD / $DATASET_NAME / $BACKBONE / $HEAD / H=$HORIZON / seed=$SEED"
echo "Results: $RUN_DIR"
