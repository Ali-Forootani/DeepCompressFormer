#!/bin/bash -l
#SBATCH -J aw_hqdeim
#SBATCH -p s.geany.gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --array=0-299%6
#SBATCH -D /u/alfo/cross_hybrid_deepkoopformer/source
#SBATCH -o /u/alfo/cross_hybrid_deepkoopformer/source/logs/%x-%A_%a.out
#SBATCH -e /u/alfo/cross_hybrid_deepkoopformer/source/logs/%x-%A_%a.err

set -euo pipefail

# ============================================================
# AW-HQDEIM FORECASTING — HPC EXPERIMENTS
# ============================================================
#
# Experiments:
#
#   5 datasets
#   5 temporal backbones
#   4 latent dynamics
#   3 random seeds
#
#   Total = 5 x 5 x 4 x 3 = 300 runs
#
# Each SLURM array task runs one independent experiment.
#
# GPU: NVIDIA L40S
#
# ============================================================


# ============================================================
# 1. HPC ENVIRONMENT
# ============================================================

module purge

module load cuda/12.2 || module load cuda || true
module load gcc/14 || true

source /u/alfo/dnn_env/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

export PYTHONUNBUFFERED=1


# ============================================================
# 2. WORKING DIRECTORIES
# ============================================================

WORKDIR="/u/alfo/cross_hybrid_deepkoopformer/source"

PYTHON_SCRIPT="${WORKDIR}/aw_hqdeim_forecasting.py"

# Directory containing the .npy datasets.
# Change this if datasets are stored elsewhere.

DATA_DIR="${WORKDIR}"

RESULT_ROOT="/geany/fs/scratch/alfo/DeepQDEIMFormer/results"

mkdir -p "${RESULT_ROOT}" "${RESULT_ROOT}/logs"

if [[ ! -f "${PYTHON_SCRIPT}" ]]; then
    echo "ERROR: Python file not found: ${PYTHON_SCRIPT}" >&2
    exit 1
fi


# ============================================================
# 3. DATASETS
# ============================================================
#
# Dataset                         Channels
# ------------------------------------------------------------
# pressure_surface_2020.npy       First 5
# crypto_coins.npy                All 2
# t2m_2016_2d.npy                 First 5
# wind_speeds_2020.npy            First 5
# df_cleaned_numeric_2.npy        All 6
#
# df_cleaned_numeric.npy is excluded.
#
# ============================================================

DATASETS=(
    "pressure_surface_2020.npy"
    "crypto_coins.npy"
    "t2m_2016_2d.npy"
    "wind_speeds_2020.npy"
    "df_cleaned_numeric_2.npy"
)


# ============================================================
# 4. TEMPORAL BACKBONES
# ============================================================

BACKBONES=(
    "transformer"
    "patchtst"
    "informer"
    "autoformer"
    "itransformer"
)


# ============================================================
# 5. LATENT DYNAMICS
# ============================================================
#
# standard : Direct multi-step forecasting
# koopman  : Spectrally constrained recursive Koopman
# node     : Neural ODE
# liquid   : Liquid continuous-time dynamics
#
# ============================================================

DYNAMICS=(
    "standard"
    "koopman"
    "node"
    "liquid"
)


# ============================================================
# 6. RANDOM SEEDS
# ============================================================

SEEDS=(
    12
    122
    1254
)


# ============================================================
# 7. EXPERIMENT COUNT
# ============================================================

N_DATASETS=${#DATASETS[@]}
N_BACKBONES=${#BACKBONES[@]}
N_DYNAMICS=${#DYNAMICS[@]}
N_SEEDS=${#SEEDS[@]}

TOTAL=$((N_DATASETS * N_BACKBONES * N_DYNAMICS * N_SEEDS))

IDX=${SLURM_ARRAY_TASK_ID:?Must run through SLURM array}

if (( IDX < 0 || IDX >= TOTAL )); then
    echo "ERROR: Invalid array index ${IDX}" >&2
    exit 1
fi


# ============================================================
# 8. MAP ARRAY INDEX TO EXPERIMENT
# ============================================================
#
# Ordering:
#
# Dataset -> Backbone -> Dynamics -> Seed
#
# Seeds vary fastest.
#
# Example:
#
# IDX 0:
# pressure_surface_2020 / transformer / standard / 12
#
# IDX 1:
# pressure_surface_2020 / transformer / standard / 122
#
# IDX 2:
# pressure_surface_2020 / transformer / standard / 1254
#
# IDX 3:
# pressure_surface_2020 / transformer / koopman / 12
#
# ============================================================

TMP=$IDX

SEED_IDX=$((TMP % N_SEEDS))
TMP=$((TMP / N_SEEDS))

DYNAMICS_IDX=$((TMP % N_DYNAMICS))
TMP=$((TMP / N_DYNAMICS))

BACKBONE_IDX=$((TMP % N_BACKBONES))
TMP=$((TMP / N_BACKBONES))

DATASET_IDX=$((TMP % N_DATASETS))


SEED="${SEEDS[$SEED_IDX]}"

HEAD="${DYNAMICS[$DYNAMICS_IDX]}"

BACKBONE="${BACKBONES[$BACKBONE_IDX]}"

DATASET="${DATASETS[$DATASET_IDX]}"


# ============================================================
# 9. DATASET PATH
# ============================================================

DATA_PATH="${DATA_DIR}/${DATASET}"

if [[ ! -f "${DATA_PATH}" ]]; then
    echo "ERROR: Dataset not found: ${DATA_PATH}" >&2
    exit 1
fi


# ============================================================
# 10. FEATURE / CHANNEL SELECTION
# ============================================================
#
# Large meteorological datasets:
#   Use channels 0,1,2,3,4
#
# Crypto:
#   Use channels 0,1
#
# Cleaned numeric 2:
#   Use channels 0,1,2,3,4,5
#
# ============================================================

FEATURE_ARGS=()

case "${DATASET}" in

    pressure_surface_2020.npy)
        FEATURE_ARGS=(--features "0,1,2,3,4")
        ;;

    t2m_2016_2d.npy)
        FEATURE_ARGS=(--features "0,1,2,3,4")
        ;;

    wind_speeds_2020.npy)
        FEATURE_ARGS=(--features "0,1,2,3,4")
        ;;

    crypto_coins.npy)
        FEATURE_ARGS=(--features "0,1")
        ;;

    df_cleaned_numeric_2.npy)
        FEATURE_ARGS=(--features "0,1,2,3,4,5")
        ;;

    *)
        echo "ERROR: Unknown dataset ${DATASET}" >&2
        exit 1
        ;;
esac


# ============================================================
# 11. TEMPORAL FORECASTING PARAMETERS
# ============================================================

SEQ_LEN=256

HORIZON=24

PATCH_LEN=8


# ============================================================
# 12. NEURAL NETWORK ARCHITECTURE
# ============================================================

D_MODEL=64

NUM_HEADS=4

NUM_LAYERS=2

DROPOUT=0.0


# ============================================================
# 13. AW-HQDEIM CONFIGURATION
# ============================================================

# Maximum number of selected KV tokens
BUDGET=16

# Minimum number of selected KV tokens
MIN_BUDGET=4

# Rank used by Q-DEIM pivot selection
QDEIM_RANK=8

# Number of sampled queries for attention saliency
SALIENCY_QUERIES=16

# Attention saliency weighting exponent
SALIENCY_POWER=1.0

# Differentiable selection surrogate
SELECTION_GRAD="st"

# Gate / soft-selection temperature
TEMPERATURE=0.25

# Joint forecasting-compression loss weight
COMPRESSION_LAMBDA=0.001


# ============================================================
# 14. TRAINING CONFIGURATION
# ============================================================

EPOCHS=100

BATCH_SIZE=32

LEARNING_RATE=0.0003

WEIGHT_DECAY=0.0001

GRAD_CLIP=1.0

EVAL_EVERY=5


# ============================================================
# 15. CHRONOLOGICAL DATA SPLITTING
# ============================================================

TRAIN_FRAC=0.70

VAL_FRAC=0.15

# Remaining 15% is reserved for testing.

# 0 means use all available observations.
MAX_ROWS=0


# ============================================================
# 16. KOOPMAN / ODE / LIQUID PARAMETERS
# ============================================================

DT=0.1

ODE_STEPS=4

RHO_MIN=0.05

RHO_MAX=0.99


# ============================================================
# 17. OUTPUT DIRECTORY
# ============================================================

DATASET_NAME="${DATASET%.npy}"

RUN_DIR="${RESULT_ROOT}/${DATASET_NAME}/${BACKBONE}/${HEAD}/seed_${SEED}"

mkdir -p "${RUN_DIR}"


# ============================================================
# 18. PRINT EXPERIMENT INFORMATION
# ============================================================

echo ""
echo "============================================================"
echo "       ADAPTIVE AW-HQDEIM FORECASTING EXPERIMENT"
echo "============================================================"

echo "SLURM JOB ID        : ${SLURM_JOB_ID:-none}"
echo "SLURM ARRAY INDEX   : ${IDX}"

echo "HOSTNAME            : $(hostname)"
echo "CUDA DEVICES        : ${CUDA_VISIBLE_DEVICES:-none}"

echo "------------------------------------------------------------"

echo "DATASET             : ${DATASET}"
echo "SELECTED FEATURES   : ${FEATURE_ARGS[*]}"

echo "BACKBONE            : ${BACKBONE}"
echo "DYNAMICS            : ${HEAD}"
echo "SEED                : ${SEED}"

echo "------------------------------------------------------------"

echo "SEQUENCE LENGTH     : ${SEQ_LEN}"
echo "FORECAST HORIZON    : ${HORIZON}"
echo "PATCH LENGTH        : ${PATCH_LEN}"

echo "MODEL DIMENSION     : ${D_MODEL}"
echo "ATTENTION HEADS     : ${NUM_HEADS}"
echo "LAYERS              : ${NUM_LAYERS}"

echo "------------------------------------------------------------"

echo "AW-HQDEIM ENABLED   : YES"
echo "ADAPTIVE BUDGET     : YES"

echo "MAXIMUM BUDGET      : ${BUDGET}"
echo "MINIMUM BUDGET      : ${MIN_BUDGET}"
echo "Q-DEIM RANK         : ${QDEIM_RANK}"

echo "SALIENCY QUERIES    : ${SALIENCY_QUERIES}"
echo "SELECTION GRADIENT  : ${SELECTION_GRAD}"

echo "COMPRESSION WEIGHT  : ${COMPRESSION_LAMBDA}"

echo "------------------------------------------------------------"

echo "EPOCHS              : ${EPOCHS}"
echo "BATCH SIZE          : ${BATCH_SIZE}"
echo "LEARNING RATE       : ${LEARNING_RATE}"

echo "------------------------------------------------------------"

echo "OUTPUT DIRECTORY    : ${RUN_DIR}"

echo "============================================================"

nvidia-smi || true


# ============================================================
# 19. RUN MODEL TRAINING
# ============================================================

srun python -u "${PYTHON_SCRIPT}" \
    --data "${DATA_PATH}" \
    --output "${RUN_DIR}" \
    \
    "${FEATURE_ARGS[@]}" \
    \
    --backbone "${BACKBONE}" \
    --head "${HEAD}" \
    \
    --qd \
    --budget "${BUDGET}" \
    --min-budget "${MIN_BUDGET}" \
    --rank "${QDEIM_RANK}" \
    \
    --saliency-queries "${SALIENCY_QUERIES}" \
    --saliency-power "${SALIENCY_POWER}" \
    \
    --selection-grad "${SELECTION_GRAD}" \
    --temperature "${TEMPERATURE}" \
    \
    --adaptive-budget \
    --inference-crop \
    \
    --compression-lambda "${COMPRESSION_LAMBDA}" \
    \
    --seq-len "${SEQ_LEN}" \
    --horizon "${HORIZON}" \
    --patch-len "${PATCH_LEN}" \
    \
    --d-model "${D_MODEL}" \
    --heads "${NUM_HEADS}" \
    --layers "${NUM_LAYERS}" \
    --dropout "${DROPOUT}" \
    \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --lr "${LEARNING_RATE}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --clip "${GRAD_CLIP}" \
    --eval-every "${EVAL_EVERY}" \
    \
    --train-frac "${TRAIN_FRAC}" \
    --val-frac "${VAL_FRAC}" \
    --max-rows "${MAX_ROWS}" \
    \
    --dt "${DT}" \
    --ode-steps "${ODE_STEPS}" \
    --rho "${RHO_MAX}" \
    --rho-min "${RHO_MIN}" \
    \
    --seed "${SEED}"


# ============================================================
# 20. COMPLETION MESSAGE
# ============================================================

echo ""
echo "============================================================"
echo "                  EXPERIMENT COMPLETED"
echo "============================================================"

echo "Dataset  : ${DATASET}"
echo "Backbone : ${BACKBONE}"
echo "Dynamics : ${HEAD}"
echo "Seed     : ${SEED}"

echo "Results  : ${RUN_DIR}"

echo "============================================================"
