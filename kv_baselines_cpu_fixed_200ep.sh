#!/bin/bash -l
#SBATCH --job-name=kv_baselines_cpu
#SBATCH --partition=s.geany
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=168:00:00
#SBATCH --array=0-1139%70
#SBATCH --output=/geany/fs/scratch/alfo/DeepQDEIMFormer/results_kv_ratio_baselines_corrected_200ep/logs/cpu-%A_%a.out
#SBATCH --error=/geany/fs/scratch/alfo/DeepQDEIMFormer/results_kv_ratio_baselines_corrected_200ep/logs/cpu-%A_%a.err

# 1140 runs: 3 selectors * 300 + H2O * 240 (no iTransformer).
# Do not include Full or AW-HQDEIM.

set -euo pipefail

WORKDIR="/u/alfo/cross_hybrid_deepkoopformer/source"
PYTHON_SCRIPT="${WORKDIR}/deepqdeimformer_budget_ratio.py"
DATA_DIR="${WORKDIR}"
RESULT_ROOT="/geany/fs/scratch/alfo/DeepQDEIMFormer/results_kv_ratio_baselines_corrected_200ep"

# Override with: sbatch --export=ALL,BUDGET_RATIO=0.50 <script>
BUDGET_RATIO="${BUDGET_RATIO:-0.25}"
RATIO_TAG="ratio_${BUDGET_RATIO//./p}"

# Array mapping: seeds fastest, followed by latent head, backbone, dataset, method.
DATASETS=(
    "pressure_surface_2020.npy"
    "crypto_coins.npy"
    "t2m_2016_2d.npy"
    "wind_speeds_2020.npy"
    "df_cleaned_numeric_2.npy"
)
ALL_BACKBONES=(transformer patchtst informer autoformer itransformer)
H2O_BACKBONES=(transformer patchtst informer autoformer)
DYNAMICS=(standard koopman node liquid)
SEEDS=(12 122 1254)

SEQ_LEN=256
HORIZON=24
PATCH_LEN=8
D_MODEL=64
NUM_HEADS=4
NUM_LAYERS=2
DROPOUT=0.0
MIN_BUDGET=4
QDEIM_RANK=8
SALIENCY_QUERIES=16
SALIENCY_POWER=1.0
SELECTION_GRAD=st
TEMPERATURE=0.25
COMPRESSION_LAMBDA=0.001
SNAP_WINDOW=5
H2O_RECENT_FRACTION=0.25
EPOCHS=200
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

module purge
module load gcc/14 || true
source /u/alfo/dnn_env/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1

[[ -f "$PYTHON_SCRIPT" ]] || { echo "Missing Python script: $PYTHON_SCRIPT" >&2; exit 1; }
IDX="${SLURM_ARRAY_TASK_ID:?Submit through sbatch --array}"

# Four CPU-friendly methods. Each of the first three has 300 combinations;
# encoder_h2o has 240, excluding iTransformer (unsupported by Python CLI).
if (( IDX < 0 || IDX >= 1140 )); then
    echo "CPU array index must be in [0,1139]" >&2; exit 1
fi
if (( IDX < 900 )); then
    CPU_METHODS=(random_kv attention_topk encoder_snapkv)
    METHOD=${CPU_METHODS[$((IDX / 300))]}
    LOCAL_IDX=$((IDX % 300))
    BACKBONES=("${ALL_BACKBONES[@]}")
else
    METHOD=encoder_h2o
    LOCAL_IDX=$((IDX - 900))
    BACKBONES=("${H2O_BACKBONES[@]}")
fi

N_SEEDS=${#SEEDS[@]}
N_DYNAMICS=${#DYNAMICS[@]}
N_BACKBONES=${#BACKBONES[@]}
N_DATASETS=${#DATASETS[@]}

if (( LOCAL_IDX < 0 || LOCAL_IDX >= N_SEEDS*N_DYNAMICS*N_BACKBONES*N_DATASETS )); then
    echo "Invalid local array index: $LOCAL_IDX" >&2
    exit 1
fi

TMP=$LOCAL_IDX
SEED=${SEEDS[$((TMP % N_SEEDS))]}
TMP=$((TMP / N_SEEDS))
HEAD=${DYNAMICS[$((TMP % N_DYNAMICS))]}
TMP=$((TMP / N_DYNAMICS))
BACKBONE=${BACKBONES[$((TMP % N_BACKBONES))]}
TMP=$((TMP / N_BACKBONES))
DATASET=${DATASETS[$((TMP % N_DATASETS))]}

DATA_PATH="${DATA_DIR}/${DATASET}"
[[ -f "$DATA_PATH" ]] || { echo "Missing data file: $DATA_PATH" >&2; exit 1; }

case "$DATASET" in
    crypto_coins.npy) FEATURE_ARGS=(--features 0,1) ;;
    df_cleaned_numeric_2.npy) FEATURE_ARGS=(--features 0,1,2,3,4,5) ;;
    pressure_surface_2020.npy|t2m_2016_2d.npy|wind_speeds_2020.npy)
        FEATURE_ARGS=(--features 0,1,2,3,4) ;;
    *) echo "Unrecognized dataset $DATASET" >&2; exit 1 ;;
esac

DATASET_NAME=${DATASET%.npy}
RUN_DIR="${RESULT_ROOT}/${RATIO_TAG}/${METHOD}/${DATASET_NAME}/${BACKBONE}/${HEAD}/seed_${SEED}"
mkdir -p "$RUN_DIR"

# Prevent repeated submissions from clobbering previously completed runs.
if [[ -s "$RUN_DIR/metrics.json" && -s "$RUN_DIR/best.pt" ]]; then
    echo "Skipping completed experiment: $RUN_DIR"
    exit 0
fi

echo "Job ${SLURM_JOB_ID:-?} task ${IDX}; host $(hostname)"
echo "Method=$METHOD Dataset=$DATASET Backbone=$BACKBONE Head=$HEAD Seed=$SEED Ratio=$BUDGET_RATIO"
echo "Results=$RUN_DIR"

srun python -u "$PYTHON_SCRIPT" \
    --data "$DATA_PATH" \
    --output "$RUN_DIR" \
    "${FEATURE_ARGS[@]}" \
    --method "$METHOD" \
    --backbone "$BACKBONE" \
    --head "$HEAD" \
    --budget-ratio "$BUDGET_RATIO" \
    --no-adaptive-budget \
    --min-budget "$MIN_BUDGET" \
    --rank "$QDEIM_RANK" \
    --saliency-queries "$SALIENCY_QUERIES" \
    --saliency-power "$SALIENCY_POWER" \
    --selection-grad "$SELECTION_GRAD" \
    --temperature "$TEMPERATURE" \
    --compression-lambda "$COMPRESSION_LAMBDA" \
    --snap-window "$SNAP_WINDOW" \
    --h2o-recent-fraction "$H2O_RECENT_FRACTION" \
    --seq-len "$SEQ_LEN" \
    --horizon "$HORIZON" \
    --patch-len "$PATCH_LEN" \
    --d-model "$D_MODEL" \
    --heads "$NUM_HEADS" \
    --layers "$NUM_LAYERS" \
    --dropout "$DROPOUT" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --lr "$LEARNING_RATE" \
    --weight-decay "$WEIGHT_DECAY" \
    --clip "$GRAD_CLIP" \
    --eval-every "$EVAL_EVERY" \
    --train-frac "$TRAIN_FRAC" \
    --val-frac "$VAL_FRAC" \
    --max-rows "$MAX_ROWS" \
    --dt "$DT" \
    --ode-steps "$ODE_STEPS" \
    --rho "$RHO_MAX" \
    --rho-min "$RHO_MIN" \
    --seed "$SEED"

# Verify the saved configuration corresponds to the scheduled task.
python - "$RUN_DIR/config.json" "$RUN_DIR/metrics.json" "$BACKBONE" "$HEAD" "$METHOD" "$EPOCHS" <<'PY_CHECK'
import json, sys
config, metrics = [json.load(open(p)) for p in sys.argv[1:3]]
backbone, head, method, epochs = sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
for name, actual, expected in (
    ('backbone', config['backbone'], backbone),
    ('head', config['head'], head),
    ('method', config['method'], method),
    ('epochs', config['epochs'], epochs),
    ('metrics.backbone', metrics['backbone'], backbone),
    ('metrics.head', metrics['head'], head),
    ('metrics.method', metrics['method'], method),
):
    if actual != expected:
        raise SystemExit(f'Configuration mismatch: {name}={actual!r}, expected {expected!r}')
print('Verified saved backbone, head, method and epochs', flush=True)
PY_CHECK

echo "COMPLETED: $RUN_DIR"
