# DeepCompressFormer

**DeepCompressFormer: Attention-Weighted Key–Value Token Compression for Transformer-Based Time-Series Forecasting**

Ali Forootani, Raffaele Iervolino, and Jochen Buettner

## Overview

DeepCompressFormer is a modular PyTorch research framework for multivariate time-series forecasting with key–value (KV) token compression. It combines lightweight Transformer-based encoder variants, interchangeable KV-selection mechanisms, and latent dynamical models.

The framework preserves the query sequence and scaled dot-product softmax attention while selecting representative key–value pairs independently for each attention head. The proposed attention-weighted hierarchical Q-DEIM (AW-HQDEIM) selector combines sampled-query attention relevance with reduced-subspace geometry. The implementation uses batched thin SVD and greedy pivoting followed by residual-based token selection.

The accompanying manuscript investigates forecasting accuracy, theoretical compression stability, and the accuracy–compression–complexity trade-off across 2,040 experiments. A nominal retention ratio of 25% yields average KV-token reductions of approximately 70–75%, depending on the backbone and dataset. Reduced token counts do not necessarily imply equivalent end-to-end runtime savings.

## Supported configurations

### Attention backbones

| CLI argument | Representation |
| --- | --- |
| `transformer` | Temporal tokens |
| `patchtst` | Nonoverlapping multivariate patches |
| `informer` | Temporal tokens with interlayer pooling |
| `autoformer` | Moving-average detrending and temporal tokens |
| `itransformer` | Variable-wise tokens |

These are lightweight research variants sharing a common attention-block implementation, not complete reproductions of the original architectures.

### Latent dynamics

| CLI argument | Latent prediction |
| --- | --- |
| `standard` | Direct horizon-dependent linear prediction |
| `koopman` | Contractive, symmetric Koopman-structured linear evolution |
| `node` | Neural ODE with explicit Euler integration |
| `liquid` | Liquid time-constant dynamics with state-dependent relaxation |

### KV-selection mechanisms

| CLI argument | Description |
| --- | --- |
| `full` | Uncompressed attention (Full-KV reference) |
| `aw_hqdeim` | Attention-weighted joint KV subspace selection |
| `random_kv` | Uniform random selection without replacement |
| `attention_topk` | Top-K positions ranked by sampled-query attention relevance |
| `qdeim` | Unweighted joint KV subspace selection |
| `encoder_snapkv` | Attention relevance with local average smoothing |
| `encoder_h2o` | Attention heavy hitters combined with recent temporal tokens |

Encoder SnapKV and encoder H2O are encoder-oriented adaptations, **not** implementations of their original autoregressive KV-cache algorithms. Encoder H2O does not support iTransformer because its tokens represent variables rather than temporal positions.

## Repository layout

The following layout assumes the supplied Python program, Slurm scripts, and prepared data are placed in the repository root, matching the original scripts' organization.

```text
DeepCompressFormer/
├── README.md
├── deepqdeimformer_budget_ratio.py
├── submit_kv_baselines_fixed_200ep.sh
├── kv_baselines_cpu_fixed_200ep.sh
├── kv_qdeim_gpu_fixed_200ep.sh
├── pressure_surface_2020.npy
├── crypto_coins.npy
├── t2m_2016_2d.npy
├── wind_speeds_2020.npy
└── df_cleaned_numeric_2.npy
```

The dataset files must be obtained or prepared separately if they are not included in the repository.

## Installation

A recent Python 3 environment (Python 3.10 or later recommended) and a compatible PyTorch installation are required. The core dependencies are NumPy, PyTorch, and scikit-learn. Pandas is needed for CSV input.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy torch scikit-learn pandas
```

For GPU runs, install a CUDA-compatible PyTorch build suitable for your system. The original Slurm GPU script attempts to load CUDA 12.2, with a fallback to the cluster's default CUDA module. Exact Python and package versions from the original environment should be recorded separately for strict reproducibility.

The program automatically uses CUDA when available; append `--cpu` to explicitly select CPU execution.

## Datasets

The manuscript considers five real-world multivariate time series.

| Dataset | Expected prepared file | Zero-based feature indices | Source |
| --- | --- | --- | --- |
| Surface pressure | `pressure_surface_2020.npy` | 0,1,2,3,4 | [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview) |
| Cryptocurrency | `crypto_coins.npy` | 0,1 | [Cryptocurrency Data Analysis](https://github.com/Chisomnwa/Cryptocurrency-Data-Analysis) |
| Near-surface air temperature | `t2m_2016_2d.npy` | 0,1,2,3,4 | [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview) |
| Wind speed | `wind_speeds_2020.npy` | 0,1,2,3,4 | [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview) |
| Electricity generation | `df_cleaned_numeric_2.npy` | 0,1,2,3,4,5 | [Energy Demand and Electricity Price Forecasting](https://github.com/afshinfaramarzi/Energy-Demand-electricity-price-Forecasting/tree/main) |

The ERA5 datasets represent atmospheric variables over Germany; the energy dataset contains Spanish electricity generation data.

The loader accepts two-dimensional arrays of shape `[time, features]` in NPY, NPZ (first stored array), or CSV (numeric columns only) format. Rows must be chronologically ordered, contain finite values, and provide sufficient observations for the selected window and horizon. Feature indices refer to the columns in the prepared arrays, not necessarily the original raw data.

The source links above identify the underlying data sources. Exact reproduction additionally requires the same prepared arrays, feature ordering, sampling, and preprocessing used in the manuscript.

### Forecasting protocol

- Chronological training/validation/test proportions: 70% / 15% / 15%.
- Feature-wise min–max scaling fitted only on the training observations.
- Historical input length: 256; forecasting horizon: 24.
- Unit-stride sliding windows with disjoint forecast-target intervals between splits.
- Validation and test inputs may use historical observations from preceding splits.
- Forecasting metrics are calculated on normalized targets.

## Running an experiment

Run the following command from the repository root to reproduce one AW-HQDEIM / PatchTST / Koopman configuration for the pressure dataset.

```bash
python deepqdeimformer_budget_ratio.py \
    --data pressure_surface_2020.npy \
    --output results/aw_hqdeim/pressure/patchtst/koopman/seed_12 \
    --features 0,1,2,3,4 \
    --method aw_hqdeim \
    --backbone patchtst --head koopman \
    --budget-ratio 0.25 --no-adaptive-budget \
    --min-budget 4 --rank 8 \
    --saliency-queries 16 --saliency-power 1.0 \
    --selection-grad st --temperature 0.25 \
    --compression-lambda 0.001 \
    --snap-window 5 --h2o-recent-fraction 0.25 \
    --seq-len 256 --horizon 24 --patch-len 8 \
    --d-model 64 --heads 4 --layers 2 --dropout 0.0 \
    --epochs 200 --batch-size 32 --lr 0.0003 \
    --weight-decay 0.0001 --clip 1.0 --eval-every 5 \
    --train-frac 0.70 --val-frac 0.15 --max-rows 0 \
    --dt 0.1 --ode-steps 4 --rho 0.99 --rho-min 0.05 \
    --seed 12 --cpu
```

For a matched Full-KV experiment, replace `--method aw_hqdeim` with `--method full` and use a separate output directory. In Full-KV mode the retention ratio does not reduce the number of KV tokens. For Q-DEIM on a CUDA-equipped system, select `--method qdeim` and omit `--cpu`.

To view all available command-line options:

```bash
python deepqdeimformer_budget_ratio.py --help
```

**Important:** The manuscript uses the explicit settings above, not all of the Python CLI defaults. In particular, `--max-rows 0` uses the full dataset, `--epochs 200` overrides the default 100 epochs, and `--no-adaptive-budget` disables the adaptive allocation that AW-HQDEIM otherwise enables by default.

For each compressed attention layer with N input tokens, the fixed ratio r determines the retained token count as M = min(N, max(1, ceil(r × N))). The realized reduction is therefore backbone-dependent, especially for variable-wise tokens. The `--min-budget` parameter controls the lower limit of adaptive gating (capped by M), not a minimum of four retained tokens in fixed-ratio mode.

## Experimental settings

| Parameter | Value |
| --- | --- |
| Historical window / forecast horizon | 256 / 24 |
| Patch length | 8 |
| Representation dimension | 64 |
| Attention heads / encoder blocks | 4 / 2 |
| Feedforward dimension | 256 |
| Dropout | 0 |
| Nominal KV-retention ratio | 0.25 |
| Maximum SVD rank | 8 |
| Sampled saliency queries / exponent | 16 / 1.0 |
| Selection gradient / temperature | Straight-through / 0.25 |
| Compression regularization coefficient | 0.001 |
| SnapKV smoothing window | 5 |
| H2O recent-token fraction | 0.25 |
| Optimizer | AdamW |
| Epochs / batch size | 200 / 32 |
| Learning rate / weight decay | 0.0003 / 0.0001 |
| Gradient clipping | Global norm 1.0 |
| Validation schedule | Epoch 1, every 5 epochs, and final epoch |
| Koopman eigenvalue bounds | 0.05–0.99 |
| NODE / liquid integration | Euler, interval 0.1, 4 substeps (step size 0.025) |
| Random seeds | 12, 122, 1254 |

The checkpoint with the lowest validation MSE is used for final testing. With the fixed token budget, the compression regularizer is independent of the model parameters. Straight-through gradients approximate the discrete selection operation; random KV uses ordinary gather gradients.

## HPC execution with Slurm

Before submission, edit the original scripts to match your cluster:

- Set `WORKDIR`, `DATA_DIR`, `RESULT_ROOT`, and the Python virtual environment activation path.
- Update the Slurm partitions, GPU resource specification, module names, time limits, and absolute log paths in the `#SBATCH` directives as appropriate.
- Ensure the log directory exists **before** calling `sbatch`.
- Make the Python file and five prepared arrays accessible from every compute node.

The provided wrapper submits the corrected 200-epoch CPU and GPU baseline arrays:

```bash
bash submit_kv_baselines_fixed_200ep.sh
```

The paper uses a 0.25 retention ratio. To launch a separate sensitivity experiment at 0.50:

```bash
BUDGET_RATIO=0.50 bash submit_kv_baselines_fixed_200ep.sh
```

Alternatively, submit the arrays separately after creating the configured log directory:

```bash
sbatch --export=ALL,BUDGET_RATIO=0.25 kv_baselines_cpu_fixed_200ep.sh
sbatch --export=ALL,BUDGET_RATIO=0.25 kv_qdeim_gpu_fixed_200ep.sh
```

### Experiment count and hardware allocation

| Selector | Runs | Execution environment |
| --- | ---: | --- |
| Full-KV | 300 | CPU |
| AW-HQDEIM | 300 | CPU |
| Random-KV | 300 | CPU |
| Attention TopK | 300 | CPU |
| Q-DEIM | 300 | GPU |
| Encoder SnapKV | 300 | CPU |
| Encoder H2O | 240 | CPU |
| **Total** | **2,040** | |

Each unrestricted selector covers 5 datasets × 5 backbones × 4 latent heads × 3 seeds = 300 configurations. Encoder H2O excludes iTransformer, reducing its count to 240.

- CPU baseline jobs: 1,140 tasks (up to 70 concurrent), each requesting 8 CPU cores and 48 GB RAM.
- Q-DEIM jobs: 300 tasks (up to 8 concurrent), each requesting one NVIDIA L40S GPU, 8 CPU cores, and 32 GB host RAM.
- Both arrays request a maximum wall time of 168 hours per task.
- Full-KV and AW-HQDEIM account for the remaining 600 CPU experiments. The supplied baseline scripts explicitly exclude those two methods. Run them using the single-experiment command above over all datasets, backbones, latent heads, and seeds, or use separate Slurm arrays with the same settings. Their original submission scripts are not part of the supplied baseline launcher.

The array index varies over seeds first, followed by dynamics, backbone, dataset, and method. Completed tasks with nonempty `metrics.json` and `best.pt` are skipped. A post-run check verifies the recorded backbone, dynamics, selector, and configured number of epochs.

## Output files

Each run writes:

| File | Contents |
| --- | --- |
| `config.json` | Complete command-line configuration |
| `metrics.json` | Train/validation/test MSE, test MAE, runtime, layer token counts and budgets, parameter count, best epoch, split sizes |
| `best.pt` | Model state dictionary selected by validation MSE |
| `history.csv` | Epoch, training MSE, validation MSE and MAE at evaluation checkpoints |
| `test_predictions.npy` | Normalized test forecasts |
| `test_targets.npy` | Normalized ground-truth test targets |

The original baseline arrays organize their results as:

```text
RESULT_ROOT/
└── ratio_0p25/
    └── METHOD/
        └── DATASET/
            └── BACKBONE/
                └── HEAD/
                    └── seed_SEED/
```

Slurm stdout/stderr files are written to the configured results log directory.

For each experiment, RMSE can be computed as the square root of the recorded test MSE. Layer-specific KV reductions can be derived from the recorded input token counts and mean selected budgets; use a consistent aggregation convention when summarizing architectures. The training script does not itself generate the manuscript's aggregate statistical tables.

## Reproducibility and limitations

- Use matched dataset, backbone, latent head, seed, and retention settings when comparing selectors.
- The reported benchmark uses the SVD-based implementation. Optional adaptive budgets and inference cropping are available in the code but are not used in the fixed-budget comparison.
- Random selection is stochastic during evaluation, and the program seeds Python, NumPy, and PyTorch without enforcing fully deterministic algorithms.
- The recorded elapsed time includes training, validation, checkpointing, and final evaluations. It is not isolated inference latency. Since Q-DEIM uses GPUs and the other campaigns use CPUs, the measured times are descriptive rather than hardware-normalized speedups.
- The reduction in KV-token counts does not account for every selection, projection, or training operation; it should not be equated directly with FLOP or memory savings.
- Exact reproduction requires the original prepared arrays, compatible dependencies, and consistent experimental settings.

## Citation

If you use DeepCompressFormer in your research, please cite the accompanying manuscript.

```bibtex
@unpublished{forootani_deepcompressformer,
  title  = {{DeepCompressFormer}: Attention-Weighted Key--Value
            Token Compression for Transformer-Based Time-Series Forecasting},
  author = {Forootani, Ali and Iervolino, Raffaele and Buettner, Jochen},
  note   = {Manuscript}
}
```

Update this entry with the preprint identifier or publication details when available.

## Contact

Ali Forootani — Max Planck Institute of Geoanthropology, Jena, Germany  
Email: [aliforootani@ieee.org](mailto:aliforootani@ieee.org)
