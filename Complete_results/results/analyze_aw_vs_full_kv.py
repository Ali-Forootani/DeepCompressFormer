#!/usr/bin/env python3
"""Statistical analysis for run_aw_hqdeim_vs_full_kv_slurm_adv.sh.

Reads results/{full_kv,aw_hqdeim}/DATASET/BACKBONE/DYNAMICS/horizon_H/seed_S/metrics.json
and optionally config.json. Reports per-dataset statistics, aggregating the 3
seeds *within* each method/backbone/dynamics/horizon configuration. Pairwise
comparisons match the same dataset, backbone, dynamics, horizon and seed.

Usage:
 python analyze_aw_vs_full_kv.py --root /home/forootani/Documents/Koopformer/DeepQDEIMFormer/results
 python analyze_aw_vs_full_kv.py --root ./results --no-plots

Outputs ROOT/statistical_analysis/aw_vs_full_kv/.
Requires numpy, pandas; matplotlib optional unless --no-plots.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

DATASETS = ['pressure_surface_2020', 'crypto_coins', 't2m_2016_2d',
            'wind_speeds_2020', 'df_cleaned_numeric_2']
BACKBONES = ['transformer', 'patchtst', 'informer', 'autoformer', 'itransformer']
DYNAMICS = ['standard', 'koopman', 'node', 'liquid']
HORIZONS = [4, 8, 16, 24]
SEEDS = [12, 122, 1254]
METHODS = ['full_kv', 'aw_hqdeim']
METRICS = ['train_mse', 'validation_mse', 'test_mse', 'test_mae',
           'elapsed_seconds', 'parameters', 'best_epoch', 'mean_budget']
KEY = ['dataset', 'backbone', 'dynamics', 'horizon', 'seed']
CONFIG = ['dataset', 'method', 'backbone', 'dynamics', 'horizon']


def read_json(p):
    try:
        return json.loads(p.read_text())
    except (ValueError, OSError) as exc:
        print(f'[WARN] Unreadable {p}: {exc}')
        return None


def build_runs(root):
    rows, completeness = [], []
    for dataset in DATASETS:
        for method in METHODS:
            for backbone in BACKBONES:
                for dynamics in DYNAMICS:
                    for horizon in HORIZONS:
                        for seed in SEEDS:
                            folder = root / method / dataset / backbone / dynamics / f'horizon_{horizon}' / f'seed_{seed}'
                            metricfile = folder / 'metrics.json'
                            record = dict(dataset=dataset, method=method, backbone=backbone,
                                          dynamics=dynamics, horizon=horizon, seed=seed,
                                          path=str(folder))
                            if not metricfile.exists():
                                completeness.append({**record, 'status': 'missing_metrics'})
                                continue
                            metrics = read_json(metricfile)
                            if not isinstance(metrics, dict):
                                completeness.append({**record, 'status': 'invalid_metrics'})
                                continue
                            cfg = read_json(folder / 'config.json') if (folder / 'config.json').exists() else {}
                            if cfg is None:
                                cfg = {}
                            mismatch = []
                            for field, expected in [('seed', seed), ('horizon', horizon),
                                                    ('backbone', backbone), ('head', dynamics)]:
                                value = cfg.get(field, metrics.get(field))
                                if value is not None and str(value) != str(expected):
                                    mismatch.append(f'{field}={value}')
                            qd = cfg.get('qd', metrics.get('qd'))
                            if qd is not None and bool(qd) != (method == 'aw_hqdeim'):
                                mismatch.append(f'qd={qd}')
                            if mismatch:
                                completeness.append({**record, 'status': 'configuration_mismatch: ' + '; '.join(mismatch)})
                                continue
                            for col in METRICS:
                                if col == 'mean_budget':
                                    budgets = metrics.get('layer_mean_budget')
                                    if isinstance(budgets, list):
                                        budgets = [v for v in budgets if v is not None]
                                        value = float(np.mean(budgets)) if budgets else np.nan
                                    else:
                                        value = np.nan
                                else:
                                    value = metrics.get(col, np.nan)
                                try:
                                    record[col] = float(value)
                                except (TypeError, ValueError):
                                    record[col] = np.nan
                            # Dataset-dependent target count in attention blocks.
                            feature_count = {'crypto_coins':2, 'df_cleaned_numeric_2':6}.get(dataset, 5)
                            base_tokens = (256 // 8 if backbone == 'patchtst' else
                                           feature_count if backbone == 'itransformer' else 256)
                            record['input_attention_tokens'] = base_tokens
                            record['budget_fraction_first_layer'] = (record['mean_budget'] / base_tokens
                                                                      if np.isfinite(record['mean_budget']) and base_tokens else np.nan)
                            record['test_to_train_ratio'] = (record['test_mse'] / record['train_mse']
                                                              if record['train_mse'] > 0 else np.nan)
                            record['generalization_gap_percent'] = (100*(record['test_to_train_ratio']-1)
                                                                    if np.isfinite(record['test_to_train_ratio']) else np.nan)
                            if not np.isfinite(record['test_mse']):
                                completeness.append({**record, 'status': 'invalid_test_mse'})
                                continue
                            rows.append(record)
                            completeness.append({**{k: record[k] for k in ['dataset','method','backbone','dynamics','horizon','seed','path']}, 'status': 'complete'})
    return pd.DataFrame(rows), pd.DataFrame(completeness)


def aggregate(df, groups):
    if df.empty:
        return pd.DataFrame()
    keys = [*groups]
    agg_cols = [m for m in METRICS + ['budget_fraction_first_layer', 'test_to_train_ratio',
                                       'generalization_gap_percent'] if m in df.columns]
    parts = df.groupby(keys, dropna=False, sort=False)
    out = parts.size().rename('n_runs').to_frame()
    out['n_seeds'] = parts['seed'].nunique()
    for m in agg_cols:
        g = parts[m]
        out[m + '_mean'] = g.mean()
        out[m + '_std'] = g.std(ddof=1)  # sample SD; NaN when only 1 value
        out[m + '_median'] = g.median()
        out[m + '_min'] = g.min()
        out[m + '_max'] = g.max()
    return out.reset_index()


def paired(df):
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    measures = ['test_mse', 'test_mae', 'train_mse', 'validation_mse', 'elapsed_seconds', 'mean_budget']
    lhs = df[df.method == 'full_kv'][KEY + measures]
    rhs = df[df.method == 'aw_hqdeim'][KEY + measures]
    pairs = lhs.merge(rhs, on=KEY, how='inner', suffixes=('_full', '_aw'), validate='one_to_one')
    for metric in ['test_mse', 'test_mae', 'train_mse', 'validation_mse']:
        f, a = pairs[f'{metric}_full'], pairs[f'{metric}_aw']
        pairs[f'{metric}_improvement_pct'] = 100 * (f - a) / f.where(f > 0)
        pairs[f'{metric}_log_ratio'] = np.log(a.where(a > 0) / f.where(f > 0))
    pairs['aw_wins_test_mse'] = pairs['test_mse_aw'] < pairs['test_mse_full']
    pairs['runtime_reduction_pct'] = 100 * (pairs['elapsed_seconds_full'] - pairs['elapsed_seconds_aw']) / pairs['elapsed_seconds_full'].where(pairs['elapsed_seconds_full'] > 0)
    parts = pairs.groupby(['dataset', 'backbone', 'dynamics', 'horizon'], sort=False)
    out = parts.size().rename('n_pairs').to_frame()
    out['wins_aw'] = parts['aw_wins_test_mse'].sum()
    out['ties'] = parts.apply(lambda x: int((x['test_mse_aw'] == x['test_mse_full']).sum()), include_groups=False)
    for metric in ['test_mse', 'test_mae', 'train_mse', 'validation_mse']:
        col = f'{metric}_improvement_pct'
        out[col + '_mean'] = parts[col].mean()
        out[col + '_std'] = parts[col].std(ddof=1)
        out[col + '_median'] = parts[col].median()
        col = f'{metric}_log_ratio'
        out[col + '_mean'] = parts[col].mean()
        out[col + '_std'] = parts[col].std(ddof=1)
    out['runtime_reduction_pct_mean'] = parts['runtime_reduction_pct'].mean()
    out['runtime_reduction_pct_std'] = parts['runtime_reduction_pct'].std(ddof=1)
    return pairs, out.reset_index()


def write_csv(df, path):
    if not df.empty:
        df.to_csv(path, index=False, float_format='%.12g')


def plot_mse(summary, dst, dataset):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for method in METHODS:
        sub = summary[summary.method == method]
        if sub.empty:
            continue
        # Each panel is one horizon; rows = backbone, columns = head
        for horizon in HORIZONS:
            h = sub[sub.horizon == horizon]
            heat = h.pivot(index='backbone', columns='dynamics', values='test_mse_mean').reindex(index=BACKBONES, columns=DYNAMICS)
            if heat.notna().sum().sum() == 0:
                continue
            fig, ax = plt.subplots(figsize=(9, 5))
            arr = heat.to_numpy(dtype=float)
            im = ax.imshow(np.ma.masked_invalid(np.log10(np.maximum(arr, np.finfo(float).tiny))), aspect='auto', cmap='viridis')
            for i in range(len(BACKBONES)):
                for j in range(len(DYNAMICS)):
                    if np.isfinite(arr[i, j]):
                        ax.text(j, i, f'{arr[i,j]:.2g}', ha='center', va='center', fontsize=9, color='white')
            ax.set_xticks(range(len(DYNAMICS)), DYNAMICS)
            ax.set_yticks(range(len(BACKBONES)), BACKBONES)
            ax.set_title(f'{dataset} | {method} | H={horizon} | mean test MSE (3 seeds)')
            fig.colorbar(im, ax=ax, label='log10(mean test MSE)')
            fig.tight_layout()
            fig.savefig(dst / f'heatmap_test_mse_{method}_h{horizon}.png', dpi=180)
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=Path.cwd(), help='Results folder containing full_kv/ and aw_hqdeim/')
    ap.add_argument('--output', type=Path, default=None, help='Default ROOT/statistical_analysis/aw_vs_full_kv')
    ap.add_argument('--no-plots', action='store_true')
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    if not any((root / m).is_dir() for m in METHODS):
        ap.error(f'Neither full_kv/ nor aw_hqdeim/ exists under {root}')
    outdir = args.output or root / 'statistical_analysis' / 'aw_vs_full_kv'
    outdir.mkdir(parents=True, exist_ok=True)
    runs, completeness = build_runs(root)
    write_csv(completeness, outdir / 'run_completeness.csv')
    if runs.empty:
        print('No complete metrics.json files found. See run_completeness.csv and verify directory layout.')
        return
    write_csv(runs, outdir / 'all_runs.csv')
    main_groups = ['dataset', 'method', 'backbone', 'dynamics', 'horizon']
    summary = aggregate(runs, main_groups)
    write_csv(summary, outdir / 'seed_averaged_all_datasets.csv')
    pairs, paired_summary = paired(runs)
    write_csv(pairs, outdir / 'matched_seed_pairs_all_datasets.csv')
    write_csv(paired_summary, outdir / 'paired_comparison_all_datasets.csv')
    for dataset in DATASETS:
        dst = outdir / dataset
        dst.mkdir(exist_ok=True)
        sub = runs[runs.dataset == dataset]
        write_csv(sub, dst / 'all_runs.csv')
        smry = summary[summary.dataset == dataset].copy()
        write_csv(smry, dst / 'seed_averaged.csv')
        write_csv(aggregate(sub, ['dataset','method','backbone','dynamics']), dst / 'pooled_over_horizons_descriptive_only.csv')
        write_csv(aggregate(sub, ['dataset','method','horizon']), dst / 'by_method_horizon_descriptive_only.csv')
        write_csv(aggregate(sub, ['dataset','method','backbone']), dst / 'by_method_backbone_descriptive_only.csv')
        write_csv(aggregate(sub, ['dataset','method','dynamics']), dst / 'by_method_dynamics_descriptive_only.csv')
        psub = pairs[pairs.dataset == dataset] if not pairs.empty else pairs
        write_csv(psub, dst / 'matched_seed_pairs.csv')
        write_csv(paired_summary[paired_summary.dataset == dataset] if not paired_summary.empty else paired_summary,
                  dst / 'paired_vs_full_kv.csv')
        write_csv(completeness[completeness.dataset == dataset], dst / 'run_completeness.csv')
        if not smry.empty:
            for method in METHODS:
                s = smry[smry.method == method].sort_values('test_mse_mean')
                write_csv(s, dst / f'ranking_{method}.csv')
            if not args.no_plots:
                try:
                    plot_mse(smry, dst, dataset)
                except ImportError:
                    print('[WARN] matplotlib unavailable; run --no-plots or install matplotlib')
        expected = len(METHODS)*len(BACKBONES)*len(DYNAMICS)*len(HORIZONS)*len(SEEDS)
        print(f'{dataset}: {len(sub)}/{expected} runs; {len(psub)}/240 matched pairs')
    complete_pairs = len(pairs)
    print(f'\nTOTAL: {len(runs)}/2400 completed; {complete_pairs}/1200 matched pairs')
    print(f'Analysis saved to: {outdir}')
    print('NOTE: seed_averaged.csv contains exactly one row per method/backbone/dynamics/horizon;')
    print('      *_std is sample SD across available seeds (NaN if n=1).')
    print('      Pooled-over-horizon reports are descriptive only: do not treat configurations as independent seeds.')
    print('      Runtime includes training and evaluation; token-budget fraction is not measured memory/FLOP reduction.')

if __name__ == '__main__':
    main()
