#!/usr/bin/env python3
"""Per-dataset statistical analysis of DeepQDEIMFormer experiments.

Usage:
  python analyze_deepqdeim_results.py --root /home/forootani/Documents/Koopformer/DeepQDEIMFormer/results --family aw_hqdeim
  python analyze_deepqdeim_results.py --root /path/to/results --family all

Each family and dataset is analyzed separately. No cross-dataset pooling.
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    from scipy import stats
except ImportError:
    stats = None

DATASETS = ['pressure_surface_2020', 'crypto_coins', 't2m_2016_2d',
            'wind_speeds_2020', 'df_cleaned_numeric_2']
BACKBONES = ['transformer', 'patchtst', 'informer', 'autoformer', 'itransformer']
DYNAMICS = ['standard', 'koopman', 'node', 'liquid']
SEEDS = [12, 122, 1254]
FAMILIES = ['aw_hqdeim', 'full_kv', 'latent_landmark_comparison',
            'latent_landmark_comparison_small_regularized', 'window_landmark_comparison']
NUMERIC = ['train_mse', 'validation_mse', 'test_mse', 'test_mae',
           'elapsed_seconds', 'parameters', 'best_epoch', 'mean_budget']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path.cwd(), help='Results directory')
    p.add_argument('--family', default='aw_hqdeim',
                   help='Experiment family directory (default: aw_hqdeim), or all')
    p.add_argument('--out', type=Path, default=None, help='Analysis output directory; defaults to ROOT/statistical_analysis')
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    p.add_argument('--no-plots', action='store_true')
    return p.parse_args()


def load_json(path):
    try:
        with path.open() as f:
            return json.load(f)
    except (OSError, ValueError) as err:
        print(f'[WARN] Cannot read {path}: {err}')
        return None


def dataset_name(cfg, path):
    data = cfg.get('data') or cfg.get('dataset') or cfg.get('data_path') or ''
    text = str(data) + '/' + '/'.join(path.parts)
    matches = [name for name in DATASETS if name in text]
    if len(matches) == 1:
        return matches[0]
    # Allow additional datasets with explicit --data file names.
    if data:
        return Path(str(data)).stem
    return None


def find_family_root(root, family):
    candidate = root / family
    if candidate.is_dir():
        return candidate
    if root.name == family or family == 'aw_hqdeim':
        # Supports SLURM layout where dataset folders are directly beneath RESULT_ROOT.
        return root
    return None


def family_metrics(root, family):
    base = find_family_root(root, family)
    if base is None:
        return []
    paths = sorted(base.rglob('metrics.json'))
    # When scanning parent directly, do not collect other known family subfolders.
    if base.resolve() == root.resolve():
        paths = [p for p in paths if not set(p.relative_to(root).parts[:-1]).intersection(
            set(FAMILIES) - {family}) and 'statistical_analysis' not in p.relative_to(root).parts]
    return paths


def read_rows(root, families):
    rows, problems = [], []
    seen = set()
    for family in families:
        paths = family_metrics(root, family)
        print(f'[SCAN] {family}: {len(paths)} metrics.json files found')
        for path in paths:
            if (family, path.resolve()) in seen:
                continue
            seen.add((family, path.resolve()))
            metric = load_json(path)
            if metric is None:
                problems.append({'family': family, 'path': str(path), 'issue': 'invalid metrics.json'})
                continue
            config = load_json(path.with_name('config.json')) or {}
            dataset = dataset_name(config, path)
            if not dataset:
                problems.append({'family': family, 'path': str(path), 'issue': 'unknown dataset'})
                continue
            bb = metric.get('backbone', config.get('backbone'))
            head = metric.get('head', config.get('head'))
            seed = config.get('seed')
            if seed is None:
                match = re.search(r'seed[_-]?(\d+)', str(path.parent))
                seed = int(match.group(1)) if match else None
            try:
                seed = int(seed) if seed is not None else None
            except (ValueError, TypeError):
                seed = None
            raw_budgets = metric.get('layer_mean_budget', [])
            if not isinstance(raw_budgets, list):
                raw_budgets = []
            budgets = pd.to_numeric(pd.Series(raw_budgets), errors='coerce')
            budgets = budgets[np.isfinite(budgets)]
            row = {'family': family, 'dataset': dataset, 'backbone': str(bb),
                   'dynamics': str(head), 'seed': seed, 'run_dir': str(path.parent),
                   'qd': metric.get('qd', config.get('qd')),
                   'horizon': config.get('horizon'), 'seq_len': config.get('seq_len'),
                   'patch_len': config.get('patch_len'),
                   'budget_max': metric.get('budget_max', config.get('budget')),
                   'rank': metric.get('rank', config.get('rank')),
                   'mean_budget': float(budgets.mean()) if len(budgets) else np.nan}
            for col in NUMERIC:
                if col != 'mean_budget':
                    row[col] = metric.get(col, np.nan)
            # Config fingerprint: avoid silently aggregating distinct experiment conditions.
            for key in ['min_budget', 'compression_lambda', 'selection_grad',
                        'adaptive_budget', 'saliency_queries', 'd_model', 'layers']:
                row[key] = config.get(key)
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(problems, columns=['family', 'path', 'issue'])


def safe_name(txt):
    return re.sub(r'[^a-zA-Z0-9_.-]+', '_', str(txt))


def save(df, path):
    df.to_csv(path, index=False, float_format='%.10g')


def fmt(x):
    return f'{x:.4g}' if pd.notna(x) else 'NA'


def summarize(group, cols):
    records = []
    for keys, subset in group:
        if not isinstance(keys, tuple):
            keys = (keys,)
        entry = dict(zip(group.keys, keys))
        entry['n_runs'] = len(subset)
        entry['n_seeds'] = subset.seed.nunique()
        for col in cols:
            x = pd.to_numeric(subset[col], errors='coerce').dropna().astype(float)
            entry[col + '_mean'] = x.mean() if len(x) else np.nan
            entry[col + '_std'] = x.std(ddof=1) if len(x) > 1 else np.nan
            entry[col + '_median'] = x.median() if len(x) else np.nan
            entry[col + '_min'] = x.min() if len(x) else np.nan
            entry[col + '_max'] = x.max() if len(x) else np.nan
            if len(x) > 1:
                tcrit = stats.t.ppf(.975, len(x)-1) if stats is not None else np.nan
                entry[col + '_ci95_low'] = x.mean() - tcrit*x.std(ddof=1)/np.sqrt(len(x))
                entry[col + '_ci95_high'] = x.mean() + tcrit*x.std(ddof=1)/np.sqrt(len(x))
            else:
                entry[col + '_ci95_low'] = np.nan
                entry[col + '_ci95_high'] = np.nan
        records.append(entry)
    return pd.DataFrame(records)


def paired_tests(df, baseline='standard'):
    """Exact backbone-and-seed matching; never compare unmatched configurations."""
    result = []
    keys = ['backbone', 'seed', 'horizon', 'seq_len', 'patch_len']
    d = df.copy()
    for key in keys:
        d[key] = d[key].fillna('NA').astype(str)
    base = d[d.dynamics == baseline]
    # Exclude ambiguous duplicate keys rather than arbitrarily choosing one run.
    base = base.loc[~base.duplicated(keys, keep=False)]
    for alt in sorted(set(d.dynamics) - {baseline}):
        part = d[d.dynamics == alt]
        part = part.loc[~part.duplicated(keys, keep=False)]
        merged = part.merge(base, on=keys, suffixes=('_alt', '_base'), validate='one_to_one')
        for bb, chunk in merged.groupby('backbone', sort=False):
            for metric in ['test_mse', 'test_mae']:
                x = pd.to_numeric(chunk[f'{metric}_alt'], errors='coerce').to_numpy(dtype=float)
                y = pd.to_numeric(chunk[f'{metric}_base'], errors='coerce').to_numpy(dtype=float)
                ok = np.isfinite(x) & np.isfinite(y) & (y > 0)
                x, y = x[ok], y[ok]
                if not len(x):
                    continue
                delta = y - x
                improve = 100 * delta / y
                p = np.nan
                if stats is not None and len(x) > 1 and not np.allclose(delta, 0, rtol=1e-12, atol=1e-14):
                    p = float(stats.ttest_rel(y, x).pvalue)
                std = float(np.std(improve, ddof=1)) if len(improve) > 1 else np.nan
                crit = stats.t.ppf(.975, len(improve)-1) if stats is not None and len(improve) > 1 else np.nan
                result.append({'backbone': bb, 'baseline': baseline, 'alternative': alt,
                               'metric': metric, 'n_pairs': len(x), 'wins': int(np.sum(delta > 0)),
                               'ties': int(np.sum(delta == 0)),
                               'mean_alternative': np.mean(x), 'mean_baseline': np.mean(y),
                               'improvement_of_means_pct': 100*(np.mean(y)-np.mean(x))/np.mean(y),
                               'paired_improvement_pct_mean': np.mean(improve),
                               'paired_improvement_pct_std': std,
                               'paired_ci95_low': np.mean(improve)-crit*std/np.sqrt(len(improve)),
                               'paired_ci95_high': np.mean(improve)+crit*std/np.sqrt(len(improve)),
                               'paired_t_pvalue_exploratory': p})
    return pd.DataFrame(result)


def plot_heatmap(table, directory, metric, caption):
    if table.empty or metric not in table:
        return
    piv = table.pivot(index='backbone', columns='dynamics', values=metric)
    piv = piv.reindex(index=[b for b in BACKBONES if b in piv.index] +
                     [b for b in piv.index if b not in BACKBONES],
                     columns=[d for d in DYNAMICS if d in piv.columns] +
                     [d for d in piv.columns if d not in DYNAMICS])
    data = piv.to_numpy(dtype=float)
    if not np.isfinite(data).any():
        return
    fig, ax = plt.subplots(figsize=(max(7, len(piv.columns)*1.5), max(4, len(piv)*0.7)))
    # A common logarithmic scale reveals differences among very small MSE values.
    from matplotlib.colors import LogNorm
    pos = data[np.isfinite(data) & (data > 0)]
    norm = LogNorm(vmin=pos.min(), vmax=pos.max()) if len(pos) and pos.max()>pos.min() else None
    img = ax.imshow(data, aspect='auto', norm=norm)
    fig.colorbar(img, ax=ax, label=caption)
    ax.set_xticks(range(len(piv.columns)), piv.columns)
    ax.set_yticks(range(len(piv.index)), piv.index)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            if np.isfinite(data[i, j]):
                ax.text(j, i, fmt(data[i, j]), ha='center', va='center', fontsize=8,
                        bbox={'facecolor':'white', 'alpha':.6, 'edgecolor':'none', 'pad':1})
    ax.set_title(caption)
    fig.tight_layout()
    fig.savefig(directory / (metric + '_heatmap.png'), dpi=200)
    plt.close(fig)


def plot_generalization(df, directory):
    d = df.groupby(['backbone', 'dynamics'], dropna=False)[['train_mse', 'validation_mse', 'test_mse']].mean()
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(max(10, len(d)*0.48), 5.5))
    x = np.arange(len(d))
    width = .25
    for j, metric in enumerate(['train_mse', 'validation_mse', 'test_mse']):
        ax.bar(x+(j-1)*width, d[metric], width, label=metric)
    ax.set_xticks(x, [f'{a}\n{b}' for a,b in d.index], rotation=65, ha='right', fontsize=8)
    ax.set_ylabel('MSE (normalized target scale)')
    ax.set_title('Train / Validation / Test generalization')
    ax.legend()
    ax.set_yscale('log')
    fig.tight_layout()
    fig.savefig(directory / 'generalization.png', dpi=200)
    plt.close(fig)


def check_expected(df, seeds, exhaustive):
    configs = df[['horizon', 'seq_len', 'patch_len']].drop_duplicates()
    result = []
    for _, condition in configs.iterrows():
        sub = df.copy()
        for col in ['horizon', 'seq_len', 'patch_len']:
            sub = sub[sub[col].fillna(-9999) == (condition[col] if pd.notna(condition[col]) else -9999)]
        backbones = BACKBONES if exhaustive else sorted(set(sub.backbone))
        heads = DYNAMICS if exhaustive else sorted(set(sub.dynamics))
        for bb in backbones:
            for head in heads:
                for seed in seeds:
                    matching = sub[(sub.backbone == bb) & (sub.dynamics == head) & (sub.seed == seed)]
                    result.append({'backbone': bb, 'dynamics': head, 'seed': seed,
                                   'horizon': condition['horizon'], 'seq_len': condition['seq_len'],
                                   'patch_len': condition['patch_len'],
                                   'status': 'missing' if len(matching)==0 else
                                   ('duplicate' if len(matching)>1 else 'complete')})
    return pd.DataFrame(result)


def analyze_one(df, folder, seeds, plots=True, exhaustive=False):
    folder.mkdir(parents=True, exist_ok=True)
    df = df.sort_values(['backbone', 'dynamics', 'seed']).copy()
    df['test_to_train_ratio'] = df.test_mse / df.train_mse.replace(0, np.nan)
    df['test_minus_train_mse'] = df.test_mse - df.train_mse
    df['test_minus_validation_mse'] = df.test_mse - df.validation_mse
    df['generalization_gap_pct'] = 100*(df.test_mse-df.train_mse)/df.train_mse.replace(0, np.nan)
    save(df, folder/'all_runs.csv')
    keys = ['backbone','dynamics']
    cols = NUMERIC + ['test_to_train_ratio', 'test_minus_train_mse',
                      'test_minus_validation_mse', 'generalization_gap_pct']
    detail = summarize(df.groupby(keys, dropna=False, sort=False), cols)
    save(detail, folder/'by_backbone_dynamics.csv')
    if detail.empty:
        return
    bybb = summarize(df.groupby(['backbone'], dropna=False), cols)
    byhead = summarize(df.groupby(['dynamics'], dropna=False), cols)
    save(bybb, folder/'by_backbone.csv')
    save(byhead, folder/'by_dynamics.csv')
    bycond = summarize(df.groupby(['horizon', 'patch_len', 'backbone', 'dynamics'], dropna=False), cols)
    save(bycond, folder/'by_horizon_patch_backbone_dynamics.csv')
    ranks = detail.sort_values('test_mse_mean', na_position='last').copy()
    ranks.insert(0, 'rank', np.arange(1,len(ranks)+1))
    save(ranks, folder/'ranking_test_mse.csv')
    pairs = paired_tests(df)
    save(pairs, folder/'paired_vs_standard.csv')
    missing = check_expected(df, seeds, exhaustive=exhaustive)
    save(missing, folder/'run_completeness.csv')
    # A readable text report with actual measured results.
    with (folder/'report.txt').open('w') as f:
        f.write(f'Family: {df.family.iloc[0]}\nDataset: {df.dataset.iloc[0]}\n')
        f.write(f'Complete metrics files: {len(df)} | distinct seeds: {df.seed.nunique()}\n')
        f.write(f"Expected combinations: {len(missing)} | missing: {(missing.status == 'missing').sum()} | duplicate: {(missing.status == 'duplicate').sum()}\n\n")
        f.write('BEST FIVE BY MEAN TEST MSE (seed-aggregated)\n')
        for _, row in ranks.head(5).iterrows():
            f.write(f"{int(row['rank'])}. {row.backbone} / {row.dynamics}: "
                    f"{fmt(row.test_mse_mean)} +/- {fmt(row.test_mse_std)} "
                    f"(n={int(row.n_runs)}), test MAE={fmt(row.test_mae_mean)}\n")
        f.write('\nCAUTION: Normalization is fit to training data; MSE is on scaled units.\n')
        f.write('Seed count 3 gives wide uncertainty; paired t-test p-values are exploratory.\n')
        f.write('Averaging across backbones is descriptive, not an independent-sample test.\n')
        f.write('Mean layer budgets are token counts, NOT measured GPU memory or latency savings.\n')
        if stats is None:
            f.write('scipy unavailable: p-values and 95% t confidence intervals omitted.\n')
    if plots:
        plot_heatmap(detail, folder, 'test_mse_mean', 'Mean test MSE across seeds')
        plot_heatmap(detail, folder, 'test_mae_mean', 'Mean test MAE across seeds')
        plot_heatmap(detail, folder, 'test_to_train_ratio_mean', 'Mean test/train MSE ratio')
        plot_heatmap(detail, folder, 'mean_budget_mean', 'Mean retained KV-token budget')
        plot_generalization(df, folder)
    print(f'  [OK] {folder}: {len(df)} runs, {(missing.status == "missing").sum()} missing combinations')


def main():
    a = parse_args()
    root = a.root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f'Results directory does not exist: {root}')
    families = FAMILIES if a.family == 'all' else [a.family]
    out = (a.out or root/'statistical_analysis').expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    data, problems = read_rows(root, families)
    save(problems, out/'read_problems.csv')
    if data.empty:
        raise SystemExit('No usable metrics.json found. Check --family and the directory structure.')
    # Strict safeguards: do not silently mix different horizons, configurations, or duplicated runs.
    numeric_cols = NUMERIC + ['horizon', 'seq_len', 'patch_len', 'budget_max', 'rank']
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    save(data, out/'all_families_runs.csv')
    condition_cols = ['horizon','seq_len','patch_len','budget_max','rank',
                      'min_budget','compression_lambda','selection_grad',
                      'adaptive_budget','saliency_queries','d_model','layers', 'qd']
    for (family, dataset), block in data.groupby(['family', 'dataset'], sort=True):
        # Each condition gets its own output; no pooling incompatible experiments.
        configurations = block[condition_cols].fillna('NA').astype(str).drop_duplicates()
        for idx, (_, condition) in enumerate(configurations.iterrows(), 1):
            sub = block.copy()
            for key in condition_cols:
                sub = sub[sub[key].fillna('NA').astype(str) == condition[key]]
            destination = out/safe_name(family)/safe_name(dataset)
            if len(configurations)>1:
                destination = destination/f'configuration_{idx:02d}'
            analyze_one(sub, destination, a.seeds, not a.no_plots,
                        exhaustive=(family == 'aw_hqdeim'))
    print(f'\nFinished. Open: {out}')


if __name__ == '__main__':
    main()
