#!/usr/bin/env python3
"""Analyze matched DeepQDEIMFormer 200-epoch KV token-selection runs.

Usage (from Complete_results):
  python analyze_deepqdeimformer_200ep.py --root .
  python analyze_deepqdeimformer_200ep.py --root . --ratio 0.25
  python analyze_deepqdeimformer_200ep.py --root . --include-legacy

Dependencies: numpy, pandas, scipy. Inputs remain untouched.

Inference is exploratory: configuration-level variation (backbone x head) is
not a random sample of architectures, and only three seeds are available.
"""
import argparse
import json
import math
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

# Keep raw experiment identifiers separate from publication-ready dataset names.
DATASET_LABELS = {
    "pressure_surface_2020": "Pressure",
    "crypto_coins": "Cryptocurrency",
    "t2m_2016_2d": "Temperature",
    "wind_speeds_2020": "Wind Speed",
    "df_cleaned_numeric_2": "Energy",
}
DATASETS = list(DATASET_LABELS.values())
BACKBONES = ["transformer", "patchtst", "informer", "autoformer", "itransformer"]
HEADS = ["standard", "koopman", "node", "liquid"]
SEEDS = [12, 122, 1254]
METHODS = ["full", "aw_hqdeim", "random_kv", "attention_topk", "encoder_snapkv", "encoder_h2o", "qdeim"]

# Use internal CLI identifiers for analysis; export paper-ready labels to CSV.
METHOD_LABELS = {
    "full": "Full-KV",
    "aw_hqdeim": "AW-HQDEIM",
    "random_kv": "Random-KV",
    "attention_topk": "Attention TopK",
    "encoder_snapkv": "Encoder SnapKV",
    "encoder_h2o": r"Encoder H2O",
    "qdeim": "Q-DEIM",
}


def export_csv(frame, path, index=False):
    """Export presentation labels without altering IDs used for matching/ranking.

    The H2O name contains literal LaTeX math delimiters for csvsimple tables.
    """
    formatted = frame.copy()
    for column in ("method", "reference"):
        if column in formatted.columns:
            labels = METHOD_LABELS if column == "method" else {
                "full": "Full-KV", "aw": "AW-HQDEIM"}
            formatted[column] = formatted[column].replace(labels)
    formatted.to_csv(path, index=index)

KEYS = ["ratio", "dataset", "backbone", "head", "seed"]
CONFIG = ["ratio", "dataset", "backbone", "head"]


def finite(x):
    try:
        y = float(x)
        return y if math.isfinite(y) else np.nan
    except (TypeError, ValueError):
        return np.nan


def readjson(p):
    with p.open() as f:
        return json.load(f)


def safe_ratio(value):
    value = finite(value)
    return round(value, 8) if np.isfinite(value) else np.nan


def token_stats(details, method):
    """Equal weighting for attention layers (not queries or head count)."""
    if not isinstance(details, list) or not details:
        return np.nan, np.nan, np.nan
    total_input = total_selected = 0.
    valid = 0
    for layer in details:
        if not isinstance(layer, dict):
            continue
        n = finite(layer.get("input_tokens"))
        m = finite(layer.get("mean_selected_kv"))
        if np.isfinite(n) and np.isfinite(m) and n > 0:
            total_input += n
            total_selected += m
            valid += 1
    if not valid or not total_input:
        return np.nan, np.nan, np.nan
    return total_selected / valid, total_input / valid, 100. * total_selected / total_input


def parse_run(p, root, warnings_out):
    """Read self-describing config instead of trusting directories alone."""
    conf_path = p.parent / "config.json"
    ckpt = p.parent / "best.pt"
    if not conf_path.is_file() or not ckpt.is_file() or ckpt.stat().st_size == 0:
        warnings_out.append({"path":str(p.parent), "issue":"Missing config.json or nonempty best.pt"})
        return None
    try:
        c, m = readjson(conf_path), readjson(p)
    except Exception as e:
        warnings_out.append({"path":str(p.parent), "issue":f"Unparseable JSON: {e}"})
        return None
    method = c.get("method")
    dataset_raw = Path(str(c.get("data", ""))).stem
    dataset = DATASET_LABELS.get(dataset_raw, dataset_raw)
    backbone, head = c.get("backbone"), c.get("head")
    seed = c.get("seed")
    configured_ratio = safe_ratio(c.get("budget_ratio"))
    # Full-KV never uses a compression budget. Canonicalize to a missing
    # ratio even if the launch script saved --budget-ratio 0.25 in config.json.
    # This prevents Full-KV from being counted twice in ranking pools.
    ratio = np.nan if method == "full" else configured_ratio
    expected = {"method": method, "backbone": backbone, "head":head}
    problems = []
    for key, val in expected.items():
        if key in m and m[key] != val:
            problems.append(f"metrics.{key} differs from config")
    if method not in METHODS or dataset not in DATASETS or backbone not in BACKBONES or head not in HEADS:
        problems.append("Unknown method/dataset/backbone/head")
    if seed not in SEEDS:
        problems.append("Unexpected seed")
    if c.get("epochs") != 200:
        problems.append(f"epochs={c.get('epochs')} (expected 200)")
    if method != "full" and not np.isfinite(ratio):
        problems.append("Compressed method has no budget_ratio")
    if c.get("adaptive_budget") is not False:
        problems.append("adaptive_budget is not False")
    if method == "encoder_h2o" and backbone == "itransformer":
        problems.append("Unsupported encoder_h2o / itransformer")
    mse, mae = finite(m.get("test_mse")), finite(m.get("test_mae"))
    if not np.isfinite(mse) or mse < 0 or not np.isfinite(mae) or mae < 0:
        problems.append("Invalid test_mse or test_mae")
    # Guard against accidental run mixing when rerunning experiments.
    for param, expected_val in {"seq_len":256, "horizon":24, "patch_len":8,
                                 "d_model":64, "heads":4, "layers":2,
                                 "train_frac":.70, "val_frac":.15}.items():
        if param not in c or not np.isclose(finite(c.get(param)), expected_val):
            problems.append(f"Unexpected {param}={c.get(param)}")
    if problems:
        warnings_out.append({"path":str(p.parent), "issue":"; ".join(problems)})
        return None
    selected, original, retained = token_stats(m.get("layer_budget_details"), method)
    return dict(source=str(p.parent.relative_to(root)), method=method,
                dataset=dataset, backbone=backbone, head=head, seed=int(seed),
                ratio=ratio, test_mse=mse, test_rmse=math.sqrt(mse), test_mae=mae,
                train_mse=finite(m.get("train_mse")), validation_mse=finite(m.get("validation_mse")),
                elapsed_seconds=finite(m.get("elapsed_seconds")),
                parameters=finite(m.get("parameters")), best_epoch=finite(m.get("best_epoch")),
                kv_selected_per_layer=selected, kv_original_per_layer=original,
                kv_retained_pct=retained, kv_reduction_pct=(100-retained if np.isfinite(retained) else np.nan),
                epochs=int(c.get("epochs")), device_requested=str(c.get("cpu", "unspecified")),
                train_samples=finite(m.get("train_samples")), test_samples=finite(m.get("test_samples")))


def aggregate(df, groupcols, cols, prefix=""):
    rows = []
    for group, part in df.groupby(groupcols, dropna=False, sort=True):
        if not isinstance(group, tuple):
            group = (group,)
        entry = dict(zip(groupcols, group))
        entry["n_runs"] = len(part)
        entry["n_seeds"] = part.seed.nunique() if "seed" in part else np.nan
        for col in cols:
            vals = pd.to_numeric(part[col], errors="coerce").dropna()
            entry[f"{prefix}{col}_mean"] = vals.mean() if len(vals) else np.nan
            entry[f"{prefix}{col}_sd"] = vals.std(ddof=1) if len(vals)>1 else np.nan
            entry[f"{prefix}{col}_median"] = vals.median() if len(vals) else np.nan
        rows.append(entry)
    return pd.DataFrame(rows)


def holm(pvals):
    """Holm-adjust finite p-values; NaNs preserved."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return out
    order = valid[np.argsort(p[valid])]
    adj = np.maximum.accumulate(np.minimum(1., p[order] * (len(order) - np.arange(len(order)))))
    out[order] = adj
    return out


def paired_signflip_p(x, rng, permutations):
    """Two-sided paired sign-flip test on independent-ish config means.

    Exact for n<=15; otherwise Monte Carlo with plus-one correction.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    obs = abs(x.mean())
    if len(x) <= 15:
        idx = np.arange(2 ** len(x), dtype=np.uint32)[:, None]
        signs = 2 * ((idx >> np.arange(len(x), dtype=np.uint32)) & 1).astype(float) - 1
        return float(np.mean(np.abs(signs @ x / len(x)) >= obs - 1e-12))
    exceed = 0
    done = 0
    while done < permutations:
        b = min(1000, permutations - done)
        signs = rng.choice([-1., 1.], size=(b, len(x)))
        exceed += int(np.count_nonzero(np.abs(signs @ x / len(x)) >= obs - 1e-12))
        done += b
    return (exceed + 1) / (permutations + 1)


def bootstrap_ci(x, rng, repeats):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    samples = np.empty(repeats)
    for start in range(0, repeats, 1000):
        k = min(1000, repeats-start)
        choices = rng.integers(0, len(x), size=(k, len(x)))
        samples[start:start+k] = x[choices].mean(axis=1)
    return tuple(np.quantile(samples, [.025, .975]))


def paired_comparisons(run_frame, rng, permutations, bootstraps):
    """Pair each run against full and AW using same dataset/backbone/head/seed.

    To compare across budget ratios, full reference is duplicated virtually.
    No synthesized observations are included in run-level sample counts.
    """
    compressed = run_frame[run_frame.method != "full"].copy()
    full = run_frame[run_frame.method == "full"].drop(columns=["ratio"])
    # No full reference for varying ratios: duplicate only through pairing.
    full = full.rename(columns={c:f"full_{c}" for c in ["test_mse", "test_rmse", "test_mae", "kv_retained_pct"]})
    full = full[["dataset", "backbone", "head", "seed", "full_test_mse", "full_test_rmse", "full_test_mae", "full_kv_retained_pct"]]
    comp = compressed.merge(full, on=["dataset", "backbone", "head", "seed"], how="left", validate="many_to_one")
    aw = compressed[compressed["method"] == "aw_hqdeim"]
    aw = aw[KEYS + ["test_mse", "test_rmse", "test_mae"]].rename(columns={
        "test_mse":"aw_test_mse", "test_rmse":"aw_test_rmse", "test_mae":"aw_test_mae"})
    comp = comp.merge(aw, on=KEYS, how="left", validate="many_to_one")
    for ref in ("full", "aw"):
        for metric in ("mse", "rmse", "mae"):
            base = comp[f"{ref}_test_{metric}"]
            comp[f"{ref}_improvement_{metric}_pct"] = 100 * (1 - comp[f"test_{metric}"] / base.where(base > 0))
            comp[f"{ref}_delta_{metric}"] = comp[f"test_{metric}"] - base
    # Equivalent 100*(method MSE - AW MSE)/method MSE. Positive favors AW.
    comp["aw_vs_method_improvement_mse_pct"] = 100 * (comp.test_mse - comp.aw_test_mse) / comp.test_mse.where(comp.test_mse > 0)
    comp["aw_vs_method_improvement_rmse_pct"] = 100 * (comp.test_rmse - comp.aw_test_rmse) / comp.test_rmse.where(comp.test_rmse > 0)
    return comp


def inference_by_dataset(comp, rng, permutations, bootstraps):
    """Inference on per-(dataset, backbone, head) means over matched seeds.

    Comparisons within a dataset are multiplicity-corrected using Holm.
    These are exploratory architecture-stratified tests, not population claims.
    """
    entries = []
    for ref, methods in [("full", [m for m in METHODS if m != "full"]),
                         ("aw", [m for m in METHODS if m not in ("full", "aw_hqdeim")])]:
        col = f"{ref}_improvement_mse_pct"
        for ratio in sorted(comp.ratio.dropna().unique()):
            for ds in DATASETS:
                group_results = []
                for method in methods:
                    part = comp[(comp.ratio == ratio) & (comp.dataset == ds) & (comp["method"] == method)]
                    # Each backbone/head is one configuration unit; average over its paired seeds first.
                    units = part.groupby(["backbone", "head"])[col].agg(["mean", "count"]).reset_index()
                    units = units[units["count"] == len(SEEDS)]
                    vec = units["mean"].dropna().to_numpy(float)
                    if not len(vec):
                        continue
                    ci_lo, ci_hi = bootstrap_ci(vec, rng, bootstraps)
                    group_results.append(dict(reference=ref, ratio=ratio, dataset=ds, method=method,
                        n_configurations=len(vec), n_matched_seeds=int(len(vec)*len(SEEDS)),
                        mean_config_improvement_mse_pct=float(vec.mean()),
                        sd_config_improvement_mse_pct=float(vec.std(ddof=1)) if len(vec)>1 else np.nan,
                        median_config_improvement_mse_pct=float(np.median(vec)),
                        win_config_pct=100.*float(np.mean(vec > 0)),
                        ci95_low_pct=ci_lo, ci95_high_pct=ci_hi,
                        p_signflip=paired_signflip_p(vec, rng, permutations)))
                if group_results:
                    corrected = holm([x["p_signflip"] for x in group_results])
                    for item, p in zip(group_results, corrected):
                        item["p_holm_within_dataset_reference"] = p
                        entries.append(item)
    return pd.DataFrame(entries)


def expected_coverage(ratios, runs):
    records = []
    known = set(zip(runs["method"], runs.dataset, runs.backbone, runs["head"], runs.seed, runs.ratio))
    for method in METHODS[:-1]:  # qdeim optional; no scheduled tasks
        rlist = [np.nan] if method == "full" else ratios
        for ratio in rlist:
            for ds in DATASETS:
                for b in BACKBONES:
                    if method == "encoder_h2o" and b == "itransformer":
                        continue
                    for head in HEADS:
                        for seed in SEEDS:
                            k = (method, ds, b, head, seed, ratio)
                            # NaN cannot be looked up as a normal set key.
                            if method == "full":
                                found = bool(((runs["method"] == "full") & (runs.dataset == ds) &
                                    (runs.backbone == b) & (runs["head"] == head) & (runs.seed == seed)).any())
                            else:
                                found = k in known
                            records.append(dict(method=method, ratio=ratio, dataset=ds, backbone=b,
                                                head=head, seed=seed, present=found))
    return pd.DataFrame(records)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path.cwd(), help="Complete_results directory")
    ap.add_argument("--output", type=Path, default=None, help="Output directory; default ROOT/statistical_analysis_200ep")
    ap.add_argument("--ratio", type=float, default=None, help="Analyze only this budget ratio, e.g. 0.25")
    ap.add_argument("--include-legacy", action="store_true", help="Also scan ROOT/results; still require 200 epochs and matching configuration")
    ap.add_argument("--permutations", type=int, default=20000)
    ap.add_argument("--bootstraps", type=int, default=10000)
    ap.add_argument("--random-seed", type=int, default=2026)
    args = ap.parse_args()
    root = args.root.resolve()
    out = (args.output or root / "statistical_analysis_200ep").resolve()
    if out == root:
        ap.error("--output cannot equal --root")
    if args.permutations < 100 or args.bootstraps < 100:
        ap.error("At least 100 permutations and bootstrap replicates required")
    dirs = [root / "results_full_aw_hqdeim_fixed_200ep", root / "results_kv_ratio_baselines_corrected_200ep"]
    if args.include_legacy:
        dirs.append(root / "results")
    missing = [str(d) for d in dirs[:2] if not d.is_dir()]
    if missing:
        ap.error("Missing experiment directories: " + ", ".join(missing))
    out.mkdir(parents=True, exist_ok=True)
    warnings_out, rows = [], []
    for d in dirs:
        if not d.is_dir():
            warnings_out.append({"path":str(d), "issue":"Optional legacy results directory not found"})
            continue
        for p in sorted(d.rglob("metrics.json")):
            record = parse_run(p, root, warnings_out)
            if record is not None:
                rows.append(record)
    pd.DataFrame(warnings_out, columns=["path", "issue"]).pipe(export_csv, out / "WARNINGS_invalid_runs.csv", index=False)
    if not rows:
        ap.error("No validated 200-epoch runs found. Inspect WARNINGS_invalid_runs.csv")
    runs = pd.DataFrame(rows)
    # One physical full run per dataset/backbone/head/seed; all other methods per ratio.
    key = ["method", "dataset", "backbone", "head", "seed", "ratio"]
    dupe = runs[runs.duplicated(key, keep=False)].sort_values(key)
    dupe.pipe(export_csv, out / "WARNINGS_duplicate_runs.csv", index=False)
    if len(dupe):
        raise SystemExit(f"{len(dupe)} duplicate runs detected; resolve WARNINGS_duplicate_runs.csv before analysis")
    available_ratios = sorted(runs.loc[runs["method"] != "full", "ratio"].dropna().unique())
    if args.ratio is not None:
        selected = safe_ratio(args.ratio)
        available_ratios = [r for r in available_ratios if abs(r-selected)<1e-8]
        if not available_ratios:
            ap.error(f"No compressed runs at budget ratio {args.ratio}")
        runs = runs[(runs["method"] == "full") | runs.ratio.isin(available_ratios)].copy()
    if not available_ratios:
        ap.error("No compressed runs found")
    runs.pipe(export_csv, out / "01_RUNS_validated.csv", index=False)
    coverage = expected_coverage(available_ratios, runs)
    coverage.pipe(export_csv, out / "02_COVERAGE_expected_vs_present.csv", index=False)
    coverage.groupby(["method", "ratio"], dropna=False).present.agg(["sum", "count"]).reset_index().pipe(export_csv, 
        out / "03_COVERAGE_summary.csv", index=False)
    coverage.loc[~coverage.present].pipe(export_csv, out / "04_MISSING_expected_runs.csv", index=False)

    statscols = ["test_mse", "test_rmse", "test_mae", "kv_selected_per_layer", "kv_original_per_layer",
                 "kv_retained_pct", "kv_reduction_pct", "elapsed_seconds", "parameters", "best_epoch"]
    # Full is ratio independent, unlike the other methods.
    seed_stats = aggregate(runs, ["ratio", "dataset", "backbone", "head", "method"], statscols)
    seed_stats.pipe(export_csv, out / "05_MAIN_seed_mean_sd_by_configuration.csv", index=False)
    # Means across configurations are descriptive (not pooled independent replicates).
    agg = aggregate(runs, ["ratio", "dataset", "method"], statscols)
    agg.pipe(export_csv, out / "06_METHOD_overall_descriptive_seed_level.csv", index=False)
    comp = paired_comparisons(runs, np.random.default_rng(args.random_seed), args.permutations, args.bootstraps)
    comp.pipe(export_csv, out / "07_MATCHED_seed_level_comparisons.csv", index=False)
    paired_cols = ["full_improvement_mse_pct", "full_improvement_rmse_pct", "full_improvement_mae_pct",
                   "aw_improvement_mse_pct", "aw_improvement_rmse_pct", "aw_improvement_mae_pct",
                   "aw_vs_method_improvement_mse_pct", "aw_vs_method_improvement_rmse_pct"]
    group = ["ratio", "dataset", "backbone", "head", "method"]
    cstats = aggregate(comp, group, paired_cols)
    cstats["complete_matched_triplet"] = cstats.n_seeds == 3
    cstats.pipe(export_csv, out / "08_MATCHED_seed_mean_sd_by_configuration.csv", index=False)
    # For overall paired comparisons, first average within each config, then
    # average those config means: avoid giving extra weight to partial seed sets.
    complete = cstats[cstats.complete_matched_triplet].copy()
    collapsed = []
    for (ratio, dataset, method), part in complete.groupby(["ratio", "dataset", "method"]):
        row = dict(ratio=ratio, dataset=dataset, method=method, n_complete_configs=len(part))
        for name in paired_cols:
            vals = part[f"{name}_mean"].dropna()
            row[f"{name}_config_mean"] = vals.mean() if len(vals) else np.nan
            row[f"{name}_config_sd"] = vals.std(ddof=1) if len(vals)>1 else np.nan
            row[f"{name}_config_win_pct"] = 100*(vals>0).mean() if len(vals) else np.nan
        collapsed.append(row)
    pd.DataFrame(collapsed).pipe(export_csv, out / "09_MATCHED_dataset_level_improvements.csv", index=False)

    # ------------------------------------------------------------------
    # CORRECTED RANKINGS
    # ------------------------------------------------------------------
    # All methods are ranked on the SAME dataset/backbone/head/ratio cell.
    # Each method contributes ONE mean (over the same three seeds).
    # Full-KV is a ratio-independent physical baseline, brought into every
    # ratio-specific ranking pool exactly once. It is NEVER copied into
    # 'subset' and then appended again.
    #
    # We use complete three-seed estimates from seed_stats directly, rather
    # than selecting ranking pools through paired-result availability. Thus
    # missing AW-HQDEIM cannot inadvertently suppress an otherwise valid
    # Full-vs-other-method ranking. This also allows partial method coverage.
    # Across five backbones x four heads there are at most 20 configurations
    # per dataset and ratio (16 for encoder_h2o, which lacks iTransformer).
    ranking_rows = []
    numeric_metrics = ("test_mse", "test_rmse", "test_mae")
    seed_stats_complete = seed_stats[seed_stats["n_seeds"] == len(SEEDS)].copy()
    full_stats = seed_stats_complete[seed_stats_complete["method"] == "full"].copy()
    compressed_stats = seed_stats_complete[seed_stats_complete["method"] != "full"].copy()

    if not full_stats.empty:
        full_keys = ["dataset", "backbone", "head"]
        if full_stats.duplicated(full_keys).any():
            raise SystemExit("Full-KV has multiple seed-level configurations. "
                             "Resolve duplicates before computing rankings.")
    rank_keys = ["ratio", "dataset", "backbone", "head"]
    for (ratio, ds, backbone, head), grp in compressed_stats.groupby(rank_keys, sort=True):
        # Select non-Full candidates for this ratio/configuration.
        pool = grp.copy()
        # Add Full-KV once, independently of its stored budget_ratio.
        reference = full_stats[(full_stats["dataset"] == ds) &
                               (full_stats["backbone"] == backbone) &
                               (full_stats["head"] == head)]
        if len(reference) > 1:
            raise SystemExit(f"Ambiguous Full-KV reference for {ds}/{backbone}/{head}")
        if len(reference) == 1:
            pool = pd.concat([pool, reference.assign(ratio=ratio)], ignore_index=True)

        # Never silently alter ranks via duplicate methods.
        if pool["method"].duplicated().any():
            methods = pool.loc[pool["method"].duplicated(keep=False), "method"].tolist()
            raise SystemExit(f"Duplicate ranking methods for {ds}/{backbone}/{head} "
                             f"at ratio {ratio}: {methods}")
        if len(pool) < 2:
            continue

        for metric in numeric_metrics:
            metric_col = f"{metric}_mean"
            eligible = pool[np.isfinite(pd.to_numeric(pool[metric_col], errors="coerce"))].copy()
            if len(eligible) < 2:
                continue
            values = eligible[metric_col].to_numpy(dtype=float)
            # Rank 1 = smallest error. Ties get average ranks.
            ranks_here = rankdata(values, method="average")
            minimum = np.min(values)
            for i, (_, record) in enumerate(eligible.iterrows()):
                ranking_rows.append(dict(
                    ratio=float(ratio), dataset=ds, backbone=backbone,
                    head=head, method=record["method"], metric=metric,
                    mean_metric=float(values[i]), rank=float(ranks_here[i]),
                    winner=int(np.isclose(values[i], minimum, rtol=1e-12, atol=1e-14)),
                    methods_compared=int(len(eligible)),
                ))

    rank_columns = ["ratio", "dataset", "backbone", "head", "method", "metric",
                    "mean_metric", "rank", "winner", "methods_compared"]
    ranks = pd.DataFrame(ranking_rows, columns=rank_columns)
    unique_ranking_key = ["ratio", "dataset", "backbone", "head", "metric", "method"]
    if ranks.duplicated(unique_ranking_key).any():
        raise SystemExit("Internal ranking error: duplicate method within a ranking pool")

    if not ranks.empty:
        # An additional invariant detects the original Full-KV 40-versus-20 bug.
        full_counts = ranks.loc[ranks["method"] == "full"].groupby(
            ["ratio", "dataset", "metric"]).size()
        if (full_counts > len(BACKBONES) * len(HEADS)).any():
            raise SystemExit("Full-KV incorrectly ranked more than 20 times per dataset/ratio/metric")
        h2o_counts = ranks.loc[ranks["method"] == "encoder_h2o"].groupby(
            ["ratio", "dataset", "metric"]).size()
        if (h2o_counts > len([b for b in BACKBONES if b != "itransformer"]) * len(HEADS)).any():
            raise SystemExit("H2O incorrectly ranked more than 16 times per dataset/ratio/metric")
        if ((ranks["method"] == "encoder_h2o") &
                (ranks["backbone"] == "itransformer")).any():
            raise SystemExit("Unsupported H2O/iTransformer appeared in rankings")

    ranks.pipe(export_csv, out / "10_RANKS_per_configuration.csv", index=False)
    summary_cols = ["ratio", "dataset", "method", "metric", "n_configurations",
                    "mean_rank", "median_rank", "wins", "win_fraction"]
    if not ranks.empty:
        rank_summary = ranks.groupby(["ratio", "dataset", "method", "metric"]).agg(
            n_configurations=("rank", "size"), mean_rank=("rank", "mean"),
            median_rank=("rank", "median"), wins=("winner", "sum"),
            win_fraction=("winner", "mean")).reset_index()
    else:
        rank_summary = pd.DataFrame(columns=summary_cols)
    rank_summary.pipe(export_csv, out / "11_RANKS_summary.csv", index=False)

    rng = np.random.default_rng(args.random_seed)
    inf = inference_by_dataset(comp, rng, args.permutations, args.bootstraps)
    inf.pipe(export_csv, out / "12_INFERENCE_exploratory_signflip_bootstrap_holm.csv", index=False)

    # Ratios: token counts are from last evaluation forward pass, representative
    # of fixed budgets but not a measured end-to-end speedup or peak memory.
    metadata = {
        "roots_scanned": [str(d) for d in dirs], "ratios_analyzed":available_ratios,
        "valid_run_count":len(runs), "invalid_warning_count":len(warnings_out),
        "duplicate_count":len(dupe), "ranking_row_count":int(len(ranks)), "total_expected":int(len(coverage)),
        "total_missing":int((~coverage.present).sum()),
        "seed_list":SEEDS, "dataset_labels": DATASET_LABELS,
        "method_labels": METHOD_LABELS,
        "bootstrap_replicates":args.bootstraps,
        "signflip_permutations":args.permutations,
        "notes":[
            "Only completed 200-epoch runs with saved config.json, metrics.json and best.pt are accepted.",
            "Full KV is a single ratio-independent reference; not replicated as additional physical runs.",
            "Full-KV's configured budget ratio is retained as configured_budget_ratio, while its analytical ratio is NaN.",
            "Ranking pools contain one complete-three-seed mean per method, including Full-KV exactly once.",
            "Ranks are computed over available methods in each dataset/backbone/head/ratio configuration; missing methods are not imputed.",
            "Rank 1 denotes minimum test error. Winner ties use np.isclose; ranks use scipy.stats.rankdata average ties.",
            "MAE/MSE are on MinMax-scaled targets, not original engineering units.",
            "RMSE is calculated per run as sqrt(test_mse), then summarized across seeds.",
            "The relative percentage improvement is paired per seed, then averaged; it is not the ratio of aggregated mean MSE values.",
            "For statistical inference, first average paired seed differences per backbone-head configuration.",
            "Sign-flip tests and bootstrap confidence intervals are exploratory over architecture configurations; architectures are not independent random samples.",
            "Holm correction is applied within each dataset, budget ratio and reference family.",
            "No statistically meaningful seed-only significance claim is made from n=3 seeds.",
            "KV retention is total selected token count / total available token count across attention layers, not actual peak memory or FLOPs.",
            "CPU/GPU and machine details are not recorded in config; do not interpret elapsed_seconds as hardware-controlled speedups.",
            "The encoder SnapKV and H2O variants are adaptations, not original autoregressive inference algorithms.",
            "H2O on iTransformer is not included in the scheduled design.",
        ]}
    (out / "00_README_analysis.json").write_text(json.dumps(metadata, indent=2))
    print(f"Analyzed {len(runs)} valid runs; {len(warnings_out)} warnings.")
    print(f"Ratios: {available_ratios}; expected {len(coverage)}, missing {(~coverage.present).sum()}")
    print(f"Wrote analysis to: {out}")
    print("WARNING: Some uncompleted/mismatched runs? Check 03_COVERAGE_summary.csv, 04_MISSING_expected_runs.csv and WARNINGS_invalid_runs.csv")

if __name__ == "__main__":
    main()
