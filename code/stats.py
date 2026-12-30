"""Statistics (GATE3 Section 7): principal-level cluster bootstrap,
paired cross-seed tests with Wilcoxon check, Holm correction, effect sizes.
"""
import numpy as np
import pandas as pd
from scipy import stats


def cluster_bootstrap_diff(df_a, df_b, metric_fn, n_resamples=1000, seed=123):
    """Cluster bootstrap of metric_fn(B) - metric_fn(A) over principals.

    df_a and df_b must be row-aligned frames for two detectors on the same
    transactions (same principal column). Principals are resampled with
    replacement; rows of a resampled principal enter with multiplicity.
    Returns (point estimate, CI low, CI high).
    """
    rng = np.random.default_rng(seed)
    principals = df_a["principal"].unique()
    idx_by_p = {p: np.where(df_a["principal"].values == p)[0] for p in principals}
    point = metric_fn(df_b) - metric_fn(df_a)
    diffs = []
    for _ in range(n_resamples):
        chosen = rng.choice(principals, size=len(principals), replace=True)
        idx = np.concatenate([idx_by_p[p] for p in chosen])
        diffs.append(metric_fn(df_b.iloc[idx]) - metric_fn(df_a.iloc[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def paired_tests(per_seed_a, per_seed_b):
    """Paired t test, Wilcoxon signed-rank, and Cohen's dz on per-seed diffs."""
    a = np.asarray(per_seed_a, dtype=float); b = np.asarray(per_seed_b, dtype=float)
    d = b - a
    d = d[np.isfinite(d)]
    if len(d) < 3 or np.all(d == 0):
        return {"n": len(d), "mean_diff": float(d.mean()) if len(d) else np.nan,
                "t_p": np.nan, "wilcoxon_p": np.nan, "cohen_dz": np.nan}
    t = stats.ttest_1samp(d, 0.0)
    try:
        w = stats.wilcoxon(d)
        wp = float(w.pvalue)
    except ValueError:
        wp = np.nan
    dz = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "t_p": float(t.pvalue),
            "wilcoxon_p": wp, "cohen_dz": dz}


def holm(pvals):
    """Holm adjusted p values, returned in the original order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, idx in enumerate(order):
        val = (len(p) - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj
