"""Evaluation metrics (GATE3 Section 7). Headline metrics are per-class
PR-AUC, recall at fixed false positive rates, severity-weighted loss and
total cost per 1000 transactions, false-block rate, attribution accuracy,
and calibration. Accuracy and ROC-AUC are computed only for the appendix
table.
"""
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             accuracy_score, f1_score)


def pr_auc(y, s):
    if len(np.unique(y)) < 2:
        return np.nan
    return float(average_precision_score(y, s))


def recall_at_fpr(y, s, fpr_target):
    order = np.argsort(-s)
    y_sorted = np.asarray(y)[order]
    P = y_sorted.sum(); N = len(y_sorted) - P
    if P == 0 or N == 0:
        return np.nan
    tp = np.cumsum(y_sorted); fp = np.cumsum(1 - y_sorted)
    fpr = fp / N
    ok = np.where(fpr <= fpr_target)[0]
    if len(ok) == 0:
        return 0.0
    return float(tp[ok[-1]] / P)


def ece(y, s, bins=10):
    y = np.asarray(y); s = np.asarray(s)
    edges = np.quantile(s, np.linspace(0, 1, bins + 1))
    edges[0] = -np.inf; edges[-1] = np.inf
    out = 0.0
    for i in range(bins):
        m = (s > edges[i]) & (s <= edges[i + 1])
        if m.sum() > 0:
            out += abs(y[m].mean() - s[m].mean()) * m.mean()
    return float(out)


def scorecard(df, score):
    """Full metric set for one detector on one frame (binary OUT vs IN)."""
    y = (df["label"].values != "IN").astype(int)
    out = {"pr_auc_out": pr_auc(y, score),
           "prevalence_out": float(y.mean()),
           "recall_at_fpr_0.001": recall_at_fpr(y, score, 0.001),
           "recall_at_fpr_0.01": recall_at_fpr(y, score, 0.01),
           "ece": ece(y, np.clip(score, 0, 1)) if np.nanmin(score) >= 0 and np.nanmax(score) <= 1 else np.nan}
    for cls in ["OUT-B", "OUT-M", "NVM"]:
        yc = (df["label"].values == cls).astype(int)
        out[f"pr_auc_{cls}"] = pr_auc(yc, score)
    try:
        out["roc_auc_appendix"] = float(roc_auc_score(y, score))
    except ValueError:
        out["roc_auc_appendix"] = np.nan
    return out


def attribution_metrics(y_true_dims, y_pred_dims):
    """Exact-set accuracy and per-dimension F1 for attribution."""
    exact = np.mean([set(t) == set(p) for t, p in zip(y_true_dims, y_pred_dims)])
    dims = ["amount", "payee", "purpose", "time", "cumulative"]
    res = {"attribution_exact": float(exact)}
    for d in dims:
        yt = np.array([1 if d in t else 0 for t in y_true_dims])
        yp = np.array([1 if d in p else 0 for p in y_pred_dims])
        res[f"attr_f1_{d}"] = float(f1_score(yt, yp, zero_division=0)) if yt.sum() else np.nan
    return res
