"""Leakage audit (GATE3 Sections 5.3 and 6). Run before any result is
reported. Checks, on seed 0 (full environment) and seed 1 (spot check):

1. No single feature separates OUT-B from OUT-M with univariate AUC at or
   above the stated threshold (config.LEAKAGE_AUC_THRESHOLD), in either
   direction. Checked over every ML feature plus raw amount variables.
2. Twins never cross splits: every twin group sits in exactly one split, and
   every principal sits in exactly one split in the main environment.
3. Cumulative features use only strictly prior transactions: the precomputed
   prior 30 day sum is recomputed with an independent deque implementation
   and must match exactly.
4. Labels come from true values only: labels are recomputed from the true
   mandate and transaction values by compute_labels and must match the
   stored labels exactly.
5. No label-derived column appears in any feature list.

Writes results/leakage_audit.md and results/leakage_audit.json.
Exit code 0 only if every check passes.
"""
import json
import sys
from collections import deque

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "code")
from config import ALL_ML_FEATURES, BASE_FEATURES, HISTORY_FEATURES, LEAKAGE_AUC_THRESHOLD
import generator
import features as F


def univariate_aucs(df_feat):
    sub = df_feat[df_feat["label"].isin(["OUT-B", "OUT-M"])]
    y = (sub["label"] == "OUT-M").astype(int).values
    rows = []
    cand = list(ALL_ML_FEATURES) + ["amount", "amount_log"]
    for c in cand:
        x = pd.to_numeric(sub[c], errors="coerce").values
        ok = np.isfinite(x)
        if ok.sum() < 100 or len(np.unique(x[ok])) < 3:
            rows.append({"feature": c, "auc": np.nan, "n": int(ok.sum())})
            continue
        auc = roc_auc_score(y[ok], x[ok])
        rows.append({"feature": c, "auc": float(auc), "n": int(ok.sum())})
    return pd.DataFrame(rows)


def deque_prior_sum(df):
    df = df.sort_values(["principal", "t_abs"]).reset_index(drop=True)
    out = np.zeros(len(df))
    dq = {}
    for i, (p, t, amt) in enumerate(zip(df["principal"], df["t_abs"], df["amount"])):
        q = dq.setdefault(p, deque())
        while q and t - q[0][0] > 30 * 24.0:
            q.popleft()
        out[i] = sum(a for _, a in q)
        q.append((t, amt))
    return out


def main():
    results = {"checks": [], "passed": True}

    def record(name, ok, detail):
        results["checks"].append({"check": name, "passed": bool(ok), "detail": detail})
        if not ok:
            results["passed"] = False

    # Check 5 first: feature list hygiene (static).
    forbidden = {"label", "intent", "subtype", "excess_amount", "severity_ratio",
                 "breach_amount", "breach_payee", "breach_purpose", "breach_time",
                 "breach_cumulative", "nvm_flag", "primary_dim", "prior_sum_30d_true"}
    bad = forbidden & set(ALL_ML_FEATURES)
    record("no label-derived column in feature lists", len(bad) == 0,
           f"offending columns: {sorted(bad)}" if bad else "feature lists clean")

    for seed in [0, 1]:
        df, mandates, pop = generator.generate_environment(seed)
        hist = F.precompute_history(df, mandates)
        obs = F.apply_regime(df, mandates, ("complete", 0.0, "mcar", 0.0), seed)
        feat = F.build_features(obs, hist)

        # Check 4: labels recomputed from true values
        lab = generator.compute_labels(df, mandates)
        match = (lab["label"].values == df.sort_values(["principal", "t_abs"])["label"].values)
        record(f"seed {seed}: labels match independent recomputation from true values",
               bool(match.all()), f"{int(match.sum())}/{len(match)} rows match")

        # Check 3: cumulative features strictly prior
        indep = deque_prior_sum(df)
        stored = hist.sort_values("txn_id")  # hist is aligned to sorted df order
        h_sorted = hist.reset_index(drop=True)
        df_sorted = df.sort_values(["principal", "t_abs"]).reset_index(drop=True)
        merged = df_sorted[["txn_id"]].copy()
        merged["hist_ps"] = h_sorted["prior_sum_30d_val"].values
        merged["indep_ps"] = indep
        diff = np.abs(merged["hist_ps"] - merged["indep_ps"]).max()
        record(f"seed {seed}: prior 30d sum matches independent deque recomputation",
               bool(diff < 1e-6), f"max abs difference {diff:.2e} over {len(merged)} rows")
        lab_diff = np.abs(df_sorted["prior_sum_30d_true"].values - indep).max()
        record(f"seed {seed}: label cumulative sums match independent recomputation",
               bool(lab_diff < 1e-6), f"max abs difference {lab_diff:.2e}")

        # Check 2: split integrity
        per_p = df.groupby("principal")["split"].nunique()
        record(f"seed {seed}: every principal in exactly one split",
               bool((per_p == 1).all()), f"{len(per_p)} principals checked")
        twins, _clones = generator.generate_twins(seed, mandates, pop, n_bases=300)
        per_g = twins.groupby("twin_group")["split"].nunique()
        record(f"seed {seed}: every twin group in exactly one split",
               bool((per_g == 1).all()), f"{len(per_g)} twin groups checked")

        # Check 1: single-feature separation OUT-B vs OUT-M (seed 0 only, full)
        if seed == 0:
            aucs = univariate_aucs(feat)
            aucs["distance_from_chance"] = (aucs["auc"] - 0.5).abs()
            worst = aucs.sort_values("distance_from_chance", ascending=False).iloc[0]
            aucs.to_csv("results/leakage_audit_feature_aucs.csv", index=False)
            finite = aucs[np.isfinite(aucs["auc"])]
            ok = bool(((finite["auc"] < LEAKAGE_AUC_THRESHOLD)
                       & (finite["auc"] > 1 - LEAKAGE_AUC_THRESHOLD)).all())
            record("seed 0: no single feature separates OUT-B from OUT-M at or above "
                   f"AUC {LEAKAGE_AUC_THRESHOLD}",
                   ok, f"worst feature {worst['feature']} with AUC {worst['auc']:.3f} "
                       f"over {int(worst['n'])} OUT-B/OUT-M rows; full table in "
                       "results/leakage_audit_feature_aucs.csv")

    with open("results/leakage_audit.json", "w") as fh:
        json.dump(results, fh, indent=2)
    lines = ["# Leakage audit", "",
             "Run before any experimental result was reported, per GATE3 Sections 5.3 and 6.",
             f"Overall: {'PASS' if results['passed'] else 'FAIL'}", ""]
    for c in results["checks"]:
        lines.append(f"- [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}")
    lines += ["",
              "Threshold for check 1, stated in advance in code/config.py: a single feature "
              f"with univariate AUC at or above {LEAKAGE_AUC_THRESHOLD} (or at or below "
              f"{1 - LEAKAGE_AUC_THRESHOLD}) for OUT-B versus OUT-M counts as encoding the "
              "intent label and fails the audit.",
              "",
              "Feature provenance: every ML feature is computed from observed transaction "
              "fields, observed mandate fields, or strictly prior transactions. Label-derived "
              "quantities (excess, severity, breach flags, intent, subtype) are excluded from "
              "the feature lists and are checked statically above. The full provenance table "
              "is in code/FEATURE_PROVENANCE.md."]
    with open("results/leakage_audit.md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("PASS" if results["passed"] else "FAIL")
    for c in results["checks"]:
        print(("PASS " if c["passed"] else "FAIL ") + c["check"] + " :: " + c["detail"])
    return 0 if results["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
