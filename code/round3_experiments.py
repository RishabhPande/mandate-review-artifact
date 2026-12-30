"""Revision round 3 experiments (claims alignment pass, 17 Dec 2026).

Implements, per the author's round 3 items:
- Item 3: guarantee cross-tabs. For every policy (D1, HYB_DET, HYB_ML,
  HYB_ML_B, ML_ONLY, HYB_SEM_UNRES) in the missingness, observation-error,
  and combined regimes at 5 percent nominal step-up capacity: the
  cross-tabulation of the checker's three outcomes (verified pass,
  verified fail, unresolved) against the policy decision (approve, block,
  step-up), the achieved step-up rate, and the split of unverified
  approvals into genuine (true label not IN: the case would have failed
  verification on true values) and would-pass (true label IN).
- Item 6 (data): per-seed decision counts and severity loss per policy,
  sufficient to recompute total cost under distinct decline and step-up
  friction prices (extraction does the grid).
- Item 5: attribution repair. The E4 attribution classifier retrained on
  the twin training population, which contains primary examples of all
  five dimensions, and scored on the same twin test rows as the
  main-trained classifier: primary accuracy and exact-set accuracy
  reported separately, per-dimension primary F1, plus a reconciliation of
  breach-flag counts against primary counts on the twin test population.

Outputs in results/: round3_crosstabs.csv, round3_decision_counts.csv,
round3_attribution_repair.csv, round3_flag_reconciliation.json,
round3_meta.json.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
from config import SEEDS, BASE_FEATURES, HISTORY_FEATURES
import generator as G
import features as F
import detectors as D
from run_experiments import eval_frame
from revision_experiments import costs, topk_mask, hybrid_decisions, det_order_key
from round2_experiments import (REG_BY_NAME, POLICY_REGIMES, per_dim_breach,
                                policy_decisions, base_loss, DIMS)

CAP = 0.05
POLICIES = ["D1", "HYB_DET", "HYB_ML", "HYB_ML_B", "ML_ONLY", "HYB_SEM_UNRES"]


def all_decisions(te, breach, unknown, sem_only, score, thr, k):
    decs, verified, unresolved = policy_decisions(breach, unknown, sem_only,
                                                  score, thr, k)
    hyb, _, _ = hybrid_decisions(breach, unknown, score, det_order_key(te), k)
    decs["HYB_DET"] = hyb["HYB_DET"]
    return decs, verified, unresolved


def crosstab_rows(seed, regime, policy, outcome, dec):
    rows = []
    n = len(dec)
    for oc in ["verified_pass", "verified_fail", "unresolved"]:
        m = outcome == oc
        for dc in ["approve", "block", "step-up"]:
            c = int(np.sum(m & (dec == dc)))
            rows.append({"seed": seed, "regime": regime, "policy": policy,
                         "checker_outcome": oc, "decision": dc, "n": c,
                         "share_of_outcome": float(c / m.sum()) if m.sum() else np.nan,
                         "share_of_all": float(c / n)})
    return rows


def main():
    t0 = time.time()
    ct_rows, dc_rows, rep_rows = [], [], []
    recon = {"flag_counts": {}, "primary_counts": {}, "rows_by_flag_count": {},
             "total_rows": 0}
    cols_all = BASE_FEATURES + HISTORY_FEATURES
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else SEEDS

    for seed in seeds:
        ts = time.time()
        df, mandates, pop = G.generate_environment(seed)
        twins, clone_mandates = G.generate_twins(seed, mandates, pop)
        hist = F.precompute_history(df, mandates)
        twin_hist = F.precompute_history(twins, clone_mandates)

        for rname in POLICY_REGIMES:
            regime = REG_BY_NAME[rname]
            obs = F.apply_regime(df, mandates, regime, seed)
            feat = F.build_features(obs, hist)
            frames = eval_frame(feat, mandates)
            tr, va, te = frames["train"], frames["val"], frames["test"]
            fn5, thr5, _ = D.train_ml(tr, va, "hgb_hist", cols_all)
            s_te = fn5(te)
            _, breach, unknown = D.checker_scores(te, use_true=False)
            b = per_dim_breach(te)
            sem_only = (b["payee"] | b["purpose"]) & ~(
                b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"])
            outcome = np.where(breach, "verified_fail",
                               np.where(unknown, "unresolved", "verified_pass"))
            label = te["label"].values
            k = int(round(CAP * len(te)))
            decs, verified, unresolved = all_decisions(te, breach, unknown,
                                                       sem_only, s_te, thr5, k)
            for pname in POLICIES:
                dec = decs[pname]
                ct_rows.extend(crosstab_rows(seed, rname, pname, outcome, dec))
                c = costs(te, dec)
                appr = dec == "approve"
                unver = appr & ~verified
                dc_rows.append({
                    "seed": seed, "regime": rname, "policy": pname,
                    "n": int(len(te)),
                    "severity_loss_per_1000": c["severity_loss_per_1000"],
                    "total_cost_base_per_1000": c["total_cost_per_1000"],
                    "achieved_stepup_rate": float(np.mean(dec == "step-up")),
                    "nominal_capacity": CAP,
                    "in_block_n": int(np.sum((label == "IN") & (dec == "block"))),
                    "in_stepup_n": int(np.sum((label == "IN") & (dec == "step-up"))),
                    "out_stepup_n": int(np.sum((label != "IN") & (dec == "step-up"))),
                    "out_block_n": int(np.sum((label != "IN") & (dec == "block"))),
                    "in_n": int(np.sum(label == "IN")),
                    "unverified_approved_n": int(np.sum(unver)),
                    "unverified_genuine_n": int(np.sum(unver & (label != "IN"))),
                    "unverified_wouldpass_n": int(np.sum(unver & (label == "IN"))),
                    "genuine_loss_per_1000": float(
                        base_loss(te)[unver & (label != "IN")].sum()
                        / len(te) * 1000),
                })
        # ---- item 5: attribution repair on the complete regime ----
        regime = REG_BY_NAME["complete"]
        main_frames = eval_frame(F.build_features(
            F.apply_regime(df, mandates, regime, seed), hist), mandates)
        twin_frames = eval_frame(F.build_features(
            F.apply_regime(twins, clone_mandates, regime, seed), twin_hist),
            clone_mandates)
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        dims_idx = {d: i for i, d in enumerate(DIMS)}
        te_out = twin_frames["test"]
        te_out = te_out[te_out["primary_dim"].isin(DIMS)].copy()
        flag_cols = {d: f"breach_{d}" for d in DIMS}
        true_sets = [set(d for d in DIMS if row[flag_cols[d]])
                     for _, row in te_out.iterrows()]
        prim_true = te_out["primary_dim"].values
        # flag reconciliation on this seed's twin test rows
        recon["total_rows"] += int(len(te_out))
        fc = pd.Series([len(s) for s in true_sets]).value_counts().to_dict()
        for kk, vv in fc.items():
            recon["rows_by_flag_count"][str(int(kk))] = \
                recon["rows_by_flag_count"].get(str(int(kk)), 0) + int(vv)
        for d in DIMS:
            recon["flag_counts"][d] = recon["flag_counts"].get(d, 0) + int(
                te_out[flag_cols[d]].sum())
            recon["primary_counts"][d] = recon["primary_counts"].get(d, 0) + int(
                np.sum(prim_true == d))
        for part, train_frame in [("main_trained", main_frames["train"]),
                                  ("twin_trained_repaired", twin_frames["train"])]:
            tr_out = train_frame[train_frame["primary_dim"].isin(DIMS)]
            model = make_pipeline(
                SimpleImputer(strategy="constant", fill_value=-1.0),
                HistGradientBoostingClassifier(max_iter=250, random_state=7))
            X = tr_out[cols_all].replace([np.inf, -np.inf], np.nan)
            model.fit(X, tr_out["primary_dim"].map(dims_idx).values)
            pred = model.predict(te_out[cols_all].replace([np.inf, -np.inf], np.nan))
            pred_dims = np.array([DIMS[i] for i in pred])
            exact = float(np.mean([{p} == t for p, t in zip(pred_dims, true_sets)]))
            prim = float(np.mean(pred_dims == prim_true))
            rep_rows.append({"seed": seed, "classifier": part, "dimension": "ALL",
                             "n": int(len(te_out)), "primary_acc": prim,
                             "exact_set_acc": exact, "primary_f1": np.nan})
            for d in DIMS:
                tp = int(np.sum((pred_dims == d) & (prim_true == d)))
                fp = int(np.sum((pred_dims == d) & (prim_true != d)))
                fn_ = int(np.sum((pred_dims != d) & (prim_true == d)))
                f1 = (2 * tp / (2 * tp + fp + fn_)) if (2 * tp + fp + fn_) else np.nan
                rep_rows.append({"seed": seed, "classifier": part, "dimension": d,
                                 "n": int(np.sum(prim_true == d)),
                                 "primary_acc": np.nan, "exact_set_acc": np.nan,
                                 "primary_f1": float(f1)})
        print(f"seed {seed} done in {time.time() - ts:.0f}s", flush=True)

    R = "results"
    pd.DataFrame(ct_rows).to_csv(f"{R}/round3_crosstabs.csv", index=False)
    pd.DataFrame(dc_rows).to_csv(f"{R}/round3_decision_counts.csv", index=False)
    pd.DataFrame(rep_rows).to_csv(f"{R}/round3_attribution_repair.csv", index=False)
    with open(f"{R}/round3_flag_reconciliation.json", "w") as fh:
        json.dump(recon, fh, indent=2)
    meta = {"runtime_seconds": time.time() - t0, "seeds": seeds,
            "release": "CR3"}
    with open(f"{R}/round3_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))
    print(json.dumps(recon, indent=2))


if __name__ == "__main__":
    main()
