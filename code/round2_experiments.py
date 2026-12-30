"""Revision round 2 experiments (author review round 2, 17 Dec 2026).

Implements, per the author's ranked items:
- Item 2: hybrid under wrong evidence. Combined missingness plus semantic
  observation error regimes; policies HYB_ML_B (semantic breaches treated
  as known), HYB_SEM_UNRES (semantic-only breaches treated as unresolved
  and triaged), and ML_ONLY, at matched step-up capacity (0.05 headline;
  0.01 and 0.10 also saved) and matched IN step-up budgets (0.01, 0.05).
- Item 3: decision composition for D1, ML_ONLY, HYB_ML, HYB_ML_B in the
  missingness regimes and for the item 2 policies in the combined and
  amb_high regimes: share approved without verified authority, breach
  loss carried by those approvals, IN declines, IN step-ups, total cost.
- Item 7: feature-list assertion. Exact feature lists per detector are
  dumped, and the no-sum arm (D5-RC) is asserted programmatically to
  contain no prior-sum feature and no equivalent derived value (checked
  by name, by column identity, and by correlation with the true prior
  sum and with the cumulative ratio on a real frame).
- Item 8: attribution audit. (a) Training support of the E4 attribution
  classifier by primary dimension, per seed. (b) Exact checker
  attribution as a positive control on twin test rows (complete regime):
  the observed breach set and primary dimension from the checker logic.
  (c) The E4 classifier retrained as in the main run. (d) A diagnostic
  classifier trained on twin training rows, where purpose primaries
  exist, tested on the same twin test rows.
- Item 10: frozen HYB_ML_B and ML_ONLY on the held-out DGP variant at
  matched capacity 0.05, per seed, complete and mcar_rho0.3 regimes.

Outputs in results/: round2_policies.csv, round2_composition.csv,
round2_heldout_policies.csv, round2_attribution_audit.csv,
round2_assertions.json, round2_summary.json, round2_meta.json.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats as _stats

sys.path.insert(0, "code")
from config import (SEEDS, BASE_FEATURES, HISTORY_FEATURES,
                    FRICTION_BASE, BENIGN_APPROVE_FACTOR)
import generator as G
import features as F
import detectors as D
from run_experiments import eval_frame
from revision_experiments import (costs, topk_mask, generate_variant_environment,
                                  NR_COLS, RC_COLS, SUM_FEATURES)

DIMS = ["amount", "payee", "purpose", "time", "cumulative"]
CAP_HEADLINE = 0.05
CAPS = [0.01, 0.05, 0.10]
BUDGETS = [0.01, 0.05]

REGIMES_R2 = [
    ("complete", 0.0, "mcar", 0.0),
    ("mcar_rho0.3", 0.30, "mcar", 0.0),
    ("mcar_rho0.5", 0.50, "mcar", 0.0),
    ("amb_high", 0.0, "mcar", 0.30),
    ("comb_rho0.3_a0.3", 0.30, "mcar", 0.30),
    ("comb_rho0.5_a0.3", 0.50, "mcar", 0.30),
]
REG_BY_NAME = {r[0]: r for r in REGIMES_R2}
POLICY_REGIMES = ["mcar_rho0.3", "mcar_rho0.5", "amb_high",
                  "comb_rho0.3_a0.3", "comb_rho0.5_a0.3"]


def per_dim_breach(df):
    """Per-dimension observed breaches, mirroring detectors.checker_scores."""
    amt = df["amount"].values
    prior = df["prior_sum_30d_val"].values
    b = {}
    b["amount"] = (df["known_a_max"].values == 1) & np.isfinite(df["a_max_obs"].values) \
        & (amt > df["a_max_obs"].values)
    b["cumulative"] = (df["known_cum_cap"].values == 1) & np.isfinite(df["cum_cap_obs"].values) \
        & ((prior + amt) > df["cum_cap_obs"].values)
    b["payee"] = (df["known_payee_set"].values == 1) & (df["payee_in_set_obs"].values == 0)
    b["purpose"] = (df["known_cat_set"].values == 1) & (df["cat_in_set_obs"].values == 0)
    b["time"] = (df["known_time_window"].values == 1) & (df["time_in_window_obs"].values == 0)
    b["expiry"] = (df["known_expiry"].values == 1) & (df["mandate_expired_obs"].values == 1)
    b["binding"] = (df["known_binding"].values == 1) & (df["binding_match_obs"].values == 0)
    return b


def base_loss(df):
    label = df["label"].values; excess = df["excess_amount"].values
    return np.where(label == "OUT-B", BENIGN_APPROVE_FACTOR * excess,
                    np.where(label != "IN", excess, 0.0))


def composition(df, dec, verified):
    """Item 3 decision composition for one policy on one test frame."""
    dec = np.asarray(dec); label = df["label"].values
    bl = base_loss(df); n = len(df); is_in = label == "IN"
    appr = dec == "approve"
    unver_approved = appr & ~verified
    return {
        "share_approved_without_verified": float(np.mean(unver_approved)),
        "share_of_approvals_unverified": float(np.mean(unver_approved[appr])) if appr.any() else np.nan,
        "breach_loss_unverified_approvals_per_1000": float(
            bl[unver_approved & (label != "IN")].sum() / n * 1000),
        "breach_loss_all_approvals_per_1000": float(
            bl[appr & (label != "IN")].sum() / n * 1000),
        "in_decline_rate": float(np.mean(dec[is_in] == "block")) if is_in.any() else np.nan,
        "in_stepup_rate": float(np.mean(dec[is_in] == "step-up")) if is_in.any() else np.nan,
        "out_approved_rate": float(np.mean(dec[label != "IN"] == "approve")),
    }


def policy_decisions(breach, unknown, sem_only, score, thr, k):
    """Decision arrays for the policies. k = step-up capacity count."""
    verified = ~breach & ~unknown
    unresolved = unknown & ~breach
    out = {}
    # D1 blanket
    out["D1"] = np.where(breach, "block", np.where(unknown, "step-up", "approve"))
    # ML_ONLY
    dec = np.where(score >= thr, "block", "approve")
    step = topk_mask(score, score < thr, k)
    out["ML_ONLY"] = np.where(step, "step-up", dec)
    # HYB_ML: block known, approve verified, queue unresolved by score,
    # approve the unescalated residue
    step = topk_mask(score, unresolved, k)
    out["HYB_ML"] = np.where(breach, "block", np.where(step, "step-up", "approve"))
    # HYB_ML_B: three-way on the residue
    blk = unresolved & (score >= thr)
    step = topk_mask(score, unresolved & (score < thr), k)
    out["HYB_ML_B"] = np.where(breach | blk, "block",
                               np.where(step, "step-up", "approve"))
    # HYB_SEM_UNRES: semantic-only breaches are not treated as known; they
    # join the unresolved pool and are triaged the same three-way way.
    hard_breach = breach & ~sem_only
    pool = (unknown | sem_only) & ~hard_breach
    blk = pool & (score >= thr)
    step = topk_mask(score, pool & (score < thr), k)
    out["HYB_SEM_UNRES"] = np.where(hard_breach | blk, "block",
                                  np.where(step, "step-up", "approve"))
    return out, verified, unresolved


def run_assertions(sample_frame):
    """Item 7: exact feature lists and the no-sum assertion."""
    lists = {
        "D2": BASE_FEATURES, "D3": BASE_FEATURES, "D4": BASE_FEATURES,
        "D5": BASE_FEATURES + HISTORY_FEATURES, "D5_NR": NR_COLS, "D5_RC": RC_COLS,
    }
    res = {"feature_lists": {k: list(v) for k, v in lists.items()}}
    rc = set(RC_COLS)
    res["rc_contains_sum_features"] = sorted(rc & set(SUM_FEATURES))
    res["rc_contains_prior_sum_value_column"] = "prior_sum_30d_val" in rc
    res["any_list_contains_prior_sum_value_column"] = any(
        "prior_sum_30d_val" in v for v in lists.values())
    # equivalence check on a real frame: no D5-RC input may be a near
    # duplicate (abs correlation above 0.99) of the true prior sum or of
    # the cumulative ratio feature it is meant to ablate.
    df = sample_frame
    target_sum = df["prior_sum_30d_val"].values
    target_ratio = df["cum_ratio_prior_obs"].replace([np.inf, -np.inf], np.nan).values
    cors_sum, cors_ratio = {}, {}
    for c in RC_COLS:
        x = pd.to_numeric(df[c], errors="coerce").values.astype(float)
        ok = np.isfinite(x) & np.isfinite(target_sum)
        if ok.sum() > 100 and np.std(x[ok]) > 0:
            cors_sum[c] = float(np.corrcoef(x[ok], target_sum[ok])[0, 1])
        ok2 = np.isfinite(x) & np.isfinite(target_ratio)
        if ok2.sum() > 100 and np.std(x[ok2]) > 0:
            cors_ratio[c] = float(np.corrcoef(x[ok2], target_ratio[ok2])[0, 1])
    res["rc_max_abs_corr_with_prior_sum"] = {
        "feature": max(cors_sum, key=lambda k: abs(cors_sum[k])),
        "value": max(cors_sum.values(), key=abs)}
    res["rc_max_abs_corr_with_cum_ratio"] = {
        "feature": max(cors_ratio, key=lambda k: abs(cors_ratio[k])),
        "value": max(cors_ratio.values(), key=abs)}
    res["assertion_no_sum_pass"] = bool(
        not res["rc_contains_sum_features"]
        and not res["rc_contains_prior_sum_value_column"]
        and abs(res["rc_max_abs_corr_with_prior_sum"]["value"]) < 0.99
        and abs(res["rc_max_abs_corr_with_cum_ratio"]["value"]) < 0.99)
    # D4 precision: which base features are derived from prior transactions
    res["d4_prior_derived_features"] = ["payee_new_to_principal"]
    res["d4_windowed_history_features"] = sorted(set(BASE_FEATURES) & set(HISTORY_FEATURES))
    return res


def attribution_audit(tr, twin_frames, cols):
    """Item 8 audit for one seed, complete regime frames."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    rows = []
    dims_idx = {d: i for i, d in enumerate(DIMS)}
    # (a) training support in the main-stream training split
    sup = tr["primary_dim"].value_counts().to_dict()
    for d in DIMS:
        rows.append({"seed": None, "part": "train_support_main", "dimension": d,
                     "n": int(sup.get(d, 0))})
    twin_te = twin_frames["test"]
    twin_tr = twin_frames["train"]
    te_out = twin_te[twin_te["primary_dim"].isin(DIMS)].copy()
    # (b) checker attribution positive control on twin test rows
    b = per_dim_breach(te_out)
    flag_map = {"amount": b["amount"], "payee": b["payee"], "purpose": b["purpose"],
                "time": b["time"], "cumulative": b["cumulative"]}
    true_sets = []
    for i in range(len(te_out)):
        s = {d for d in DIMS if flag_map[d][i]}
        true_sets.append(s if s else {te_out["primary_dim"].values[i]})
    pred_sets = []
    for i in range(len(te_out)):
        s = {d for d in DIMS if flag_map[d][i]}
        pred_sets.append(s if s else set())
    exact = np.mean([p == t for p, t in zip(pred_sets, true_sets)])
    prim_true = te_out["primary_dim"].values
    prim_pred = np.array([next((d for d in DIMS if d in p), "none") for p in pred_sets])
    rows.append({"seed": None, "part": "checker_control", "dimension": "ALL",
                 "n": int(len(te_out)), "exact_set_acc": float(exact),
                 "primary_acc": float(np.mean(prim_pred == prim_true))})
    for d in DIMS:
        rows.append({"seed": None, "part": "checker_control_dim", "dimension": d,
                     "n": int(np.sum(prim_true == d)),
                     "n_predicted_primary": int(np.sum(prim_pred == d)),
                     "n_correct_primary": int(np.sum((prim_true == d) & (prim_pred == d)))})
    # (c) and (d): learned classifiers
    for part, train_frame in [("e4_classifier_main_trained", tr),
                              ("diagnostic_twin_trained", twin_tr)]:
        tr_out = train_frame[train_frame["primary_dim"].isin(DIMS)]
        classes_present = sorted(tr_out["primary_dim"].unique())
        model = make_pipeline(SimpleImputer(strategy="constant", fill_value=-1.0),
                              HistGradientBoostingClassifier(max_iter=250, random_state=7))
        X = tr_out[cols].replace([np.inf, -np.inf], np.nan)
        model.fit(X, tr_out["primary_dim"].map(dims_idx).values)
        pred = model.predict(te_out[cols].replace([np.inf, -np.inf], np.nan))
        pred_dims = np.array([DIMS[i] for i in pred])
        rows.append({"seed": None, "part": part + "_classes",
                     "dimension": ",".join(classes_present), "n": int(len(tr_out))})
        for d in DIMS:
            rows.append({"seed": None, "part": part, "dimension": d,
                         "n": int(np.sum(prim_true == d)),
                         "n_predicted_primary": int(np.sum(pred_dims == d)),
                         "n_correct_primary": int(np.sum(
                             (prim_true == d) & (pred_dims == d)))})
    return rows


def main():
    t0 = time.time()
    pol_rows, comp_rows, held_rows, attr_rows = [], [], [], []
    assertions = None
    cols_all = BASE_FEATURES + HISTORY_FEATURES
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else SEEDS
    tag = sys.argv[2] if len(sys.argv) > 2 else ""

    for seed in seeds:
        ts = time.time()
        df, mandates, pop = G.generate_environment(seed)
        twins, clone_mandates = G.generate_twins(seed, mandates, pop)
        hist = F.precompute_history(df, mandates)
        twin_hist = F.precompute_history(twins, clone_mandates)
        score_fns = {}

        for rname in POLICY_REGIMES + ["complete"]:
            regime = REG_BY_NAME[rname]
            obs = F.apply_regime(df, mandates, regime, seed)
            feat = F.build_features(obs, hist)
            frames = eval_frame(feat, mandates)
            tr, va, te = frames["train"], frames["val"], frames["test"]
            fn5, thr5, _ = D.train_ml(tr, va, "hgb_hist", cols_all)
            if rname in ("complete", "mcar_rho0.3"):
                score_fns[rname] = (fn5, thr5)
            if rname == "complete":
                if assertions is None:
                    assertions = run_assertions(te)
                arows = attribution_audit(tr, eval_frame(
                    F.build_features(F.apply_regime(twins, clone_mandates, regime, seed),
                                     twin_hist), clone_mandates), cols_all)
                for r in arows:
                    r["seed"] = seed
                attr_rows.extend(arows)
                continue
            s_te = fn5(te)
            _, breach, unknown = D.checker_scores(te, use_true=False)
            b = per_dim_breach(te)
            sem_b = b["payee"] | b["purpose"]
            other_b = b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"]
            sem_only = sem_b & ~other_b
            verified = ~breach & ~unknown
            for cap in CAPS:
                k = int(round(cap * len(te)))
                decs, _, _ = policy_decisions(breach, unknown, sem_only, s_te, thr5, k)
                names = (["D1", "ML_ONLY", "HYB_ML", "HYB_ML_B"] if "_rho" in rname
                         and "comb" not in rname else
                         ["ML_ONLY", "HYB_ML_B", "HYB_SEM_UNRES"])
                if rname == "amb_high":
                    names = ["ML_ONLY", "HYB_ML_B", "HYB_SEM_UNRES"]
                for pname in names:
                    dec = decs[pname]
                    c = costs(te, dec)
                    pol_rows.append({"seed": seed, "regime": rname, "policy": pname,
                                     "capacity_rate": cap, **c})
                    if cap == CAP_HEADLINE:
                        comp = composition(te, dec, verified)
                        comp_rows.append({"seed": seed, "regime": rname,
                                          "policy": pname, "capacity_rate": cap,
                                          **comp,
                                          "total_cost_per_1000": c["total_cost_per_1000"],
                                          "severity_loss_per_1000": c["severity_loss_per_1000"]})
            # matched IN step-up budgets for the item 2 trio (combined and
            # amb regimes), budget set on validation as in round 1
            if rname in ("amb_high", "comb_rho0.3_a0.3", "comb_rho0.5_a0.3"):
                s_va = fn5(va)
                _, breach_va, unknown_va = D.checker_scores(va, use_true=False)
                bv = per_dim_breach(va)
                sem_va = (bv["payee"] | bv["purpose"]) & ~(
                    bv["amount"] | bv["cumulative"] | bv["time"] | bv["expiry"] | bv["binding"])
                for budget in BUDGETS:
                    # step-up count whose validation IN step-up rate fits
                    # the budget, per policy pool, computed on validation
                    # decisions at increasing k by score order in the pool
                    pools = {}
                    pools["ML_ONLY"] = (s_va < thr5)
                    pools["HYB_ML_B"] = (unknown_va & ~breach_va) & (s_va < thr5)
                    pools["HYB_SEM_UNRES"] = (((unknown_va | sem_va)
                                             & ~(breach_va & ~sem_va)) & (s_va < thr5))
                    lab_va = va["label"].values; n_in_va = int(np.sum(lab_va == "IN"))
                    for pname, pool in pools.items():
                        idx = np.where(pool)[0]
                        order = idx[np.argsort(-s_va[idx])]
                        cum_in = np.cumsum(lab_va[order] == "IN")
                        allowed = np.where(cum_in / max(n_in_va, 1) <= budget)[0]
                        kk = int(allowed[-1] + 1) if len(allowed) else 0
                        rate = kk / len(va)
                        k = int(round(rate * len(te)))
                        decs, _, _ = policy_decisions(breach, unknown, sem_only,
                                                      s_te, thr5, k)
                        c = costs(te, decs[pname])
                        pol_rows.append({"seed": seed, "regime": rname,
                                         "policy": pname + "_budget",
                                         "capacity_rate": -budget, **c})
        # ---- item 10: held-out policies, frozen from the original DGP ----
        vdf, vmand, vpop = generate_variant_environment(100 + seed)
        vhist = F.precompute_history(vdf, vmand)
        for rname in ("complete", "mcar_rho0.3"):
            regime = REG_BY_NAME[rname]
            obs = F.apply_regime(vdf, vmand, regime, 100 + seed)
            feat = F.build_features(obs, vhist)
            te = eval_frame(feat, vmand)["test"]
            fn5, thr5 = score_fns[rname]
            s_te = fn5(te)
            _, breach, unknown = D.checker_scores(te, use_true=False)
            b = per_dim_breach(te)
            sem_only = (b["payee"] | b["purpose"]) & ~(
                b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"])
            k = int(round(CAP_HEADLINE * len(te)))
            decs, _, _ = policy_decisions(breach, unknown, sem_only, s_te, thr5, k)
            for pname in ("HYB_ML_B", "ML_ONLY"):
                c = costs(te, decs[pname])
                held_rows.append({"seed": seed, "regime": rname, "policy": pname,
                                  "capacity_rate": CAP_HEADLINE, **c})
        print(f"seed {seed} done in {time.time() - ts:.0f}s", flush=True)

    R = "results"
    pd.DataFrame(pol_rows).to_csv(f"{R}/round2_policies{tag}.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(f"{R}/round2_composition{tag}.csv", index=False)
    pd.DataFrame(held_rows).to_csv(f"{R}/round2_heldout_policies{tag}.csv", index=False)
    pd.DataFrame(attr_rows).to_csv(f"{R}/round2_attribution_audit{tag}.csv", index=False)
    with open(f"{R}/round2_assertions{tag}.json", "w") as fh:
        json.dump(assertions, fh, indent=2)
    meta = {"runtime_seconds": time.time() - t0, "seeds": seeds,
            "assertion_no_sum_pass": assertions["assertion_no_sum_pass"]}
    with open(f"{R}/round2_meta{tag}.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
