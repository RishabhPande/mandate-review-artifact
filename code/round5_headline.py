"""Round 5 headline suite (canonical release CR5).

Seeds 0 to 29 (30 seeds) for the headline experiments:
- E1/E2 detector scorecards, including the stronger baselines of the
  author's round 5 item 3: XGBoost, LightGBM, and CatBoost, each trained
  on identical splits and features, in a base-feature variant (against
  D4) and a base-plus-history variant (against D5).
- The E2 dose response (D1 vs D5 severity-weighted loss).
- The capacity-matched hybrid policy comparison (HYB-DET, HYB-ML,
  HYB-ML-B, ML-ONLY, D1) in the missingness regimes, decision
  composition at 5 percent capacity, and the guarantee cross-tabulation
  at MCAR rho 0.50.
- HYB-SEM-UNRES in the observation-error and combined regimes.
- Calibration of D5 per regime: Brier score, ECE, quantile reliability
  bins, and threshold-region bins (round 5 item 8).
- Field-level ablation (round 5 item 4): the deterministic checker with
  each mandate field masked in turn (all 30 seeds), and D5 retrained
  without each field's feature group (seeds 0 to 19).
- Per-row outputs for the headline contrasts, saved as npz for the
  cluster bootstrap and the cost-assumption sweep.

Outputs in results/: cr5_e1_scorecards.csv, cr5_dose.csv,
cr5_hybrid.csv, cr5_composition.csv, cr5_crosstabs.csv,
cr5_decision_counts.csv, cr5_calibration.csv, cr5_reliability.csv,
cr5_field_ablation_checker.csv, cr5_field_ablation_d5.csv,
cr5_headline_bootstrap.json, cr5_predictions_<regime>.npz,
cr5_headline_meta.json
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss

sys.path.insert(0, "code")
from config import (REGIMES, BASE_FEATURES, HISTORY_FEATURES,
                    FRICTION_BASE, BENIGN_APPROVE_FACTOR)
import generator as G
import features as F
import detectors as D
import metrics as M
from run_experiments import eval_frame
from revision_experiments import (costs, topk_mask, hybrid_decisions,
                                  ml_triage_decisions, det_order_key)
from round2_experiments import (REGIMES_R2, REG_BY_NAME, policy_decisions,
                                per_dim_breach, composition)
from round3_experiments import all_decisions, crosstab_rows

SEEDS30 = list(range(30))
FIELD_ABLATION_D5_SEEDS = list(range(20))
CAPS = [0.01, 0.05, 0.10, 0.20]
MISS_REGIMES = [r[0] for r in REGIMES if "_rho" in r[0]]
SEM_REGIMES = ["amb_high", "comb_rho0.3_a0.3", "comb_rho0.5_a0.3"]

FIELD_FEATURES = {
    "a_max": ["a_max_obs_log", "amount_ratio_obs", "known_a_max"],
    "cum_cap": ["cum_cap_obs_log", "cum_ratio_prior_obs", "known_cum_cap"],
    "payee_set": ["payee_in_set_obs", "known_payee_set"],
    "cat_set": ["cat_in_set_obs", "known_cat_set"],
    "time_window": ["time_in_window_obs", "known_time_window"],
    "expiry": ["mandate_expired_obs", "known_expiry"],
    "human_req": ["human_req_obs", "known_human_req"],
    "binding": ["binding_match_obs", "known_binding"],
}
ALL_COLS = BASE_FEATURES + HISTORY_FEATURES


def train_booster(df_train, df_val, kind, cols):
    """XGBoost / LightGBM / CatBoost with the same training protocol as
    detectors.train_ml: imputation, fit on train, block threshold chosen
    on validation to minimise total cost under the base cost model."""
    ytr = (df_train["label"].values != "IN").astype(int)
    Xtr = df_train[cols].replace([np.inf, -np.inf], np.nan)
    if kind == "xgb":
        from xgboost import XGBClassifier
        est = XGBClassifier(n_estimators=300, learning_rate=0.08, max_depth=6,
                            subsample=0.9, colsample_bytree=0.9,
                            tree_method="hist", n_jobs=-1, random_state=7,
                            eval_metric="logloss")
    elif kind == "lgbm":
        from lightgbm import LGBMClassifier
        est = LGBMClassifier(n_estimators=300, learning_rate=0.08,
                             num_leaves=63, random_state=7, verbose=-1,
                             n_jobs=-1)
    elif kind == "cat":
        from catboost import CatBoostClassifier
        est = CatBoostClassifier(iterations=300, learning_rate=0.08, depth=6,
                                 random_seed=7, verbose=0)
    else:
        raise ValueError(kind)
    model = make_pipeline(SimpleImputer(strategy="constant", fill_value=-1.0), est)
    model.fit(Xtr, ytr)

    def score(df):
        return model.predict_proba(df[cols].replace([np.inf, -np.inf], np.nan))[:, 1]

    s_val = score(df_val)
    best_t, best_c = 0.5, np.inf
    for t in np.quantile(s_val, np.linspace(0.5, 0.999, 60)):
        c = D.policy_costs(df_val, D.decisions_from_scores(s_val, t))["total_cost_per_1000"]
        if c < best_c:
            best_c, best_t = c, float(t)
    return score, best_t, model


BOOSTERS = {"D7_XGB": "xgb", "D8_LGBM": "lgbm", "D9_CAT": "cat"}

# ---- CR5 additions (review round 5) ----
CUM_COLS = ["prior_sum_30d_log", "cum_ratio_prior_obs"]
BEH_COLS = [c for c in HISTORY_FEATURES if c not in CUM_COLS]
CHK_FEATURES = ["chk_score", "chk_breach", "chk_unknown", "chk_b_amount",
                "chk_b_cumulative", "chk_b_payee", "chk_b_purpose",
                "chk_b_time", "chk_b_expiry", "chk_b_binding"]


def add_checker_features(frame):
    """Checker verdict as features, for the stacked baseline D10
    (review item 2b): the deterministic checker's score, its breach and
    unknown indicators, and its per-dimension breach indicators, all
    computed from observed fields only."""
    from round2_experiments import per_dim_breach as _pdb
    df = frame.copy()
    s, breach, unknown = D.checker_scores(df, use_true=False)
    b = _pdb(df)
    df["chk_score"] = np.clip(s, -2.0, 5.0)
    df["chk_breach"] = breach.astype(float)
    df["chk_unknown"] = unknown.astype(float)
    for k in ["amount", "cumulative", "payee", "purpose", "time", "expiry", "binding"]:
        df[f"chk_b_{k}"] = b[k].astype(float)
    return df


def cat_novelty_by_txn(df):
    """txn_id -> 1 if the row's category has not appeared earlier in the
    same principal's stream (observed-data quantity, decision-time)."""
    d = df.sort_values(["principal", "t_abs"])
    out = {}
    seen = {}
    for princ, cat, tid in zip(d["principal"].values, d["cat_id"].values,
                               d["txn_id"].values):
        s = seen.setdefault(princ, set())
        out[tid] = 0 if cat in s else 1
        s.add(cat)
    return out


def relevance_mask(te, cat_new):
    """Selective step-up trigger (review item 2d): an unresolved row is
    decision-relevant if a missing field could plausibly bind for this
    transaction, judged from observed quantities only.
    - payee set missing and the payee is new to this principal
    - category set missing and the category is new to this principal
    - cumulative cap missing and prior 30d sum plus amount exceeds 2.5
      times the observed per-transaction limit (the smallest plausible
      cap multiplier in the design is 3; 2.5 is the conservative trigger)
    - amount limit missing and the amount is in the top quartile of
      observed amounts relative to the observed limit distribution
    - binding missing and the payee is new to this principal
    - expiry missing and the transaction falls in the last third of the
      90-day window
    """
    amt = te["amount"].values
    a_max = te["a_max_obs"].values
    a_fill = np.nanmedian(a_max[np.isfinite(a_max)]) if np.isfinite(a_max).any() else 1.0
    ratio = amt / np.where(np.isfinite(a_max), a_max, a_fill)
    prior = te["prior_sum_30d_val"].values
    cap_proxy = 2.5 * np.where(np.isfinite(a_max), a_max, a_fill)
    rel = np.zeros(len(te), dtype=bool)
    rel |= (te["known_payee_set"].values == 0) & (te["payee_new_to_principal"].values == 1)
    rel |= (te["known_cat_set"].values == 0) & (cat_new == 1)
    rel |= (te["known_cum_cap"].values == 0) & ((prior + amt) > cap_proxy)
    rel |= (te["known_a_max"].values == 0) & (ratio > np.nanpercentile(ratio, 75))
    rel |= (te["known_binding"].values == 0) & (te["payee_new_to_principal"].values == 1)
    rel |= (te["known_expiry"].values == 0) & (te["day"].values > 60)
    return rel


def det_row(seed, regime, name, df, score, dec):
    sc = M.scorecard(df, score)
    c = D.policy_costs(df, dec)
    return {"seed": seed, "regime": regime, "detector": name, **sc, **c}


def calibration_rows(seed, regime, df, score, thr):
    y = (df["label"].values != "IN").astype(int)
    s = np.clip(score, 0.0, 1.0)
    rows = [{"seed": seed, "regime": regime, "kind": "summary",
             "brier": float(brier_score_loss(y, s)), "ece": M.ece(y, s),
             "n": int(len(y)), "prevalence": float(y.mean())}]
    edges = np.quantile(s, np.linspace(0, 1, 11))
    edges[0] = -np.inf; edges[-1] = np.inf
    for i in range(10):
        m = (s > edges[i]) & (s <= edges[i + 1])
        if m.sum() > 0:
            rows.append({"seed": seed, "regime": regime, "kind": "rel_bin",
                         "bin": i, "n": int(m.sum()),
                         "mean_score": float(s[m].mean()),
                         "empirical_rate": float(y[m].mean())})
    for lo_b, hi_b in [(-0.10, -0.05), (-0.05, 0.0), (0.0, 0.05), (0.05, 0.10),
                       (-np.inf, -0.10), (0.10, np.inf)]:
        m = (score >= thr + lo_b) & (score < thr + hi_b)
        if m.sum() > 0:
            rows.append({"seed": seed, "regime": regime, "kind": "thr_bin",
                         "bin": f"[{lo_b:+.2f},{hi_b:+.2f})", "n": int(m.sum()),
                         "mean_score": float(score[m].mean()),
                         "empirical_rate": float(y[m].mean())})
    return rows


def mask_field(frame, field):
    """Copy of a complete-regime frame with one mandate field masked,
    for the checker-side field ablation."""
    df = frame.copy()
    df[f"known_{field}"] = 0
    col = {"a_max": "a_max_obs", "cum_cap": "cum_cap_obs"}.get(field)
    if col:
        df[col] = np.nan
    obs = {"payee_set": "payee_in_set_obs", "cat_set": "cat_in_set_obs",
           "time_window": "time_in_window_obs", "expiry": "mandate_expired_obs",
           "human_req": "human_req_obs", "binding": "binding_match_obs"}.get(field)
    if obs:
        df[obs] = -1
    return df


def main():
    t0 = time.time()
    seeds_run = ([int(x) for x in sys.argv[1].split(",")]
                 if len(sys.argv) > 1 else SEEDS30)
    suffix = sys.argv[2] if len(sys.argv) > 2 else ""
    e1_rows, dose_rows, hyb_rows, comp_rows = [], [], [], []
    ct_rows, dc_rows, cal_rows, rel_rows = [], [], [], []
    fa_chk_rows, fa_d5_rows = [], []
    boot = {"complete": [], "mcar_rho0.5": []}   # per-seed pooled frames for bootstrap
    pred_store = {r: [] for r in ["complete", "mcar_rho0.15", "mcar_rho0.5",
                                  "sys_rho0.5", "amb_high"]}

    for seed in seeds_run:
        ts = time.time()
        df, mandates, pop = G.generate_environment(seed)
        hist = F.precompute_history(df, mandates)

        for regime in REGIMES:
            rname = regime[0]
            obs = F.apply_regime(df, mandates, regime, seed)
            feat = F.build_features(obs, hist)
            frames = eval_frame(feat, mandates)
            tr, va, te = frames["train"], frames["val"], frames["test"]
            s0, breach, unknown = D.checker_scores(te, use_true=False)
            s6, _, _ = D.checker_scores(te, use_true=True)
            fn5, thr5, _ = D.train_ml(tr, va, "hgb_hist", ALL_COLS)
            s5 = fn5(te)
            dec5 = D.decisions_from_scores(s5, thr5)
            fn4 = thr4 = s4 = None
            if rname in ("complete", "mcar_rho0.3", "mcar_rho0.5", "amb_low", "amb_high"):
                fn4, thr4, _ = D.train_ml(tr, va, "hgb", BASE_FEATURES)
                s4 = fn4(te)

            # ---- detector scorecards by regime ----
            if rname == "complete":
                e1_rows.append(det_row(seed, rname, "D0", te, s0,
                                       np.where(breach, "block", "approve")))
                e1_rows.append(det_row(seed, rname, "D6", te, s6,
                                       np.where(s6 > 0, "block", "approve")))
                for name, kind, cols in [("D2", "lr", BASE_FEATURES),
                                         ("D3", "rf", BASE_FEATURES),
                                         ("D4", "hgb", BASE_FEATURES),
                                         ("D5", "hgb_hist", ALL_COLS)]:
                    if name == "D5":
                        e1_rows.append(det_row(seed, rname, "D5", te, s5, dec5))
                    elif name == "D4":
                        e1_rows.append(det_row(seed, rname, "D4", te, s4,
                                               D.decisions_from_scores(s4, thr4)))
                    else:
                        fn, thr, _ = D.train_ml(tr, va, kind, cols)
                        s = fn(te)
                        e1_rows.append(det_row(seed, rname, name, te, s,
                                               D.decisions_from_scores(s, thr)))
                for bname, bkind in BOOSTERS.items():
                    for variant, cols in [("base", BASE_FEATURES), ("hist", ALL_COLS)]:
                        fn, thr, _ = train_booster(tr, va, bkind, cols)
                        s = fn(te)
                        e1_rows.append(det_row(seed, rname, f"{bname}_{variant}", te, s,
                                               D.decisions_from_scores(s, thr)))
                # CR5 item 2a: feature-access decomposition of the E1
                # penalty with the learner held fixed (HGB). D4CUM adds
                # only the two arithmetic (prior-sum) features; D4BEH
                # adds only the five behavioural history features.
                for aname, acols in [("D4CUM", BASE_FEATURES + CUM_COLS),
                                     ("D4BEH", BASE_FEATURES + BEH_COLS)]:
                    fn, thr, _ = D.train_ml(tr, va, "hgb", acols)
                    s = fn(te)
                    e1_rows.append(det_row(seed, rname, aname, te, s,
                                           D.decisions_from_scores(s, thr)))
                # CR5 item 2b: stacked baseline D10, the model plus the
                # checker's verdict as features.
                tr10 = add_checker_features(tr); va10 = add_checker_features(va)
                te10 = add_checker_features(te)
                fn, thr, _ = D.train_ml(tr10, va10, "hgb_hist", ALL_COLS + CHK_FEATURES)
                s = fn(te10)
                e1_rows.append(det_row(seed, rname, "D10_stacked", te, s,
                                       D.decisions_from_scores(s, thr)))
                # checker-side field ablation (complete regime)
                base_cost = D.policy_costs(te, np.where(breach, "block", "approve"))
                fa_chk_rows.append({"seed": seed, "field": "none_masked",
                                    "pr_auc_out": M.pr_auc((te["label"].values != "IN").astype(int), s0),
                                    **base_cost})
                for field in FIELD_FEATURES:
                    mf = mask_field(te, field)
                    sm, brm, _ = D.checker_scores(mf, use_true=False)
                    cm = D.policy_costs(te, np.where(brm, "block", "approve"))
                    fa_chk_rows.append({"seed": seed, "field": field,
                                        "pr_auc_out": M.pr_auc((te["label"].values != "IN").astype(int), sm),
                                        **cm})
            if rname == "mcar_rho0.5":
                # CR5 item 2b at high missingness: stacked baseline.
                tr10 = add_checker_features(tr); va10 = add_checker_features(va)
                te10 = add_checker_features(te)
                fn, thr, _ = D.train_ml(tr10, va10, "hgb_hist", ALL_COLS + CHK_FEATURES)
                s = fn(te10)
                e1_rows.append(det_row(seed, rname, "D10_stacked", te, s,
                                       D.decisions_from_scores(s, thr)))
                for name in ["D2", "D3"]:
                    kind, cols = D.DETECTOR_KIND[name]
                    fn, thr, _ = D.train_ml(tr, va, kind, cols)
                    s = fn(te)
                    e1_rows.append(det_row(seed, rname, name, te, s,
                                           D.decisions_from_scores(s, thr)))
                e1_rows.append(det_row(seed, rname, "D4", te, s4,
                                       D.decisions_from_scores(s4, thr4)))
                for bname, bkind in BOOSTERS.items():
                    fn, thr, _ = train_booster(tr, va, bkind, ALL_COLS)
                    s = fn(te)
                    e1_rows.append(det_row(seed, rname, f"{bname}_hist", te, s,
                                           D.decisions_from_scores(s, thr)))
            if rname in ("mcar_rho0.3", "amb_low", "amb_high") and s4 is not None:
                e1_rows.append(det_row(seed, rname, "D4", te, s4,
                                       D.decisions_from_scores(s4, thr4)))
            # D0, D1, D5 scorecards in every regime (dose response + E1/E2)
            for name, sc_, dec in [
                    ("D0", s0, np.where(breach, "block", "approve")),
                    ("D1", s0, np.where(breach, "block",
                                        np.where(unknown, "step-up", "approve"))),
                    ("D5", s5, dec5)]:
                row = det_row(seed, rname, name, te, sc_, dec)
                e1_rows.append(row)
                if name in ("D1", "D5"):
                    dose_rows.append({"seed": seed, "regime": rname, "detector": name,
                                      "swl": row["severity_loss_per_1000"],
                                      "total_cost": row["total_cost_per_1000"],
                                      "pr_auc_out": row["pr_auc_out"]})
            # ---- calibration (D5, every regime) ----
            cal_rows.extend(calibration_rows(seed, rname, te, s5, thr5))

            # ---- hybrid policies in missingness regimes ----
            if rname in MISS_REGIMES:
                key_te = det_order_key(te)
                for cap in CAPS:
                    k = int(round(cap * len(te)))
                    hyb, _, _ = hybrid_decisions(breach, unknown, s5, key_te, k)
                    unresolved_pool = unknown & ~breach
                    blk_pool = unresolved_pool & (s5 >= thr5)
                    step = topk_mask(s5, unresolved_pool & (s5 < thr5), k)
                    hyb_blk = np.where(breach | blk_pool, "block",
                                       np.where(step, "step-up", "approve"))
                    ml_dec = ml_triage_decisions(s5, thr5, k)
                    d1_dec = np.where(breach, "block",
                                      np.where(unknown, "step-up", "approve"))
                    for pname, dec in [("D1", d1_dec), ("HYB_DET", hyb["HYB_DET"]),
                                       ("HYB_ML", hyb["HYB_ML"]),
                                       ("HYB_ML_B", hyb_blk), ("ML_ONLY", ml_dec)]:
                        hyb_rows.append({"seed": seed, "regime": rname,
                                         "policy": pname, "capacity_rate": cap,
                                         **costs(te, dec)})
                # CR5 items 2c and 2d: residue-trained triage model and
                # the selective step-up trigger.
                _, br_tr, un_tr = D.checker_scores(tr, use_true=False)
                _, br_va, un_va = D.checker_scores(va, use_true=False)
                res_tr = tr[un_tr & ~br_tr].reset_index(drop=True)
                res_va = va[un_va & ~br_va].reset_index(drop=True)
                if len(res_tr) > 200 and (res_tr["label"].values != "IN").sum() > 20 \
                        and (res_va["label"].values != "IN").sum() > 5:
                    fnr, thrr, _ = D.train_ml(res_tr, res_va, "hgb_hist", ALL_COLS)
                    s5r = fnr(te)
                    unresolved_pool = unknown & ~breach
                    blk_r = unresolved_pool & (s5r >= thrr)
                    step_r = topk_mask(s5r, unresolved_pool & (s5r < thrr),
                                       int(round(0.05 * len(te))))
                    hyb_resid = np.where(breach | blk_r, "block",
                                         np.where(step_r, "step-up", "approve"))
                    hyb_rows.append({"seed": seed, "regime": rname,
                                     "policy": "HYB_RESID", "capacity_rate": 0.05,
                                     **costs(te, hyb_resid)})
                    y_res = (te["label"].values[unresolved_pool] != "IN").astype(int)
                    dose_rows.append({"seed": seed, "regime": rname,
                                      "detector": "D5R_residue_pr",
                                      "swl": float(M.pr_auc(y_res, s5r[unresolved_pool])),
                                      "total_cost": float(M.pr_auc(
                                          y_res, s5[unresolved_pool])),
                                      "pr_auc_out": np.nan})
                cat_new_map = cat_novelty_by_txn(df)
                cat_new_te = te["txn_id"].map(cat_new_map).values
                rel = relevance_mask(te, cat_new_te)
                d1_sel = np.where(breach, "block",
                                  np.where(unknown & rel, "step-up", "approve"))
                hyb_rows.append({"seed": seed, "regime": rname,
                                 "policy": "D1_SEL", "capacity_rate": -1.0,
                                 **costs(te, d1_sel)})
                # composition + crosstabs at 5 percent via round 2/3 machinery
                b = per_dim_breach(te)
                sem_only = (b["payee"] | b["purpose"]) & ~(
                    b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"])
                k5 = int(round(0.05 * len(te)))
                decs, verified, unresolved = all_decisions(te, breach, unknown,
                                                           sem_only, s5, thr5, k5)
                outcome = np.where(breach, "verified_fail",
                                   np.where(unknown, "unresolved", "verified_pass"))
                for pname, dec in decs.items():
                    comp = composition(te, dec, verified)
                    comp_rows.append({"seed": seed, "regime": rname, "policy": pname,
                                      "capacity_rate": 0.05, **comp,
                                      "total_cost_per_1000": costs(te, dec)["total_cost_per_1000"]})
                if rname == "mcar_rho0.5":
                    for pname, dec in decs.items():
                        ct_rows.extend(crosstab_rows(seed, rname, pname, outcome, dec))
                        lab = te["label"].values
                        dc_rows.append({
                            "seed": seed, "regime": rname, "policy": pname,
                            "n": int(len(te)),
                            "severity_loss_per_1000": costs(te, dec)["severity_loss_per_1000"],
                            "in_block_n": int(np.sum((lab == "IN") & (dec == "block"))),
                            "in_stepup_n": int(np.sum((lab == "IN") & (dec == "step-up"))),
                            "out_stepup_n": int(np.sum((lab != "IN") & (dec == "step-up")))})

            # ---- SEM-UNRES family in observation-error regimes ----
            if rname == "amb_high":
                b = per_dim_breach(te)
                sem_only = (b["payee"] | b["purpose"]) & ~(
                    b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"])
                k5 = int(round(0.05 * len(te)))
                decs, verified, _ = policy_decisions(breach, unknown, sem_only,
                                                     s5, thr5, k5)
                for pname in ["D1", "HYB_ML_B", "HYB_SEM_UNRES", "ML_ONLY"]:
                    dec = decs[pname]
                    hyb_rows.append({"seed": seed, "regime": rname, "policy": pname,
                                     "capacity_rate": 0.05, **costs(te, dec)})
                    comp_rows.append({"seed": seed, "regime": rname, "policy": pname,
                                      "capacity_rate": 0.05,
                                      **composition(te, dec, verified),
                                      "total_cost_per_1000": costs(te, dec)["total_cost_per_1000"]})

            # ---- D5 field ablation (seeds 0 to 19) ----
            if seed in FIELD_ABLATION_D5_SEEDS and rname in ("complete", "mcar_rho0.3", "mcar_rho0.5"):
                for field, drop in FIELD_FEATURES.items():
                    cols = [c for c in ALL_COLS if c not in drop]
                    fn, thr, _ = D.train_ml(tr, va, "hgb_hist", cols)
                    s = fn(te)
                    row = det_row(seed, rname, f"D5_no_{field}", te, s,
                                  D.decisions_from_scores(s, thr))
                    fa_d5_rows.append(row)

            # ---- stored predictions for bootstrap and cost sweeps ----
            if rname in pred_store:
                b = per_dim_breach(te)
                sem_only = (b["payee"] | b["purpose"]) & ~(
                    b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"])
                k5 = int(round(0.05 * len(te)))
                decs, verified, _ = policy_decisions(breach, unknown, sem_only,
                                                     s5, thr5, k5)
                # CR5: validation-chosen ML step-up band edge, relevance
                # mask, and the new policies' decisions, for the
                # corrected H5 grid.
                s_va = fn5(va)
                best_lo, best_c = 0.0, np.inf
                for lo in np.quantile(s_va, np.linspace(0.80, 0.999, 40)):
                    dec_va = np.where(s_va >= thr5, "block",
                                      np.where(s_va >= lo, "step-up", "approve"))
                    cc = costs(va, dec_va)["total_cost_per_1000"]
                    if cc < best_c:
                        best_c, best_lo = cc, float(lo)
                ml_band = np.where(s5 >= thr5, "block",
                                   np.where(s5 >= best_lo, "step-up", "approve"))
                cat_new_map = cat_novelty_by_txn(df)
                rel = relevance_mask(te, te["txn_id"].map(cat_new_map).values)
                d1_sel = np.where(breach, "block",
                                  np.where(unknown & rel, "step-up", "approve"))
                store = {"seed": np.full(len(te), seed),
                         "principal": te["principal"].values,
                         "label": te["label"].values,
                         "excess": te["excess_amount"].values,
                         "severity_ratio": te["severity_ratio"].values,
                         "breach": breach, "unknown": unknown,
                         "sem_only": sem_only, "s5": s5,
                         "thr5": np.full(len(te), thr5),
                         "band_lo": np.full(len(te), best_lo),
                         "rel_mask": rel,
                         "score_D5": s5, "score_D0": s0}
                for pname in ["D1", "HYB_ML_B", "ML_ONLY", "HYB_SEM_UNRES"]:
                    store[f"dec_{pname}"] = decs[pname]
                store["dec_D5"] = dec5
                store["dec_ML_BAND"] = ml_band
                store["dec_D1_SEL"] = d1_sel
                if rname == "mcar_rho0.5" and "hyb_resid" in locals():
                    store["dec_HYB_RESID"] = hyb_resid
                pred_store[rname].append(store)
                if rname in boot:
                    boot[rname].append(pd.DataFrame({
                        "principal": te["principal"].values,
                        "label": te["label"].values,
                        "excess": te["excess_amount"].values,
                        "dec_D5": dec5, "dec_HYB_ML_B": decs["HYB_ML_B"],
                        "dec_ML_ONLY": decs["ML_ONLY"]}))
        # combined regimes (round 2 definitions) for SEM-UNRES
        for rname in ["comb_rho0.3_a0.3", "comb_rho0.5_a0.3"]:
            regime = REG_BY_NAME[rname]
            obs = F.apply_regime(df, mandates, regime, seed)
            feat = F.build_features(obs, hist)
            frames = eval_frame(feat, mandates)
            tr, va, te = frames["train"], frames["val"], frames["test"]
            fn5, thr5, _ = D.train_ml(tr, va, "hgb_hist", ALL_COLS)
            s5 = fn5(te)
            _, breach, unknown = D.checker_scores(te, use_true=False)
            b = per_dim_breach(te)
            sem_only = (b["payee"] | b["purpose"]) & ~(
                b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"])
            k5 = int(round(0.05 * len(te)))
            decs, verified, _ = policy_decisions(breach, unknown, sem_only, s5, thr5, k5)
            for pname in ["D1", "HYB_ML_B", "HYB_SEM_UNRES", "ML_ONLY"]:
                dec = decs[pname]
                hyb_rows.append({"seed": seed, "regime": rname, "policy": pname,
                                 "capacity_rate": 0.05, **costs(te, dec)})
                comp_rows.append({"seed": seed, "regime": rname, "policy": pname,
                                  "capacity_rate": 0.05,
                                  **composition(te, dec, verified),
                                  "total_cost_per_1000": costs(te, dec)["total_cost_per_1000"]})
            cal_rows.extend(calibration_rows(seed, rname, te, s5, thr5))
        print(f"headline seed {seed} done in {time.time() - ts:.0f}s", flush=True)

    R = "results"
    pd.DataFrame(e1_rows).to_csv(f"{R}/cr5_e1_scorecards{suffix}.csv", index=False)
    pd.DataFrame(dose_rows).to_csv(f"{R}/cr5_dose{suffix}.csv", index=False)
    pd.DataFrame(hyb_rows).to_csv(f"{R}/cr5_hybrid{suffix}.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(f"{R}/cr5_composition{suffix}.csv", index=False)
    pd.DataFrame(ct_rows).to_csv(f"{R}/cr5_crosstabs{suffix}.csv", index=False)
    pd.DataFrame(dc_rows).to_csv(f"{R}/cr5_decision_counts{suffix}.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(f"{R}/cr5_calibration{suffix}.csv", index=False)
    pd.DataFrame(fa_chk_rows).to_csv(f"{R}/cr5_field_ablation_checker{suffix}.csv", index=False)
    pd.DataFrame(fa_d5_rows).to_csv(f"{R}/cr5_field_ablation_d5{suffix}.csv", index=False)
    for rname, frames_ in pred_store.items():
        if frames_:
            merged = {k: np.concatenate([f_[k] for f_ in frames_]) for k in frames_[0]}
            np.savez_compressed(f"{R}/cr5_predictions_{rname}{suffix}.npz", **merged)
    if suffix or len(seeds_run) != 30:
        meta = {"release": "CR5", "seeds": seeds_run, "chunk_suffix": suffix,
                "runtime_seconds": time.time() - t0}
        with open(f"{R}/cr5_headline_meta{suffix}.json", "w") as fh:
            json.dump(meta, fh, indent=2)
        print(json.dumps(meta, indent=2))
        return

    # ---- cluster bootstrap for the two headline contrasts ----
    def row_cost(label, excess, dec, friction=FRICTION_BASE):
        base = np.where(label == "OUT-B", BENIGN_APPROVE_FACTOR * excess,
                        np.where(label != "IN", excess, 0.0))
        loss = np.where(dec == "approve", base,
                        np.where(dec == "step-up", 0.25 * base, 0.0))
        fric = np.where((label == "IN") & (dec == "block"), 15.0, 0.0) \
            + np.where(dec == "step-up", 5.0, 0.0)
        return loss, fric

    rng = np.random.default_rng(20261217)
    boot_out = {}
    for rname, pa, pb, kind in [("complete", "D5", None, "severity"),
                                ("mcar_rho0.5", "HYB_ML_B", "ML_ONLY", "total")]:
        pooled = pd.concat(boot[rname]).reset_index(drop=True)
        if kind == "severity":
            la, _ = row_cost(pooled["label"].values, pooled["excess"].values,
                             pooled["dec_D5"].values)
            pooled["cost_a"] = la
            pooled["cost_b"] = 0.0
        else:
            la, fa = row_cost(pooled["label"].values, pooled["excess"].values,
                              pooled["dec_HYB_ML_B"].values)
            lb, fb = row_cost(pooled["label"].values, pooled["excess"].values,
                              pooled["dec_ML_ONLY"].values)
            pooled["cost_a"] = la + fa; pooled["cost_b"] = lb + fb
        diff = pooled["cost_a"].values - pooled["cost_b"].values
        pooled["diff"] = diff
        n = len(pooled)
        point = float(diff.sum() / n * 1000)
        principals = pooled["principal"].unique()
        idx_by_p = pooled.groupby("principal").indices
        sums = np.array([diff[idx_by_p[p]].sum() for p in principals])
        counts = np.array([len(idx_by_p[p]) for p in principals], float)
        draws = []
        for _ in range(1000):
            w = rng.multinomial(len(principals), np.full(len(principals), 1.0 / len(principals)))
            draws.append(float((w * sums).sum() / (w * counts).sum() * 1000))
        boot_out[rname] = {"contrast": f"{pa} minus {pb or 'D0'} ({kind})",
                           "point_per_1000": point,
                           "ci95": [float(np.percentile(draws, 2.5)),
                                    float(np.percentile(draws, 97.5))]}
    with open(f"{R}/cr5_headline_bootstrap.json", "w") as fh:
        json.dump(boot_out, fh, indent=2)
    meta = {"release": "CR5", "seeds": SEEDS30,
            "field_ablation_d5_seeds": FIELD_ABLATION_D5_SEEDS,
            "runtime_seconds": time.time() - t0}
    with open(f"{R}/cr5_headline_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
