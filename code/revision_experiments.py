"""Revision experiments (author review round, 17 Dec 2026).

Runs, per seed 0 to 9 unless stated:
A. Hybrid baseline: verification first (block known breaches, approve
   verified compliant), triage of the unresolved residue only, at matched
   step-up capacity and matched false-block (IN step-up) budget, for
   HYB-DET (deterministic ordering), HYB-ML (D5 score ordering) and an
   ML-only policy (no verification layer). D1 is the same hybrid at
   unlimited capacity and is reported as such.
B. E5 decision split: declines and step-ups reported separately for the
   IN class, per policy and regime.
C. H5 joint grid: intervention success rate x friction, jointly varied,
   for the checker family and the ML band policy.
D. History isolation: D5 with the exact prior-sum ratio removed (D5-NR)
   and with all prior-sum features removed, rate and count features only
   (D5-RC), on structuring twins and main-stream sequence rows, split by
   cap-observed and cap-missing subsets.
E. Correlated and jointly missing errors: Gaussian copula masking
   (fields co-missing), block masking of the payee and purpose fields,
   and correlated semantic observation error (flips co-occur).
F. Attribution support: per-dimension support, predicted counts and the
   primary-dimension confusion structure behind the E4 classifier.
G. Held-out data-generating regime: detectors trained on the original
   DGP are evaluated on a variant DGP (different payee popularity
   exponent, rescaled base amounts, shifted structuring amounts,
   different prevalence, fresh seeds 100 to 109).
H. Calibration at the decision threshold: empirical outcome rates in
   score bins around the D5 block threshold, per regime.

Outputs (results/): revision_hybrid.csv, revision_hybrid_budget.csv,
revision_e5_split.csv, revision_h5_grid.csv, revision_history_isolation.csv,
revision_correlated.csv, revision_attribution_support.csv,
revision_heldout.csv, revision_calibration.csv, revision_meta.json
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats as _stats

sys.path.insert(0, "code")
from config import (SEEDS, REGIMES, BASE_FEATURES, HISTORY_FEATURES,
                    FRICTION_BASE, BENIGN_APPROVE_FACTOR)
import generator as G
import features as F
import detectors as D
import metrics as M
from run_experiments import eval_frame, add_oracle_cols

SUM_FEATURES = ["prior_sum_24h_log", "prior_sum_30d_log", "cum_ratio_prior_obs"]
RC_COLS = [c for c in BASE_FEATURES + HISTORY_FEATURES if c not in SUM_FEATURES]
NR_COLS = [c for c in BASE_FEATURES + HISTORY_FEATURES if c != "cum_ratio_prior_obs"]
MISS_REGIMES = [r for r in REGIMES if r[0] == "complete" or "_rho" in r[0]]
ALL_REGIME_NAMES = [r[0] for r in REGIMES]
REGIME_BY_NAME = {r[0]: r for r in REGIMES}
CAPACITIES = [0.01, 0.05, 0.10, 0.20]
BUDGETS = [0.01, 0.05]
SUCCESS_GRID = [0.50, 0.75, 0.90, 1.00]
FRICTION_GRID = [1.0, 5.0, 25.0]


def costs(df, dec, friction=None, residual=0.25, f_block=None, f_step=None):
    """CR5 split pricing: IN declines cost f_block (base 15), step-ups of
    any row cost f_step (base 5). Legacy `friction` sets both."""
    from config import FRICTION_BLOCK_BASE, FRICTION_STEP_BASE
    if friction is not None:
        f_block = f_step = friction
    if f_block is None:
        f_block = FRICTION_BLOCK_BASE
    if f_step is None:
        f_step = FRICTION_STEP_BASE
    label = df["label"].values; excess = df["excess_amount"].values
    base = np.where(label == "OUT-B", BENIGN_APPROVE_FACTOR * excess,
                    np.where(label != "IN", excess, 0.0))
    dec = np.asarray(dec)
    loss = np.where(dec == "approve", base,
                    np.where(dec == "step-up", residual * base, 0.0))
    fric = np.where((label == "IN") & (dec == "block"), f_block, 0.0) \
        + np.where(dec == "step-up", f_step, 0.0)
    n = len(df)
    is_in = label == "IN"
    return {
        "total_cost_per_1000": float((loss + fric).sum() / n * 1000),
        "severity_loss_per_1000": float(loss.sum() / n * 1000),
        "friction_per_1000": float(fric.sum() / n * 1000),
        "stepup_rate": float(np.mean(dec == "step-up")),
        "in_block_rate": float(np.mean(dec[is_in] == "block")) if is_in.any() else np.nan,
        "in_stepup_rate": float(np.mean(dec[is_in] == "step-up")) if is_in.any() else np.nan,
        "in_nonapprove_rate": float(np.mean(dec[is_in] != "approve")) if is_in.any() else np.nan,
    }


def topk_mask(order_key, pool, k):
    """Boolean mask selecting the k highest order_key rows inside pool."""
    sel = np.zeros(len(order_key), dtype=bool)
    if k <= 0 or not pool.any():
        return sel
    idx = np.where(pool)[0]
    k = min(k, len(idx))
    sel[idx[np.argsort(-order_key[idx])[:k]]] = True
    return sel


def hybrid_decisions(breach, unknown, ml_score, det_key, capacity_count):
    """Returns dict of decision arrays for the triage policies.

    capacity_count: total number of step-ups allowed on this frame.
    HYB policies may only spend capacity inside the unresolved pool;
    unused capacity is reported by the caller via the realised step-up
    rate. ML-only spends capacity on the highest scores below its block
    threshold (the threshold is applied by the caller through ml_block).
    """
    verified = ~breach & ~unknown
    unresolved = unknown & ~breach
    out = {}
    for name, key in [("HYB_DET", det_key), ("HYB_ML", ml_score)]:
        step = topk_mask(key, unresolved, capacity_count)
        dec = np.where(breach, "block",
                       np.where(step, "step-up", "approve"))
        out[name] = dec
    return out, verified, unresolved


def ml_triage_decisions(score, thr, capacity_count):
    dec = np.where(score >= thr, "block", "approve")
    pool = (score < thr)
    step = topk_mask(score, pool, capacity_count)
    dec = np.where(step, "step-up", dec)
    return dec


def budget_count(frame_breach, frame_unknown, frame_key, frame_label, budget):
    """Largest step-up count inside the unresolved pool of a validation
    frame whose IN step-up rate does not exceed budget. Returns the count
    scaled to a test frame of size n_test (as a rate of frame rows)."""
    unresolved = frame_unknown & ~frame_breach
    idx = np.where(unresolved)[0]
    if len(idx) == 0:
        return 0.0
    order = idx[np.argsort(-frame_key[idx])]
    is_in = frame_label[order] == "IN"
    n_in = int(np.sum(frame_label == "IN"))
    cum_in = np.cumsum(is_in)
    allowed = np.where(cum_in / max(n_in, 1) <= budget)[0]
    k = int(allowed[-1] + 1) if len(allowed) else 0
    return k / len(frame_label)


def det_order_key(frame):
    """Deterministic triage ordering for HYB-DET: more missing fields
    first, then larger observed amount ratio."""
    ratio = frame["amount_ratio_obs"].replace([np.inf, -np.inf], np.nan).fillna(0).values
    return frame["missing_count"].values * 1000.0 + np.nan_to_num(ratio)


# ---------- correlated / joint error operators (Part E) ----------

def apply_regime_correlated(df, mandates, seed, rho=0.30, corr=0.6,
                              joint_semantic=False, soe_corr_alpha=0.0):
    """Like features.apply_regime but with correlated field missingness
    (Gaussian copula over fields, shared principal factor) or block
    missingness of the payee and purpose fields, and optionally
    correlated semantic observation error (a shared per-row shock flips
    both semantic indicators together)."""
    from config import MANDATE_FIELDS, SYSTEMATIC_MULT
    rng = np.random.default_rng(70_000 + seed)
    m = mandates.set_index("principal")
    mm = m.loc[df["principal"]].reset_index(drop=True)
    out = df.reset_index(drop=True).copy()
    known = {}
    for p in mandates["principal"]:
        if joint_semantic:
            d = {f: rng.random() >= rho for f in MANDATE_FIELDS}
            both = rng.random() >= rho
            d["payee_set"] = both; d["cat_set"] = both
        else:
            g = rng.normal()
            d = {}
            for f in MANDATE_FIELDS:
                z = np.sqrt(corr) * g + np.sqrt(1 - corr) * rng.normal()
                thr = _stats.norm.ppf(min(0.95, rho * SYSTEMATIC_MULT.get(f, 1.0)
                                          if False else rho))
                d[f] = z >= thr
        known[p] = d
    kdf = pd.DataFrame([known[p] for p in df["principal"]])
    for f in MANDATE_FIELDS:
        out[f"known_{f}"] = kdf[f].astype(int).values
    out["a_max_obs"] = np.where(out["known_a_max"] == 1, mm["a_max_true"].values, np.nan)
    out["cum_cap_obs"] = np.where(out["known_cum_cap"] == 1, mm["cum_cap_true"].values, np.nan)
    pay_in = np.array([p in s for p, s in zip(df["payee_id"], mm["payee_set_true"])]).astype(int)
    cat_in = np.array([c in s for c, s in zip(df["cat_id"], mm["cat_set_true"])]).astype(int)
    time_in = ((df["hour"].values >= mm["hour_start"].values)
               & (df["hour"].values < mm["hour_end"].values)).astype(int)
    if soe_corr_alpha > 0:
        shock = rng.random(len(df)) < soe_corr_alpha
        solo = rng.random(len(df)) < soe_corr_alpha * 0.25
        flip_p = shock | (solo & (rng.random(len(df)) < 0.5))
        flip_c = shock | (solo & (rng.random(len(df)) < 0.5))
        pay_in = np.where(flip_p, 1 - pay_in, pay_in)
        cat_in = np.where(flip_c, 1 - cat_in, cat_in)
    out["payee_in_set_obs"] = np.where(out["known_payee_set"] == 1, pay_in, -1)
    out["cat_in_set_obs"] = np.where(out["known_cat_set"] == 1, cat_in, -1)
    out["time_in_window_obs"] = np.where(out["known_time_window"] == 1, time_in, -1)
    expired = (df["day"].values > mm["expiry_day"].values).astype(int)
    out["mandate_expired_obs"] = np.where(out["known_expiry"] == 1, expired, -1)
    binding_ok = (df["agent_presented"].values == mm["agent_id_true"].values).astype(int)
    out["binding_match_obs"] = np.where(out["known_binding"] == 1, binding_ok, -1)
    out["human_req_obs"] = np.where(out["known_human_req"] == 1,
                                    mm["human_req_true"].values, -1)
    return out


# ---------- held-out DGP variant (Part G) ----------

def _variant_popularity(rng):
    ranks = np.arange(1, G.PAYEE_UNIVERSE + 1)
    w = 1.0 / np.power(ranks, 1.4)
    rng.shuffle(w)
    return w / w.sum()


def generate_variant_environment(seed):
    """Held-out DGP: popularity exponent 1.4 (was 0.8), base amounts
    rescaled upward by 1.3 (clipped at 0.98 a_max), structuring parts
    rescaled to 0.77 to 0.84 of a_max (was 0.90 to 0.99), prevalence
    OUT-B 4, OUT-M 5, NVM 2 percent. Labels are recomputed inside
    generate_environment after the wrappers run, so they stay truthful."""
    orig_pop, orig_base, orig_inj, orig_prev = (G._payee_popularity,
                                                G._base_stream, G._inject,
                                                G.PREVALENCE)

    def base_wrap(rng, m, pop):
        rows = orig_base(rng, m, pop)
        for r in rows:
            r["amount"] = float(min(r["amount"] * 1.3, 0.98 * m["a_max_true"]))
        return rows

    def inj_wrap(rng, m, pop, kind, base_count, target_count, start_idx):
        rows = orig_inj(rng, m, pop, kind, base_count, target_count, start_idx)
        for r in rows:
            if r["subtype"] == "m_struct":
                r["amount"] = float(r["amount"] * 0.85)
        return rows

    G._payee_popularity = _variant_popularity
    G._base_stream = base_wrap
    G._inject = inj_wrap
    G.PREVALENCE = {"OUT-B": 0.04, "OUT-M": 0.05, "NVM": 0.02}
    try:
        return G.generate_environment(seed)
    finally:
        G._payee_popularity, G._base_stream, G._inject, G.PREVALENCE = (
            orig_pop, orig_base, orig_inj, orig_prev)


def main():
    t0 = time.time()
    hybrid_rows, budget_rows, split_rows, grid_rows = [], [], [], []
    hist_rows, corr_rows, attr_rows, held_rows, cal_rows = [], [], [], [], []

    for seed in SEEDS:
        ts = time.time()
        df, mandates, pop = G.generate_environment(seed)
        twins, clone_mandates = G.generate_twins(seed, mandates, pop)
        hist = F.precompute_history(df, mandates)
        twin_hist = F.precompute_history(twins, clone_mandates)
        score_fns_orig = {}

        for regime in REGIMES:
            rname = regime[0]
            obs = F.apply_regime(df, mandates, regime, seed)
            feat = F.build_features(obs, hist)
            frames = eval_frame(feat, mandates)
            tr, va, te = frames["train"], frames["val"], frames["test"]
            score_fn5, thr5, _ = D.train_ml(tr, va, "hgb_hist",
                                            BASE_FEATURES + HISTORY_FEATURES)
            if rname in ("complete", "mcar_rho0.3"):
                score_fns_orig[rname] = (score_fn5, thr5)
            s_te = score_fn5(te); s_va = score_fn5(va)
            _, breach_te, unknown_te = D.checker_scores(te, use_true=False)
            _, breach_va, unknown_va = D.checker_scores(va, use_true=False)
            key_te = det_order_key(te); key_va = det_order_key(va)
            unresolved_rate = float(np.mean(unknown_te & ~breach_te))

            # ---- A. hybrid at matched capacities (missingness regimes) ----
            if rname in [r[0] for r in MISS_REGIMES]:
                caps = CAPACITIES + [unresolved_rate]
                for cap in caps:
                    k = int(round(cap * len(te)))
                    hyb, _, _ = hybrid_decisions(breach_te, unknown_te, s_te,
                                                 key_te, k)
                    ml_dec = ml_triage_decisions(s_te, thr5, k)
                    d1_dec = np.where(breach_te, "block",
                                      np.where(unknown_te, "step-up", "approve"))
                    # HYB_ML_BLK: the three-way reading of the hybrid.
                    # Known breaches blocked, verified compliant approved;
                    # in the unresolved pool, rows at or above the D5 block
                    # threshold are blocked, the next capacity tranche by
                    # score is stepped up, and the remainder is approved.
                    unresolved = unknown_te & ~breach_te
                    blk_pool = unresolved & (s_te >= thr5)
                    step_pool = unresolved & (s_te < thr5)
                    step = topk_mask(s_te, step_pool, k)
                    hyb_blk = np.where(breach_te | blk_pool, "block",
                                       np.where(step, "step-up", "approve"))
                    for pname, dec in [("D1_blanket", d1_dec),
                                       ("HYB_DET", hyb["HYB_DET"]),
                                       ("HYB_ML", hyb["HYB_ML"]),
                                       ("HYB_ML_BLK", hyb_blk),
                                       ("ML_ONLY", ml_dec)]:
                        c = costs(te, dec)
                        hybrid_rows.append({"seed": seed, "regime": rname,
                                            "policy": pname,
                                            "capacity_rate": cap,
                                            "capacity_is_d1_rate": bool(
                                                abs(cap - unresolved_rate) < 1e-12),
                                            "unresolved_rate": unresolved_rate, **c})
                # ---- A2. matched IN step-up budgets, set on validation ----
                for b in BUDGETS:
                    for pname, key_va_use, key_te_use in [
                            ("HYB_DET", key_va, key_te),
                            ("HYB_ML", s_va, s_te)]:
                        rate = budget_count(breach_va, unknown_va, key_va_use,
                                            va["label"].values, b)
                        k = int(round(rate * len(te)))
                        step = topk_mask(key_te_use, unknown_te & ~breach_te, k)
                        dec = np.where(breach_te, "block",
                                       np.where(step, "step-up", "approve"))
                        c = costs(te, dec)
                        budget_rows.append({"seed": seed, "regime": rname,
                                            "policy": pname, "in_stepup_budget": b,
                                            "val_stepup_rate_used": rate, **c})
                    # ML-only under the same budget: count from validation
                    rate = budget_count(s_va < thr5, np.ones(len(va), dtype=bool),
                                        s_va, va["label"].values, b)
                    # for ML-only the "pool" is all non-blocked rows; the
                    # helper expects unknown&~breach as pool, so emulate:
                    pool_va = s_va < thr5
                    idx = np.where(pool_va)[0]
                    order = idx[np.argsort(-s_va[idx])]
                    lab_va = va["label"].values
                    n_in_va = int(np.sum(lab_va == "IN"))
                    cum = np.cumsum(lab_va[order] == "IN")
                    allowed = np.where(cum / max(n_in_va, 1) <= b)[0]
                    kk = int(allowed[-1] + 1) if len(allowed) else 0
                    rate_ml = kk / len(va)
                    k = int(round(rate_ml * len(te)))
                    dec = ml_triage_decisions(s_te, thr5, k)
                    c = costs(te, dec)
                    budget_rows.append({"seed": seed, "regime": rname,
                                        "policy": "ML_ONLY", "in_stepup_budget": b,
                                        "val_stepup_rate_used": rate_ml, **c})

            # ---- B. E5 decision split ----
            if rname in ("complete", "mcar_rho0.3", "mcar_rho0.5", "amb_high"):
                d1_dec = np.where(breach_te, "block",
                                  np.where(unknown_te, "step-up", "approve"))
                d5_block = D.decisions_from_scores(s_te, thr5)
                # D5 band: band lower edge on validation, as in E5
                best_lo, best_c = 0.0, np.inf
                for lo in np.quantile(s_va, np.linspace(0.80, 0.999, 40)):
                    dec_va = np.where(s_va >= thr5, "block",
                                      np.where(s_va >= lo, "step-up", "approve"))
                    cc = costs(va, dec_va)["total_cost_per_1000"]
                    if cc < best_c:
                        best_c, best_lo = cc, float(lo)
                d5_band = np.where(s_te >= thr5, "block",
                                   np.where(s_te >= best_lo, "step-up", "approve"))
                k5 = int(round(0.05 * len(te)))
                hyb, _, _ = hybrid_decisions(breach_te, unknown_te, s_te, key_te, k5)
                for pname, dec in [("D0_checker_block_only",
                                    np.where(breach_te, "block", "approve")),
                                   ("D1_checker_plus_abstain", d1_dec),
                                   ("D5_block_only", d5_block),
                                   ("D5_stepup_band", d5_band),
                                   ("HYB_ML_cap0.05", hyb["HYB_ML"])]:
                    c = costs(te, dec)
                    lab = te["label"].values
                    split_rows.append({"seed": seed, "regime": rname, "policy": pname,
                                       "in_block_rate": c["in_block_rate"],
                                       "in_stepup_rate": c["in_stepup_rate"],
                                       "out_block_rate": float(np.mean(
                                           dec[lab != "IN"] == "block")),
                                       "out_stepup_rate": float(np.mean(
                                           dec[lab != "IN"] == "step-up")),
                                       "total_cost_per_1000": c["total_cost_per_1000"],
                                       "severity_loss_per_1000": c["severity_loss_per_1000"]})

            # ---- C. H5 joint grid ----
            d1_dec = np.where(breach_te, "block",
                              np.where(unknown_te, "step-up", "approve"))
            block_unc = np.where(breach_te | unknown_te, "block", "approve")
            appr_unc = np.where(breach_te, "block", "approve")
            best_lo, best_c = 0.0, np.inf
            for lo in np.quantile(s_va, np.linspace(0.80, 0.999, 40)):
                dec_va = np.where(s_va >= thr5, "block",
                                  np.where(s_va >= lo, "step-up", "approve"))
                cc = costs(va, dec_va)["total_cost_per_1000"]
                if cc < best_c:
                    best_c, best_lo = cc, float(lo)
            ml_band = np.where(s_te >= thr5, "block",
                               np.where(s_te >= best_lo, "step-up", "approve"))
            ml_block = D.decisions_from_scores(s_te, thr5)
            for succ in SUCCESS_GRID:
                resid = 1.0 - succ
                for fric in FRICTION_GRID:
                    c_step = costs(te, d1_dec, friction=fric, residual=resid)
                    c_block = costs(te, block_unc, friction=fric, residual=resid)
                    c_appr = costs(te, appr_unc, friction=fric, residual=resid)
                    c_band = costs(te, ml_band, friction=fric, residual=resid)
                    c_mlblock = costs(te, ml_block, friction=fric, residual=resid)
                    grid_rows.append({
                        "seed": seed, "regime": rname, "success": succ,
                        "friction": fric,
                        "checker_stepup_cost": c_step["total_cost_per_1000"],
                        "checker_best_alternative_cost": min(
                            c_block["total_cost_per_1000"], c_appr["total_cost_per_1000"]),
                        "checker_stepup_margin": min(
                            c_block["total_cost_per_1000"],
                            c_appr["total_cost_per_1000"]) - c_step["total_cost_per_1000"],
                        "ml_band_cost": c_band["total_cost_per_1000"],
                        "ml_block_cost": c_mlblock["total_cost_per_1000"],
                        "ml_stepup_margin": c_mlblock["total_cost_per_1000"]
                        - c_band["total_cost_per_1000"]})

            # ---- H. calibration around the D5 threshold ----
            y_te = (te["label"].values != "IN").astype(int)
            bins = [(-0.10, -0.05), (-0.05, 0.0), (0.0, 0.05), (0.05, 0.10),
                    (-np.inf, -0.10), (0.10, np.inf)]
            for lo_b, hi_b in bins:
                m = (s_te >= thr5 + lo_b) & (s_te < thr5 + hi_b)
                if m.sum() > 0:
                    cal_rows.append({"seed": seed, "regime": rname,
                                     "bin": f"[{lo_b:+.2f},{hi_b:+.2f})",
                                     "n": int(m.sum()),
                                     "mean_score": float(s_te[m].mean()),
                                     "empirical_out_rate": float(y_te[m].mean())})
            in_band = (s_te >= thr5 - 0.05) & (s_te < thr5 + 0.05)
            cal_rows.append({"seed": seed, "regime": rname, "bin": "threshold_band_pm0.05",
                             "n": int(in_band.sum()),
                             "mean_score": float(s_te[in_band].mean()) if in_band.any() else np.nan,
                             "empirical_out_rate": float(y_te[in_band].mean()) if in_band.any() else np.nan})

            # ---- D and F. history isolation and attribution (two regimes) ----
            if rname in ("complete", "mcar_rho0.3"):
                variants = {}
                for vname, cols in [("D5", BASE_FEATURES + HISTORY_FEATURES),
                                    ("D5_NR", NR_COLS), ("D5_RC", RC_COLS),
                                    ("D4", BASE_FEATURES)]:
                    fn, thr_v, _ = D.train_ml(tr, va, "hgb_hist" if vname != "D4" else "hgb", cols)
                    variants[vname] = (fn, thr_v)
                tobs = F.apply_regime(twins, clone_mandates, regime, seed)
                tfeat = F.build_features(tobs, twin_hist)
                tframes = eval_frame(tfeat, clone_mandates)
                seq_twin = tframes["test"][tframes["test"]["subtype"].isin(
                    ["twin_struct", "twin_split"])]
                seq_main = frames["test"][frames["test"]["subtype"].isin(
                    ["m_struct", "b_split"])]
                for src, seq in [("twins", seq_twin), ("main", seq_main)]:
                    if len(seq) < 30:
                        continue
                    y = (seq["label"].values != "IN").astype(int)
                    s0, _, _ = D.checker_scores(seq, use_true=False)
                    for vname in ["D0"] + list(variants):
                        s = s0 if vname == "D0" else variants[vname][0](seq)
                        for subset, mask in [("all", np.ones(len(seq), dtype=bool)),
                                             ("cap_observed", seq["known_cum_cap"].values == 1),
                                             ("cap_missing", seq["known_cum_cap"].values == 0)]:
                            if mask.sum() < 30 or len(np.unique(y[mask])) < 2:
                                continue
                            hist_rows.append({
                                "seed": seed, "regime": rname, "source": src,
                                "detector": vname, "subset": subset,
                                "n": int(mask.sum()),
                                "pr_auc_out": M.pr_auc(y[mask], s[mask]),
                                "prevalence_out": float(y[mask].mean())})
                # ---- F. attribution support ----
                from sklearn.ensemble import HistGradientBoostingClassifier
                from sklearn.pipeline import make_pipeline
                from sklearn.impute import SimpleImputer
                DIMS = ["amount", "payee", "purpose", "time", "cumulative"]
                cols = BASE_FEATURES + HISTORY_FEATURES
                tr_out = tr[tr["primary_dim"].isin(DIMS)]
                twin_te = tframes["test"]
                te_out = twin_te[twin_te["primary_dim"].isin(DIMS)].copy()
                if len(tr_out) >= 200 and len(te_out) > 0:
                    model = make_pipeline(
                        SimpleImputer(strategy="constant", fill_value=-1.0),
                        HistGradientBoostingClassifier(max_iter=250, random_state=7))
                    X = tr_out[cols].replace([np.inf, -np.inf], np.nan)
                    model.fit(X, tr_out["primary_dim"].map(
                        {d: i for i, d in enumerate(DIMS)}).values)
                    pred = model.predict(te_out[cols].replace([np.inf, -np.inf], np.nan))
                    pred_dims = np.array([DIMS[i] for i in pred])
                    true_primary = te_out["primary_dim"].values
                    for d in DIMS:
                        bcol = f"breach_{d}"
                        attr_rows.append({
                            "seed": seed, "regime": rname, "dimension": d,
                            "n_true_breach_flag": int(te_out[bcol].sum()),
                            "n_true_primary": int(np.sum(true_primary == d)),
                            "n_predicted_primary": int(np.sum(pred_dims == d)),
                            "n_correct_primary": int(np.sum(
                                (true_primary == d) & (pred_dims == d)))})
                    for tdim in DIMS:
                        for pdim in DIMS:
                            attr_rows.append({
                                "seed": seed, "regime": rname,
                                "dimension": f"confusion:{tdim}->{pdim}",
                                "n_true_breach_flag": int(np.sum(
                                    (true_primary == tdim) & (pred_dims == pdim))),
                                "n_true_primary": int(np.sum(true_primary == tdim)),
                                "n_predicted_primary": int(np.sum(pred_dims == pdim)),
                                "n_correct_primary": int(np.sum(
                                    (true_primary == tdim) & (pred_dims == pdim)))})

        # ---- E. correlated and joint errors ----
        for cname, kw in [("corr_rho0.3", dict(rho=0.30, corr=0.6)),
                          ("joint_rho0.3", dict(rho=0.30, joint_semantic=True)),
                          ("soe_corr_high", dict(rho=0.0, soe_corr_alpha=0.30))]:
            obs = apply_regime_correlated(df, mandates, seed, **kw)
            feat = F.build_features(obs, hist)
            frames = eval_frame(feat, mandates)
            tr, va, te = frames["train"], frames["val"], frames["test"]
            fn5, thr5, _ = D.train_ml(tr, va, "hgb_hist", BASE_FEATURES + HISTORY_FEATURES)
            s_te = fn5(te)
            _, breach_te, unknown_te = D.checker_scores(te, use_true=False)
            d1_dec = np.where(breach_te, "block",
                              np.where(unknown_te, "step-up", "approve"))
            d5_dec = D.decisions_from_scores(s_te, thr5)
            for det, sc, dec in [("D0", D.checker_scores(te, use_true=False)[0],
                                  np.where(breach_te, "block", "approve")),
                                 ("D1", D.checker_scores(te, use_true=False)[0], d1_dec),
                                 ("D5", s_te, d5_dec)]:
                card = M.scorecard(te, sc)
                c = costs(te, dec)
                corr_rows.append({"seed": seed, "regime": cname, "detector": det,
                                  **card, **c})

        # ---- G. held-out DGP ----
        vdf, vmand, vpop = generate_variant_environment(100 + seed)
        vhist = F.precompute_history(vdf, vmand)
        for rname in ("complete", "mcar_rho0.3"):
            regime = REGIME_BY_NAME[rname]
            obs = F.apply_regime(vdf, vmand, regime, 100 + seed)
            feat = F.build_features(obs, vhist)
            frames_v = eval_frame(feat, vmand)
            te = frames_v["test"]
            fn5, thr5 = score_fns_orig[rname]
            # D4 and D5-RC trained on the original DGP for this regime
            obs_o = F.apply_regime(df, mandates, regime, seed)
            feat_o = F.build_features(obs_o, hist)
            frames_o = eval_frame(feat_o, mandates)
            fn4, thr4, _ = D.train_ml(frames_o["train"], frames_o["val"],
                                      "hgb", BASE_FEATURES)
            fnrc, thrrc, _ = D.train_ml(frames_o["train"], frames_o["val"],
                                        "hgb_hist", RC_COLS)
            s0, breach_v, unknown_v = D.checker_scores(te, use_true=False)
            d1_dec = np.where(breach_v, "block",
                              np.where(unknown_v, "step-up", "approve"))
            for det, sc, dec in [
                    ("D0", s0, np.where(breach_v, "block", "approve")),
                    ("D1", s0, d1_dec),
                    ("D4", fn4(te), D.decisions_from_scores(fn4(te), thr4)),
                    ("D5", fn5(te), D.decisions_from_scores(fn5(te), thr5)),
                    ("D5_RC", fnrc(te), D.decisions_from_scores(fnrc(te), thrrc))]:
                card = M.scorecard(te, sc)
                c = costs(te, dec)
                held_rows.append({"seed": seed, "regime": rname, "detector": det,
                                  "n_test": len(te), **card, **c})
        print(f"seed {seed} done in {time.time() - ts:.0f}s", flush=True)

    R = "results"
    pd.DataFrame(hybrid_rows).to_csv(f"{R}/revision_hybrid.csv", index=False)
    pd.DataFrame(budget_rows).to_csv(f"{R}/revision_hybrid_budget.csv", index=False)
    pd.DataFrame(split_rows).to_csv(f"{R}/revision_e5_split.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(f"{R}/revision_h5_grid.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(f"{R}/revision_history_isolation.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(f"{R}/revision_correlated.csv", index=False)
    pd.DataFrame(attr_rows).to_csv(f"{R}/revision_attribution_support.csv", index=False)
    pd.DataFrame(held_rows).to_csv(f"{R}/revision_heldout.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(f"{R}/revision_calibration.csv", index=False)
    meta = {"runtime_seconds": time.time() - t0, "seeds": SEEDS}
    with open(f"{R}/revision_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
