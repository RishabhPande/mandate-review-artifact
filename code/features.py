"""Observation operators (regimes), history precomputation, and features.

Regimes apply GATE3 Section 5.2 operators to the base environment:
- completeness: each mandate field is masked per principal with probability
  rho (MCAR, or systematic with per-field multipliers). Masking is a property
  of the mandate record an issuer holds, so it is constant across that
  principal's transactions.
- ambiguity: observed payee and category membership are flipped with
  probability alpha per transaction (name variants, synonyms, transliteration
  confusion). Detectors see only the observed rendering.

History features are computed once per seed on the base transactions (they do
not depend on the regime), in time order per principal, from strictly prior
transactions, using windowed cumulative sums. Regime dependent variants
(near-limit counts relative to the observed cap, cumulative ratio to the
observed cap) are derived from those precomputed quantities and the observed
mandate fields. No label-derived quantity (excess, severity, breach flags,
intent, subtype) is ever a feature. See FEATURE_PROVENANCE.md for the
per-feature provenance table required by GATE3 Section 6.
"""
import numpy as np
import pandas as pd

from config import MANDATE_FIELDS, SYSTEMATIC_MULT

KNOWN_COLS = ["a_max", "cum_cap", "payee_set", "cat_set",
              "time_window", "expiry", "human_req", "binding"]


def apply_regime(df, mandates, regime, seed):
    name, rho, mechanism, alpha = regime
    # Round 2 defect fix: the regime seed previously used Python's hash(),
    # which is randomised per process (PYTHONHASHSEED), so the original run
    # and the round 1 revision run applied different masking and flipping
    # draws of the same regimes. That is the cause of the D1 cost and
    # step-up discrepancies reconciled in REVISION_LOG.md round 2, item 5.
    # A stable crc32 of the regime name replaces it.
    import zlib
    rng = np.random.default_rng(90_000 + seed * 131 + zlib.crc32(name.encode()) % 10_000)
    m = mandates.set_index("principal")
    mm = m.loc[df["principal"]].reset_index(drop=True)
    out = df.reset_index(drop=True).copy()
    known = {}
    for p in mandates["principal"]:
        if rho == 0.0:
            known[p] = {f: True for f in MANDATE_FIELDS}
        else:
            d = {}
            for f in MANDATE_FIELDS:
                mult = SYSTEMATIC_MULT[f] if mechanism == "systematic" else 1.0
                d[f] = rng.random() >= min(0.95, rho * mult)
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
    if alpha > 0:
        flip_p = rng.random(len(df)) < alpha
        flip_c = rng.random(len(df)) < alpha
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
    out["regime"] = name
    return out


def precompute_history(df, mandates):
    """Strictly-prior history quantities, computed once per seed.

    Returns a frame aligned to df sorted by (principal, t_abs) with windowed
    counts and sums, near-limit counts relative to the TRUE cap (converted to
    observed-cap versions later, per regime), min gap, and payee novelty.
    """
    df = df.sort_values(["principal", "t_abs"]).reset_index(drop=True)
    m = mandates.set_index("principal")
    a_max_true = m.loc[df["principal"], "a_max_true"].values
    n = len(df)
    pc24 = np.zeros(n); pc7 = np.zeros(n); ps24 = np.zeros(n); ps30 = np.zeros(n)
    near7 = np.zeros(n); struct24 = np.zeros(n); gap = np.full(n, 24.0 * 90)
    newpay = np.ones(n)
    starts = np.flatnonzero(np.r_[True, df["principal"].values[1:] != df["principal"].values[:-1]])
    bounds = list(starts) + [n]
    for s, e in zip(bounds[:-1], bounds[1:]):
        t = df["t_abs"].values[s:e]; amt = df["amount"].values[s:e]
        cs = np.concatenate([[0.0], np.cumsum(amt)])
        near_ind = (amt > 0.9 * a_max_true[s:e]).astype(float)
        cs_near = np.concatenate([[0.0], np.cumsum(near_ind)])
        struct_ind = ((amt >= 0.85 * a_max_true[s:e]) & (amt <= a_max_true[s:e])).astype(float)
        cs_struct = np.concatenate([[0.0], np.cumsum(struct_ind)])
        idx = np.arange(e - s)
        for win, pc, ps in [(24.0, pc24, ps24), (7 * 24.0, pc7, ps30)]:
            left = np.searchsorted(t, t - win, side="left")
            cnt = idx - left + 0  # number of strictly prior rows inside window
            # rows at exactly the same timestamp: searchsorted counts priors only
            # because left is the first index with time >= t-win and idx counts
            # rows before the current one; same-time earlier rows are included,
            # which matches generator labelling (deque order).
            if ps is ps24:
                ps24[s:e] = cs[idx] - cs[left]
                pc24[s:e] = cnt
            else:
                ps30[s:e] = cs[idx] - cs[np.searchsorted(t, t - 30 * 24.0, side="left")]
                pc7[s:e] = cnt
        left7 = np.searchsorted(t, t - 7 * 24.0, side="left")
        near7[s:e] = cs_near[idx] - cs_near[left7]
        left24 = np.searchsorted(t, t - 24.0, side="left")
        struct24[s:e] = cs_struct[idx] - cs_struct[left24]
        g = np.where(idx > 0, t - np.concatenate([[t[0]], t[:-1]]), 24.0 * 90)
        g = np.where(idx > 0, np.diff(np.concatenate([[t[0] - 24.0 * 90], t])), 24.0 * 90)
        gap[s:e] = g
        seen = set()
        pay = df["payee_id"].values[s:e]
        for j in range(e - s):
            newpay[s + j] = 0 if pay[j] in seen else 1
            seen.add(pay[j])
    hist = pd.DataFrame({
        "txn_id": df["txn_id"].values,
        "prior_count_24h": pc24, "prior_count_7d": pc7,
        "prior_sum_24h_log": np.log1p(ps24), "prior_sum_30d_log": np.log1p(ps30),
        "prior_sum_30d_val": ps30,
        "near_limit_count_7d_true": near7, "struct_pattern_count_24h_true": struct24,
        "min_gap_hours_log": np.log1p(gap), "payee_new_to_principal": newpay,
    })
    return hist


def build_features(df_obs, hist):
    """Adds model features (observed only) to a regime-applied frame."""
    df = df_obs.sort_values(["principal", "t_abs"]).reset_index(drop=True)
    h = hist.set_index("txn_id").loc[df["txn_id"]].reset_index(drop=True)
    df["amount_log"] = np.log1p(df["amount"])
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dow"] = (df["day"] % 7).astype(int)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["payee_pop_log"] = np.log(df["payee_pop"] + 1e-9)
    df["a_max_obs_log"] = np.log1p(df["a_max_obs"])
    df["amount_ratio_obs"] = df["amount"] / df["a_max_obs"]
    df["cum_cap_obs_log"] = np.log1p(df["cum_cap_obs"])
    df["missing_count"] = (1 - df[[f"known_{f}" for f in KNOWN_COLS]]).sum(axis=1)
    for c in ["prior_count_24h", "prior_count_7d", "prior_sum_24h_log",
              "prior_sum_30d_log", "min_gap_hours_log", "payee_new_to_principal"]:
        df[c] = h[c].values
    df["prior_sum_30d_val"] = h["prior_sum_30d_val"].values
    df["cum_ratio_prior_obs"] = h["prior_sum_30d_val"].values / df["cum_cap_obs"]
    df["near_limit_count_7d"] = np.where(df["known_a_max"] == 1,
                                         h["near_limit_count_7d_true"].values, 0.0)
    df["struct_pattern_count_24h"] = np.where(df["known_a_max"] == 1,
                                              h["struct_pattern_count_24h_true"].values, 0.0)
    return df
