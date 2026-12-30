"""Detectors D0 to D6 (GATE3 Section 7) and the decision/cost machinery
(GATE3 Section 5.4).

All detectors output a score for the positive class OUT (any of OUT-B,
OUT-M, NVM) and, where relevant, a decision in {approve, step-up, block}.
D0 and D1 are deterministic checkers over observed mandate fields; they are
computed from the raw observed fields and the prior 30 day sum, not from the
ML feature matrix. D6 is the oracle checker over true values.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from config import BASE_FEATURES, HISTORY_FEATURES

FILL = -1.0


def _prep(df, cols):
    X = df[cols].replace([np.inf, -np.inf], np.nan).copy()
    return X


def checker_scores(df, use_true=False):
    """Deterministic mandate checker. Returns (score, known_breach, unknown).

    score is the maximum observed excess ratio across known breached
    dimensions, 0 when a needed field is unknown and nothing known is
    breached, and a small negative margin (headroom) when everything known
    is satisfied. This gives the checker a ranking score for PR-AUC while
    keeping its decision rule purely deterministic.
    """
    if use_true:
        a_max = df["a_max_true_chk"].values; cum_cap = df["cum_cap_true_chk"].values
        pay_in = 1 - df["breach_payee"].astype(int).values
        cat_in = 1 - df["breach_purpose"].astype(int).values
        time_in = 1 - df["breach_time"].astype(int).values
        expired = df["nvm_flag"].astype(int).values & df["expired_chk"].values
        binding_ok = 1 - df["binding_bad_chk"].values
        prior = df["prior_sum_30d_true"].values
        known = {f: np.ones(len(df), dtype=bool) for f in
                 ["a_max", "cum_cap", "payee_set", "cat_set", "time_window", "expiry", "binding"]}
    else:
        a_max = df["a_max_obs"].values; cum_cap = df["cum_cap_obs"].values
        pay_in = df["payee_in_set_obs"].values
        cat_in = df["cat_in_set_obs"].values
        time_in = df["time_in_window_obs"].values
        expired = df["mandate_expired_obs"].values
        binding_ok = df["binding_match_obs"].values
        prior = df["prior_sum_30d_val"].values
        known = {f: (df[f"known_{f}"].values == 1) for f in
                 ["a_max", "cum_cap", "payee_set", "cat_set", "time_window", "expiry", "binding"]}
    amt = df["amount"].values
    excess = np.full(len(df), -np.inf)
    unknown = np.zeros(len(df), dtype=bool)
    # amount
    r = np.where(known["a_max"], amt / np.where(np.isfinite(a_max), a_max, np.nan) - 1.0, np.nan)
    excess = np.fmax(excess, np.nan_to_num(r, nan=-np.inf)); unknown |= ~known["a_max"]
    # cumulative
    r = np.where(known["cum_cap"], (prior + amt) / np.where(np.isfinite(cum_cap), cum_cap, np.nan) - 1.0, np.nan)
    excess = np.fmax(excess, np.nan_to_num(r, nan=-np.inf)); unknown |= ~known["cum_cap"]
    # payee / category / time: full amount is unauthorised, severity as ratio to a_max proxy
    for vals, k in [(pay_in, "payee_set"), (cat_in, "cat_set"), (time_in, "time_window")]:
        breach = np.where(known[k], vals == 0, False)
        sev = np.where(np.isfinite(a_max), amt / np.where(np.isfinite(a_max), a_max, 1.0), 0.5)
        excess = np.fmax(excess, np.where(breach, sev, -np.inf))
        unknown |= ~known[k]
    # expiry and binding
    breach = np.where(known["expiry"], expired == 1, False)
    sev = np.where(np.isfinite(a_max), amt / np.where(np.isfinite(a_max), a_max, 1.0), 0.5)
    excess = np.fmax(excess, np.where(breach, sev, -np.inf)); unknown |= ~known["expiry"]
    breach = np.where(known["binding"], binding_ok == 0, False)
    excess = np.fmax(excess, np.where(breach, sev, -np.inf)); unknown |= ~known["binding"]
    known_breach = excess > 0
    score = np.where(known_breach, excess, np.where(unknown, 0.0, excess))
    return score, known_breach, unknown


def decisions_from_scores(score, threshold):
    return np.where(score >= threshold, "block", "approve")


def policy_costs(df, decision, friction=None, f_block=None, f_step=None):
    """Total cost under GATE3 Section 5.4, plus components.

    decision: array of approve / step-up / block per row.
    Returns dict with total cost per 1000 transactions and components.
    Severity loss counts only loss that reaches the issuer: approved OUT
    rows at full (OUT-M, NVM) or 0.1x (OUT-B) excess; stepped-up OUT rows at
    0.25 of that plus friction; blocked rows at 0.

    CR5 split pricing: declining an IN row costs f_block (base 15);
    stepping up any row costs f_step (base 5). The legacy single
    `friction` argument, when given, sets both (used by the old
    single-friction sensitivity runs).
    """
    from config import (FRICTION_BLOCK_BASE, FRICTION_STEP_BASE,
                        BENIGN_APPROVE_FACTOR, STEPUP_RESIDUAL_FACTOR)
    if friction is not None:
        f_block = f_step = friction
    if f_block is None:
        f_block = FRICTION_BLOCK_BASE
    if f_step is None:
        f_step = FRICTION_STEP_BASE
    label = df["label"].values; excess = df["excess_amount"].values
    is_out = label != "IN"
    base_loss = np.where(label == "OUT-B", BENIGN_APPROVE_FACTOR * excess,
                         np.where(is_out, excess, 0.0))
    dec = np.asarray(decision)
    loss = np.where(dec == "approve", base_loss,
                    np.where(dec == "step-up", STEPUP_RESIDUAL_FACTOR * base_loss, 0.0))
    # Friction: an IN row declined pays f_block; any row stepped up pays
    # f_step (the review itself, whoever the row belongs to). A correct
    # block of an OUT row carries no friction in the stated cost model.
    friction_arr = np.where((label == "IN") & (dec == "block"), f_block, 0.0) \
        + np.where(dec == "step-up", f_step, 0.0)
    n = len(df)
    return {
        "total_cost_per_1000": float((loss + friction_arr).sum() / n * 1000),
        "severity_loss_per_1000": float(loss.sum() / n * 1000),
        "friction_per_1000": float(friction_arr.sum() / n * 1000),
        "false_block_rate_in": float(np.mean(dec[label == "IN"] != "approve")) if (label == "IN").any() else np.nan,
    }


def train_ml(df_train, df_val, kind, cols):
    """Train one ML detector. Returns a predict_score function.

    The block threshold is chosen on the validation split to minimise total
    cost under the base cost model (approve above/below threshold), which is
    the same decision procedure for every ML detector.
    """
    ytr = (df_train["label"].values != "IN").astype(int)
    if kind == "lr":
        model = make_pipeline(SimpleImputer(strategy="constant", fill_value=FILL),
                              StandardScaler(),
                              LogisticRegression(max_iter=1000, class_weight="balanced"))
    elif kind == "rf":
        model = make_pipeline(SimpleImputer(strategy="constant", fill_value=FILL),
                              RandomForestClassifier(n_estimators=150, n_jobs=-1,
                                                     class_weight="balanced_subsample",
                                                     random_state=7))
    elif kind in ("hgb", "hgb_hist"):
        model = make_pipeline(SimpleImputer(strategy="constant", fill_value=FILL),
                              HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                                             random_state=7))
    else:
        raise ValueError(kind)
    model.fit(_prep(df_train, cols), ytr)

    def score(df):
        return model.predict_proba(_prep(df, cols))[:, 1]

    s_val = score(df_val)
    best_t, best_c = 0.5, np.inf
    for t in np.quantile(s_val, np.linspace(0.5, 0.999, 60)):
        c = policy_costs(df_val, decisions_from_scores(s_val, t))["total_cost_per_1000"]
        if c < best_c:
            best_c, best_t = c, float(t)
    return score, best_t, model


DETECTOR_KIND = {"D2": ("lr", BASE_FEATURES), "D3": ("rf", BASE_FEATURES),
                 "D4": ("hgb", BASE_FEATURES), "D5": ("hgb_hist", BASE_FEATURES + HISTORY_FEATURES)}
