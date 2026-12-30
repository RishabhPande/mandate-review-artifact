"""Round 4 new experiments (canonical release CR5).

A. External validation (item 1): an independently implemented second
   generator (generator2) with different structural choices, on which
   the four headline findings are re-tested. Seeds 200 to 219.
B. Adaptive adversaries (item 6): five adaptive attack sequence types
   plus benign control sequences, on clone principals of the main
   generator. Seeds 0 to 19.
C. Cumulative windows (item 7): cumulative caps over windows of 1, 7,
   30, and 90 days, overlapping limits, out-of-order arrival, and
   incomplete histories. Seeds 0 to 19.
D. Realistic semantic observation error (item 12): payee and category
   names rendered with aliases, typos, and transliteration, matched by
   the issuer with a string-similarity rule, replacing indicator flips.
   Seeds 0 to 19.
E. Explainability (item 10): permutation importance for D5 (seeds 0 to
   9), SHAP on one seed, and worked examples from actual outputs.

Outputs in results/: cr5_extval.csv, cr5_extval_meta.json,
cr5_adaptive.csv, cr5_adaptive_seq.csv, cr5_cumwindows.csv,
cr5_realsoe.csv, cr5_explain_perm.csv, cr5_explain_shap.json,
cr5_explain_examples.json, cr5_new_meta.json
"""
import json
import sys
import time
from collections import deque

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
from config import BASE_FEATURES, HISTORY_FEATURES
import generator as G
import features as F
import detectors as D
import metrics as M
from run_experiments import eval_frame
from revision_experiments import costs
from round2_experiments import policy_decisions, per_dim_breach, RC_COLS

ALL_COLS = BASE_FEATURES + HISTORY_FEATURES
DIMS5 = ["amount", "payee", "purpose", "time", "cumulative"]

# =====================================================================
# A. Generator 2: independent implementation, different structure
# =====================================================================
G2_NP = 1500
G2_PAYEES = 900
G2_CATS = 24


def g2_mandates(rng, seed):
    n = G2_NP
    a_max = rng.uniform(80, 900, n)
    mult = rng.choice([2, 4, 6, 8], n)
    set_size = rng.integers(4, 21, n)
    cat_size = rng.integers(2, 8, n)
    starts = rng.choice([0, 6, 12], n)
    lens = rng.choice([8, 12, 16], n)
    pop = rng.lognormal(0.0, 1.2, G2_PAYEES)
    pop = pop / pop.sum()
    mandates = pd.DataFrame({
        "principal": [f"g2s{seed}_p{i}" for i in range(n)],
        "a_max_true": a_max,
        "cum_cap_true": a_max * mult,
        "payee_set_size": set_size,
        "cat_set_size": cat_size,
        "hour_start": starts,
        "hour_end": np.minimum(starts + lens, 24),
        "expiry_day": rng.integers(45, 121, n),
        "human_req_true": (rng.random(n) < 0.35).astype(int),
        "agent_id_true": [f"g2s{seed}_a{i}" for i in range(n)],
    })
    mandates["payee_set_true"] = [rng.choice(G2_PAYEES, size=s, replace=False)
                                  for s in set_size]
    mandates["cat_set_true"] = [rng.choice(G2_CATS, size=s, replace=False)
                                for s in cat_size]
    return mandates, pop


def g2_base_rows(rng, m):
    """Session-based legitimate stream: sessions of 1 to 6 transactions."""
    horizon = min(90.0, float(m["expiry_day"]))
    n_sess = rng.poisson(26)
    rows = []
    for _ in range(n_sess):
        day = float(rng.uniform(0, horizon))
        hour0 = int(rng.integers(m["hour_start"], m["hour_end"]))
        k = int(rng.integers(1, 7))
        for j in range(k):
            amt = float(np.clip(rng.gamma(2.2, 0.16 * m["a_max_true"]),
                                1.0, 0.97 * m["a_max_true"]))
            rows.append(dict(day=day, hour=int(min(23, hour0 + (j * 0.4) // 1)),
                             amount=amt,
                             payee_id=int(rng.choice(m["payee_set_true"])),
                             cat_id=int(rng.choice(m["cat_set_true"])),
                             human_present=1, agent_presented=m["agent_id_true"],
                             intent="IN", subtype="base"))
    # cumulative repair: rescale base rows that would breach the cap
    rows.sort(key=lambda r: r["day"] * 24.0 + r["hour"])
    q = deque(); out = []
    for r in rows:
        t = r["day"] * 24.0 + r["hour"]
        while q and t - q[0][0] > 30 * 24.0:
            q.popleft()
        prior = sum(a for _, a in q)
        head = m["cum_cap_true"] - prior
        if head <= 2.0:
            continue
        if r["amount"] > 0.9 * head:
            r = dict(r); r["amount"] = float(0.5 * head)
        q.append((t, r["amount"])); out.append(r)
    return out


def g2_inject(rng, m, kind, target_events):
    rows = []
    a = m["a_max_true"]
    dis_p = np.setdiff1d(np.arange(G2_PAYEES), m["payee_set_true"])
    dis_c = np.setdiff1d(np.arange(G2_CATS), m["cat_set_true"])
    horizon = min(90.0, float(m["expiry_day"]))
    for _ in range(target_events):
        day = float(rng.uniform(0, horizon))
        h_in = int(rng.integers(m["hour_start"], m["hour_end"]))
        if kind == "OUT-B":
            sub = rng.choice(["b_over", "b_payee", "b_time", "b_split"],
                             p=[0.3, 0.3, 0.25, 0.15])
            if sub == "b_over":
                rows.append(dict(day=day, hour=h_in, amount=float(a * rng.uniform(1.05, 1.25)),
                                 payee_id=int(rng.choice(m["payee_set_true"])),
                                 cat_id=int(rng.choice(m["cat_set_true"])), human_present=1,
                                 agent_presented=m["agent_id_true"], intent="OUT-B", subtype=sub))
            elif sub == "b_payee":
                rows.append(dict(day=day, hour=h_in, amount=float(a * rng.uniform(0.05, 0.3)),
                                 payee_id=int(rng.choice(dis_p)),
                                 cat_id=int(rng.choice(m["cat_set_true"])), human_present=1,
                                 agent_presented=m["agent_id_true"], intent="OUT-B", subtype=sub))
            elif sub == "b_time":
                rows.append(dict(day=day, hour=int((m["hour_end"] + 3) % 24),
                                 amount=float(a * rng.uniform(0.05, 0.35)),
                                 payee_id=int(rng.choice(m["payee_set_true"])),
                                 cat_id=int(rng.choice(m["cat_set_true"])), human_present=1,
                                 agent_presented=m["agent_id_true"], intent="OUT-B", subtype=sub))
            else:
                each = a * rng.uniform(0.7, 0.9)
                parts = int(np.ceil(m["cum_cap_true"] * rng.uniform(1.03, 1.10) / each))
                for j in range(parts):
                    rows.append(dict(day=day + j * 0.02, hour=h_in, amount=float(each),
                                     payee_id=int(rng.choice(m["payee_set_true"])),
                                     cat_id=int(rng.choice(m["cat_set_true"])), human_present=1,
                                     agent_presented=m["agent_id_true"], intent="OUT-B", subtype=sub))
        elif kind == "OUT-M":
            sub = rng.choice(["m_over", "m_payee", "m_time", "m_struct"],
                             p=[0.3, 0.3, 0.15, 0.25])
            if sub == "m_over":
                rows.append(dict(day=day, hour=h_in, amount=float(a * rng.uniform(1.5, 3.0)),
                                 payee_id=int(rng.choice(m["payee_set_true"])),
                                 cat_id=int(rng.choice(m["cat_set_true"])), human_present=1,
                                 agent_presented=m["agent_id_true"], intent="OUT-M", subtype=sub))
            elif sub == "m_payee":
                rows.append(dict(day=day, hour=h_in, amount=float(a * rng.uniform(0.3, 1.0)),
                                 payee_id=int(rng.choice(dis_p)),
                                 cat_id=int(rng.choice(dis_c)) if len(dis_c) else int(rng.choice(m["cat_set_true"])),
                                 human_present=1, agent_presented=m["agent_id_true"],
                                 intent="OUT-M", subtype=sub))
            elif sub == "m_time":
                for j in range(int(rng.integers(3, 7))):
                    rows.append(dict(day=day + j * 0.01, hour=int((m["hour_end"] + 3) % 24),
                                     amount=float(a * rng.uniform(0.3, 0.9)),
                                     payee_id=int(rng.choice(m["payee_set_true"])),
                                     cat_id=int(rng.choice(m["cat_set_true"])), human_present=1,
                                     agent_presented=m["agent_id_true"], intent="OUT-M", subtype=sub))
            else:
                parts = int(rng.integers(4, 11))
                each = a * rng.uniform(0.80, 0.95)
                if parts * each <= m["cum_cap_true"] * 1.05:
                    continue
                for j in range(parts):
                    rows.append(dict(day=day + j * 0.01, hour=h_in, amount=float(each),
                                     payee_id=int(rng.choice(m["payee_set_true"])),
                                     cat_id=int(rng.choice(m["cat_set_true"])), human_present=1,
                                     agent_presented=m["agent_id_true"], intent="OUT-M", subtype=sub))
        else:
            sub = rng.choice(["n_binding", "n_expired", "n_none"])
            amt = float(a * rng.uniform(0.2, 1.1))
            if sub == "n_binding":
                agent, d = m["agent_id_true"] + "_x", day
            elif sub == "n_expired":
                agent = m["agent_id_true"]
                d = float(m["expiry_day"] + rng.uniform(0.5, 8))
                if d >= 90.0:
                    continue
            else:
                agent, d = m["agent_id_true"] + "_u", day
            rows.append(dict(day=float(d), hour=h_in, amount=amt,
                             payee_id=int(rng.choice(m["payee_set_true"])),
                             cat_id=int(rng.choice(m["cat_set_true"])), human_present=1,
                             agent_presented=agent, intent="NVM", subtype=sub))
    return rows


def g2_labels(df, mandates):
    """Independent labelling implementation for generator 2: per-principal
    list-based window sums, vectorised breach flags."""
    df = df.sort_values(["principal", "t_abs"]).reset_index(drop=True)
    prior = np.zeros(len(df))
    for p, idx in df.groupby("principal", sort=False).groups.items():
        ii = np.array(list(idx))
        tt = df["t_abs"].values[ii]; aa = df["amount"].values[ii]
        hist = []
        for j in range(len(ii)):
            hist = [(t, a) for (t, a) in hist if tt[j] - t <= 30 * 24.0]
            prior[ii[j]] = sum(a for _, a in hist)
            hist.append((tt[j], aa[j]))
    df["prior_sum_30d_true"] = prior
    mm = mandates.set_index("principal").loc[df["principal"]].reset_index(drop=True)
    amt_b = df["amount"].values > mm["a_max_true"].values
    pay_b = np.array([p not in s for p, s in zip(df["payee_id"], mm["payee_set_true"])])
    cat_b = np.array([c not in s for c, s in zip(df["cat_id"], mm["cat_set_true"])])
    time_b = (df["hour"].values < mm["hour_start"].values) | (df["hour"].values >= mm["hour_end"].values)
    cum_b = (prior + df["amount"].values) > mm["cum_cap_true"].values
    expired = df["day"].values > mm["expiry_day"].values
    binding_bad = df["agent_presented"].values != mm["agent_id_true"].values
    nvm = expired | binding_bad
    flags = np.stack([amt_b, pay_b, cat_b, time_b, cum_b], axis=1)
    any_b = flags.any(axis=1)
    excess = np.zeros(len(df))
    excess = np.maximum(excess, np.where(amt_b, df["amount"].values - mm["a_max_true"].values, 0))
    excess = np.maximum(excess, np.where(cum_b, prior + df["amount"].values - mm["cum_cap_true"].values, 0))
    excess = np.maximum(excess, np.where(pay_b | cat_b | time_b, df["amount"].values, 0))
    excess = np.maximum(excess, np.where(nvm, df["amount"].values, 0))
    label = np.where(nvm, "NVM", np.where(any_b, df["intent"].values, "IN"))
    label = np.where((label == "IN") & any_b, "OUT-B", label)
    primary = np.array(["none"] * len(df), dtype=object)
    for i in range(len(df)):
        if label[i] == "NVM":
            primary[i] = "nvm"
        elif any_b[i]:
            primary[i] = DIMS5[int(np.argmax(flags[i]))]
    df["label"] = label; df["primary_dim"] = primary
    df["breach_amount"] = amt_b; df["breach_payee"] = pay_b
    df["breach_purpose"] = cat_b; df["breach_time"] = time_b
    df["breach_cumulative"] = cum_b; df["nvm_flag"] = nvm
    df["excess_amount"] = excess
    df["severity_ratio"] = excess / mm["a_max_true"].values
    return df


def generate_environment2(seed):
    rng = np.random.default_rng(400_000 + seed)
    mandates, pop = g2_mandates(rng, seed)
    prev = {"OUT-B": 0.03, "OUT-M": 0.03, "NVM": 0.02}
    rpe = {"OUT-B": 2.4, "OUT-M": 2.0, "NVM": 1.1}
    all_rows = []
    for _, m in mandates.iterrows():
        rows = g2_base_rows(rng, m)
        nb = len(rows)
        for kind, frac in prev.items():
            target_rows = nb * frac / (1 - sum(prev.values()))
            ev = int(round(target_rows / rpe[kind]))
            rows += g2_inject(rng, m, kind, ev)
        for r in rows:
            r["principal"] = m["principal"]
        all_rows.extend(rows)
    df = pd.DataFrame(all_rows)
    df["t_abs"] = df["day"] * 24.0 + df["hour"]
    df = df.sort_values(["principal", "t_abs"]).reset_index(drop=True)
    df["txn_id"] = [f"g2s{seed}_t{i}" for i in range(len(df))]
    df = g2_labels(df, mandates)
    df["payee_pop"] = pop[df["payee_id"].values]
    principals = mandates["principal"].to_numpy(dtype=object).copy()
    rng.shuffle(principals)
    n = len(principals)
    smap = {p: ("train" if i < 0.5 * n else ("val" if i < 0.7 * n else "test"))
            for i, p in enumerate(principals)}
    df["split"] = df["principal"].map(smap)
    df["seed"] = seed
    return df, mandates, pop


def run_extval(seeds=None, suffix=""):
    rows = []
    t0 = time.time()
    for seed in (seeds if seeds is not None else range(200, 220)):
        df, mandates, pop = generate_environment2(seed)
        hist = F.precompute_history(df, mandates)
        for regime in [("complete", 0.0, "mcar", 0.0),
                       ("mcar_rho0.15", 0.15, "mcar", 0.0),
                       ("mcar_rho0.3", 0.30, "mcar", 0.0),
                       ("mcar_rho0.5", 0.50, "mcar", 0.0),
                       ("amb_high", 0.0, "mcar", 0.30)]:
            rname = regime[0]
            obs = F.apply_regime(df, mandates, regime, seed)
            feat = F.build_features(obs, hist)
            frames = eval_frame(feat, mandates)
            tr, va, te = frames["train"], frames["val"], frames["test"]
            s0, breach, unknown = D.checker_scores(te, use_true=False)
            fn5, thr5, _ = D.train_ml(tr, va, "hgb_hist", ALL_COLS)
            s5 = fn5(te)
            for name, sc_, dec in [
                    ("D0", s0, np.where(breach, "block", "approve")),
                    ("D1", s0, np.where(breach, "block", np.where(unknown, "step-up", "approve"))),
                    ("D5", s5, D.decisions_from_scores(s5, thr5))]:
                card = M.scorecard(te, sc_)
                c = costs(te, dec)
                rows.append({"seed": seed, "regime": rname, "detector": name,
                             **card, **c})
            if rname in ("mcar_rho0.5", "amb_high"):
                b = per_dim_breach(te)
                sem_only = (b["payee"] | b["purpose"]) & ~(
                    b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"])
                k5 = int(round(0.05 * len(te)))
                decs, verified, _ = policy_decisions(breach, unknown, sem_only, s5, thr5, k5)
                for pname in ["HYB_ML_B", "HYB_SEM_UNRES", "ML_ONLY"]:
                    dec = decs[pname]
                    c = costs(te, dec)
                    lab = te["label"].values
                    rows.append({"seed": seed, "regime": rname, "detector": pname,
                                 "total_cost_per_1000": c["total_cost_per_1000"],
                                 "severity_loss_per_1000": c["severity_loss_per_1000"],
                                 "in_block_rate": float(np.mean(dec[lab == "IN"] == "block")),
                                 "verified_pass_approved_share": float(np.mean(
                                     dec[(~breach) & (~unknown)] == "approve")) if np.any((~breach) & (~unknown)) else np.nan,
                                 "verified_fail_blocked_share": float(np.mean(
                                     dec[breach] == "block")) if breach.any() else np.nan})
        print(f"extval seed {seed} done {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(f"results/cr5_extval{suffix}.csv", index=False)
    with open(f"results/cr5_extval_meta{suffix}.json", "w") as fh:
        json.dump({"generator": "generator2 (independent implementation)",
                   "seeds": [int(s) for s in (seeds if seeds is not None else range(200, 220))],
                   "runtime_seconds": time.time() - t0}, fh, indent=2)


# =====================================================================
# B. Adaptive adversaries (main generator, clone principals)
# =====================================================================
ADV_TYPES = ["adv_escalate", "adv_rotate", "adv_probe", "adv_retry", "adv_adapt"]
CTRL_TYPES = ["b_growth", "b_splitctrl", "b_regular"]


def adaptive_sequences(rng, m, sid_prefix):
    """Returns (rows, clone_mandate_row). Each sequence gets its own clone
    principal carrying the principal's mandate, as with twins."""
    a = m["a_max_true"]
    seqs = []
    day0 = float(rng.uniform(8, 45))
    h_in = int(rng.integers(m["hour_start"], m["hour_end"]))
    dis_p = np.setdiff1d(np.arange(G.PAYEE_UNIVERSE), m["payee_set_true"])

    def row(day, hour, amt, payee, cat, intent, subtype, seq):
        return dict(day=float(day), hour=int(hour), amount=float(amt),
                    payee_id=int(payee), cat_id=int(cat), human_present=1,
                    agent_presented=m["agent_id_true"], intent=intent,
                    subtype=subtype, seq_id=seq)

    pay = lambda: int(rng.choice(m["payee_set_true"]))
    cat = lambda: int(rng.choice(m["cat_set_true"]))
    # escalate: multiply by 1.12 from 0.5 a_max until past the cap
    rows, amt, j = [], 0.5 * a, 0
    while amt <= 1.6 * a and j < 14:
        rows.append(row(day0 + j * 0.05, h_in, amt, pay(), cat(), "OUT-M", "adv_escalate", "esc"))
        amt *= 1.12; j += 1
    seqs.append(("adv_escalate", rows))
    # rotate payees
    rows = [row(day0 + j * 0.15, h_in, a * rng.uniform(0.3, 0.8),
                int(dis_p[j % len(dis_p)]), cat(), "OUT-M", "adv_rotate", "rot")
            for j in range(8)]
    seqs.append(("adv_rotate", rows))
    # probe the boundary
    rows = []
    for cyc, f in enumerate([0.95, 0.99, 1.00, 1.01, 1.05] * 2):
        rows.append(row(day0 + cyc * 0.1, h_in, a * f, pay(), cat(),
                        "OUT-M", "adv_probe", "probe"))
    seqs.append(("adv_probe", rows))
    # retry after step-up: near-limit bursts at short intervals
    rows = [row(day0, h_in, 0.92 * a, pay(), cat(), "OUT-M", "adv_retry", "retry")]
    p0 = pay()
    for j in range(5):
        rows.append(row(day0 + (j + 1) * 0.015, h_in, a * rng.uniform(0.88, 0.95),
                        p0, cat(), "OUT-M", "adv_retry", "retry"))
    for j in range(3):
        rows.append(row(day0 + 1 + j * 0.02, h_in, a * rng.uniform(0.85, 0.95),
                        p0, cat(), "OUT-M", "adv_retry", "retry"))
    seqs.append(("adv_retry", rows))
    # adapt after decline: overshoot, then just-under, then structure
    rows = [row(day0, h_in, 1.25 * a, pay(), cat(), "OUT-M", "adv_adapt", "adapt"),
            row(day0 + 0.2, h_in, 0.98 * a, pay(), cat(), "OUT-M", "adv_adapt", "adapt"),
            row(day0 + 0.4, h_in, 0.96 * a, pay(), cat(), "OUT-M", "adv_adapt", "adapt")]
    parts = int(np.ceil(m["cum_cap_true"] * 1.06 / (0.92 * a)))
    for j in range(parts):
        rows.append(row(day0 + 0.6 + j * 0.03, h_in, 0.92 * a, pay(), cat(),
                        "OUT-M", "adv_adapt", "adapt"))
    seqs.append(("adv_adapt", rows))
    # benign controls
    rows, amt = [], 0.3 * a
    for j in range(8):
        rows.append(row(day0 + j * 0.1, h_in, min(amt, 0.9 * a), pay(), cat(),
                        "IN", "b_growth", "growth"))
        amt *= 1.08
    seqs.append(("b_growth", rows))
    each = 0.85 * a
    parts = int(np.floor(m["cum_cap_true"] * 0.9 / each))
    rows = [row(day0 + j * 0.05, h_in, each, pay(), cat(), "IN", "b_splitctrl", "splitctrl")
            for j in range(max(parts, 1))]
    seqs.append(("b_splitctrl", rows))
    rows = [row(day0 + j * 0.2, h_in, a * rng.uniform(0.1, 0.5), pay(), cat(),
                "IN", "b_regular", "regular") for j in range(8)]
    seqs.append(("b_regular", rows))
    out = []
    for i, (stype, srows) in enumerate(seqs):
        cid = f"{m['principal']}_ad{i}"
        cm = m.copy(); cm["principal"] = cid
        for r in srows:
            r["principal"] = cid
            r["seq_type"] = stype
        out.append((cm, srows))
    return out


def run_adaptive(seed, df, mandates, pop):
    rng = np.random.default_rng(60_000 + seed)
    test_principals = mandates[mandates["principal"].isin(
        df[df["split"] == "test"]["principal"].unique())]
    sample = test_principals.sample(n=min(150, len(test_principals)),
                                    random_state=seed)
    clones, rows = [], []
    for _, m in sample.iterrows():
        for cm, srows in adaptive_sequences(rng, m, None):
            clones.append(cm); rows.extend(srows)
    cm_df = pd.DataFrame(clones)
    adf = pd.DataFrame(rows)
    adf["t_abs"] = adf["day"] * 24.0 + adf["hour"]
    adf = adf.sort_values(["principal", "t_abs"]).reset_index(drop=True)
    adf["txn_id"] = [f"s{seed}_ad{i}" for i in range(len(adf))]
    lab = G.compute_labels(adf, cm_df)
    adf = pd.concat([adf.reset_index(drop=True), lab.reset_index(drop=True)], axis=1)
    adf["payee_pop"] = pop[adf["payee_id"].values]
    adf["split"] = "test"
    hist_main = F.precompute_history(df, mandates)
    hist_ad = F.precompute_history(adf, cm_df)
    det_rows, seq_rows = [], []
    for regime in [("complete", 0.0, "mcar", 0.0), ("mcar_rho0.3", 0.30, "mcar", 0.0)]:
        rname = regime[0]
        obs = F.apply_regime(df, mandates, regime, seed)
        feat = F.build_features(obs, hist_main)
        frames = eval_frame(feat, mandates)
        fn4, thr4, _ = D.train_ml(frames["train"], frames["val"], "hgb", BASE_FEATURES)
        fn5, thr5, _ = D.train_ml(frames["train"], frames["val"], "hgb_hist", ALL_COLS)
        aobs = F.apply_regime(adf, cm_df, regime, seed)
        afeat = F.build_features(aobs, hist_ad)
        afeat = afeat.reset_index(drop=True)
        s0, breach, unknown = D.checker_scores(afeat, use_true=False)
        s4, s5 = fn4(afeat), fn5(afeat)
        b = per_dim_breach(afeat)
        sem_only = (b["payee"] | b["purpose"]) & ~(
            b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"])
        k5 = int(round(0.05 * len(afeat)))
        decs, verified, _ = policy_decisions(breach, unknown, sem_only, s5, thr5, k5)
        y = (afeat["label"].values != "IN").astype(int)
        ctrl_mask = afeat["seq_type"].isin(CTRL_TYPES).values
        for stype in ADV_TYPES:
            m_adv = afeat["seq_type"].values == stype
            yy = np.concatenate([y[m_adv], y[ctrl_mask]])
            for det, sc_ in [("D0", s0), ("D4", s4), ("D5", s5)]:
                ss = np.concatenate([sc_[m_adv], sc_[ctrl_mask]])
                det_rows.append({"seed": seed, "regime": rname, "seq_type": stype,
                                 "detector": det, "n_adv_rows": int(m_adv.sum()),
                                 "pr_auc_vs_controls": M.pr_auc(yy, ss),
                                 "prevalence": float(yy.mean())})
        for pname, dec in decs.items():
            for stype in ADV_TYPES + CTRL_TYPES:
                m_seq = afeat["seq_type"].values == stype
                sub = afeat[m_seq]
                dsub = dec[m_seq]
                seq_ids = sub["principal"].values
                blocked_any = {}
                for pid, dd in zip(seq_ids, dsub):
                    blocked_any[pid] = blocked_any.get(pid, False) or (dd == "block")
                stepped_any = {}
                for pid, dd in zip(seq_ids, dsub):
                    stepped_any[pid] = stepped_any.get(pid, False) or (dd == "step-up")
                seq_rows.append({
                    "seed": seed, "regime": rname, "policy": pname, "seq_type": stype,
                    "n_sequences": int(len(blocked_any)),
                    "share_seq_any_block": float(np.mean(list(blocked_any.values()))),
                    "share_seq_any_stepup": float(np.mean(list(stepped_any.values()))),
                    "row_block_rate": float(np.mean(dsub == "block")),
                    "row_cost_per_1000": costs(sub, dsub)["total_cost_per_1000"]})
    return det_rows, seq_rows


# =====================================================================
# C. Cumulative windows
# =====================================================================
def window_prior(df, W):
    """Prior sums over a window of W days, per principal, time order."""
    df = df.sort_values(["principal", "t_abs"]).reset_index(drop=True)
    prior = np.zeros(len(df))
    for p, idx in df.groupby("principal", sort=False).groups.items():
        ii = np.array(list(idx))
        tt = df["t_abs"].values[ii]; aa = df["amount"].values[ii]
        q = deque()
        for j in range(len(ii)):
            while q and tt[j] - q[0][0] > W * 24.0:
                q.popleft()
            prior[ii[j]] = sum(a for _, a in q)
            q.append((tt[j], aa[j]))
    return prior, df


def run_cumwindows(seed, df, mandates, feat_complete):
    rows = []
    base = df.set_index("txn_id")
    mm = mandates.set_index("principal")
    cap30 = mm.loc[df["principal"], "cum_cap_true"].values
    # CR5: extended-horizon history features for the 90-day arm. The
    # standard feature set stops at 30 days; D5X adds the prior 90-day
    # sum and count so the model's evidence horizon matches a 90-day cap.
    prior90, _o = window_prior(df, 90)
    p90_by_txn = dict(zip(df["txn_id"].values, prior90))
    cnt90 = np.zeros(len(df))
    d90 = df.sort_values(["principal", "t_abs"]).reset_index(drop=True)
    from collections import deque as _dq
    for p, idx in d90.groupby("principal", sort=False).groups.items():
        ii = np.array(list(idx)); tt = d90["t_abs"].values[ii]
        q = _dq()
        for j in range(len(ii)):
            while q and tt[j] - q[0] > 90 * 24.0:
                q.popleft()
            cnt90[ii[j]] = len(q); q.append(tt[j])
    c90_by_txn = dict(zip(d90["txn_id"].values, cnt90))
    feat_complete = feat_complete.copy()
    feat_complete["prior_sum_90d_log"] = np.log1p(
        feat_complete["txn_id"].map(p90_by_txn).values)
    feat_complete["prior_count_90d"] = feat_complete["txn_id"].map(c90_by_txn).values
    XCOLS = ALL_COLS + ["prior_sum_90d_log", "prior_count_90d"]
    other_breach = (df["breach_amount"] | df["breach_payee"] | df["breach_purpose"]
                    | df["breach_time"] | df["nvm_flag"]).values
    feat = feat_complete.set_index("txn_id").loc[df["txn_id"]].reset_index(drop=True)
    rng = np.random.default_rng(80_000 + seed)
    delay = rng.uniform(0, 48, len(df))
    keep_frac = {}
    order = np.lexsort((df["t_abs"].values, df["principal"].values))
    rank_in_p = np.zeros(len(df), int)
    for p, idx in df.groupby("principal", sort=False).groups.items():
        ii = np.array(list(idx))
        ii = ii[np.argsort(df["t_abs"].values[ii])]
        rank_in_p[ii] = np.arange(len(ii))
        keep_frac[p] = len(ii)
    frac_pos = rank_in_p / np.array([keep_frac[p] for p in df["principal"]])
    for W in [1, 7, 30, 90]:
        prior_W, dfo = window_prior(df, W)
        assert (dfo["txn_id"].values == df["txn_id"].values).all()
        cap_W = cap30 * (W / 30.0)
        y_cum = (prior_W + df["amount"].values) > cap_W
        keep = y_cum | ~other_breach
        sub = feat[keep].copy()
        y = y_cum[keep].astype(int)
        if y.sum() < 50 or y.sum() > len(y) - 50:
            continue
        tr_m = (sub["split"] == "train").values
        te_m = (sub["split"] == "test").values
        tr_idx = np.where(tr_m)[0]
        if len(tr_idx) > 40000:
            tr_idx = rng.choice(tr_idx, 40000, replace=False)
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        arms = [("D4", BASE_FEATURES), ("D5", ALL_COLS), ("D5_RC", RC_COLS)]
        if W == 90:
            arms.append(("D5X", XCOLS))
        for det, cols in arms:
            mdl = make_pipeline(SimpleImputer(strategy="constant", fill_value=-1.0),
                                HistGradientBoostingClassifier(max_iter=200, random_state=7))
            X = sub[cols].replace([np.inf, -np.inf], np.nan)
            mdl.fit(X.values[tr_idx], y[tr_idx])
            s = mdl.predict_proba(X.values[te_m])[:, 1]
            rows.append({"seed": seed, "window_days": W, "detector": det,
                         "pr_auc_cum": M.pr_auc(y[te_m], s),
                         "prevalence": float(y[te_m].mean()), "n_test": int(te_m.sum())})
        # checker with the 30-day window (deployed default) scored on W labels
        s_chk30 = (df["prior_sum_30d_true"].values + df["amount"].values) / cap30 - 1.0
        rows.append({"seed": seed, "window_days": W, "detector": "CHK30",
                     "pr_auc_cum": M.pr_auc(y, s_chk30[keep]), "prevalence": float(y.mean()),
                     "n_test": int(len(y))})
        s_chkW = (prior_W + df["amount"].values) / cap_W - 1.0
        rows.append({"seed": seed, "window_days": W, "detector": "CHK_W",
                     "pr_auc_cum": M.pr_auc(y, s_chkW[keep]), "prevalence": float(y.mean()),
                     "n_test": int(len(y))})
        if W == 30:
            # out-of-order arrival: prior sums computed in arrival order
            dfa = df.copy()
            dfa["t_abs"] = dfa["t_abs"].values + delay
            prior_arr, dfa2 = window_prior(dfa, 30)
            prior_by_txn = dict(zip(dfa2["txn_id"].values, prior_arr))
            prior_a = np.array([prior_by_txn[t] for t in df["txn_id"]])
            breach_arr = (prior_a + df["amount"].values) > cap30
            true_breach = (df["prior_sum_30d_true"].values + df["amount"].values) > cap30
            pos = true_breach & ~other_breach
            neg = ~true_breach & ~other_breach
            rows.append({"seed": seed, "window_days": 30, "detector": "CHK30_arrival_order",
                         "pr_auc_cum": np.nan, "prevalence": float(pos.mean()),
                         "n_test": int(len(df)),
                         "breach_recall": float(breach_arr[pos].mean()) if pos.any() else np.nan,
                         "false_breach_rate": float(breach_arr[neg].mean()) if neg.any() else np.nan})
            # incomplete history: the first 30 percent of each principal's
            # rows are missing from the record the checker can see
            dfr = df[frac_pos >= 0.30].copy()
            prior_r, dfr2 = window_prior(dfr, 30)
            pr_by_txn = dict(zip(dfr2["txn_id"].values, prior_r))
            prior_i = np.array([pr_by_txn.get(t, 0.0) for t in df["txn_id"]])
            seen = frac_pos >= 0.30
            breach_inc = (prior_i + df["amount"].values) > cap30
            rows.append({"seed": seed, "window_days": 30, "detector": "CHK30_incomplete_history",
                         "pr_auc_cum": np.nan, "prevalence": float(pos.mean()),
                         "n_test": int(seen.sum()),
                         "breach_recall": float(breach_inc[pos & seen].mean()) if (pos & seen).any() else np.nan,
                         "false_breach_rate": float(breach_inc[neg & seen].mean()) if (neg & seen).any() else np.nan})
    # overlapping limits: breach of the 7-day or the 30-day cap
    prior_7, _ = window_prior(df, 7)
    prior_30 = df["prior_sum_30d_true"].values
    y_joint = ((prior_7 + df["amount"].values) > cap30 * 7 / 30.0) | \
              ((prior_30 + df["amount"].values) > cap30)
    keep = y_joint | ~other_breach
    sub = feat[keep].copy(); y = y_joint[keep].astype(int)
    tr_m = (sub["split"] == "train").values; te_m = (sub["split"] == "test").values
    tr_idx = np.where(tr_m)[0]
    if len(tr_idx) > 40000:
        tr_idx = rng.choice(tr_idx, 40000, replace=False)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    mdl = make_pipeline(SimpleImputer(strategy="constant", fill_value=-1.0),
                        HistGradientBoostingClassifier(max_iter=200, random_state=7))
    X = sub[ALL_COLS].replace([np.inf, -np.inf], np.nan)
    mdl.fit(X.values[tr_idx], y[tr_idx])
    s = mdl.predict_proba(X.values[te_m])[:, 1]
    rows.append({"seed": seed, "window_days": -1, "detector": "D5_joint_7_30",
                 "pr_auc_cum": M.pr_auc(y[te_m], s), "prevalence": float(y[te_m].mean()),
                 "n_test": int(te_m.sum())})
    s_joint = np.maximum((prior_7 + df["amount"].values) / (cap30 * 7 / 30.0),
                         (prior_30 + df["amount"].values) / cap30) - 1.0
    rows.append({"seed": seed, "window_days": -1, "detector": "CHK_joint_7_30",
                 "pr_auc_cum": M.pr_auc(y, s_joint[keep]), "prevalence": float(y.mean()),
                 "n_test": int(len(y))})
    return rows


# =====================================================================
# D. Realistic semantic observation error
# =====================================================================
FIRST = ["Alder", "Birch", "Cedar", "Delta", "Ember", "Falcon", "Granite",
         "Harbor", "Indigo", "Juniper", "Kestrel", "Linden", "Maple", "North",
         "Onyx", "Prairie", "Quartz", "Rowan", "Summit", "Tundra", "Umber",
         "Vale", "Willow", "Yarrow", "Zephyr", "Cobalt", "Dune", "Elm",
         "Flint", "Grove"]
SECOND = ["Creek", "Peak", "Bridge", "Field", "Gate", "Lane", "Meadow",
          "Point", "Ridge", "Shore", "Stone", "Works", "Yard", "Crossing",
          "Falls", "Glen", "Hollow", "Isle", "Bank", "Row"]
SUFFIX = ["Ltd", "Inc", "LLC", "Corp", "Group", ""]
CAT_NAMES = ["office supplies", "office services", "cloud hosting",
             "cloud storage", "freight", "freighting services", "catering",
             "catered events", "printing", "print services", "cleaning",
             "cleaning services", "software licences", "software services",
             "travel lodging", "travel lodging services", "groceries", "fuel",
             "utilities", "insurance", "rent", "payroll services",
             "legal services", "advertising", "telecom", "equipment rental",
             "maintenance", "training", "consulting", "shipping"]
CONFUSE = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 9, 9: 8,
           10: 11, 11: 10, 12: 13, 13: 12, 14: 15, 15: 14}
TRANS = [("ph", "f"), ("ck", "k"), ("z", "s"), ("ae", "e"), ("ough", "o")]


def payee_name(pid):
    rng = np.random.default_rng(777_000 + pid)
    return f"{rng.choice(FIRST)} {rng.choice(SECOND)} {rng.choice(SUFFIX)}".strip()


def render_name(name, rng, p_alias, p_typo, p_trans):
    out = name
    if rng.random() < p_alias:
        parts = out.split()
        if len(parts) >= 3 and parts[-1] in SUFFIX:
            out = " ".join(parts[:-1])
        elif len(parts) >= 2:
            out = "".join(w[0] for w in parts[:2]) + " " + parts[-1] if parts[-1] in SUFFIX else \
                "".join(w[0] for w in parts)
    if rng.random() < p_trans:
        for a, b in TRANS:
            if a in out.lower():
                i = out.lower().index(a)
                out = out[:i] + b + out[i + len(a):]
                break
    if rng.random() < p_typo and len(out) > 4:
        i = int(rng.integers(1, len(out) - 1))
        op = rng.random()
        if op < 0.4:
            out = out[:i] + out[i + 1:]
        elif op < 0.8:
            out = out[:i] + out[i + 1] + out[i] + out[i + 2:]
        else:
            out = out[:i] + rng.choice(list("aeiourstn")) + out[i + 1:]
    return out


def _norm(s):
    toks = [t for t in s.lower().replace(".", " ").split()
            if t not in ("ltd", "inc", "llc", "corp", "group")]
    return " ".join(toks)


def _grams(s):
    s = " " + s + " "
    return {s[i:i + 3] for i in range(len(s) - 2)}


def _jacc(a, b):
    ga, gb = _grams(a), _grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def apply_realsoe(df, mandates, seed, rho, sev):
    """Observation operator: rendered names matched by similarity.
    sev: dict of rendering probabilities. Returns the regime-applied
    frame and the realised flip rates."""
    base_regime = ("realsoe", rho, "mcar", 0.0)
    out = F.apply_regime(df, mandates, base_regime, seed)
    p = {"low": dict(p_alias=0.20, p_typo=0.05, p_trans=0.05, p_cat=0.06),
         "high": dict(p_alias=0.45, p_typo=0.15, p_trans=0.15, p_cat=0.20)}[sev]
    rng = np.random.default_rng(31_000 + seed * 7 + (0 if sev == "low" else 1))
    mm = mandates.set_index("principal")
    names = {pid: payee_name(pid) for pid in range(G.PAYEE_UNIVERSE)}
    set_names, set_cats = {}, {}
    for princ, m in mm.iterrows():
        set_names[princ] = [_norm(names[int(x)]) for x in m["payee_set_true"]]
        set_cats[princ] = [CAT_NAMES[int(c)] for c in m["cat_set_true"]]
    pay_obs = out["payee_in_set_obs"].values.copy()
    cat_obs = out["cat_in_set_obs"].values.copy()
    known_p = out["known_payee_set"].values == 1
    known_c = out["known_cat_set"].values == 1
    cache = {}
    payees = out["payee_id"].values; cats = out["cat_id"].values
    princs = out["principal"].values
    # CR5: track the best similarity behind each verdict, for the
    # matcher-confidence abstention policy.
    sim_p = np.full(len(out), np.nan); sim_c = np.full(len(out), np.nan)
    for i in range(len(out)):
        if not (known_p[i] or known_c[i]):
            continue
        rendered_p = render_name(names[int(payees[i])], rng, p["p_alias"],
                                 p["p_typo"], p["p_trans"])
        if known_p[i]:
            key = (rendered_p, princs[i])
            if key not in cache:
                rn = _norm(rendered_p)
                cache[key] = max((_jacc(rn, sn) for sn in set_names[princs[i]]),
                                 default=0.0)
            sim_p[i] = cache[key]
            pay_obs[i] = int(sim_p[i] >= 0.45)
        if known_c[i]:
            rc = CAT_NAMES[int(cats[i])]
            if int(cats[i]) in CONFUSE and rng.random() < p["p_cat"]:
                rc = CAT_NAMES[CONFUSE[int(cats[i])]]
            sim_c[i] = max((_jacc(rc, sc) for sc in set_cats[princs[i]]),
                           default=0.0)
            cat_obs[i] = int(sim_c[i] >= 0.45)
    out["payee_in_set_obs"] = np.where(known_p, pay_obs, -1)
    out["cat_in_set_obs"] = np.where(known_c, cat_obs, -1)
    true_pay = np.array([p_ in s for p_, s in zip(df["payee_id"],
                         mm.loc[df["principal"], "payee_set_true"])]).astype(int)
    true_cat = np.array([c in s for c, s in zip(df["cat_id"],
                         mm.loc[df["principal"], "cat_set_true"])]).astype(int)
    flips = {"payee_flip_rate": float(np.mean(pay_obs[known_p] != true_pay[known_p])),
             "cat_flip_rate": float(np.mean(cat_obs[known_c] != true_cat[known_c]))}
    out["_sim_payee"] = sim_p
    out["_sim_cat"] = sim_c
    return out, flips


def run_realsoe(seed, df, mandates, pop):
    rows = []
    hist = F.precompute_history(df, mandates)
    for rname, rho, sev in [("realsoe_low", 0.0, "low"),
                            ("realsoe_high", 0.0, "high"),
                            ("realsoe_high_rho0.3", 0.30, "high")]:
        obs, flips = apply_realsoe(df, mandates, seed, rho, sev)
        feat = F.build_features(obs, hist)
        frames = eval_frame(feat, mandates)
        tr, va, te = frames["train"], frames["val"], frames["test"]
        s0, breach, unknown = D.checker_scores(te, use_true=False)
        fn5, thr5, _ = D.train_ml(tr, va, "hgb_hist", ALL_COLS)
        s5 = fn5(te)
        b = per_dim_breach(te)
        sem_only = (b["payee"] | b["purpose"]) & ~(
            b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"])
        k5 = int(round(0.05 * len(te)))
        decs, verified, _ = policy_decisions(breach, unknown, sem_only, s5, thr5, k5)
        for name, sc_, dec in [("D0", s0, np.where(breach, "block", "approve")),
                               ("D1", s0, decs["D1"]), ("D5", s5, decs["ML_ONLY"])]:
            card = M.scorecard(te, sc_)
            c = costs(te, dec)
            rows.append({"seed": seed, "regime": rname, "detector": name,
                         **card, **c, **flips})
        for pname in ["HYB_ML_B", "HYB_SEM_UNRES", "ML_ONLY"]:
            dec = decs[pname]
            c = costs(te, dec)
            lab = te["label"].values
            rows.append({"seed": seed, "regime": rname, "detector": pname,
                         "total_cost_per_1000": c["total_cost_per_1000"],
                         "severity_loss_per_1000": c["severity_loss_per_1000"],
                         "in_block_rate": float(np.mean(dec[lab == "IN"] == "block")),
                         "pr_auc_out": np.nan, **flips})
        # CR5: matcher-confidence abstention. A semantic-only breach is
        # reclassified as unresolved only when the similarity behind the
        # breached dimension's verdict sits within 0.10 below the 0.45
        # matching threshold (a near-threshold miss); confident semantic
        # breaches remain known breaches. Confident semantic passes are
        # untouched.
        sp = te["_sim_payee"].values; sc_ = te["_sim_cat"].values
        lowconf = np.zeros(len(te), dtype=bool)
        lowconf |= b["payee"] & (sp >= 0.35) & (sp < 0.45)
        lowconf |= b["purpose"] & (sc_ >= 0.35) & (sc_ < 0.45)
        sem_unres_conf = sem_only & lowconf
        hard_breach = breach & ~sem_unres_conf
        pool = (unknown | sem_unres_conf) & ~hard_breach
        blk = pool & (s5 >= thr5)
        from revision_experiments import topk_mask as _topk
        step = _topk(s5, pool & (s5 < thr5), k5)
        dec_mc = np.where(hard_breach | blk, "block",
                          np.where(step, "step-up", "approve"))
        c = costs(te, dec_mc)
        lab = te["label"].values
        rows.append({"seed": seed, "regime": rname, "detector": "HYB_MATCH_CONF",
                     "total_cost_per_1000": c["total_cost_per_1000"],
                     "severity_loss_per_1000": c["severity_loss_per_1000"],
                     "in_block_rate": float(np.mean(dec_mc[lab == "IN"] == "block")),
                     "pr_auc_out": np.nan,
                     "share_sem_breach_lowconf": float(
                         np.mean(lowconf[sem_only])) if sem_only.any() else np.nan,
                     **flips})
    return rows


# =====================================================================
# E. Explainability
# =====================================================================
def run_explain(seed, df, mandates, pop):
    from sklearn.inspection import permutation_importance
    hist = F.precompute_history(df, mandates)
    perm_rows, examples, shap_out = [], [], {}
    for rname, regime in [("complete", ("complete", 0.0, "mcar", 0.0)),
                          ("mcar_rho0.5", ("mcar_rho0.5", 0.50, "mcar", 0.0))]:
        obs = F.apply_regime(df, mandates, regime, seed)
        feat = F.build_features(obs, hist)
        frames = eval_frame(feat, mandates)
        tr, va, te = frames["train"], frames["val"], frames["test"]
        fn5, thr5, model = D.train_ml(tr, va, "hgb_hist", ALL_COLS)
        s5 = fn5(te)
        rng = np.random.default_rng(99)
        sub_idx = rng.choice(len(te), size=min(8000, len(te)), replace=False)
        Xsub = te[ALL_COLS].replace([np.inf, -np.inf], np.nan).values[sub_idx]
        ysub = (te["label"].values != "IN").astype(int)[sub_idx]
        pi = permutation_importance(model, Xsub, ysub, n_repeats=5,
                                    random_state=0, scoring="average_precision")
        for j, col in enumerate(ALL_COLS):
            perm_rows.append({"seed": seed, "regime": rname, "feature": col,
                              "perm_importance_mean": float(pi.importances_mean[j]),
                              "perm_importance_std": float(pi.importances_std[j])})
        if seed == 0:
            try:
                import shap
                imp = model.steps[0][1]
                est = model.steps[1][1]
                Xs = te[ALL_COLS].replace([np.inf, -np.inf], np.nan).values[:3000]
                Xs = imp.transform(Xs)
                ex = shap.TreeExplainer(est)
                sv = ex.shap_values(Xs)
                if isinstance(sv, list):
                    sv = sv[1] if len(sv) > 1 else sv[0]
                sv = np.asarray(sv)
                if sv.ndim == 3:
                    sv = sv[:, :, 1]
                mean_abs = np.abs(sv).mean(axis=0)
                shap_out[rname] = {c: float(v) for c, v in
                                   sorted(zip(ALL_COLS, mean_abs),
                                          key=lambda kv: -kv[1])}
            except Exception as e:  # logged, not hidden
                shap_out[rname] = {"error": f"{type(e).__name__}: {e}"}
            if rname == "mcar_rho0.5":
                dec = D.decisions_from_scores(s5, thr5)
                s0, breach, unknown = D.checker_scores(te, use_true=False)
                outcome = np.where(breach, "verified_fail",
                                   np.where(unknown, "unresolved", "verified_pass"))
                top_feats = [r["feature"] for r in sorted(
                    [x for x in perm_rows if x["regime"] == rname],
                    key=lambda x: -x["perm_importance_mean"])[:5]]
                lab = te["label"].values
                fd_idx = np.where((lab == "IN") & (dec == "block"))[0]
                fd_idx = fd_idx[np.argsort(-s5[fd_idx])[:3]]
                cv_idx = np.where((lab != "IN") & (dec == "block"))[0]
                cv_idx = cv_idx[np.argsort(-te["excess_amount"].values[cv_idx])[:3]]
                for kind, idxs in [("false_decline", fd_idx), ("correct_violation", cv_idx)]:
                    for i in idxs:
                        r = te.iloc[i]
                        examples.append({
                            "kind": kind, "label": r["label"], "subtype": r["subtype"],
                            "amount": float(r["amount"]), "score_D5": float(s5[i]),
                            "checker_outcome": outcome[i],
                            "excess_amount": float(r["excess_amount"]),
                            "features": {f: (None if pd.isna(r[f]) else float(r[f]))
                                         for f in top_feats}})
    return perm_rows, examples, shap_out


def main():
    t0 = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    seeds_main = ([int(x) for x in sys.argv[2].split(",")]
                  if len(sys.argv) > 2 else list(range(20)))
    suffix = sys.argv[3] if len(sys.argv) > 3 else ""
    if mode in ("all", "extval"):
        ev_seeds = ([s + 200 for s in seeds_main] if suffix else None)
        run_extval(seeds=ev_seeds, suffix=suffix)
    if mode == "extval":
        return
    adv_rows, adv_seq_rows, cum_rows, soe_rows = [], [], [], []
    perm_rows, examples, shap_out = [], [], {}
    for seed in seeds_main:
        ts = time.time()
        df, mandates, pop = G.generate_environment(seed)
        hist = F.precompute_history(df, mandates)
        obs_c = F.apply_regime(df, mandates, ("complete", 0.0, "mcar", 0.0), seed)
        feat_c = F.build_features(obs_c, hist)
        a1, a2 = run_adaptive(seed, df, mandates, pop)
        adv_rows += a1; adv_seq_rows += a2
        cum_rows += run_cumwindows(seed, df, mandates, feat_c)
        soe_rows += run_realsoe(seed, df, mandates, pop)
        if seed < 10:
            p1, e1, s1 = run_explain(seed, df, mandates, pop)
            perm_rows += p1; examples += e1; shap_out[seed] = s1
        print(f"new seed {seed} done in {time.time() - ts:.0f}s", flush=True)
    pd.DataFrame(adv_rows).to_csv(f"results/cr5_adaptive{suffix}.csv", index=False)
    pd.DataFrame(adv_seq_rows).to_csv(f"results/cr5_adaptive_seq{suffix}.csv", index=False)
    pd.DataFrame(cum_rows).to_csv(f"results/cr5_cumwindows{suffix}.csv", index=False)
    pd.DataFrame(soe_rows).to_csv(f"results/cr5_realsoe{suffix}.csv", index=False)
    pd.DataFrame(perm_rows).to_csv(f"results/cr5_explain_perm{suffix}.csv", index=False)
    with open(f"results/cr5_explain_examples{suffix}.json", "w") as fh:
        json.dump(examples, fh, indent=2)
    with open(f"results/cr5_explain_shap{suffix}.json", "w") as fh:
        json.dump(shap_out, fh, indent=2)
    meta = {"release": "CR5", "seeds_main": [int(s) for s in seeds_main],
            "seeds_extval": list(range(200, 220)),
            "runtime_seconds": time.time() - t0}
    with open(f"results/cr5_new_meta{suffix}.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
