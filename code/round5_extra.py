"""Round 5 additional experiments (canonical release CR5).

F. MNAR and channel missingness (review item 4). The main design's
   missingness is independent of intent. Here the per-principal masking
   probability is coupled to the principal's malicious-traffic share
   (MNAR: missingness depends on the unobserved intent composition), and
   a channel regime models selective disclosure: half of principals
   arrive through a channel that never discloses the payee and category
   fields to the issuer.
G. Signal-strength sweep (review item 3). The behavioural separability
   of structuring is swept by blending structuring part amounts toward
   benign split-purchase amounts; hybrid and model-only costs are
   tracked across the axis.
H. Selective labels (review, important). A bounded production-training
   simulation: labels are observed only for rows a legacy checker
   policy would have intervened on, plus a 5 percent audit sample of
   approved rows; the triage model trained on that censored set is
   compared with the fully labelled model.

Outputs: results/cr5_mnar.csv, results/cr5_signal.csv,
results/cr5_sellabels.csv, results/cr5_extra_meta.json
"""
import json
import sys
import time
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
from config import (REGIMES, BASE_FEATURES, HISTORY_FEATURES, MANDATE_FIELDS,
                    SYSTEMATIC_MULT)
import generator as G
import features as F
import detectors as D
import metrics as M
from run_experiments import eval_frame
from revision_experiments import costs, topk_mask
from round2_experiments import policy_decisions, per_dim_breach

ALL_COLS = BASE_FEATURES + HISTORY_FEATURES


def _frame_from_known(df, mandates, known, seed, alpha=0.0, name="custom"):
    """Builds an observed frame from a per-principal known-field dict,
    mirroring features.apply_regime's construction."""
    rng = np.random.default_rng(90_000 + seed * 131 + zlib.crc32(name.encode()) % 10_000)
    m = mandates.set_index("principal")
    mm = m.loc[df["principal"]].reset_index(drop=True)
    out = df.reset_index(drop=True).copy()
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


def apply_mnar(df, mandates, seed, rho, coupling=1.5):
    """Per-principal masking probability coupled to the principal's
    malicious (OUT-M plus NVM) share of generated traffic. Detectors
    never see the share; it parameterises the regime only."""
    rng = np.random.default_rng(55_000 + seed)
    lab = df.groupby("principal")["label"].apply(
        lambda s: float(s.isin(["OUT-M", "NVM"]).mean()))
    mu, sd = lab.mean(), lab.std() if lab.std() > 0 else 1.0
    known = {}
    p_by_p = {}
    for p in mandates["principal"]:
        z = (lab.get(p, mu) - mu) / sd
        pp = float(np.clip(rho * (1.0 + coupling * z), 0.02, 0.95))
        p_by_p[p] = pp
        known[p] = {f: rng.random() >= pp for f in MANDATE_FIELDS}
    realised = float(np.mean(list(p_by_p.values())))
    corr = float(np.corrcoef([p_by_p[p] for p in lab.index], lab.values)[0, 1])
    return _frame_from_known(df, mandates, known, seed, name=f"mnar_rho{rho}"), \
        {"realised_rho": realised, "miss_intent_corr": corr}


def apply_channel(df, mandates, seed, rho=0.30):
    """Selective disclosure by channel: principals on channel B (half,
    assigned by a fixed per-seed draw) never disclose payee_set or
    cat_set; all other fields are MCAR at rho on both channels."""
    rng = np.random.default_rng(66_000 + seed)
    chan_b = {p: rng.random() < 0.5 for p in mandates["principal"]}
    known = {}
    for p in mandates["principal"]:
        d = {f: rng.random() >= rho for f in MANDATE_FIELDS}
        if chan_b[p]:
            d["payee_set"] = False
            d["cat_set"] = False
        known[p] = d
    realised = float(np.mean([np.mean([not v for v in d.values()])
                              for d in known.values()]))
    return _frame_from_known(df, mandates, known, seed, name="channel_rho0.3"), \
        {"realised_rho": realised, "miss_intent_corr": np.nan}


def run_missingness_variant(seeds, kind):
    rows = []
    for seed in seeds:
        df, mandates, pop = G.generate_environment(seed)
        hist = F.precompute_history(df, mandates)
        levels = [0.15, 0.30, 0.50] if kind == "mnar" else [0.30]
        for rho in levels:
            if kind == "mnar":
                obs, meta = apply_mnar(df, mandates, seed, rho)
                rname = f"mnar_rho{rho}"
            else:
                obs, meta = apply_channel(df, mandates, seed, rho)
                rname = "channel_rho0.3"
            feat = F.build_features(obs, hist)
            frames = eval_frame(feat, mandates)
            tr, va, te = frames["train"], frames["val"], frames["test"]
            fn5, thr5, _ = D.train_ml(tr, va, "hgb_hist", ALL_COLS)
            s5 = fn5(te)
            s0, breach, unknown = D.checker_scores(te, use_true=False)
            b = per_dim_breach(te)
            sem_only = (b["payee"] | b["purpose"]) & ~(
                b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"])
            k5 = int(round(0.05 * len(te)))
            decs, _, _ = policy_decisions(breach, unknown, sem_only, s5, thr5, k5)
            for name, sc_, dec in [
                    ("D0", s0, np.where(breach, "block", "approve")),
                    ("D1", s0, decs["D1"]),
                    ("D5", s5, D.decisions_from_scores(s5, thr5)),
                    ("HYB_ML_B", s5, decs["HYB_ML_B"]),
                    ("ML_ONLY", s5, decs["ML_ONLY"])]:
                c = costs(te, dec)
                rows.append({"seed": seed, "regime": rname, "detector": name,
                             "pr_auc_out": M.pr_auc((te["label"].values != "IN").astype(int), sc_),
                             **c, **meta})
        print(f"{kind} seed {seed} done", flush=True)
    return rows


def generate_signal_environment(seed, signal):
    """Structuring amounts blended toward benign split amounts.
    signal = 1 reproduces the original generator; signal = 0 draws the
    structuring part size from the benign split range, removing the
    amount-pattern separability while keeping the cumulative breach."""
    orig_inj = G._inject

    def inj_wrap(rng, m, pop, kind, base_count, target_count, start_idx):
        rows = orig_inj(rng, m, pop, kind, base_count, target_count, start_idx)
        if signal < 1.0:
            idx = [i for i, r in enumerate(rows) if r["subtype"] == "m_struct"]
            if idx:
                a = m["a_max_true"]
                r_b = rng.uniform(0.60, 0.80)
                cur = rows[idx[0]]["amount"] / a
                target = r_b + signal * (cur - r_b)
                f = target / cur if cur > 0 else 1.0
                for i in idx:
                    rows[i]["amount"] = float(rows[i]["amount"] * f)
        return rows

    G._inject = inj_wrap
    try:
        return G.generate_environment(seed)
    finally:
        G._inject = orig_inj


def run_signal(seeds):
    rows = []
    for seed in seeds:
        for signal in [0.0, 0.5, 1.0]:
            df, mandates, pop = generate_signal_environment(seed, signal)
            twins, clone_mandates = G.generate_twins(seed, mandates, pop)
            hist = F.precompute_history(df, mandates)
            twin_hist = F.precompute_history(twins, clone_mandates)
            for regime in [("complete", 0.0, "mcar", 0.0),
                           ("mcar_rho0.3", 0.30, "mcar", 0.0)]:
                rname = regime[0]
                obs = F.apply_regime(df, mandates, regime, seed)
                feat = F.build_features(obs, hist)
                frames = eval_frame(feat, mandates)
                tr, va, te = frames["train"], frames["val"], frames["test"]
                fn5, thr5, _ = D.train_ml(tr, va, "hgb_hist", ALL_COLS)
                fn4, thr4, _ = D.train_ml(tr, va, "hgb", BASE_FEATURES)
                s5, s4 = fn5(te), fn4(te)
                s0, breach, unknown = D.checker_scores(te, use_true=False)
                b = per_dim_breach(te)
                sem_only = (b["payee"] | b["purpose"]) & ~(
                    b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"])
                k5 = int(round(0.05 * len(te)))
                decs, _, _ = policy_decisions(breach, unknown, sem_only, s5, thr5, k5)
                for pname in ["HYB_ML_B", "ML_ONLY"]:
                    c = costs(te, decs[pname])
                    rows.append({"seed": seed, "signal": signal, "regime": rname,
                                 "kind": "policy", "detector": pname, **c,
                                 "pr_auc_out": np.nan})
                # sequence-row detection (main stream and twins)
                tobs = F.apply_regime(twins, clone_mandates, regime, seed)
                tfeat = F.build_features(tobs, twin_hist)
                tframes = eval_frame(tfeat, clone_mandates)
                for src, frame, fns in [
                        ("main", te, {"D4": (fn4, s4), "D5": (fn5, s5)}),
                        ("twins", tframes["test"], None)]:
                    seq = frame[frame["subtype"].isin(["m_struct", "b_split"])]
                    if len(seq) < 30:
                        continue
                    y = (seq["label"].values != "IN").astype(int)
                    if len(np.unique(y)) < 2:
                        continue
                    sc0, _, _ = D.checker_scores(seq, use_true=False)
                    rows.append({"seed": seed, "signal": signal, "regime": rname,
                                 "kind": f"seq_{src}", "detector": "D0",
                                 "pr_auc_out": M.pr_auc(y, sc0),
                                 "total_cost_per_1000": np.nan})
                    for det in ["D4", "D5"]:
                        if fns is not None:
                            s = fns[det][1][frame["subtype"].isin(
                                ["m_struct", "b_split"]).values]
                        else:
                            fn = fn4 if det == "D4" else fn5
                            s = fn(seq)
                        rows.append({"seed": seed, "signal": signal, "regime": rname,
                                     "kind": f"seq_{src}", "detector": det,
                                     "pr_auc_out": M.pr_auc(y, s),
                                     "total_cost_per_1000": np.nan})
        print(f"signal seed {seed} done", flush=True)
    return rows


def run_sellabels(seeds):
    rows = []
    for seed in seeds:
        df, mandates, pop = G.generate_environment(seed)
        hist = F.precompute_history(df, mandates)
        for regime in [("mcar_rho0.3", 0.30, "mcar", 0.0),
                       ("mcar_rho0.5", 0.50, "mcar", 0.0)]:
            rname = regime[0]
            obs = F.apply_regime(df, mandates, regime, seed)
            feat = F.build_features(obs, hist)
            frames = eval_frame(feat, mandates)
            tr, va, te = frames["train"], frames["val"], frames["test"]
            fn_full, thr_full, _ = D.train_ml(tr, va, "hgb_hist", ALL_COLS)
            # censored training set: labels observed for train rows a
            # legacy checker-plus-abstain policy would not have approved
            # (known breach or unresolved), plus a 5 percent audit
            # sample of the approved rows.
            _, br_tr, un_tr = D.checker_scores(tr, use_true=False)
            intervened = br_tr | un_tr
            rng = np.random.default_rng(77_000 + seed)
            audit = (~intervened) & (rng.random(len(tr)) < 0.05)
            keep = intervened | audit
            tr_c = tr[keep].reset_index(drop=True)
            _, br_va, un_va = D.checker_scores(va, use_true=False)
            va_c = va[br_va | un_va].reset_index(drop=True)
            fn_c, thr_c, _ = D.train_ml(tr_c, va_c, "hgb_hist", ALL_COLS)
            s0, breach, unknown = D.checker_scores(te, use_true=False)
            b = per_dim_breach(te)
            sem_only = (b["payee"] | b["purpose"]) & ~(
                b["amount"] | b["cumulative"] | b["time"] | b["expiry"] | b["binding"])
            k5 = int(round(0.05 * len(te)))
            for name, fn, thr in [("full", fn_full, thr_full),
                                  ("selective", fn_c, thr_c)]:
                s = fn(te)
                decs, _, _ = policy_decisions(breach, unknown, sem_only, s, thr, k5)
                c = costs(te, decs["HYB_ML_B"])
                rows.append({"seed": seed, "regime": rname, "training": name,
                             "pr_auc_out": M.pr_auc(
                                 (te["label"].values != "IN").astype(int), s),
                             "labelled_train_rows": int(len(tr)) if name == "full"
                             else int(keep.sum()),
                             "labelled_train_out_share": float(
                                 (tr["label"].values != "IN").mean()) if name == "full"
                             else float((tr_c["label"].values != "IN").mean()),
                             **c})
        print(f"sellabels seed {seed} done", flush=True)
    return rows


def main():
    t0 = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 \
        else list(range(20))
    if mode in ("all", "mnar"):
        pd.DataFrame(run_missingness_variant(seeds, "mnar")).to_csv(
            "results/cr5_mnar.csv", index=False)
    if mode in ("all", "channel"):
        pd.DataFrame(run_missingness_variant(seeds, "channel")).to_csv(
            "results/cr5_channel.csv", index=False)
    if mode in ("all", "signal"):
        s_seeds = seeds[:10]
        pd.DataFrame(run_signal(s_seeds)).to_csv("results/cr5_signal.csv", index=False)
    if mode in ("all", "sellabels"):
        pd.DataFrame(run_sellabels(seeds[:10])).to_csv(
            "results/cr5_sellabels.csv", index=False)
    meta = {"release": "CR5", "mode": mode, "seeds": seeds,
            "runtime_seconds": time.time() - t0}
    with open(f"results/cr5_extra_meta_{mode}.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
