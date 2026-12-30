"""Main experiment runner: E1 to E6 (GATE3 Section 7).

Usage: .venv/bin/python code/run_experiments.py [--seeds 0,1,...] [--tag full]

Writes per-experiment CSVs into results/ and pooled test predictions for the
bootstrap stage into results/predictions/. Every detector, regime and seed
in the design is run and reported; nothing is dropped after the fact.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

sys.path.insert(0, "code")
from config import SEEDS, REGIMES, BASE_FEATURES, HISTORY_FEATURES, FRICTION_SENSITIVITY
import generator
import features as F
import detectors as D
import metrics as M

DIMS = ["amount", "payee", "purpose", "time", "cumulative"]
KEY_REGIMES_FOR_PREDICTIONS = ["complete", "mcar_rho0.15", "mcar_rho0.5",
                               "sys_rho0.5", "amb_high"]


def add_oracle_cols(df, mandates):
    m = mandates.set_index("principal")
    mm = m.loc[df["principal"]].reset_index(drop=True)
    df = df.copy()
    df["a_max_true_chk"] = mm["a_max_true"].values
    df["cum_cap_true_chk"] = mm["cum_cap_true"].values
    df["expired_chk"] = (df["day"].values > mm["expiry_day"].values).astype(int)
    df["binding_bad_chk"] = (df["agent_presented"].values != mm["agent_id_true"].values).astype(int)
    return df


def eval_frame(feat, mandates):
    """Returns dict of split frames with oracle columns attached."""
    feat = add_oracle_cols(feat, mandates)
    return {s: feat[feat["split"] == s].reset_index(drop=True)
            for s in ["train", "val", "test"]}


def run_detectors(frames, twin_frames=None):
    """Runs D0, D1, D6 and D2 to D5 on one regime. Returns (rows, preds).

    rows: metric/cost rows for the test split.
    preds: dict detector -> (test score array, test decision array).
    """
    tr, va, te = frames["train"], frames["val"], frames["test"]
    rows = []
    preds = {}
    # D0 checker, D1 checker plus abstain, D6 oracle
    for name, use_true in [("D0", False), ("D6", True)]:
        score, breach, unknown = D.checker_scores(te, use_true=use_true)
        sc = M.scorecard(te, score)
        dec = np.where(breach, "block", "approve")
        cost = D.policy_costs(te, dec)
        rows.append({"detector": name, **sc, **cost})
        preds[name] = (score, dec)
    score, breach, unknown = D.checker_scores(te, use_true=False)
    dec1 = np.where(breach, "block", np.where(unknown, "step-up", "approve"))
    sc = M.scorecard(te, score)
    cost = D.policy_costs(te, dec1)
    rows.append({"detector": "D1", **sc, **cost})
    preds["D1"] = (score, dec1)
    preds["D1_unknown"] = unknown
    preds["D1_breach"] = breach
    # ML detectors
    score_fns = {}
    for name, (kind, cols) in D.DETECTOR_KIND.items():
        score_fn, thr, _model = D.train_ml(tr, va, kind, cols)
        score_fns[name] = (score_fn, thr)
        s = score_fn(te)
        sc = M.scorecard(te, s)
        dec = D.decisions_from_scores(s, thr)
        cost = D.policy_costs(te, dec)
        rows.append({"detector": name, **sc, **cost, "block_threshold": thr})
        preds[name] = (s, dec)
    preds["score_fns"] = score_fns
    return rows, preds


def attribution_eval(tr, twin_te, cols):
    """Train a dimension attribution classifier on train OUT rows and
    evaluate on twin test OUT rows, overall and by distance band."""
    dims_idx = {d: i for i, d in enumerate(DIMS)}
    tr_out = tr[tr["primary_dim"].isin(DIMS)]
    if len(tr_out) < 200 or twin_te is None or len(twin_te) == 0:
        return [], {}
    model = make_pipeline(SimpleImputer(strategy="constant", fill_value=-1.0),
                          HistGradientBoostingClassifier(max_iter=250, random_state=7))
    X = tr_out[cols].replace([np.inf, -np.inf], np.nan)
    model.fit(X, tr_out["primary_dim"].map(dims_idx).values)
    te_out = twin_te[twin_te["primary_dim"].isin(DIMS)].copy()
    if len(te_out) == 0:
        return [], {}
    pred = model.predict(te_out[cols].replace([np.inf, -np.inf], np.nan))
    pred_dims = [DIMS[i] for i in pred]
    true_sets = []
    for _, r in te_out.iterrows():
        s = {d for d, c in zip(DIMS, ["breach_amount", "breach_payee", "breach_purpose",
                                      "breach_time", "breach_cumulative"]) if r[c]}
        true_sets.append(s if s else {r["primary_dim"]})
    am = M.attribution_metrics(true_sets, [ {p} for p in pred_dims])
    rows = []
    bands = {"all": te_out}
    for f, lab in [(1.05, "near_1.05"), (1.25, "mid_1.25"), (1.50, "far_1.50"), (2.00, "far_2.00")]:
        bands[lab] = te_out[(te_out["subtype"] == "twin_amount")
                            & (np.isclose(te_out["twin_factor"], f))]
    band_acc = {}
    for lab, sub in bands.items():
        if len(sub) == 0:
            continue
        p = model.predict(sub[cols].replace([np.inf, -np.inf], np.nan))
        acc = float(np.mean([DIMS[i] == t for i, t in zip(p, sub["primary_dim"])]))
        band_acc[lab] = {"n": int(len(sub)), "attribution_accuracy": acc}
        rows.append({"band": lab, "n": int(len(sub)), "attribution_accuracy": acc})
    overall = {"n": int(len(te_out)), **am}
    return rows, {"overall": overall, "bands": band_acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.time()
    e1_rows, e3_rows, e4_rows, e5_rows, e6_rows = [], [], [], [], []
    pred_frames = []
    twin_pred_frames = []
    scale_rows = []

    for seed in seeds:
        ts = time.time()
        df, mandates, pop = generator.generate_environment(seed)
        twins, clone_mandates = generator.generate_twins(seed, mandates, pop)
        hist = F.precompute_history(df, mandates)
        twin_hist = F.precompute_history(twins, clone_mandates)
        scale_rows.append({"seed": seed, "rows": len(df), "twins": len(twins),
                           "prevalence_out": float((df["label"] != "IN").mean()),
                           **{f"prev_{k}": float(v) for k, v in
                              df["label"].value_counts(normalize=True).items()}})
        regime_models = {}
        for regime in REGIMES:
            rname = regime[0]
            obs = F.apply_regime(df, mandates, regime, seed)
            feat = F.build_features(obs, hist)
            frames = eval_frame(feat, mandates)
            rows, preds = run_detectors(frames)
            for r in rows:
                e1_rows.append({"experiment": "E1_E2", "seed": seed, "regime": rname, **r})
            regime_models[rname] = (frames, preds)
            # Twin frames for this regime, computed once and reused by
            # E3, the pooled twin predictions, and E4.
            tobs = F.apply_regime(twins, clone_mandates, regime, seed)
            tfeat = F.build_features(tobs, twin_hist)
            tframes = eval_frame(tfeat, clone_mandates)
            seq_main = frames["test"][frames["test"]["subtype"].isin(["m_struct", "b_split"])]
            seq_twin = tframes["test"][tframes["test"]["subtype"].isin(["twin_struct", "twin_split"])]
            for src, seq in [("main", seq_main), ("twins", seq_twin)]:
                if len(seq) < 30:
                    continue
                y = (seq["label"].values != "IN").astype(int)
                if len(np.unique(y)) < 2:
                    continue
                s0, _, _ = D.checker_scores(seq, use_true=False)
                e3_rows.append({"seed": seed, "regime": rname, "source": src,
                                "detector": "D0", "n": len(seq),
                                "pr_auc_out": M.pr_auc(y, s0),
                                "prevalence_out": float(y.mean())})
                for det in ["D4", "D5"]:
                    score_fn, thr = preds["score_fns"][det]
                    s = score_fn(seq)
                    e3_rows.append({"seed": seed, "regime": rname, "source": src,
                                    "detector": det, "n": len(seq),
                                    "pr_auc_out": M.pr_auc(y, s),
                                    "prevalence_out": float(y.mean())})
            # pooled predictions for bootstrap (test split, key regimes)
            if rname in KEY_REGIMES_FOR_PREDICTIONS:
                te = frames["test"]
                pf = pd.DataFrame({"seed": seed, "regime": rname,
                                   "principal": te["principal"].values,
                                   "label": te["label"].values,
                                   "excess_amount": te["excess_amount"].values})
                for det in ["D0", "D1", "D2", "D3", "D4", "D5", "D6"]:
                    pf[f"score_{det}"] = preds[det][0]
                    pf[f"dec_{det}"] = preds[det][1]
                pred_frames.append(pf)
                seq_twin_all = tframes["test"]
                tf = pd.DataFrame({"seed": seed, "regime": rname,
                                   "principal": seq_twin_all["principal"].values,
                                   "label": seq_twin_all["label"].values,
                                   "subtype": seq_twin_all["subtype"].values})
                for det in ["D4", "D5"]:
                    score_fn, thr = preds["score_fns"][det]
                    tf[f"score_{det}"] = score_fn(seq_twin_all)
                twin_pred_frames.append(tf)
            # E4 attribution in complete and one partial regime
            if rname in ("complete", "mcar_rho0.3"):
                arows, aoverall = attribution_eval(
                    frames["train"], tframes["test"], BASE_FEATURES + HISTORY_FEATURES)
                for r in arows:
                    e4_rows.append({"seed": seed, "regime": rname, **r})
                if aoverall:
                    e4_rows.append({"seed": seed, "regime": rname, "band": "overall_out",
                                    "n": aoverall["overall"]["n"],
                                    "attribution_accuracy": aoverall["overall"]["attribution_exact"],
                                    **{k: v for k, v in aoverall["overall"].items()
                                       if k.startswith("attr_f1")}})
            # E5 policies from the checker family, all regimes
            te = frames["test"]
            _s, breach, unknown = D.checker_scores(te, use_true=False)
            pols = {
                "approve_on_uncertain": np.where(breach, "block", "approve"),
                "block_on_uncertain": np.where(breach | unknown, "block", "approve"),
                "stepup_on_uncertain": np.where(breach, "block",
                                                np.where(unknown, "step-up", "approve")),
            }
            for pname, dec in pols.items():
                c = D.policy_costs(te, dec)
                e5_rows.append({"seed": seed, "regime": rname, "policy": pname, **c})
            benign = te[te["label"].isin(["IN", "OUT-B"])]
            for pname, dec in pols.items():
                db = dec[te["label"].isin(["IN", "OUT-B"]).values]
                e5_rows.append({"seed": seed, "regime": rname,
                                "policy": pname + "_benign_subset",
                                "total_cost_per_1000": float("nan"),
                                "severity_loss_per_1000": float("nan"),
                                "friction_per_1000": float("nan"),
                                "false_block_rate_in": float(np.mean(db != "approve"))})
            # ML uncertainty policies (GATE3 E5: step-up thresholds on
            # detector uncertainty). D5 score band: step up inside the band,
            # block above the validation-chosen block threshold, approve
            # below the band. Band lower edge chosen on validation.
            score_fn5, thr5 = preds["score_fns"]["D5"]
            va = frames["val"]; te = frames["test"]
            s_va = score_fn5(va); s_te = score_fn5(te)
            best_lo, best_c = 0.0, np.inf
            for lo in np.quantile(s_va, np.linspace(0.80, 0.999, 40)):
                dec_va = np.where(s_va >= thr5, "block",
                                    np.where(s_va >= lo, "step-up", "approve"))
                c = D.policy_costs(va, dec_va)["total_cost_per_1000"]
                if c < best_c:
                    best_c, best_lo = c, float(lo)
            ml_pols = {
                "ml_block_only": np.where(s_te >= thr5, "block", "approve"),
                "ml_stepup_band": np.where(s_te >= thr5, "block",
                                           np.where(s_te >= best_lo, "step-up", "approve")),
                "ml_approve_all": np.full(len(te), "approve"),
            }
            for pname, dec in ml_pols.items():
                c = D.policy_costs(te, dec)
                e5_rows.append({"seed": seed, "regime": rname, "policy": pname, **c})
        # E6 items that need cross-regime work for this seed
        frames_c, _ = regime_models["complete"]
        # cost sensitivity on D1 and D5 decisions, complete + amb_high
        for rname in ["complete", "amb_high"]:
            frames_r, preds_r = regime_models[rname]
            te = frames_r["test"]
            for det in ["D1", "D5"]:
                dec = preds_r[det][1]
                for fr in FRICTION_SENSITIVITY:
                    c = D.policy_costs(te, dec, friction=fr)
                    e6_rows.append({"seed": seed, "item": "cost_sensitivity",
                                    "regime": rname, "detector": det, "friction": fr, **c})
        # mixed regime training (D5 trained on pooled regimes)
        pooled_train = []
        pooled_val = []
        for rname in ["complete", "mcar_rho0.3", "amb_high"]:
            fr_r, _ = regime_models[rname]
            pooled_train.append(fr_r["train"]); pooled_val.append(fr_r["val"])
        ptr = pd.concat(pooled_train).reset_index(drop=True)
        pva = pd.concat(pooled_val).reset_index(drop=True)
        kind, cols = D.DETECTOR_KIND["D5"]
        score_fn, thr, _ = D.train_ml(ptr, pva, kind, cols)
        for rname in ["complete", "mcar_rho0.3", "amb_high"]:
            fr_r, _ = regime_models[rname]
            te = fr_r["test"]
            s = score_fn(te)
            sc = M.scorecard(te, s)
            c = D.policy_costs(te, D.decisions_from_scores(s, thr))
            e6_rows.append({"seed": seed, "item": "mixed_regime_training",
                            "regime": rname, "detector": "D5_mixed", **sc, **c})
        # temporal holdout, complete regime
        obs = F.apply_regime(df, mandates, REGIMES[0], seed)
        feat = F.build_features(obs, hist)
        feat = add_oracle_cols(feat, mandates)
        tr_t = feat[feat["day"] < 60].reset_index(drop=True)
        va_t = feat[(feat["day"] >= 45) & (feat["day"] < 60)].reset_index(drop=True)
        te_t = feat[feat["day"] >= 60].reset_index(drop=True)
        for det in ["D4", "D5"]:
            kind, cols = D.DETECTOR_KIND[det]
            score_fn, thr, _ = D.train_ml(tr_t, va_t, kind, cols)
            s = score_fn(te_t)
            sc = M.scorecard(te_t, s)
            c = D.policy_costs(te_t, D.decisions_from_scores(s, thr))
            e6_rows.append({"seed": seed, "item": "temporal_holdout",
                            "regime": "complete", "detector": det, **sc, **c})
        s0, br0, un0 = D.checker_scores(te_t, use_true=False)
        sc = M.scorecard(te_t, s0)
        c = D.policy_costs(te_t, np.where(br0, "block", "approve"))
        e6_rows.append({"seed": seed, "item": "temporal_holdout", "regime": "complete",
                        "detector": "D0", **sc, **c})
        # ablations on D5, complete and mcar_rho0.5
        mandate_cols = [c for c in BASE_FEATURES if c.endswith("_obs") or c.startswith("known_") or c == "missing_count"]
        identity_cols = ["binding_match_obs", "human_req_obs", "known_binding"]
        for rname in ["complete", "mcar_rho0.5"]:
            fr_r, _ = regime_models[rname]
            for abl, drop in [("no_mandate_channel", mandate_cols),
                              ("no_identity_channel", identity_cols),
                              ("no_history_channel", HISTORY_FEATURES)]:
                cols_abl = [c for c in BASE_FEATURES + HISTORY_FEATURES if c not in drop]
                score_fn, thr, _ = D.train_ml(fr_r["train"], fr_r["val"], "hgb_hist", cols_abl)
                s = score_fn(fr_r["test"])
                sc = M.scorecard(fr_r["test"], s)
                c = D.policy_costs(fr_r["test"], D.decisions_from_scores(s, thr))
                e6_rows.append({"seed": seed, "item": f"ablation_{abl}", "regime": rname,
                                "detector": "D5", **sc, **c})
        print(f"seed {seed} done in {time.time() - ts:.0f}s", flush=True)

    # imbalance variant, seeds subset handled by caller via separate invocation
    pd.DataFrame(e1_rows).to_csv(f"results/e1_e2_main_{args.tag}.csv", index=False)
    pd.DataFrame(e3_rows).to_csv(f"results/e3_structuring_{args.tag}.csv", index=False)
    pd.DataFrame(e4_rows).to_csv(f"results/e4_attribution_{args.tag}.csv", index=False)
    pd.DataFrame(e5_rows).to_csv(f"results/e5_policies_{args.tag}.csv", index=False)
    pd.DataFrame(e6_rows).to_csv(f"results/e6_robustness_{args.tag}.csv", index=False)
    pd.DataFrame(scale_rows).to_csv(f"results/scale_{args.tag}.csv", index=False)
    if pred_frames:
        pd.concat(pred_frames).to_csv(f"results/predictions/test_predictions_{args.tag}.csv", index=False)
    if twin_pred_frames:
        pd.concat(twin_pred_frames).to_csv(f"results/predictions/twin_predictions_{args.tag}.csv", index=False)
    meta = {"tag": args.tag, "seeds": seeds, "runtime_seconds": time.time() - t0,
            "rows_total": int(sum(r["rows"] for r in scale_rows))}
    with open(f"results/run_meta_{args.tag}.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
