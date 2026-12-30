"""Round 5 cost analyses (canonical release CR5).

Three computations, all from the frozen per-regime predictions saved by
round5_headline.py (merged by round5_merge.py):

1. Cost-assumption sweep under the corrected split pricing (declines of
   in-scope rows priced at f_block, step-ups of any row at f_step).
2. The corrected H5 grid (review item 1): step-up margins for the
   checker family (blanket and selective triggers) and for the learned
   score band, over intervention success x decline friction x step-up
   friction, with declines priced at or above step-ups. Margins are
   computed per seed from frozen decisions; only the prices vary.
3. TOST equivalence tests (review item 5c) for the two headline
   near-ties, replacing the post-hoc materiality margin. The margin is
   50 cost units per 1,000 transactions, justified from the cost
   structure: it is the step-up friction of a one-percentage-point
   capacity tranche (0.01 x f_step 5 x 1,000), the smallest capacity
   increment at which the policies in this paper are quoted.

Outputs: results/cr5_cost_sweep.csv, results/cr5_h5_grid.csv,
results/cr5_tost.json
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "code")
from round2_experiments import policy_decisions


def load_pred(regime, seed):
    try:
        z = np.load(f"results/cr5_predictions_{regime}.npz", allow_pickle=True)
    except FileNotFoundError:
        return None
    m = z["seed"] == seed
    if not m.any():
        return None
    return {k: z[k][m] for k in z.files}


def price(label, excess, dec, f_block, f_step, benign=0.10, residual=0.25):
    """Per-row cost under the corrected split pricing."""
    base = np.where(label == "OUT-B", benign * excess,
                    np.where(label != "IN", excess, 0.0))
    per = np.where(dec == "approve", base,
                   np.where(dec == "step-up", residual * base, 0.0))
    per = per + np.where((label == "IN") & (dec == "block"), f_block, 0.0)
    per = per + np.where(dec == "step-up", f_step, 0.0)
    return per


def cost1000(label, excess, dec, **kw):
    return float(price(label, excess, dec, **kw).sum() / len(label) * 1000.0)


GRID = {
    "base": dict(f_block=15.0, f_step=5.0, benign=0.10, residual=0.25),
    "friction_low": dict(f_block=1.0, f_step=1.0, benign=0.10, residual=0.25),
    "friction_high": dict(f_block=25.0, f_step=25.0, benign=0.10, residual=0.25),
    "decline_expensive": dict(f_block=25.0, f_step=5.0, benign=0.10, residual=0.25),
    "decline_very_expensive": dict(f_block=50.0, f_step=5.0, benign=0.10, residual=0.25),
    "stepup_expensive": dict(f_block=25.0, f_step=15.0, benign=0.10, residual=0.25),
    "benign_x5": dict(f_block=15.0, f_step=5.0, benign=0.50, residual=0.25),
    "benign_x0": dict(f_block=15.0, f_step=5.0, benign=0.00, residual=0.25),
    "residual_high": dict(f_block=15.0, f_step=5.0, benign=0.10, residual=0.50),
    "residual_zero": dict(f_block=15.0, f_step=5.0, benign=0.10, residual=0.00),
    "ops_free": dict(f_block=0.0, f_step=0.0, benign=0.10, residual=0.25),
}


def sweep():
    rows = []
    for regime in ["complete", "mcar_rho0.5", "amb_high"]:
        for seed in range(30):
            z = load_pred(regime, seed)
            if z is None:
                continue
            frame = pd.DataFrame({"label": z["label"],
                                  "excess_amount": z["excess"]})
            breach, unknown = z["breach"], z["unknown"]
            sem_only = z["sem_only"]
            score, thr = z["s5"], float(z["thr5"][0])
            k5 = int(round(0.05 * len(frame)))
            decs, _, _ = policy_decisions(breach, unknown, sem_only, score, thr, k5)
            decs["D5"] = z["dec_D5"]
            decs["D1_SEL"] = z["dec_D1_SEL"]
            for gname, w in GRID.items():
                for pname, dec in decs.items():
                    rows.append({"seed": seed, "regime": regime, "grid": gname,
                                 "policy": pname,
                                 "total_cost_per_1000": cost1000(
                                     frame["label"].values,
                                     frame["excess_amount"].values, dec, **w)})
    pd.DataFrame(rows).to_csv("results/cr5_cost_sweep.csv", index=False)
    print("cost sweep rows:", len(rows))


SUCCESS = [0.50, 0.75, 0.90, 1.00]
F_BLOCKS = [5.0, 15.0, 25.0, 50.0]
F_STEPS = [1.0, 5.0, 15.0]


def h5_grid():
    rows = []
    for regime in ["complete", "mcar_rho0.15", "mcar_rho0.5", "sys_rho0.5",
                   "amb_high"]:
        for seed in range(30):
            z = load_pred(regime, seed)
            if z is None:
                continue
            lab, exc = z["label"], z["excess"]
            breach, unknown, rel = z["breach"], z["unknown"], z["rel_mask"]
            unc = unknown & ~breach
            sel = unc & rel
            fams = {}
            fams["checker_blanket"] = (
                np.where(breach, "block", np.where(unc, "step-up", "approve")),
                np.where(breach | unc, "block", "approve"),
                np.where(breach, "block", "approve"),
                float(np.mean(unc)))
            fams["checker_selective"] = (
                np.where(breach, "block", np.where(sel, "step-up", "approve")),
                np.where(breach | sel, "block", "approve"),
                np.where(breach, "block", "approve"),
                float(np.mean(sel)))
            fams["ml_band"] = (z["dec_ML_BAND"], z["dec_D5"], z["dec_D5"],
                               float(np.mean(z["dec_ML_BAND"] == "step-up")))
            for fam, (d_step, d_block, d_appr, pool_share) in fams.items():
                for succ in SUCCESS:
                    resid = 1.0 - succ
                    for fb in F_BLOCKS:
                        for fs in F_STEPS:
                            if fb < fs:
                                continue
                            c_step = cost1000(lab, exc, d_step, f_block=fb,
                                              f_step=fs, residual=resid)
                            c_block = cost1000(lab, exc, d_block, f_block=fb,
                                               f_step=fs, residual=resid)
                            c_appr = cost1000(lab, exc, d_appr, f_block=fb,
                                              f_step=fs, residual=resid)
                            rows.append({
                                "seed": seed, "regime": regime, "family": fam,
                                "success": succ, "f_block": fb, "f_step": fs,
                                "stepup_cost": c_step,
                                "best_alternative_cost": min(c_block, c_appr),
                                "stepup_margin": min(c_block, c_appr) - c_step,
                                "pool_share": pool_share})
    df = pd.DataFrame(rows)
    df.to_csv("results/cr5_h5_grid.csv", index=False)
    print("h5 grid rows:", len(df))


TOST_MARGIN = 50.0


def tost(diffs, margin=TOST_MARGIN):
    d = np.asarray(diffs, float)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    t1 = (d.mean() + margin) / se
    t2 = (margin - d.mean()) / se
    p = max(stats.t.cdf(-t1, n - 1), stats.t.cdf(-t2, n - 1))
    return {"n": int(n), "mean_diff": float(d.mean()),
            "sd": float(d.std(ddof=1)),
            "ci95": [float(d.mean() - stats.t.ppf(0.975, n - 1) * se),
                     float(d.mean() + stats.t.ppf(0.975, n - 1) * se)],
            "margin": margin, "tost_p": float(p),
            "equivalent": bool(p < 0.05)}


def tost_all():
    out = {}
    for regime, pa, pb in [("mcar_rho0.5", "HYB_ML_B", "ML_ONLY"),
                           ("amb_high", "HYB_SEM_UNRES", "ML_ONLY")]:
        diffs = []
        for seed in range(30):
            z = load_pred(regime, seed)
            if z is None:
                continue
            lab, exc = z["label"], z["excess"]
            ca = price(lab, exc, z[f"dec_{pa}"], 15.0, 5.0).sum()
            cb = price(lab, exc, z[f"dec_{pb}"], 15.0, 5.0).sum()
            diffs.append(float((ca - cb) / len(lab) * 1000.0))
        out[f"{regime}:{pa}-{pb}"] = tost(diffs)
    with open("results/cr5_tost.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    sweep()
    h5_grid()
    tost_all()
