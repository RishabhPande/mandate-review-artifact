"""Round 6 derivations, all from frozen CR5 outputs. No new experiment runs.

1. Cross-tabulation of checker outcome x policy action x true scope, with
   counts and approval loss, from the frozen per-row predictions
   (amb_high: evidence wrong; mcar_rho0.5: unresolved approvals split by
   true scope).
2. H5 grid margins against each comparator separately (vs block-only,
   vs approve-only, vs both), recomputed from the frozen predictions with
   the release's own pricing (round5_costs.price); the recomputation is
   validated against the frozen cr5_h5_grid.csv margins.
3. TOST equivalence at the earlier 25-unit margin, from the summary
   statistics frozen in results/cr5_tost.json.
4. Paired interval for the second-generator semantic edge (Appendix P),
   from results/cr5_extval.csv.
5. Seed-count audit of every frozen suite file behind a printed table.

Outputs: results/round6_derivations.json,
         results/round6_crosstab_amb_high.csv,
         results/round6_crosstab_mcar_rho0.5.csv,
         results/round6_h5_comparators.csv
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

R = "results"
out = {}


def approve_loss(label, excess):
    return np.where(label == "OUT-B", 0.1 * excess,
                    np.where(label != "IN", excess, 0.0))


def outcome_of(z):
    breach, unknown = z["breach"], z["unknown"]
    return np.where(breach, "verified_fail",
                    np.where(unknown, "unresolved", "verified_pass"))


def crosstab(regime, policies):
    z = np.load(f"{R}/cr5_predictions_{regime}.npz", allow_pickle=True)
    lab = z["label"]
    exc = z["excess"]
    oc = outcome_of(z)
    scope = np.where(lab == "IN", "IN", "OUT")
    loss = approve_loss(lab, exc)
    n = len(lab)
    rows = []
    for o in ["verified_pass", "verified_fail", "unresolved"]:
        for s in ["IN", "OUT"]:
            m = (oc == o) & (scope == s)
            row = {"regime": regime, "checker_outcome": o, "true_scope": s,
                   "count_per_1000": float(m.sum() / n * 1000)}
            for p in policies:
                dec = z[f"dec_{p}"]
                for a in ["approve", "block", "step-up"]:
                    row[f"{p}_{a}_share"] = float(
                        np.mean(dec[m] == a)) if m.any() else 0.0
                row[f"{p}_approval_loss_per_1000"] = float(
                    loss[m & (dec == "approve")].sum() / n * 1000)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f"{R}/round6_crosstab_{regime}.csv", index=False)
    return df, z


amb, zamb = crosstab("amb_high", ["D1", "HYB_ML_B", "HYB_SEM_UNRES", "ML_ONLY"])
out["amb_high_seeds"] = int(len(np.unique(zamb["seed"])))
out["amb_high_rows"] = int(len(zamb["label"]))
mcar, zmcar = crosstab("mcar_rho0.5", ["D1", "HYB_ML_B", "ML_ONLY"])
out["mcar_rho0.5_seeds"] = int(len(np.unique(zmcar["seed"])))

# Headline wrongly-approved / wrongly-declined cells, amb_high
def cell(df, o, s):
    return df[(df.checker_outcome == o) & (df.true_scope == s)].iloc[0]

vp_out = cell(amb, "verified_pass", "OUT")
vf_in = cell(amb, "verified_fail", "IN")
out["amb_wrongly_approved"] = {
    "count_per_1000": vp_out["count_per_1000"],
    "loss_HYB_ML_B": vp_out["HYB_ML_B_approval_loss_per_1000"],
    "loss_HYB_SEM_UNRES": vp_out["HYB_SEM_UNRES_approval_loss_per_1000"],
    "loss_ML_ONLY": vp_out["ML_ONLY_approval_loss_per_1000"],
    "loss_D1": vp_out["D1_approval_loss_per_1000"],
}
out["amb_manufactured_breach"] = {
    "count_per_1000": vf_in["count_per_1000"],
    "share_of_IN": float(vf_in["count_per_1000"] /
                         amb[amb.true_scope == "IN"]["count_per_1000"].sum()),
}
# unresolved approvals split by scope, mcar_rho0.5
for pol in ["HYB_ML_B", "ML_ONLY"]:
    ui = cell(mcar, "unresolved", "IN")
    uo = cell(mcar, "unresolved", "OUT")
    out[f"mcar_unresolved_approvals_{pol}"] = {
        "IN_count_per_1000": ui["count_per_1000"] * ui[f"{pol}_approve_share"],
        "OUT_count_per_1000": uo["count_per_1000"] * uo[f"{pol}_approve_share"],
        "OUT_loss_per_1000": uo[f"{pol}_approval_loss_per_1000"],
        "total_share_of_all": float(
            (ui["count_per_1000"] * ui[f"{pol}_approve_share"] +
             uo["count_per_1000"] * uo[f"{pol}_approve_share"]) / 1000),
    }

# ---- H5 grid, margins against each comparator separately ----
import sys
sys.path.insert(0, "code")
from round5_costs import price  # noqa: E402

SUCCESS = [0.50, 0.75, 0.90, 1.00]
F_BLOCKS = [5.0, 15.0, 25.0, 50.0]
F_STEPS = [1.0, 5.0, 15.0]
rows = []
for regime in ["complete", "mcar_rho0.15", "mcar_rho0.5", "sys_rho0.5",
               "amb_high"]:
    z = np.load(f"{R}/cr5_predictions_{regime}.npz", allow_pickle=True)
    for seed in sorted(np.unique(z["seed"])):
        m = z["seed"] == seed
        lab, exc = z["label"][m], z["excess"][m]
        breach, unknown, rel = z["breach"][m], z["unknown"][m], z["rel_mask"][m]
        unc = unknown & ~breach
        sel = unc & rel
        fams = {
            "checker_blanket": (
                np.where(breach, "block", np.where(unc, "step-up", "approve")),
                np.where(breach | unc, "block", "approve"),
                np.where(breach, "block", "approve")),
            "checker_selective": (
                np.where(breach, "block", np.where(sel, "step-up", "approve")),
                np.where(breach | sel, "block", "approve"),
                np.where(breach, "block", "approve")),
            "ml_band": (z["dec_ML_BAND"][m], z["dec_D5"][m], z["dec_D5"][m]),
        }
        for fam, (d_step, d_block, d_appr) in fams.items():
            for succ in SUCCESS:
                resid = 1.0 - succ
                for fb in F_BLOCKS:
                    for fs in F_STEPS:
                        if fb < fs:
                            continue
                        kw = dict(f_block=fb, f_step=fs, residual=resid)
                        c_step = float(price(lab, exc, d_step, **kw).sum()
                                       / len(lab) * 1000)
                        c_block = float(price(lab, exc, d_block, **kw).sum()
                                        / len(lab) * 1000)
                        c_appr = float(price(lab, exc, d_appr, **kw).sum()
                                       / len(lab) * 1000)
                        rows.append({
                            "seed": int(seed), "regime": regime, "family": fam,
                            "success": succ, "f_block": fb, "f_step": fs,
                            "margin_vs_block": c_block - c_step,
                            "margin_vs_approve": c_appr - c_step,
                            "margin_vs_best": min(c_block, c_appr) - c_step})
g6 = pd.DataFrame(rows)
g6.to_csv(f"{R}/round6_h5_comparators.csv", index=False)

frozen = pd.read_csv(f"{R}/cr5_h5_grid.csv")
mg = g6.merge(frozen, on=["seed", "regime", "family", "success",
                           "f_block", "f_step"], how="inner")
out["h5_recompute_validation"] = {
    "cells_compared": int(len(mg)),
    "max_abs_margin_diff": float(
        (mg["margin_vs_best"] - mg["stepup_margin"]).abs().max()),
}
piv = (g6.groupby(["regime", "family", "success", "f_block", "f_step"])[
    ["margin_vs_block", "margin_vs_approve", "margin_vs_best"]].mean()
    .reset_index())
shares = {}
for (reg, fam), sub in piv.groupby(["regime", "family"]):
    shares[f"{reg}.{fam}"] = {
        "n_cells": int(len(sub)),
        "share_vs_block": float((sub.margin_vs_block > 0).mean()),
        "share_vs_approve": float((sub.margin_vs_approve > 0).mean()),
        "share_vs_both": float((sub.margin_vs_best > 0).mean()),
        "best_margin_vs_both": float(sub.margin_vs_best.max()),
    }
out["h5_comparator_shares"] = shares

# ---- TOST at the earlier margin of 25 ----
tj = json.load(open(f"{R}/cr5_tost.json"))
tost25 = {}
for k, v in tj.items():
    se = v["sd"] / np.sqrt(v["n"])
    for margin in [25.0, 50.0]:
        t1 = (v["mean_diff"] + margin) / se
        t2 = (margin - v["mean_diff"]) / se
        p = max(stats.t.cdf(-t1, v["n"] - 1), stats.t.cdf(-t2, v["n"] - 1))
        tost25[f"{k}@{margin}"] = {"p": float(p), "equivalent": bool(p < 0.05)}
out["tost_margins"] = tost25

# ---- Second-generator paired interval (Appendix P) ----
e = pd.read_csv(f"{R}/cr5_extval.csv")
p = e[e.regime == "amb_high"].pivot_table(
    index="seed", columns="detector", values="total_cost_per_1000")
diff = p["HYB_SEM_UNRES"] - p["ML_ONLY"]
n = len(diff)
se = diff.std(ddof=1) / np.sqrt(n)
tc = stats.t.ppf(0.975, n - 1)
out["extval_sem_edge"] = {
    "n": int(n), "mean_diff": float(diff.mean()),
    "sd_diff": float(diff.std(ddof=1)),
    "ci95": [float(diff.mean() - tc * se), float(diff.mean() + tc * se)],
    "seeds_negative": int((diff < 0).sum()),
    "level_SEM": float(p["HYB_SEM_UNRES"].mean()),
    "level_ML": float(p["ML_ONLY"].mean()),
    "level_HYB_ML_B": float(p["HYB_ML_B"].mean()),
}

# ---- Seed audit ----
audit = {}
for f in ["cr5_e1_scorecards", "cr5_dose", "cr5_hybrid", "cr5_composition",
          "cr5_crosstabs", "cr5_decision_counts", "cr5_h5_grid",
          "cr5_calibration", "cr5_field_ablation_checker",
          "cr5_field_ablation_d5", "cr5_cost_sweep", "cr5_realsoe",
          "cr5_extval", "cr5_adaptive", "cr5_adaptive_seq", "cr5_cumwindows",
          "cr5_mnar", "cr5_channel", "cr5_signal", "cr5_sellabels",
          "cr5_explain_perm", "e4_attribution_full", "e5_policies_full"]:
    try:
        s = pd.read_csv(f"{R}/{f}.csv", usecols=["seed"])["seed"]
        audit[f] = {"n_seeds": int(s.nunique()), "min": int(s.min()),
                    "max": int(s.max())}
    except Exception as ex:
        audit[f] = {"error": str(ex)}
out["seed_audit"] = audit

with open(f"{R}/round6_derivations.json", "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))
