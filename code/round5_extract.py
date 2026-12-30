"""Canonical extraction for release CR5.

Reads every CR5 output file and writes results/cr5_numbers.json: a
machine-readable index of every quantity the round 5 manuscript prints,
each mapped to the file and computation it came from. No number in the
manuscript is transcribed from anywhere else.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

R = "results"
OUT = {}


def rec(key, value):
    OUT[key] = value


def ms(x):
    x = np.asarray(x, float)
    return {"mean": float(np.nanmean(x)), "sd": float(np.nanstd(x, ddof=1)),
            "n": int(np.sum(~np.isnan(x)))}


def load(name):
    return pd.read_csv(f"{R}/{name}")


def paired(a, b):
    d = (a - b).dropna()
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "n": int(n),
            "ci95": [float(d.mean() - stats.t.ppf(0.975, n - 1) * se),
                     float(d.mean() + stats.t.ppf(0.975, n - 1) * se)],
            "dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan}


e1 = load("cr5_e1_scorecards.csv")
for regime in ["complete", "mcar_rho0.3", "mcar_rho0.5", "amb_low", "amb_high"]:
    sub = e1[e1.regime == regime]
    for det, g in sub.groupby("detector"):
        rec(f"e1.{regime}.{det}", {
            "pr_auc": ms(g["pr_auc_out"]), "swl": ms(g["severity_loss_per_1000"]),
            "total": ms(g["total_cost_per_1000"]),
            "fbr": ms(g["false_block_rate_in"]),
            "recall1": ms(g["recall_at_fpr_0.01"])})

dose = load("cr5_dose.csv")
dose_main = dose[~dose.detector.isin(["D5R_residue_pr"])]
piv = dose_main.pivot_table(index=["seed", "regime"], columns="detector",
                            values="swl")
for regime, g in dose_main.groupby("regime"):
    row = {}
    for det, gg in g.groupby("detector"):
        row[det] = ms(gg["swl"])
    rec(f"dose.{regime}", row)
for mech, regs in [("mcar", ["complete", "mcar_rho0.15", "mcar_rho0.3", "mcar_rho0.5"]),
                   ("sys", ["complete", "sys_rho0.15", "sys_rho0.3", "sys_rho0.5"])]:
    adv = pd.DataFrame({r: piv["D1"].xs(r, level="regime")
                        - piv["D5"].xs(r, level="regime") for r in regs})
    mono = adv.apply(lambda row: bool(np.all(np.diff(row.values) >= 0)), axis=1)
    breaks = []
    for seed, row in adv.iterrows():
        v = row.values
        for i in range(len(v) - 1):
            if v[i + 1] < v[i]:
                breaks.append({"seed": int(seed), "step": f"{regs[i]}->{regs[i+1]}",
                               "drop": float(v[i] - v[i + 1]),
                               "d1_from": float(piv["D1"].loc[(seed, regs[i])]),
                               "d1_to": float(piv["D1"].loc[(seed, regs[i + 1])]),
                               "d5_from": float(piv["D5"].loc[(seed, regs[i])]),
                               "d5_to": float(piv["D5"].loc[(seed, regs[i + 1])])})
    slopes = adv.apply(lambda row: float(np.polyfit([0, .15, .3, .5], row.values, 1)[0]),
                       axis=1)
    rec(f"dose.monotonicity.{mech}", {
        "n_mono": int(mono.sum()), "n_seeds": int(len(mono)),
        "breaks": breaks, "slope": ms(slopes.values),
        "advantage": {r: ms(adv[r].values) for r in regs}})
resid = dose[dose.detector == "D5R_residue_pr"]
for regime, g in resid.groupby("regime"):
    rec(f"residue_pr.{regime}", {"D5R": ms(g["swl"]), "D5": ms(g["total_cost"])})

hyb = load("cr5_hybrid.csv")
for (regime, cap), g in hyb.groupby(["regime", "capacity_rate"]):
    row = {}
    for pol, gg in g.groupby("policy"):
        row[pol] = {"total": ms(gg["total_cost_per_1000"]),
                    "swl": ms(gg["severity_loss_per_1000"]),
                    "friction": ms(gg["friction_per_1000"]),
                    "in_block": ms(gg["in_block_rate"]),
                    "in_stepup": ms(gg["in_stepup_rate"])}
    rec(f"hybrid.{regime}.cap{cap}", row)
for regime in ["mcar_rho0.3", "mcar_rho0.5", "sys_rho0.5"]:
    for cap in [0.05, 0.10]:
        p = hyb[(hyb.regime == regime) & (hyb.capacity_rate == cap)].pivot_table(
            index="seed", columns="policy", values="total_cost_per_1000")
        if {"HYB_ML_B", "ML_ONLY", "HYB_ML"}.issubset(p.columns):
            rec(f"hybrid.paired.{regime}.cap{cap}.HYB_ML_B-ML_ONLY",
                paired(p["HYB_ML_B"], p["ML_ONLY"]))
            rec(f"hybrid.paired.{regime}.cap{cap}.HYB_ML-ML_ONLY",
                paired(p["HYB_ML"], p["ML_ONLY"]))
        if "HYB_RESID" in p.columns:
            rec(f"hybrid.paired.{regime}.cap{cap}.HYB_RESID-HYB_ML_B",
                paired(p["HYB_RESID"], p["HYB_ML_B"]))
for regime in ["amb_high", "comb_rho0.3_a0.3", "comb_rho0.5_a0.3"]:
    p = hyb[(hyb.regime == regime) & (hyb.capacity_rate == 0.05)].pivot_table(
        index="seed", columns="policy", values="total_cost_per_1000")
    if {"HYB_SEM_UNRES", "ML_ONLY"}.issubset(p.columns):
        rec(f"hybrid.paired.{regime}.cap0.05.SEM-ML_ONLY",
            paired(p["HYB_SEM_UNRES"], p["ML_ONLY"]))
        rec(f"hybrid.paired.{regime}.cap0.05.SEM-HYB_ML_B",
            paired(p["HYB_SEM_UNRES"], p["HYB_ML_B"]))
for pol in ["HYB_ML_B", "ML_ONLY", "HYB_ML"]:
    g5 = hyb[(hyb.regime == "mcar_rho0.5") & (hyb.capacity_rate == 0.05)
             & (hyb.policy == pol)]
    g10 = hyb[(hyb.regime == "mcar_rho0.5") & (hyb.capacity_rate == 0.10)
              & (hyb.policy == pol)]
    rec(f"capacity_decomp.{pol}", {
        "cap5_total": ms(g5["total_cost_per_1000"]), "cap10_total": ms(g10["total_cost_per_1000"]),
        "cap5_swl": ms(g5["severity_loss_per_1000"]), "cap10_swl": ms(g10["severity_loss_per_1000"]),
        "cap5_fric": ms(g5["friction_per_1000"]), "cap10_fric": ms(g10["friction_per_1000"]),
        "cap5_in_stepup": ms(g5["in_stepup_rate"]), "cap10_in_stepup": ms(g10["in_stepup_rate"])})

comp = load("cr5_composition.csv")
for (regime, pol), g in comp.groupby(["regime", "policy"]):
    rec(f"composition.{regime}.{pol}", {
        c: ms(g[c]) for c in ["share_approved_without_verified",
                              "breach_loss_unverified_approvals_per_1000",
                              "in_decline_rate", "in_stepup_rate",
                              "total_cost_per_1000"]})
ct = load("cr5_crosstabs.csv")
ctab = {}
for (pol, outcome, dec), g in ct.groupby(["policy", "checker_outcome", "decision"]):
    ctab.setdefault(pol, {}).setdefault(outcome, {})[dec] = ms(g["share_of_outcome"])
rec("crosstabs.mcar_rho0.5", ctab)

cal = load("cr5_calibration.csv")
summ = cal[cal.kind == "summary"]
for regime, g in summ.groupby("regime"):
    rec(f"calibration.{regime}", {"brier": ms(g["brier"]), "ece": ms(g["ece"])})

fa = load("cr5_field_ablation_checker.csv")
base = fa[fa.field == "none_masked"].set_index("seed")
for field, g in fa[fa.field != "none_masked"].groupby("field"):
    gg = g.set_index("seed")
    rec(f"field_ablation.checker.{field}", {
        "pr_drop": float((base["pr_auc_out"] - gg["pr_auc_out"]).mean()),
        "cost_increase": float((gg["total_cost_per_1000"]
                                - base["total_cost_per_1000"]).mean())})
fad = load("cr5_field_ablation_d5.csv")
full = e1[(e1.regime.isin(["complete", "mcar_rho0.3", "mcar_rho0.5"]))
          & (e1.detector == "D5")].groupby("regime")["pr_auc_out"].mean()
for (regime, det), g in fad.groupby(["regime", "detector"]):
    field = det.replace("D5_no_", "")
    rec(f"field_ablation.d5.{regime}.{field}",
        {"pr_drop": float(full[regime] - g["pr_auc_out"].mean())})

try:
    rec("stats_summary", json.load(open(f"{R}/stats_summary.json")))
except FileNotFoundError:
    pass
try:
    rec("hypothesis_verdicts", load("hypothesis_verdicts.csv").to_dict("records"))
except FileNotFoundError:
    pass
try:
    rec("gate5_extras", json.load(open(f"{R}/gate5_extras.json")))
except FileNotFoundError:
    pass
hi = load("revision_history_isolation.csv")
for (regime, source, subset), g in hi.groupby(["regime", "source", "subset"]):
    row = {det: ms(gg["pr_auc_out"]) for det, gg in g.groupby("detector")}
    rec(f"history_isolation.{regime}.{source}.{subset}", row)
ho = load("revision_heldout.csv")
for (regime, det), g in ho.groupby(["regime", "detector"]):
    rec(f"heldout.{regime}.{det}", {"pr_auc": ms(g["pr_auc_out"]),
                                    "total": ms(g["total_cost_per_1000"]),
                                    "swl": ms(g["severity_loss_per_1000"])})
try:
    r2p = load("round2_policies.csv")
    for (regime, pol, cap), g in r2p.groupby(["regime", "policy", "capacity_rate"]):
        rec(f"round2.{regime}.{pol}.cap{cap}",
            {"total": ms(g["total_cost_per_1000"]),
             "in_block": ms(g["in_block_rate"]), "in_stepup": ms(g["in_stepup_rate"])})
except FileNotFoundError:
    pass
try:
    rec("attribution_repair", load("round3_attribution_repair.csv").to_dict("records"))
    rec("attribution_support", load("revision_attribution_support.csv").to_dict("records"))
except FileNotFoundError:
    pass
try:
    corr = load("revision_correlated.csv")
    for (regime, det), g in corr.groupby(["regime", "detector"]):
        rec(f"correlated.{regime}.{det}", {"pr_auc": ms(g["pr_auc_out"]),
                                           "total": ms(g["total_cost_per_1000"])})
except FileNotFoundError:
    pass
try:
    e6 = load("e6_robustness_full.csv")
    for (item, regime, det), g in e6.groupby(["item", "regime", "detector"]):
        rec(f"e6.{item}.{regime}.{det}", {"pr_auc": ms(g["pr_auc_out"]),
                                          "total": ms(g["total_cost_per_1000"]),
                                          "swl": ms(g["severity_loss_per_1000"])})
except FileNotFoundError:
    pass
try:
    e5p = load("e5_policies_full.csv")
    for (regime, pol), g in e5p.groupby(["regime", "policy"]):
        if pol.endswith("_benign_subset"):
            continue
        rec(f"e5.{regime}.{pol}", {"total": ms(g["total_cost_per_1000"]),
                                   "swl": ms(g["severity_loss_per_1000"])})
except FileNotFoundError:
    pass

ev = load("cr5_extval.csv")
for (regime, det), g in ev.groupby(["regime", "detector"]):
    rec(f"extval.{regime}.{det}", {"pr_auc": ms(g["pr_auc_out"]),
                                   "swl": ms(g["severity_loss_per_1000"]),
                                   "total": ms(g["total_cost_per_1000"]),
                                   "vp_approved": ms(g["verified_pass_approved_share"]),
                                   "vf_blocked": ms(g["verified_fail_blocked_share"])})
ad = load("cr5_adaptive.csv")
for (regime, det), g in ad.groupby(["regime", "detector"]):
    for typ, gg in g.groupby("seq_type"):
        rec(f"adaptive.{regime}.{det}.{typ}", {"pr_auc": ms(gg["pr_auc_vs_controls"])})
ads = load("cr5_adaptive_seq.csv")
for (regime, pol, typ), g in ads.groupby(["regime", "policy", "seq_type"]):
    rec(f"adaptive_seq.{regime}.{pol}.{typ}",
        {"any_block": ms(g["share_seq_any_block"])})
cw = load("cr5_cumwindows.csv")
for (w, det), g in cw.groupby(["window_days", "detector"]):
    row = {"pr_auc": ms(g["pr_auc_cum"]), "prevalence": ms(g["prevalence"])}
    if g["breach_recall"].notna().any():
        row["breach_recall"] = ms(g["breach_recall"])
        row["false_breach"] = ms(g["false_breach_rate"])
    rec(f"cumwindows.{w}.{det}", row)
rs = load("cr5_realsoe.csv")
for (regime, det), g in rs.groupby(["regime", "detector"]):
    row = {"total": ms(g["total_cost_per_1000"]),
           "swl": ms(g["severity_loss_per_1000"]),
           "in_block": ms(g["in_block_rate"]),
           "payee_flip": ms(g["payee_flip_rate"]), "cat_flip": ms(g["cat_flip_rate"])}
    if "share_sem_breach_lowconf" in g and g["share_sem_breach_lowconf"].notna().any():
        row["lowconf_share"] = ms(g["share_sem_breach_lowconf"])
    rec(f"realsoe.{regime}.{det}", row)
perm = load("cr5_explain_perm.csv")
for regime, g in perm.groupby("regime"):
    top = g.groupby("feature")["perm_importance_mean"].mean().sort_values(ascending=False)
    rec(f"explain_perm.{regime}", {k: float(v) for k, v in top.head(10).items()})
try:
    rec("explain_examples", json.load(open(f"{R}/cr5_explain_examples.json")))
    rec("explain_shap", json.load(open(f"{R}/cr5_explain_shap.json")))
except FileNotFoundError:
    pass

mn = load("cr5_mnar.csv")
for (regime, det), g in mn.groupby(["regime", "detector"]):
    rec(f"mnar.{regime}.{det}", {"pr_auc": ms(g["pr_auc_out"]),
                                 "swl": ms(g["severity_loss_per_1000"]),
                                 "total": ms(g["total_cost_per_1000"]),
                                 "realised_rho": ms(g["realised_rho"]),
                                 "corr": ms(g["miss_intent_corr"])})
d1m = mn[mn.detector == "D1"].pivot_table(index="seed", columns="regime",
                                         values="severity_loss_per_1000")
d5m = mn[mn.detector == "D5"].pivot_table(index="seed", columns="regime",
                                         values="severity_loss_per_1000")
adv_m = {r: (d1m[r] - d5m[r]) for r in d1m.columns}
rec("mnar.advantage", {r: ms(v.values) for r, v in adv_m.items()})
rec("mnar.monotone_seeds", {
    "n_mono": int(sum(1 for i in adv_m["mnar_rho0.15"].index
                      if adv_m["mnar_rho0.15"][i] <= adv_m["mnar_rho0.3"][i]
                      <= adv_m["mnar_rho0.5"][i])),
    "n": int(len(adv_m["mnar_rho0.15"]))})
ch = load("cr5_channel.csv")
for (regime, det), g in ch.groupby(["regime", "detector"]):
    rec(f"channel.{regime}.{det}", {"pr_auc": ms(g["pr_auc_out"]),
                                    "swl": ms(g["severity_loss_per_1000"]),
                                    "total": ms(g["total_cost_per_1000"]),
                                    "realised_rho": ms(g["realised_rho"])})
sg = load("cr5_signal.csv")
for (signal, regime, kind, det), g in sg.groupby(["signal", "regime", "kind", "detector"]):
    row = {}
    if g["pr_auc_out"].notna().any():
        row["pr_auc"] = ms(g["pr_auc_out"])
    if g["total_cost_per_1000"].notna().any():
        row["total"] = ms(g["total_cost_per_1000"])
    rec(f"signal.{signal}.{regime}.{kind}.{det}", row)
for regime in ["complete", "mcar_rho0.3"]:
    p = sg[(sg.kind == "policy") & (sg.regime == regime)].pivot_table(
        index=["seed", "signal"], columns="detector", values="total_cost_per_1000")
    if {"HYB_ML_B", "ML_ONLY"}.issubset(p.columns):
        d = (p["HYB_ML_B"] - p["ML_ONLY"]).groupby("signal")
        rec(f"signal.crossover.{regime}", {str(k): ms(v.values) for k, v in d})
sl = load("cr5_sellabels.csv")
for (regime, trn), g in sl.groupby(["regime", "training"]):
    rec(f"sellabels.{regime}.{trn}", {"pr_auc": ms(g["pr_auc_out"]),
                                      "total": ms(g["total_cost_per_1000"]),
                                      "labelled_rows": ms(g["labelled_train_rows"]),
                                      "out_share": ms(g["labelled_train_out_share"])})

cs = load("cr5_cost_sweep.csv")
for (regime, grid, pol), g in cs.groupby(["regime", "grid", "policy"]):
    rec(f"cost_sweep.{regime}.{grid}.{pol}", ms(g["total_cost_per_1000"]))
winners = {}
for (regime, grid), g in cs.groupby(["regime", "grid"]):
    m = g.groupby("policy")["total_cost_per_1000"].mean()
    winners[f"{regime}.{grid}"] = str(m.idxmin())
rec("cost_sweep.winners", winners)
hg = load("cr5_h5_grid.csv")
for (regime, fam), g in hg.groupby(["regime", "family"]):
    cell = g.groupby(["success", "f_block", "f_step"])["stepup_margin"].agg(
        ["mean", lambda s: float((s > 0).mean())])
    cells = {}
    for (succ, fb, fs), row in cell.iterrows():
        cells[f"s{succ}_fb{fb}_fs{fs}"] = {"mean_margin": float(row["mean"]),
                                          "share_seeds_positive": float(row.iloc[1])}
    rec(f"h5_grid.{regime}.{fam}", cells)
    rec(f"h5_grid.{regime}.{fam}.summary", {
        "share_cells_mean_positive": float(np.mean(
            [c["mean_margin"] > 0 for c in cells.values()])),
        "n_cells": len(cells),
        "max_mean_margin": float(max(c["mean_margin"] for c in cells.values())),
        "pool_share": ms(g["pool_share"])})
rec("tost", json.load(open(f"{R}/cr5_tost.json")))
rec("bootstrap", json.load(open(f"{R}/cr5_headline_bootstrap.json")))
try:
    rec("scale", load("scale_full.csv").to_dict("records"))
except FileNotFoundError:
    pass

with open(f"{R}/cr5_numbers.json", "w") as fh:
    json.dump(OUT, fh, indent=2, default=str)
print(f"cr5_numbers.json written: {len(OUT)} top-level keys")
