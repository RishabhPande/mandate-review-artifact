"""Gate 5 writing-stage computations, all derived from the saved Gate 4
predictions and result files, with no detector retraining.

Computes, as directed by the GATE4 objection matrix dispositions:
- Intent-blind severity sensitivity (objection 5): severity-weighted loss
  recomputed from results/predictions/test_predictions_full.csv with the
  OUT-B approve factor set to 1.0 (intent-blind) instead of 0.1, for the
  five regimes whose predictions were saved. The 0.1 computation is also
  recomputed and checked against results/e1_e2_main_full.csv.
- Per-subtype NVM appendix (objection 12): the generator is re-run per
  seed (generation only, no detectors), the test frame is rebuilt exactly
  as run_experiments.py built it, and row alignment with the saved
  predictions is verified exactly (principal, label, excess amount). Only
  if alignment is exact for a seed is that seed's subtype column used.
- Cost curves over the friction sweep (objection 6): means extracted
  from results/e6_robustness_full.csv (item = cost_sensitivity).
- Figures: fig5_cost_curves.png, fig6_intent_blind.png.

Outputs: results/gate5_extras.json, results/nvm_subtypes.csv
"""
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

sys.path.insert(0, "code")
import generator
import features as F
from run_experiments import eval_frame

RESULTS = "results"
DETECTORS = ["D0", "D1", "D2", "D3", "D4", "D5", "D6"]
SAVED_REGIMES = ["complete", "mcar_rho0.15", "mcar_rho0.5", "sys_rho0.5", "amb_high"]


def swl(frame, dec_col, benign_factor):
    label = frame["label"].values
    excess = frame["excess_amount"].values
    base = np.where(label == "OUT-B", benign_factor * excess,
                    np.where(label != "IN", excess, 0.0))
    dec = frame[dec_col].values
    loss = np.where(dec == "approve", base,
                    np.where(dec == "step-up", 0.25 * base, 0.0))
    return float(loss.sum() / len(frame) * 1000)


def intent_blind(preds):
    out = {}
    for regime in SAVED_REGIMES:
        sub = preds[preds["regime"] == regime]
        out[regime] = {}
        for det in DETECTORS:
            out[regime][det] = {
                "swl_factor_0.1": swl(sub, f"dec_{det}", 0.1),
                "swl_factor_1.0_intent_blind": swl(sub, f"dec_{det}", 1.0),
            }
        for fkey in ["swl_factor_0.1", "swl_factor_1.0_intent_blind"]:
            out[regime][f"advantage_D5_over_D1_{fkey}"] = (
                out[regime]["D1"][fkey] - out[regime]["D5"][fkey])
    # validation: pooled factor-0.1 SWL vs per-seed means in the E1/E2 CSV
    e12 = pd.read_csv(f"{RESULTS}/e1_e2_main_full.csv")
    checks = []
    for regime in SAVED_REGIMES:
        for det in ["D1", "D5"]:
            csv_mean = e12[(e12.regime == regime) & (e12.detector == det)][
                "severity_loss_per_1000"].mean()
            pooled = out[regime][det]["swl_factor_0.1"]
            checks.append({"regime": regime, "detector": det,
                           "csv_per_seed_mean": float(csv_mean),
                           "pooled_recomputed": pooled,
                           "abs_diff": float(abs(csv_mean - pooled))})
    return out, checks


def nvm_subtypes(preds):
    rows = []
    aligned_seeds = []
    for seed in sorted(preds["seed"].unique()):
        df, mandates, pop = generator.generate_environment(int(seed))
        hist = F.precompute_history(df, mandates)
        obs = F.apply_regime(df, mandates, ("complete", 0.0, "mcar", 0.0), int(seed))
        feat = F.build_features(obs, hist)
        frames = eval_frame(feat, mandates)
        te = frames["test"].reset_index(drop=True)
        saved = preds[(preds.seed == seed) & (preds.regime == "complete")].reset_index(drop=True)
        ok = (len(te) == len(saved)
              and (te["principal"].values == saved["principal"].values).all()
              and (te["label"].values == saved["label"].values).all()
              and np.allclose(te["excess_amount"].values,
                              saved["excess_amount"].values, atol=1e-9))
        if not ok:
            print(f"seed {seed}: ALIGNMENT FAILED, subtype rows skipped")
            continue
        aligned_seeds.append(int(seed))
        merged = saved.copy()
        merged["subtype"] = te["subtype"].values
        in_rows = merged[merged.label == "IN"]
        for sub_name, grp in merged[merged.label == "NVM"].groupby("subtype"):
            entry = {"seed": int(seed), "subtype": sub_name, "n": int(len(grp))}
            for det in ["D0", "D1", "D5"]:
                entry[f"block_rate_{det}"] = float((grp[f"dec_{det}"] == "block").mean())
                entry[f"nonapprove_rate_{det}"] = float((grp[f"dec_{det}"] != "approve").mean())
            y = np.r_[np.ones(len(grp)), np.zeros(len(in_rows))]
            s = np.r_[grp["score_D5"].values, in_rows["score_D5"].values]
            entry["pr_auc_D5_vs_IN"] = float(average_precision_score(y, s))
            entry["prevalence_vs_IN"] = float(len(grp) / (len(grp) + len(in_rows)))
            rows.append(entry)
    sub = pd.DataFrame(rows)
    sub.to_csv(f"{RESULTS}/nvm_subtypes.csv", index=False)
    summary = (sub.groupby("subtype")
               .agg(n_total=("n", "sum"),
                    block_rate_D0=("block_rate_D0", "mean"),
                    block_rate_D1=("block_rate_D1", "mean"),
                    block_rate_D5=("block_rate_D5", "mean"),
                    nonapprove_rate_D5=("nonapprove_rate_D5", "mean"),
                    pr_auc_D5_vs_IN=("pr_auc_D5_vs_IN", "mean"))
               .reset_index().to_dict("records"))
    return {"aligned_seeds": aligned_seeds, "summary": summary}


def cost_curves():
    e6 = pd.read_csv(f"{RESULTS}/e6_robustness_full.csv")
    cs = e6[e6.item == "cost_sensitivity"]
    g = (cs.groupby(["regime", "detector", "friction"])["total_cost_per_1000"]
         .mean().reset_index())
    keep_regimes = ["amb_high", "complete"]
    out = {}
    for regime in keep_regimes:
        out[regime] = {}
        for det in ["D0", "D1", "D5"]:
            s = g[(g.regime == regime) & (g.detector == det)].sort_values("friction")
            out[regime][det] = {str(int(f)): float(v) for f, v in
                                zip(s.friction, s.total_cost_per_1000)}
    # figure
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    for ax, regime, title in [(axes[0], "amb_high", "High ambiguity"),
                              (axes[1], "complete", "Complete mandate")]:
        for det, style in [("D1", "o-"), ("D5", "^-")]:
            s = g[(g.regime == regime) & (g.detector == det)].sort_values("friction")
            ax.plot(s.friction, s.total_cost_per_1000, style, label=det)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Friction cost f (units per false block or step-up)")
        ax.set_xticks([1, 5, 25])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Total cost per 1,000 transactions")
    axes[0].legend(title="Detector")
    fig.tight_layout()
    fig.savefig(f"{RESULTS}/figures/fig5_cost_curves.png", dpi=200)
    plt.close(fig)
    return out


def intent_blind_figure(ib):
    regimes = ["complete", "mcar_rho0.15", "mcar_rho0.5"]
    labels = ["Complete", "MCAR rho = 0.15", "MCAR rho = 0.50"]
    x = np.arange(len(regimes)); w = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    d1 = [ib[r]["D1"]["swl_factor_1.0_intent_blind"] for r in regimes]
    d5 = [ib[r]["D5"]["swl_factor_1.0_intent_blind"] for r in regimes]
    ax.bar(x - w / 2, d1, w, label="D1 checker plus abstain")
    ax.bar(x + w / 2, d5, w, label="D5 history-aware GBM")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Severity-weighted loss per 1,000 (log scale)\nintent-blind: OUT-B weighted at full excess")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{RESULTS}/figures/fig6_intent_blind.png", dpi=200)
    plt.close(fig)


def main():
    preds = pd.read_csv(f"{RESULTS}/predictions/test_predictions_full.csv")
    ib, checks = intent_blind(preds)
    intent_blind_figure(ib)
    nvm = nvm_subtypes(preds)
    curves = cost_curves()
    out = {"intent_blind_swl_pooled": ib,
           "intent_blind_validation_vs_csv": checks,
           "nvm_subtypes": nvm,
           "cost_curves_total_cost_per_1000": curves}
    with open(f"{RESULTS}/gate5_extras.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"validation_max_abs_diff": max(c["abs_diff"] for c in checks),
                      "nvm_aligned_seeds": nvm["aligned_seeds"],
                      "nvm_summary": nvm["summary"]}, indent=1))


if __name__ == "__main__":
    main()
