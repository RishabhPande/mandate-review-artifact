"""Merge CR5 chunk outputs into the canonical file names and compute
the headline cluster bootstrap from the merged predictions.

Chunks use suffixes _a to _f (headline, 6 chunks of 5 seeds) and _a to
_d (new experiments, 4 chunks of 5 seeds; external validation likewise).
Run after all chunks finish.
"""
import json

import numpy as np
import pandas as pd

R = "results"
HL = ["_a", "_b", "_c", "_d", "_e", "_f"]
NW = ["_a", "_b", "_c", "_d"]


def merge_csv(name, suffixes):
    import os
    parts = []
    for s in suffixes:
        path = f"{R}/{name}{s}.csv"
        if not os.path.exists(path) or os.path.getsize(path) <= 2:
            print(f"skipping empty/missing chunk {name}{s}")
            continue
        parts.append(pd.read_csv(path))
    out = pd.concat(parts)
    out.to_csv(f"{R}/{name}.csv", index=False)
    print(f"merged {name}: {len(out)} rows")
    return out


for name in ["cr5_e1_scorecards", "cr5_dose", "cr5_hybrid", "cr5_composition",
             "cr5_crosstabs", "cr5_decision_counts", "cr5_calibration",
             "cr5_field_ablation_checker", "cr5_field_ablation_d5"]:
    merge_csv(name, HL)
for name in ["cr5_extval", "cr5_adaptive", "cr5_adaptive_seq",
             "cr5_cumwindows", "cr5_realsoe", "cr5_explain_perm"]:
    merge_csv(name, NW)

for regime in ["complete", "mcar_rho0.15", "mcar_rho0.5", "sys_rho0.5", "amb_high"]:
    parts = []
    for s in HL:
        try:
            parts.append(np.load(f"{R}/cr5_predictions_{regime}{s}.npz", allow_pickle=True))
        except FileNotFoundError:
            print(f"missing predictions chunk {regime}{s}")
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    np.savez_compressed(f"{R}/cr5_predictions_{regime}.npz", **merged)
    print(f"merged predictions {regime}: {len(merged['label'])} rows")

examples, shap_out = [], {}
for s in NW:
    try:
        with open(f"{R}/cr5_explain_examples{s}.json") as fh:
            examples += json.load(fh)
        with open(f"{R}/cr5_explain_shap{s}.json") as fh:
            shap_out.update(json.load(fh))
    except FileNotFoundError:
        print(f"missing explain chunk {s}")
with open(f"{R}/cr5_explain_examples.json", "w") as fh:
    json.dump(examples, fh, indent=2)
with open(f"{R}/cr5_explain_shap.json", "w") as fh:
    json.dump(shap_out, fh, indent=2)
print(f"merged explain: {len(examples)} examples")

# ---- cluster bootstrap from merged predictions (as in round4_headline)
# CR5 split pricing: IN declines at 15, step-ups at 5.
FRICTION_BLOCK = 15.0
FRICTION_STEP = 5.0
BENIGN = 0.10


def row_cost(label, excess, dec):
    base = np.where(label == "OUT-B", BENIGN * excess,
                    np.where(label != "IN", excess, 0.0))
    loss = np.where(dec == "approve", base,
                    np.where(dec == "step-up", 0.25 * base, 0.0))
    fric = np.where((label == "IN") & (dec == "block"), FRICTION_BLOCK, 0.0) \
        + np.where(dec == "step-up", FRICTION_STEP, 0.0)
    return loss, fric


rng = np.random.default_rng(20261217)
boot_out = {}
for regime, pa, pb in [("complete", "D5", None),
                       ("mcar_rho0.5", "HYB_ML_B", "ML_ONLY")]:
    z = np.load(f"{R}/cr5_predictions_{regime}.npz", allow_pickle=True)
    pooled = pd.DataFrame({
        "principal": z["principal"], "label": z["label"],
        "excess": z["excess"],
        "dec_a": z[f"dec_{pa}"], "dec_b": z[f"dec_{pb}"] if pb else None})
    la, fa = row_cost(pooled["label"].values, pooled["excess"].values,
                      pooled["dec_a"].values)
    if pb:
        lb, fb = row_cost(pooled["label"].values, pooled["excess"].values,
                          pooled["dec_b"].values)
        diff = (la + fa) - (lb + fb)
        what = f"{pa} minus {pb} total cost per 1,000"
    else:
        diff = la
        what = f"{pa} severity loss per 1,000 (level)"
    pooled["diff"] = diff
    n = len(pooled)
    point = float(diff.sum() / n * 1000)
    idx_by_p = pooled.groupby("principal").indices
    principals = list(idx_by_p.keys())
    sums = np.array([diff[idx_by_p[p]].sum() for p in principals])
    counts = np.array([len(idx_by_p[p]) for p in principals], float)
    draws = []
    for _ in range(1000):
        w = rng.multinomial(len(principals),
                            np.full(len(principals), 1.0 / len(principals)))
        draws.append(float((w * sums).sum() / (w * counts).sum() * 1000))
    boot_out[regime] = {"contrast": what, "point_per_1000": point,
                        "ci95": [float(np.percentile(draws, 2.5)),
                                 float(np.percentile(draws, 97.5))]}
with open(f"{R}/cr5_headline_bootstrap.json", "w") as fh:
    json.dump(boot_out, fh, indent=2)
print(json.dumps(boot_out, indent=2))
meta = {"release": "CR5", "seeds": list(range(30)),
        "field_ablation_d5_seeds": list(range(20)), "merged": True}
with open(f"{R}/cr5_headline_meta.json", "w") as fh:
    json.dump(meta, fh, indent=2)
meta_new = {"release": "CR5", "seeds_main": list(range(20)),
            "seeds_extval": list(range(200, 220)), "merged": True}
with open(f"{R}/cr5_new_meta.json", "w") as fh:
    json.dump(meta_new, fh, indent=2)
with open(f"{R}/cr5_extval_meta.json", "w") as fh:
    json.dump({"generator": "generator2 (independent implementation)",
               "seeds": list(range(200, 220)), "merged": True}, fh, indent=2)
print("merge done")
