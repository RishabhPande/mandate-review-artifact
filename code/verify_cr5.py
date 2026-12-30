"""CR5 frozen review artifact: freeze the canonical release's inputs into
review_artifact/, then verify that the printed-number index
(results/cr5_numbers.json) regenerates exactly from the frozen outputs.

Run: .venv/bin/python code/verify_cr5.py
Writes review_artifact/verification_report.txt and prints the result.
"""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
ART = os.path.join(ROOT, "review_artifact")
FROZEN = os.path.join(ART, "frozen_results")
os.makedirs(FROZEN, exist_ok=True)

FREEZE = [
    "cr5_numbers.json", "cr5_e1_scorecards.csv", "cr5_dose.csv",
    "cr5_hybrid.csv", "cr5_composition.csv", "cr5_crosstabs.csv",
    "cr5_decision_counts.csv", "cr5_calibration.csv",
    "cr5_field_ablation_checker.csv", "cr5_field_ablation_d5.csv",
    "cr5_headline_bootstrap.json", "cr5_extval.csv", "cr5_adaptive.csv",
    "cr5_adaptive_seq.csv", "cr5_cumwindows.csv", "cr5_realsoe.csv",
    "cr5_cost_sweep.csv", "cr5_h5_grid.csv", "cr5_tost.json",
    "cr5_mnar.csv", "cr5_channel.csv", "cr5_signal.csv", "cr5_sellabels.csv", "cr5_explain_perm.csv", "cr5_explain_shap.json",
    "cr5_explain_examples.json", "stats_summary.json", "revision_summary.json",
    "gate5_extras.json", "e1_e2_main_full.csv", "e3_structuring_full.csv",
    "e4_attribution_full.csv", "e5_policies_full.csv", "e6_imbalance.csv",
    "revision_h5_grid.csv", "revision_history_isolation.csv",
    "revision_correlated.csv", "revision_heldout.csv",
    "round2_policies.csv", "round3_crosstabs.csv",
    "round3_decision_counts.csv", "round3_attribution_repair.csv",
    "scale_full.csv", "hypothesis_verdicts.csv",
]
for f in FREEZE:
    src = os.path.join(RES, f)
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(FROZEN, f))
for f in ["cr5_predictions_complete.npz", "cr5_predictions_mcar_rho0.5.npz",
          "cr5_predictions_amb_high.npz"]:
    src = os.path.join(RES, f)
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(FROZEN, f))
for cfg in ["config.py"]:
    shutil.copyfile(os.path.join(ROOT, "code", cfg),
                    os.path.join(ART, cfg))

# Regenerate the index from the live results (identical files) and compare
# leaf by leaf against the frozen copy.
before = json.load(open(os.path.join(FROZEN, "cr5_numbers.json")))
subprocess.run([sys.executable, os.path.join(ROOT, "code", "round5_extract.py")],
               cwd=ROOT, check=True, capture_output=True)
after = json.load(open(os.path.join(RES, "cr5_numbers.json")))

fails = []
count = [0]

def walk(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k not in b:
                fails.append(f"{path}.{k}: missing after regeneration")
            else:
                walk(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            fails.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        count[0] += 1
        if abs(a - b) > 1e-6 * max(1.0, abs(a)):
            fails.append(f"{path}: {a} vs {b}")
    else:
        if a != b:
            fails.append(f"{path}: {a!r} vs {b!r}")

walk(before, after, "cr5_numbers")
report = [f"CR5 headline-number verification: {count[0]} numeric leaves "
          f"compared, {len(fails)} mismatches."]
report += fails[:50] if fails else ["All compared values agree within 1e-6 relative tolerance."]
with open(os.path.join(ART, "verification_report.txt"), "w") as fh:
    fh.write("\n".join(report) + "\n")
with open(os.path.join(ART, "manifest.json"), "w") as fh:
    json.dump({"release": "CR5",
               "command": ".venv/bin/python code/verify_cr5.py",
               "frozen_files": sorted(os.listdir(FROZEN)),
               "note": "Regeneration pipeline: code/cr5_master.sh"}, fh, indent=2)
print("\n".join(report))
assert not fails, "CR5 verification failed"
