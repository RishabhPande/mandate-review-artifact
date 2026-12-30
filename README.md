# When the Mandate Is Not Enough: review artifact

Anonymized review copy of the code, generators, and frozen results for
the manuscript "When the Mandate Is Not Enough: Issuer-Side Evaluation
of Delegated-Authority Violations Under Underspecified Agent Mandates".
This copy accompanies the submission for peer review. A public deposit
with a persistent identifier follows on acceptance.

## Contents

- `code/`: the complete experimental code.
  - `generator.py`: the first synthetic data-generating process;
    `round5_new.py` contains the independently implemented second
    generator, the adaptive adversary sequences, the cumulative-window
    evaluation, the realistic semantic rendering family, and the
    explainability analyses.
  - `features.py`: the observation operators (missingness and semantic
    observation error) and feature construction, with
    `FEATURE_PROVENANCE.md` giving per-feature provenance.
  - `detectors.py`: the deterministic checkers, learned detectors, and
    the decision and cost machinery.
  - `audit.py`: the pre-run leakage audit. It runs first in the
    pipeline; if it fails, no results are produced.
  - `run_experiments.py`, `revision_experiments.py`,
    `round2_experiments.py`, `round3_experiments.py`,
    `gate5_extras.py`: the original and supporting experiment suites.
  - `round5_headline.py`: the headline suite (detector scorecards,
    dose response, hybrid policies, calibration, field ablation, and
    the round 5 additions: stacked baseline, feature-access arms,
    residue-trained triage, selective step-up trigger).
  - `round5_extra.py`: the MNAR and channel missingness regimes, the
    signal-strength sweep, and the selective-labels simulation.
  - `round5_costs.py`: the cost-assumption sweep, the corrected H5
    grid, and the TOST equivalence tests, all computed from frozen
    per-row predictions.
  - `round5_merge.py`: merges chunked outputs and computes the
    principal-level cluster bootstrap.
  - `round5_extract.py`: regenerates `results/cr5_numbers.json`, the
    machine-readable index of every number printed in the manuscript.
  - `verify_cr5.py`: freezes the release outputs into
    `review_artifact/` form and verifies that the printed-number index
    regenerates exactly from them.
  - `config.py`: all configuration, including random seeds, regime
    definitions, feature lists, and the cost model.
- `results/`: the frozen outputs of the canonical release (result
  tables per experiment, the leakage audit, and
  `cr5_numbers.json`), plus the frozen per-row predictions for the
  headline regimes (`cr5_predictions_*.npz`), from which every policy
  cost in the paper can be recomputed without rerunning the
  experiments.
- `figures/`: the manuscript figures.

## Reproduction

Python 3 with numpy, pandas, scikit-learn, scipy, xgboost, lightgbm,
catboost, and shap. All computation is CPU-only. The pipeline is
chunked and resumable; the driver scripts used for the canonical
release are `code/cr5_support.sh`, `code/cr5_rest.sh`, and
`code/cr5_extra.sh` in the full research artifact, and the individual
suite entry points above can be run directly with the seed arguments
documented in each file. Expected wall time for the full release is
roughly six hours on a small shared-CPU machine; no single suite is
expensive, and the cost is in the seed count.

## Data

No real, personal, or proprietary data are used anywhere in this
artifact. Both data-generating processes are synthetic and fully
specified by the code and configuration above.

## Round 6 additions (19 Dec 2026)

- `code/round6_derivations.py` derives, from the frozen CR5 predictions
  and outputs only, the checker-outcome cross-tabulations
  (`results/round6_crosstab_amb_high.csv`,
  `results/round6_crosstab_mcar_rho0.5.csv`), the per-comparator H5
  margins (`results/round6_h5_comparators.csv`), the paired interval
  for the second-generator edge, the TOST check at the earlier
  25-unit margin, and the seed-count audit
  (`results/round6_derivations.json`). Its H5 recomputation
  reproduces `results/cr5_h5_grid.csv` exactly (19,800 cells,
  maximum absolute difference 0.0).
- Bundle completeness fix: `code/round5_extract.py` is the release
  version (an earlier draft in this bundle crashed on a clean run),
  and the frozen files the extraction pipeline reads are all present.
  A clean-copy run of this bundle on 19 Dec 2026 regenerated
  `results/cr5_numbers.json` with 17,865 numeric leaves and 0
  mismatches against the shipped index.
