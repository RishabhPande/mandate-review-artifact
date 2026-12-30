# Leakage audit

Run before any experimental result was reported, per GATE3 Sections 5.3 and 6.
Overall: PASS

- [PASS] no label-derived column in feature lists: feature lists clean
- [PASS] seed 0: labels match independent recomputation from true values: 111889/111889 rows match
- [PASS] seed 0: prior 30d sum matches independent deque recomputation: max abs difference 1.09e-11 over 111889 rows
- [PASS] seed 0: label cumulative sums match independent recomputation: max abs difference 0.00e+00
- [PASS] seed 0: every principal in exactly one split: 2000 principals checked
- [PASS] seed 0: every twin group in exactly one split: 300 twin groups checked
- [PASS] seed 0: no single feature separates OUT-B from OUT-M at or above AUC 0.9: worst feature amount_ratio_obs with AUC 0.680 over 6175 OUT-B/OUT-M rows; full table in results/leakage_audit_feature_aucs.csv
- [PASS] seed 1: labels match independent recomputation from true values: 111023/111023 rows match
- [PASS] seed 1: prior 30d sum matches independent deque recomputation: max abs difference 2.55e-11 over 111023 rows
- [PASS] seed 1: label cumulative sums match independent recomputation: max abs difference 0.00e+00
- [PASS] seed 1: every principal in exactly one split: 2000 principals checked
- [PASS] seed 1: every twin group in exactly one split: 300 twin groups checked

Threshold for check 1, stated in advance in code/config.py: a single feature with univariate AUC at or above 0.9 (or at or below 0.09999999999999998) for OUT-B versus OUT-M counts as encoding the intent label and fails the audit.

Feature provenance: every ML feature is computed from observed transaction fields, observed mandate fields, or strictly prior transactions. Label-derived quantities (excess, severity, breach flags, intent, subtype) are excluded from the feature lists and are checked statically above. The full provenance table is in code/FEATURE_PROVENANCE.md.
