"""Configuration for the mandate underspecification experiments.

All values come from GATE3.md Sections 5 and 6. Anything changed here
relative to GATE3 must be recorded in DEVIATIONS.md.
"""
import numpy as np

SEEDS = list(range(10))
N_PRINCIPALS = 2000
WINDOW_DAYS = 90
MEAN_TXNS_PER_PRINCIPAL = 110  # Poisson draw per principal; the cumulative
# cap binds for many principals (base draws that would breach are rescaled or
# skipped), giving about 120k realised rows per seed
PAYEE_UNIVERSE = 2000
N_CATEGORIES = 30
DISTANCE_FACTORS = [0.80, 0.95, 1.00, 1.05, 1.25, 1.50, 2.00]

# Prevalence design (GATE3 Section 6): IN 92, OUT-B 3, OUT-M 3, NVM 2 percent.
PREVALENCE = {"OUT-B": 0.03, "OUT-M": 0.03, "NVM": 0.02}
IMBALANCE_PREVALENCE = {"OUT-B": 0.008, "OUT-M": 0.008, "NVM": 0.004}  # 2 percent total

# Mandate fields, in mandate vector order (a_max, C_W, P, K, T, e, u, b)
MANDATE_FIELDS = ["a_max", "cum_cap", "payee_set", "cat_set", "time_window",
                  "expiry", "human_req", "binding"]
# Systematic missingness multipliers (GATE3: payee and purpose fields missing
# more often, mimicking free-text mandate capture).
SYSTEMATIC_MULT = {"a_max": 0.6, "cum_cap": 0.8, "payee_set": 2.0, "cat_set": 1.8,
                   "time_window": 0.7, "expiry": 0.5, "human_req": 0.7, "binding": 0.6}

RHO_LEVELS = [0.0, 0.15, 0.30, 0.50]
ALPHA_LEVELS = {"low": 0.10, "high": 0.30}

# Cost model (GATE3 Section 5.4), amounts in the same currency units as amounts.
# CR5 corrected pricing (review item 1): a decline and a step-up are
# different interventions and are priced differently. Declining a
# legitimate transaction refuses it outright (abandonment and attrition
# risk); stepping one up delays it pending confirmation. The base case
# therefore prices a decline of an in-scope row at 15 and a step-up of
# any row at 5, a ratio of 3 to 1, and the H5 grid and cost sweeps vary
# the two independently with declines priced at or above step-ups.
FRICTION_BASE = 5.0
FRICTION_BLOCK_BASE = 15.0
FRICTION_STEP_BASE = 5.0
FRICTION_SENSITIVITY = [1.0, 5.0, 25.0]
BENIGN_APPROVE_FACTOR = 0.1
STEPUP_RESIDUAL_FACTOR = 0.25

# Leakage audit threshold (GATE3 Section 5.3): a single feature whose
# univariate AUC for OUT-B vs OUT-M reaches this value is treated as encoding
# the intent label and fails the audit.
LEAKAGE_AUC_THRESHOLD = 0.90

REGIMES = (
    [("complete", 0.0, "mcar", 0.0)]
    + [(f"mcar_rho{r}", r, "mcar", 0.0) for r in RHO_LEVELS[1:]]
    + [(f"sys_rho{r}", r, "systematic", 0.0) for r in RHO_LEVELS[1:]]
    + [(f"amb_{k}", 0.0, "mcar", v) for k, v in ALPHA_LEVELS.items()]
)

BASE_FEATURES = [
    "amount_log", "hour_sin", "hour_cos", "dow", "is_weekend",
    "payee_pop_log", "payee_new_to_principal", "human_present",
    "cat_id",
    "a_max_obs_log", "amount_ratio_obs", "cum_cap_obs_log",
    "payee_in_set_obs", "cat_in_set_obs", "time_in_window_obs",
    "mandate_expired_obs", "binding_match_obs", "human_req_obs",
    "known_a_max", "known_cum_cap", "known_payee_set", "known_cat_set",
    "known_time_window", "known_expiry", "known_human_req", "known_binding",
    "missing_count",
]
HISTORY_FEATURES = [
    "prior_count_24h", "prior_count_7d", "prior_sum_24h_log", "prior_sum_30d_log",
    "cum_ratio_prior_obs", "near_limit_count_7d", "min_gap_hours_log",
    "struct_pattern_count_24h",
]
ALL_ML_FEATURES = BASE_FEATURES + HISTORY_FEATURES

RNG = np.random.default_rng
