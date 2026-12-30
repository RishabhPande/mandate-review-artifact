# Feature provenance (GATE3 Section 6)

Every feature below is available at decision time. "Observed" means the value
as rendered to the issuer after the completeness and ambiguity operators.
Label-derived quantities (excess amount, severity ratio, breach flags, intent,
subtype, primary dimension) are never features.

| Feature | Source | Timing | True or observed |
|---|---|---|---|
| amount_log | transaction amount | current transaction | observed (amounts are always observed) |
| hour_sin, hour_cos, dow, is_weekend | transaction timestamp | current | observed |
| payee_pop_log | payee universe popularity | static | observed |
| payee_new_to_principal | principal transaction history | strictly prior | observed |
| human_present | transaction flag | current | observed |
| cat_id | transaction category identifier | current | observed |
| a_max_obs_log, amount_ratio_obs | mandate per-transaction cap | mandate record | observed (missing if masked) |
| cum_cap_obs_log | mandate cumulative cap | mandate record | observed (missing if masked) |
| payee_in_set_obs | mandate payee set vs rendered payee | mandate record plus current | observed (rendering after ambiguity operator) |
| cat_in_set_obs | mandate category set vs rendered category | mandate record plus current | observed |
| time_in_window_obs | mandate time window vs timestamp | mandate record plus current | observed |
| mandate_expired_obs | mandate expiry vs transaction day | mandate record plus current | observed |
| binding_match_obs | mandate agent binding vs presented agent | mandate record plus current | observed |
| human_req_obs | mandate human-present requirement | mandate record | observed |
| known_* (8 indicators) | completeness operator output | mandate record | observed |
| missing_count | completeness operator output | mandate record | observed |
| prior_count_24h, prior_count_7d | principal transaction history | strictly prior | observed |
| prior_sum_24h_log, prior_sum_30d_log | principal transaction history | strictly prior | observed |
| cum_ratio_prior_obs | prior 30 day sum vs observed cumulative cap | strictly prior plus mandate record | observed |
| near_limit_count_7d | prior transactions above 0.9 of observed cap | strictly prior | observed (zero when cap unknown) |
| struct_pattern_count_24h | prior transactions in 0.85 to 1.0 of observed cap, last 24h | strictly prior | observed (zero when cap unknown) |
| min_gap_hours_log | time since previous transaction | strictly prior | observed |

The deterministic checkers (D0, D1, D6) do not use this feature matrix. They
read the observed (or, for D6, true) mandate fields and the strictly prior
30 day sum directly, which is what a production mandate checker would do.
