# Simulation replication results (sim_v3)

Work folder: `revision/analyses/sim_v3/`
Python: `python`
Original repo scripts and committed outputs were read only. Numbered repo scripts were not executed in place.
Pool n = 200,000 unless noted. Unrounded values are in the CSVs.

Applicant-pool targets used by the code (not the rounded manuscript labels): honest g–C = .013 / .032 / .054; applicant g–C = .007 / −.074 / −.272 for US / Pooled / Non-US.

---

## Task A. Random-faker model, 25 pools

Script: `taskA_run.py`, using `model.py` (verified copy of `09_selection_simulation.py`).
Primary conditions: prevalence .40, sigma .50, d target .45, V_G = .31, V_C = .19.
25 independent pools per context. Seed rule: `seed_base * 10 + {US:1, Pooled:2, Non-US:3}` with seed bases 2026–2050. Both selection ratios reuse the same pool. Closed-form `calibrate` was re-called in every pool; mu_f and b do not depend on the realized pool, so their Monte Carlo SEs are 0.

Monte Carlo SE = SD across 25 pools / sqrt(25).

| Context | SR | % hires changed | Hire perf., honest | Hire perf., faked | Loss (%) | Abs. loss (SD) | AIR honest | AIR faked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| US | .10 | 35.48 (0.05) | 0.593 (0.001) | 0.538 (0.001) | 9.25 (0.14) | 0.055 (0.001) | 0.382 (0.002) | 0.386 (0.002) |
| US | .30 | 22.36 (0.03) | 0.379 (0.001) | 0.348 (0.001) | 8.39 (0.12) | 0.032 (0.000) | 0.519 (0.001) | 0.522 (0.002) |
| Pooled | .10 | 32.10 (0.05) | 0.588 (0.001) | 0.532 (0.001) | 9.43 (0.21) | 0.055 (0.001) | 0.383 (0.002) | 0.422 (0.002) |
| Pooled | .30 | 22.56 (0.03) | 0.376 (0.001) | 0.337 (0.001) | 10.37 (0.15) | 0.039 (0.001) | 0.523 (0.002) | 0.553 (0.001) |
| Non-US | .10 | 30.90 (0.07) | 0.580 (0.002) | 0.488 (0.002) | 15.91 (0.16) | 0.092 (0.001) | 0.391 (0.002) | 0.546 (0.003) |
| Non-US | .30 | 25.98 (0.02) | 0.372 (0.001) | 0.298 (0.001) | 19.94 (0.15) | 0.074 (0.001) | 0.529 (0.002) | 0.663 (0.002) |

Pool diagnostics (same for both SRs within a context):

| Context | Achieved d | Achieved r(g, C_obs) | SD ratio C_obs/C | r(y, C_obs) | mu_f | b |
|---|---:|---:|---:|---:|---:|---:|
| US | 0.450 (0.000) | 0.001 (0.000) | 1.215 (0.000) | 0.152 (0.000) | 1.252 | 0.011 |
| Pooled | 0.462 (0.000) | −0.084 (0.000) | 1.241 (0.000) | 0.118 (0.000) | 1.261 | 0.307 |
| Non-US | 0.486 (0.000) | −0.282 (0.000) | 1.461 (0.000) | 0.028 (0.000) | 1.374 | 1.093 |

Files: `taskA_random_faker_25pools.csv`, `taskA_summary.csv`, `taskA_seeds.json`.

v24 Table 4 is a single seed-2026 sequential draw from `09_selection_simulation.py`. Those published cells sit near these 25-pool means for percent hires changed, and farther for some loss and AIR cells (for example Non-US SR .10 AIR faked: published 0.52, 25-pool mean 0.546). That is Monte Carlo variation, not a coding discrepancy.

---

## Task B. Closed-form composite values

Script: `taskB_closed_form.py`.
Equal-weight validity and composite d: `09.composite_params` (same formula as `05.composite`).
Regression-weighted R: `05` formula `sqrt((V_G^2 + V_C^2 − 2 V_G V_C r12) / (1 − r12^2))`.
Expected hire performance: `09` Part A, `validity * norm.pdf(norm.isf(sr)) / sr`.
Adverse-impact ratio: `09.ai_ratio`, minority proportion 1/6.

| r12 | Equal-weight validity | Regression R | Composite d | Perf., SR .10 | AIR, SR .10 | Perf., SR .30 | AIR, SR .30 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| .03 | .348 | .359 | 0.502 | 0.611 | 0.383 | 0.404 | 0.523 |
| .01 | .352 | .362 | 0.507 | 0.617 | 0.379 | 0.408 | 0.519 |
| −.074 | .367 | .376 | 0.529 | 0.645 | 0.361 | 0.426 | 0.502 |
| −.27 | .414 | .421 | 0.596 | 0.726 | 0.313 | 0.480 | 0.455 |

v24 sentence, SR = .10: expected hire performance 0.61, 0.62, 0.65, and 0.73 SD; AIR 0.38, 0.38, 0.36, and 0.31.

Computed values rounded to two decimals: performance 0.61, 0.62, 0.64, 0.73; AIR 0.38, 0.38, 0.36, 0.31.

Mismatch: the third performance value is 0.6448, which rounds to 0.64, not 0.65. `table7_selection_consequences.csv` stores 0.645 for pooled applicants at SR .10. Using r12 = −.07 instead of −.074 gives 0.643, which also rounds to 0.64. Using the code Non-US value −.272 instead of −.27 gives performance 0.727 and AIR 0.313, which still round to 0.73 and 0.31.

File: `taskB_closed_form.csv`.

---

## Task C. Trait-driven model: sources, table check, replication means

### C1. Which script produced each published table

- **v24 Table 5** (fit distances): targeted-inflation distances come from `12_study2_expanded_model.py` / `16_study2_sixtarget_refit.py` linear targeted fit, field / field-conservative / laboratory anchors, HEXACO (`howard`) integrity correlations, seed 2026. Desirability-proportional distances and the range across anchor sets come from `12_study2_expanded_model.py` variant D, same seed and HH source.
- **v24 Table 6** (selection outcomes): `16_study2_sixtarget_refit.py`, primary specification = field-conservative anchors, targeted inflation, linear form, seed 2026. Columns through H gap, HEXACO use `study2_sixtarget_refit.csv`. H gap, overt tests uses `study2_sixtarget_refit_hh_overt.csv`.
- **Supplement Table S9**: Study 1 rows from `09_selection_simulation.py` / `table7_selection_consequences.csv` (sigma = .50). Study 2 rows from `16_study2_sixtarget_refit.py` prevalence sweep plus the 40% linear primary rows.
- **Supplement Table S10**: `16_study2_sixtarget_refit.py` six-target refit of linear / censored / free_skill, field-conservative anchors, seed 2026; overt H gaps from the `_hh_overt` run.
- **Supplement Table S11**: `16_study2_sixtarget_refit.py` section 6c, six-target linear fit, all three anchor sets, `howard`, seed 2026.

`11_study2_trait_model.py` and `13_study2_validation.py` are the older four-trait / four-target model. They did not produce Tables 5–6 or S9–S11.

Table check against committed CSVs, half-up rounding to the published precision: **270 cells checked, 0 mismatches**.

### C2. 25-replication means for the primary specification

Committed 25-replication files (`study2_validation_results.csv` and `_hh_overt.csv`, seeds 2026–2050) belong to the four-trait model in script 13. They lack AIR honest, the H gap as a stored column, the random-faker benchmark on the same pools, and the six-target linear specification that Table 6 reports. Those files were therefore not used for the Table 6 replication means.

A copy of the six-target machinery (`trait_model.py`, from script 16) was run in `sim_v3`. One replication took 3.5 s; 25 replications for both integrity sources finished in about 1.4 min each. Seeds 2026–2050. Each seed builds fresh US, Pooled, and Non-US pools, then re-solves the propensity and the six-target linear fit. The random-faker benchmark is calibrated and applied on the same pool.

Copied model check: sequential seed-2026 rebuild matched published Table 6 / script-16 values (US dist 6.20, 34.870% changed, 10.373% loss; Pooled 4.95 / 28.825 / 7.931; Non-US 4.90 / 20.010 / 9.779).

HEXACO (`howard`) replication means (MC SE in parentheses):

| Context | SR | % changed | Loss (%) | AIR honest | AIR faked | Mean H, faked-in | Mean H, displaced | H gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| US | .10 | 34.83 (0.06) | 9.73 (0.23) | 0.380 (0.002) | 0.370 (0.002) | 0.069 (0.002) | 0.262 (0.002) | −0.193 (0.003) |
| US | .30 | 21.34 (0.03) | 8.24 (0.11) | 0.520 (0.002) | 0.513 (0.002) | −0.047 (0.002) | 0.137 (0.002) | −0.183 (0.002) |
| Pooled | .10 | 29.16 (0.05) | 7.62 (0.14) | 0.382 (0.002) | 0.365 (0.002) | 0.046 (0.002) | 0.265 (0.003) | −0.219 (0.004) |
| Pooled | .30 | 21.61 (0.02) | 9.59 (0.13) | 0.521 (0.001) | 0.517 (0.002) | −0.056 (0.002) | 0.129 (0.002) | −0.185 (0.002) |
| Non-US | .10 | 19.93 (0.05) | 9.07 (0.16) | 0.390 (0.002) | 0.363 (0.002) | −0.062 (0.003) | 0.370 (0.003) | −0.432 (0.005) |
| Non-US | .30 | 25.29 (0.03) | 18.22 (0.20) | 0.527 (0.002) | 0.525 (0.002) | −0.121 (0.002) | 0.185 (0.001) | −0.305 (0.002) |

Overt integrity source, same seeds:

| Context | SR | % changed | Loss (%) | AIR honest | AIR faked | Mean H, faked-in | Mean H, displaced | H gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| US | .10 | 34.83 (0.05) | 9.71 (0.17) | 0.381 (0.002) | 0.372 (0.002) | 0.100 (0.002) | 0.413 (0.002) | −0.314 (0.003) |
| US | .30 | 21.39 (0.02) | 8.42 (0.12) | 0.521 (0.001) | 0.511 (0.001) | −0.066 (0.002) | 0.214 (0.002) | −0.280 (0.002) |
| Pooled | .10 | 29.23 (0.06) | 7.59 (0.19) | 0.383 (0.002) | 0.366 (0.002) | 0.080 (0.003) | 0.420 (0.002) | −0.339 (0.003) |
| Pooled | .30 | 21.61 (0.02) | 9.34 (0.11) | 0.524 (0.001) | 0.519 (0.001) | −0.079 (0.002) | 0.208 (0.002) | −0.287 (0.003) |
| Non-US | .10 | 19.87 (0.06) | 9.26 (0.16) | 0.388 (0.003) | 0.361 (0.002) | −0.101 (0.004) | 0.575 (0.003) | −0.676 (0.004) |
| Non-US | .30 | 25.30 (0.04) | 18.25 (0.15) | 0.527 (0.002) | 0.525 (0.002) | −0.183 (0.002) | 0.284 (0.001) | −0.466 (0.003) |

Random-faker benchmark on the same HEXACO pools:

| Context | SR | % changed | Loss (%) | AIR honest | AIR faked | Mean H, faked-in | Mean H, displaced | H gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| US | .10 | 35.52 (0.04) | 9.69 (0.16) | 0.380 (0.002) | 0.385 (0.003) | 0.112 (0.002) | 0.282 (0.002) | −0.171 (0.003) |
| US | .30 | 22.35 (0.02) | 8.59 (0.15) | 0.520 (0.002) | 0.522 (0.002) | −0.008 (0.002) | 0.163 (0.002) | −0.171 (0.002) |
| Pooled | .10 | 32.10 (0.05) | 9.61 (0.18) | 0.382 (0.002) | 0.418 (0.002) | 0.173 (0.002) | 0.279 (0.003) | −0.105 (0.004) |
| Pooled | .30 | 22.54 (0.03) | 10.31 (0.14) | 0.521 (0.001) | 0.551 (0.001) | 0.038 (0.002) | 0.158 (0.002) | −0.121 (0.002) |
| Non-US | .10 | 30.90 (0.04) | 16.03 (0.13) | 0.390 (0.002) | 0.546 (0.003) | 0.277 (0.002) | 0.270 (0.003) | 0.006 (0.004) |
| Non-US | .30 | 25.93 (0.02) | 19.96 (0.12) | 0.527 (0.002) | 0.661 (0.002) | 0.104 (0.002) | 0.158 (0.002) | −0.054 (0.002) |

File: `taskC_table6_replication_means.csv` (also overt random-faker columns). Detail: `taskC_replications_detail.csv`, `taskC_replications_detail_hh_overt.csv`.

v24 Table 6 note claims replication-mean SEs of at most 0.07 points (% changed), 0.19 points (loss), 0.002 (AIR), and 0.004 (mean H). On the six-target linear replications computed here, the largest HEXACO SEs were 0.061, 0.226, 0.0025, and 0.0034. The loss SE bound of 0.19 does not hold for this specification. The published Table 6 single-pool loss values differ from these replication means by up to 0.73 points (Non-US, SR .10: 9.8 vs 9.07).

The manuscript’s 0.07 / 0.19 / 0.002 / 0.004 bounds match the four-trait script-13 summaries more closely than these six-target replications.

### C3. Censored and freed-skill forms

Committed files contain only the seed-2026 single-pool refit for the censored and freed-skill forms. No 25-replication results exist for those forms. Single-pool values are in `taskC_forms_single_pool.csv`. HEXACO examples at SR .10: US censored loss 18.3%, H gap −0.41; US freed-skill loss 18.2%, H gap −0.38; Non-US censored loss 21.2%, H gap −0.84. These are single-pool values.

---

## Task D. Validity-input sensitivity, trait-driven model

Script: `taskD_validity.py`. Primary specification, six-target linear fit, `howard`. Integrity validity held at .18.
5 pools per scenario, seeds 2026–2030. Runtime 0.60 min, so 5 pools were kept.

Fitted faking parameters do not depend on the validity inputs: `calibrate` never receives V_G, V_C, or V_H. On a probe pool, changing validities left percent hires changed, both AIRs, and the H gap unchanged, and changed percent loss.

Within every pool, percent hires changed, both AIRs, and the H gap were identical across the 21 validity cells (max within-pool SD of percent hires changed = 7e-15). Those outcomes are invariant to the validity inputs. Percent loss and absolute loss are not.

| Context | SR | % changed | AIR honest | AIR faked | H gap | Loss % min–max | Abs. loss min–max | Negative loss? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| US | .10 | 34.86 | 0.384 | 0.373 | −0.188 | 6.28–13.82 | 0.034–0.087 | no |
| US | .30 | 21.34 | 0.523 | 0.519 | −0.188 | 4.74–11.21 | 0.016–0.045 | no |
| Pooled | .10 | 29.23 | 0.384 | 0.371 | −0.216 | 4.19–11.71 | 0.024–0.070 | no |
| Pooled | .30 | 21.65 | 0.527 | 0.528 | −0.186 | 6.05–12.11 | 0.019–0.050 | no |
| Non-US | .10 | 19.77 | 0.388 | 0.368 | −0.429 | 3.40–14.73 | 0.019–0.088 | no |
| Non-US | .30 | 25.29 | 0.531 | 0.532 | −0.298 | 11.13–23.50 | 0.036–0.095 | no |

Implied observed-score validity of Conscientiousness at the default inputs (5-pool mean of r(y, C_obs)): US .151; Pooled .115; Non-US .017.

Files: `taskD_trait_validity_grid.csv`, `taskD_ranges.csv`, `taskD_obs_validity.csv`.

---

## Task E. Figure of the prevalence x magnitude grid

Script: `figure3_faking_grid.py`.
Source: `sim_sensitivity/task3_grid_summary.csv` (144 parameter cells x 2 selection ratios).
Output: `revision/manuscript/figures_apa/figure3_faking_grid.png`.
Two panels, selection ratio .10 left and .30 right. Marker shape by prevalence (.10 to .60). White fill, black edges. Dashed lines at d = 0.35 and 0.55; solid line at d = 0.45. Arial. No figure title. 300 dpi. Drawn at 6.5 in wide; saved PNG is 6.45 in wide after tight bounding box.

The PNG was opened. Axis labels, panel titles, ticks, reference lines, and the legend below the panels do not overlap or clip. Smallest lettering in the drawn figure is **8.0 pt** (tick labels and legend). Axis labels and panel titles are 9.0 pt. Scaled to 6.5 in wide, the 8.0 pt lettering prints at about 8.1 pt.

---

## Caveats, failures, and mismatches with v24

1. Task B: v24 prints 0.65 SD expected hire performance at SR .10 for the pooled applicant intercorrelation. The closed-form value is 0.6448 (0.645 in `table7`), which rounds to 0.64.
2. Task C table check of Tables 5, 6, S9, S10, and S11 found no cell mismatches after half-up rounding (270 cells).
3. Committed 25-replication files are for the four-trait script-13 model, not Table 6’s six-target linear model. Table 6 replication means were recomputed here.
4. v24 Table 6 Monte Carlo SE bounds do not all hold for the six-target linear replications (loss SE reached 0.226).
5. Censored and freed-skill outcomes remain single-pool (seed 2026). Replication results for those forms were not in the committed files and were not re-run.
6. Task A used the code applicant correlations (.007, −.074, −.272), not the rounded labels .01, −.07, −.27.
7. Task A closed-form calibration does not vary across pools; mu_f and b have MC SE 0.
8. Task D validity ranges are the requested sensitivity grid, not literature values. Five pools were enough; the 40-minute limit was not approached.
9. The random-faker benchmark in Task C is run on the six-trait pools, so its H means are not the Study 1 two-trait model.
10. Nothing under `repo\` was edited. `database\` and `data\` were not read. No packages were installed.

## Files written

Scripts: `model.py`, `study2_params.py`, `trait_model.py`, `taskA_run.py`, `taskB_closed_form.py`, `taskC_check_tables.py`, `taskC_recheck_round.py`, `verify_trait_copy.py`, `taskC_time_one.py`, `taskC_replications.py`, `taskD_validity.py`, `figure3_faking_grid.py`
Task A: `taskA_random_faker_25pools.csv`, `taskA_summary.csv`, `taskA_seeds.json`
Task B: `taskB_closed_form.csv`
Task C: `taskC_table_check.json`, `taskC_table_mismatches.csv`, `taskC_replications_detail.csv`, `taskC_replications_summary.csv`, `taskC_replications_detail_hh_overt.csv`, `taskC_replications_summary_hh_overt.csv`, `taskC_table6_replication_means.csv`, `taskC_forms_single_pool.csv`
Task D: `taskD_trait_validity_grid.csv`, `taskD_ranges.csv`, `taskD_obs_validity.csv`
Task E: `figure3_faking_grid.py` and `revision/manuscript/figures_apa/figure3_faking_grid.png`
This file: `RESULTS.md`
