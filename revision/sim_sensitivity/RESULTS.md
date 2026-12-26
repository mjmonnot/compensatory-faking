# Monte Carlo sensitivity analysis: applicant faking selection consequences

Work folder: `revision/sim_sensitivity/`
Python: `python` (3.14.11)
Seeds: `seeds.json`
Model source copied from read-only `repo\code\09_selection_simulation.py` (`calibrate`, `simulate`). Numbered repo scripts were not executed or imported.

Pool n = 200,000. Primary calibration: p_fake = .40, sigma = .50, d target = .45, V_G = .31, V_C = .19 unless a task states otherwise.

Paper comparison claims used here: 22-36% of hires changed; 8-19% lower mean performance at 40% prevalence.

---

## Task 0. Reproduction of the six primary rows

Independent-seed reimplementation (one pool per condition). Published values are from `output_committed\table7_selection_consequences.csv` Part B.

| Context | SR | Seed | Pub hires % | Rep hires % | Pub loss % | Rep loss % | Pub AI honest | Rep AI honest | Pub AI faked | Rep AI faked | Within stated bands |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| US | .10 | 10001 | 35.8 | 35.5 | 10.3 | 9.1 | .396 | .360 | .390 | .369 | no |
| US | .30 | 10002 | 22.5 | 22.2 | 8.4 | 8.6 | .529 | .523 | .515 | .520 | yes |
| Pooled | .10 | 10003 | 32.3 | 32.1 | 8.9 | 10.5 | .394 | .401 | .443 | .420 | no |
| Pooled | .30 | 10004 | 22.5 | 22.7 | 10.8 | 9.8 | .530 | .523 | .556 | .555 | yes |
| Non-US | .10 | 10005 | 30.8 | 31.4 | 15.0 | 18.4 | .371 | .387 | .515 | .542 | no |
| Non-US | .30 | 10006 | 26.0 | 25.8 | 18.7 | 20.1 | .538 | .533 | .663 | .670 | yes |

Stated bands: about 0.5 pp on percent hires changed, about 1.5 points on percent performance loss, .03 on AI ratios.

Independent-seed rows did not all fall inside those bands. Diagnosis:

1. Calibration matched published mu_f and b (US 1.252 / .011; Pooled 1.261 / .307; Non-US 1.374 / 1.093).
2. Replaying the original sequential RNG (`default_rng(2026)`, original call order) reproduced all six published rows exactly, including rounded percents and AI ratios (`task0_rng_replay.csv`). The copied model is the published model.
3. Twenty additional independent pools per condition (`task0_mc_spread.csv`) gave means close to the published values. Single-pool SD of percent performance loss was about 0.5 to 0.9 points; single-pool SD of AI ratios was about .006 to .014. Some published AI and loss values sit more than the stated band away from the 20-pool mean (Non-US SR .10 AI faked: published .515, 20-pool mean .549, SD .014).

The independent-seed mismatches are Monte Carlo variation from a different RNG stream, not a coding discrepancy. Later tasks therefore use multi-pool means.

---

## Task 1. Sensitivity to validity inputs

V_C in {.10, .13, .16, .19, .22, .25, .28} crossed with V_G in {.23, .31, .40}. These ranges are sensitivity bounds chosen for this analysis, not literature values.

Design: 5 pools per context (seeds in `seeds.json`). The same pool was scored under every V_G x V_C x SR cell so that invariance of selection outcomes to the validity inputs could be checked. y was redrawn for each validity pair. Means and Monte Carlo SEs are in `task1_validity_grid_summary.csv`.

### Dependence check

Within each pool, percent hires changed and both AI ratios were identical across the 21 validity cells (max within-pool SD of percent hires changed = 1.4e-14). Those outcomes do not depend on V_G or V_C. Percent performance loss and absolute performance loss (perf_honest - perf_faked, SD units) do depend on the validity inputs.

### Range of cell means across the validity grid

| Context | SR | % hires changed | % perf loss min-max | Abs loss min-max (SD) | AI honest | AI faked |
|---|---:|---:|---:|---:|---:|---:|
| US | .10 | 35.66 | 6.11-12.49 | .031-.080 | .372 | .384 |
| US | .30 | 22.25 | 5.30-11.26 | .014-.046 | .522 | .522 |
| Pooled | .10 | 32.10 | 8.23-10.03 | .032-.077 | .386 | .422 |
| Pooled | .30 | 22.55 | 8.56-11.29 | .021-.055 | .525 | .556 |
| Non-US | .10 | 30.86 | 11.23-21.52 | .067-.127 | .389 | .549 |
| Non-US | .30 | 25.99 | 15.86-24.53 | .054-.098 | .530 | .662 |

Baseline cell (V_G = .31, V_C = .19), 5-pool means: US 8.89% / 8.19%; Pooled 9.57% / 9.69%; Non-US 15.64% / 19.96% loss at SR .10 / .30.

US percent loss fell below 8% in several low-V_C cells (minimum 5.30% at SR .30, V_G = .31, V_C = .10). Non-US percent loss exceeded 19% in several cells (maximum 24.53% at SR .30, V_G = .40, V_C = .10). Absolute loss remained positive in every cell.

In US and Pooled, higher V_C generally raised percent loss. In Non-US, higher V_C generally lowered percent loss while absolute loss stayed in a narrower band, because honest-hire mean performance rose with V_C.

---

## Task 2. Self-consistent validity

For each context, corr(y, C_obs) was estimated on 8 pools over honest V_C from .00 to .90 in steps of .01, with V_G held at .31 and faking held at the primary calibration. v* was solved by linear interpolation.

Observed-score validity at baseline honest V_C = .19 (8-pool curve): US .152; Pooled .117; Non-US .029.

| Context | Contamination | v* | corr(y, C_obs) at v* |
|---|---|---:|---:|
| US | full: corr(y, C_obs) = .19 | .237 | .190 |
| US | half: 0.5*corr(y, C_obs) + 0.5*v = .19 | .210 | .170 |
| Pooled | full | .281 | .190 |
| Pooled | half | .230 | .150 |
| Non-US | full | .426 | .190 |
| Non-US | half | .286 | .094 |

Outcomes under v* (5 pools; selection outcomes unchanged from the V_C = .19 baseline on the same seeds):

| Contamination | Context | SR | V_C | % hires changed | % perf loss (MCSE) | Abs loss | AI honest | AI faked |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| full | US | .10 | .237 | 35.58 | 10.59 (.25) | .068 | .381 | .391 |
| full | US | .30 | .237 | 22.38 | 9.59 (.25) | .040 | .519 | .523 |
| full | Pooled | .10 | .281 | 32.14 | 10.10 (.30) | .071 | .379 | .416 |
| full | Pooled | .30 | .281 | 22.45 | 11.02 (.27) | .050 | .522 | .548 |
| full | Non-US | .10 | .426 | 31.02 | 10.68 (.10) | .092 | .393 | .554 |
| full | Non-US | .30 | .426 | 26.00 | 15.18 (.18) | .085 | .532 | .666 |
| half | US | .10 | .210 | 35.58 | 10.11 (.27) | .062 | .381 | .391 |
| half | US | .30 | .210 | 22.38 | 9.11 (.26) | .036 | .519 | .523 |
| half | Pooled | .10 | .230 | 32.14 | 9.99 (.33) | .064 | .379 | .416 |
| half | Pooled | .30 | .230 | 22.45 | 10.77 (.30) | .044 | .522 | .548 |
| half | Non-US | .10 | .286 | 31.02 | 13.55 (.13) | .094 | .393 | .554 |
| half | Non-US | .30 | .286 | 26.00 | 17.47 (.27) | .078 | .532 | .666 |
| baseline | US | .10 | .190 | 35.58 | 9.72 (.29) | .057 | .381 | .391 |
| baseline | US | .30 | .190 | 22.38 | 8.71 (.27) | .033 | .519 | .523 |
| baseline | Pooled | .10 | .190 | 32.14 | 9.89 (.36) | .059 | .379 | .416 |
| baseline | Pooled | .30 | .190 | 22.45 | 10.54 (.33) | .040 | .522 | .548 |
| baseline | Non-US | .10 | .190 | 31.02 | 16.47 (.16) | .096 | .393 | .554 |
| baseline | Non-US | .30 | .190 | 26.00 | 19.85 (.36) | .074 | .532 | .666 |

Percent hires changed under v* remained 22.4-35.6%. Percent performance loss under v* remained positive in every primary condition: full contamination 9.59-15.18%; half contamination 9.11-17.47%. Direction of the performance loss survived. Rough size: US and Pooled losses stayed near the baseline 8-11% band and rose slightly. Non-US percent loss fell relative to baseline (full: 10.68% and 15.18% versus baseline 16.47% and 19.85%) because honest-hire mean performance rose with v*. Absolute Non-US loss stayed near .08-.09 SD.

The published .19 Conscientiousness validity, if treated as an observed-score validity under this faking model, corresponds to a higher honest validity, especially in Non-US. That correction did not reverse the sign of the performance loss.

---

## Task 3. Prevalence x magnitude grid without calibration

Calibration dropped. rho0 = .032, sigma = .50, V_G = .31, V_C = .19. Grid: p_fake in {.10, .20, .30, .40, .50, .60}; mu_f in {0.25, 0.50, 0.75, 1.00, 1.50, 2.00}; b in {0, .10, .20, .40}; SR in {.10, .30}. Three pools per cell. Full cell table: `task3_grid_summary.csv`.

Flag: implied pool mean shift d in [.35, .55]. This is an illustrative tolerance band around the published d = .45, not a published confidence interval.

30 of 144 parameter cells (60 of 288 SR-specific rows) fell in the band.

### Flagged cells (d in [.35, .55])

| SR | n cells | d | r(g, C_obs) | SD ratio C | % hires changed | % perf loss | AI honest | AI faked |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| .10 | 30 | .350-.548 | -.190 to .023 | 1.124-1.416 | 24.01-46.24 | 5.53-17.36 | .368-.395 | .368-.453 |
| .30 | 30 | .350-.548 | -.190 to .023 | 1.124-1.416 | 16.65-29.38 | 4.88-17.18 | .508-.531 | .510-.581 |

Smallest flagged percent loss:
- SR .10: 5.53% at p_fake = .50, mu_f = 0.75, b = .10, d = .357
- SR .30: 4.88% at p_fake = .50, mu_f = 0.75, b = 0, d = .352

Largest flagged percent loss:
- SR .10: 17.36% at p_fake = .30, mu_f = 2.00, b = 0, d = .498
- SR .30: 17.18% at p_fake = .30, mu_f = 2.00, b = .40, d = .502

### Whole grid

| SR | n cells | d | r(g, C_obs) | SD ratio C | % hires changed | % perf loss | AI honest | AI faked |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| .10 | 144 | .025-.969 | -.201 to .024 | 1.015-1.504 | 4.06-46.24 | 0.89-17.36 | .368-.398 | .360-.453 |
| .30 | 144 | .025-.969 | -.201 to .024 | 1.015-1.504 | 2.80-30.76 | 0.72-17.59 | .508-.531 | .509-.583 |

At p_fake = .40 only (24 parameter cells): SR .10 hires 13.68-45.22%, loss 2.35-14.41%; SR .30 hires 9.06-30.76%, loss 2.18-17.59%. Implied d ranged .097-.653.

Percent performance loss was positive in every grid cell. Several flagged cells had percent hires changed outside 22-36% and percent loss below 8%.

This grid uses rho0 = .032 only. It does not recompute the US or Non-US calibrated contexts.

---

## Comparison with the paper's stated conclusions

Published primary rows: hires changed 22.5-35.8%; performance loss 8.4-18.7%.

Results that weaken or sit outside those stated ranges:

- Task 1: US percent loss reached 5.30% (below 8%). Non-US percent loss reached 24.53% (above 19%). Hires changed stayed at the calibrated primary values because they do not depend on validity.
- Task 2: Non-US percent loss under full contamination fell to 10.68% and 15.18%. US and Pooled losses stayed inside 8-19%. Hires changed stayed inside 22-36%.
- Task 3 flagged cells: hires changed 16.65-46.24%; percent loss 4.88-17.36%. Both ranges extend outside 22-36% and 8-19%.
- Task 3 at p_fake = .40 without calibration: hires changed 9.06-45.22%; percent loss 2.18-17.59%.

Direction of performance loss (faked hiring lower mean true performance than honest hiring) held in every computed cell of Tasks 1-3.

---

## Caveats and failures

- Independent-seed Task 0 did not meet the stated single-draw bands on three of six rows. Exact RNG replay matched the published table. Analysis continued after that diagnosis.
- Task 1 validity ranges are analyst-chosen sensitivity bounds, not literature values.
- Task 1 used the same 5 pools across validity cells within a context. MCSEs therefore describe pool-to-pool variation, not independent draws per validity cell.
- Task 2 v* was solved on an 8-pool correlation curve with linear interpolation on a .01 grid. Outcome re-runs used 5 different pools; corr(y, C_obs) on those pools was .189-.191 at the full-contamination v*, not exactly .19.
- Task 2 assumes the validation contamination process matches this applicant-pool faking model. Half contamination is the specified mixture 0.5*corr(y, C_obs) + 0.5*v = .19.
- Task 2 holds V_G at .31. It does not apply the same contamination correction to cognitive-ability validity.
- Task 3 drops calibration, uses rho0 = .032 only, and uses 3 pools per cell. MCSEs from 3 pools are coarse.
- The Task 3 d band [.35, .55] is illustrative, not a confidence interval.
- Percent performance loss divides by mean true performance of honest hires. Absolute SD loss can move differently from percent loss when V_C changes.
- No cell in Tasks 1-3 produced a negative performance loss. No solver failure occurred in Task 2; all six v* roots were found on the evaluated grid.
- Nothing under `W\repo` was edited. No packages were installed.

## Files written

Scripts: `model.py`, `run_task0.py`, `diagnose_task0.py`, `run_tasks_1_to_3.py`, `extract_summaries.py`
Task 0: `task0_reproduction.csv`, `task0_summary.json`, `task0_rng_replay.csv`, `task0_mc_spread.csv`
Task 1: `task1_validity_grid_detail.csv`, `task1_validity_grid_summary.csv`, `task1_validity_dependence_check.csv`, `task1_validity_grid_ranges.csv`
Task 2: `task2_validity_curves.csv`, `task2_vstar_solutions.csv`, `task2_outcomes_detail.csv`, `task2_outcomes_summary.csv`
Task 3: `task3_grid_detail.csv`, `task3_grid_summary.csv`, `task3_flagged_cells.csv`, `task3_grid_ranges.csv`
Other: `seeds.json`, `RESULTS.md`
