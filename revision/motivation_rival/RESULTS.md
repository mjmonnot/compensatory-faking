# Test-taking motivation rival account: formal predictions and data

All values below are computed in this folder. Confirmation: Conscientiousness applicants mean r = -0.074202 (rounds to -.074; k = 20, N = 20,757); incumbents mean r = 0.032410 (rounds to +.032; k = 71, N = 18,241.5). Unrounded applicant-minus-incumbent contrast = -0.106612, 95% CI [-0.181723, -0.031502], z = -2.782, p = .0054. Paper-rounded targets used in Task 3: overall contrast -.106; non-US contrast -.326.

## Closed form (Task 1)

G, C, and M are standardized. corr(G, C) = rho0, corr(M, C) = r_MC, corr(M, G) = r_MG.

High stakes: G_obs = G, so corr(G_obs, C) = rho0.

Low stakes: G_obs = G + lambda * M.

Var(G_obs) = 1 + lambda^2 + 2 * lambda * r_MG

corr(G_obs, C) = (rho0 + lambda * r_MC) / sqrt(1 + lambda^2 + 2 * lambda * r_MG)

Effort variance share: s = lambda^2 / Var(G_obs). When r_MG = 0 this is s = lambda^2 / (1 + lambda^2), so lambda = sqrt(s / (1 - s)) and

corr_low = rho0 * sqrt(1 - s) + r_MC * sqrt(s)

contrast (high minus low) = rho0 * (1 - sqrt(1 - s)) - r_MC * sqrt(s)

When r_MG != 0, lambda is the positive root of lambda^2 * (1 - s) - 2 * s * r_MG * lambda - s = 0.

Predicted high-stakes correlation equals rho0 in every cell.

## Task 1a. Predicted high-minus-low contrast, r_MG = 0

### rho0 = 0

| r_MC \ s | .02 | .05 | .10 | .15 | .20 | .30 |
|---|---|---|---|---|---|---|
| .10 | -.0141 | -.0224 | -.0316 | -.0387 | -.0447 | -.0548 |
| .20 | -.0283 | -.0447 | -.0632 | -.0775 | -.0894 | -.1095 |
| .30 | -.0424 | -.0671 | -.0949 | -.1162 | -.1342 | -.1643 |
| .40 | -.0566 | -.0894 | -.1265 | -.1549 | -.1789 | -.2191 |
| .50 | -.0707 | -.1118 | -.1581 | -.1936 | -.2236 | -.2739 |

### rho0 = .03

| r_MC \ s | .02 | .05 | .10 | .15 | .20 | .30 |
|---|---|---|---|---|---|---|
| .10 | -.0138 | -.0216 | -.0301 | -.0364 | -.0416 | -.0499 |
| .20 | -.0280 | -.0440 | -.0617 | -.0751 | -.0863 | -.1046 |
| .30 | -.0421 | -.0663 | -.0933 | -.1138 | -.1310 | -.1594 |
| .40 | -.0563 | -.0887 | -.1250 | -.1526 | -.1757 | -.2142 |
| .50 | -.0704 | -.1110 | -.1566 | -.1913 | -.2204 | -.2690 |

### rho0 = .05

| r_MC \ s | .02 | .05 | .10 | .15 | .20 | .30 |
|---|---|---|---|---|---|---|
| .10 | -.0136 | -.0211 | -.0291 | -.0348 | -.0394 | -.0466 |
| .20 | -.0278 | -.0435 | -.0607 | -.0736 | -.0842 | -.1014 |
| .30 | -.0419 | -.0658 | -.0923 | -.1123 | -.1289 | -.1561 |
| .40 | -.0561 | -.0882 | -.1239 | -.1510 | -.1736 | -.2109 |
| .50 | -.0702 | -.1105 | -.1555 | -.1897 | -.2183 | -.2657 |

r_MG = .10 grids are in `task1_contrast_grid_rho0_*_rMG_0.10.csv`. With rho0 = 0 the r_MG = .10 contrasts match r_MG = 0. With rho0 > 0 the r_MG = .10 contrasts are slightly smaller in magnitude.

Simulation (1,000,000 draws, seed 20261224) matched the closed form within .0022 on r_low and within .0004 on the contrast in four cells (`task1_simulation_checks.csv`).

## Task 1b. Cells that reach the observed contrasts

r_MG = 0, 90 cells: 37 have contrast <= -.106; 8 lie within .010 of -.106; 0 have contrast <= -.326; 0 lie within .010 of -.326.

Cells within .010 of -.106:

| rho0 | r_MC | s | predicted contrast | predicted r_low |
|---|---|---|---|---|
| 0 | .20 | .30 | -.1095 | +.1095 |
| 0 | .50 | .05 | -.1118 | +.1118 |
| .03 | .20 | .30 | -.1046 | +.1346 |
| .03 | .30 | .15 | -.1138 | +.1438 |
| .03 | .50 | .05 | -.1110 | +.1410 |
| .05 | .20 | .30 | -.1014 | +.1514 |
| .05 | .30 | .15 | -.1123 | +.1623 |
| .05 | .50 | .05 | -.1105 | +.1605 |

Closest cell to -.106: rho0 = .03, r_MC = .20, s = .30, contrast = -.1046.

Largest-magnitude cell on the grid: rho0 = 0, r_MC = .50, s = .30, contrast = -.2739. Gap to -.326 is .052.

Reproducing -.106 requires either a large effort share (s = .15 to .30) or a large effort-Conscientiousness correlation (r_MC = .50). Reproducing -.326 is outside the grid.

r_MG = .10: same counts (37 reach -.106; 0 reach -.326).

## Task 1c. Predicted high-stakes correlation

In all 180 cells, predicted high-stakes r = rho0, which is 0, .03, or .05. Predicted low-stakes r on the grid ranges from +.014 to +.316. The account as specified does not produce a negative applicant correlation.

## Task 1d. Trait-general vs trait-specific contrasts

The contrast is a function of r_MC. Illustration at rho0 = .03, s = .10, r_MG = 0:

| r_MC | r_high | r_low | contrast |
|---|---|---|---|
| 0 | .030 | .0285 | +.0015 |
| .05 | .030 | .0443 | -.0143 |
| .10 | .030 | .0601 | -.0301 |
| .30 | .030 | .1233 | -.0933 |
| .50 | .030 | .1866 | -.1566 |

A trait with r_MC near 0 has a near-zero contrast (only the small attenuation term rho0 * (1 - sqrt(1 - s))). A trait with positive r_MC has a negative high-minus-low contrast. The account therefore predicts trait-specific contrasts whose size tracks each trait's correlation with test-taking effort. It predicts trait-general contrasts only if several traits share similar r_MC.

## Task 2. Bare-bones means and applicant-minus-group contrasts

Low-stakes pooled = incumbents + students + community. Military is reported in the means file and is not one of the four comparison groups.

### Means (r, k, N, 95% CI)

| Trait | Applicants | Incumbents | Students | Community | Military |
|---|---|---|---|---|---|
| N | -.111, 21, 22775 [-.144, -.078] | -.098, 83, 20634 [-.124, -.073] | -.055, 295, 84840 [-.066, -.045] | -.073, 93, 73310 [-.086, -.061] | -.100, 36, 31580 [-.122, -.078] |
| E | +.016, 15, 13137 [-.020, +.053] | +.030, 66, 16822 [+.006, +.054] | -.022, 263, 95564 [-.033, -.010] | -.017, 92, 76025 [-.032, -.001] | -.014, 21, 16140 [-.045, +.018] |
| O | +.143, 13, 13756 [+.115, +.171] | +.146, 49, 10634 [+.115, +.177] | +.170, 198, 74456 [+.148, +.192] | +.233, 60, 52544 [+.212, +.254] | +.133, 19, 9861 [+.097, +.170] |
| A | +.019, 11, 18848 [-.015, +.054] | -.003, 64, 17238 [-.029, +.022] | -.012, 200, 75721 [-.025, +.001] | -.041, 45, 49694 [-.061, -.022] | +.023, 23, 21006 [-.009, +.055] |
| C | -.074, 20, 20757 [-.144, -.004] | +.032, 71, 18242 [+.005, +.060] | -.024, 173, 58015 [-.037, -.012] | -.002, 57, 54120 [-.020, +.016] | +.012, 22, 21372 [-.017, +.040] |

Pooled low-stakes C: r = -.007, k = 301, N = 130377, 95% CI [-.017, +.002].

### Applicant-minus-comparison contrast (diff [95% CI], z, p)

| Trait | vs incumbents | vs students | vs community | vs pooled low-stakes |
|---|---|---|---|---|
| N | -.013 [-.055, +.029], z=-0.61, p=.540 | -.056 [-.090, -.021], z=-3.18, p=.001 | -.038 [-.073, -.003], z=-2.11, p=.035 | -.043 [-.077, -.010], z=-2.53, p=.011 |
| E | -.014 [-.057, +.030], z=-0.61, p=.540 | +.038 [-.000, +.076], z=1.94, p=.052 | +.033 [-.007, +.072], z=1.63, p=.102 | +.031 [-.006, +.068], z=1.64, p=.101 |
| O | -.003 [-.045, +.039], z=-0.15, p=.881 | -.027 [-.063, +.009], z=-1.49, p=.136 | -.090 [-.125, -.055], z=-5.02, p<.001 | -.049 [-.081, -.017], z=-3.02, p=.002 |
| A | +.023 [-.020, +.066], z=1.05, p=.294 | +.032 [-.005, +.069], z=1.69, p=.091 | +.061 [+.021, +.101], z=3.00, p=.003 | +.041 [+.005, +.077], z=2.23, p=.026 |
| C | -.107 [-.182, -.032], z=-2.78, p=.005 | -.050 [-.121, +.021], z=-1.37, p=.169 | -.072 [-.144, +.000], z=-1.95, p=.051 | -.067 [-.138, +.004], z=-1.86, p=.063 |

Significant at .05: N vs students, community, pooled; O vs community, pooled; A vs community, pooled; C vs incumbents.

Not significant at .05: all five traits vs incumbents except C; E vs all four groups; O vs incumbents and students; A vs incumbents and students; C vs students, community, and pooled low-stakes.

Conscientiousness ordering of mean r (most positive to most negative): incumbents +.032, military +.012, community -.002, students -.024, applicants -.074. Pooled low-stakes = -.007.

Regional C (country == United States of America vs otherwise): US applicants +.007 (k=10, N=14707); US incumbents +.013; US contrast -.006, p=.851. Non-US applicants -.272 (k=10, N=6050); non-US incumbents +.054; non-US contrast -.326, 95% CI [-.416, -.236], z=-7.08, p<.001.

## Task 3. Fraction of observed contrast under two sensitivity corners

Corners are sensitivity bounds chosen for this analysis. They are not literature values.

Primary case r_MG = 0. Fraction = predicted contrast / observed contrast.

| Corner | rho0 | predicted contrast | predicted applicant r | fraction of -.106 | fraction of -.326 | gap: -.074 - rho0 | gap: -.272 - rho0 | gap: +.007 - rho0 |
|---|---|---|---|---|---|---|---|---|
| generous r_MC=.30, s=.10 | 0 | -.0949 | 0 | .895 | .291 | -.074 | -.272 | +.007 |
| generous r_MC=.30, s=.10 | .03 | -.0933 | .03 | .880 | .286 | -.104 | -.302 | -.023 |
| generous r_MC=.30, s=.10 | .05 | -.0923 | .05 | .871 | .283 | -.124 | -.322 | -.043 |
| extreme r_MC=.50, s=.30 | 0 | -.2739 | 0 | 2.584 | .840 | -.074 | -.272 | +.007 |
| extreme r_MC=.50, s=.30 | .03 | -.2690 | .03 | 2.537 | .825 | -.104 | -.302 | -.023 |
| extreme r_MC=.50, s=.30 | .05 | -.2657 | .05 | 2.507 | .815 | -.124 | -.322 | -.043 |

If motivation were the only process, the applicant correlation would equal rho0. Observed applicant values sit below every rho0 in {0, .03, .05} for the overall pool and the non-US pool. The US applicant value +.007 sits .007 above rho0 = 0 and .023 below rho0 = .03.

Using unrounded estimated contrasts (-.106612 overall, -.326040 non-US) changes the fractions by less than .006.

r_MG = .10 fractions are in `task3_corners.csv`. They are equal to the r_MG = 0 fractions when rho0 = 0 and slightly smaller when rho0 > 0.

The generous corner can produce about 87-90% of the overall contrast of -.106 and about 28-29% of the non-US contrast of -.326. The extreme corner can produce a contrast larger than -.106 (about 2.5 times) and about 82-84% of -.326. Neither corner produces a negative applicant correlation.

## Task 4. Bottom line

(i) What the account can and cannot explain. The motivation account can produce a negative high-minus-low contrast because low-stakes observed ability can correlate positively with Conscientiousness when effort correlates with Conscientiousness. Under the generous sensitivity corner it can produce most of the overall incumbent contrast in magnitude. Under the extreme corner it can produce a contrast larger than the overall contrast and most of the non-US contrast in magnitude. The account cannot produce a negative high-stakes correlation when rho0 >= 0. It therefore cannot, by itself, produce the observed applicant values -.074 (overall) or -.272 (non-US).

(ii) Observed features consistent with the account. Positive incumbent C-g (+.032 overall, +.054 non-US). Near-zero US applicant C-g (+.007) together with a near-zero US incumbent value (+.013) and a nonsignificant US contrast. A near-zero contrast for a trait whose r_MC is near 0. Direction of the C applicant-incumbent contrast (applicants lower than incumbents).

(iii) Observed features not consistent with the account as a complete explanation. Negative overall applicant C-g (-.074), whose 95% CI excludes 0. Negative non-US applicant C-g (-.272). Non-US contrast -.326, which no grid cell reaches. C-g is not most positive in the low-stakes groups that would typically be treated as lowest-motivation research samples: students -.024 and community -.002 sit below incumbents +.032. Applicant-minus-student, applicant-minus-community, and applicant-minus-pooled-low-stakes C contrasts are not significant at .05. Other traits show significant applicant contrasts against some low-stakes groups (N vs students/community/pooled; O vs community/pooled; A vs community/pooled).

## Caveats

- rho0, r_MC, s, and r_MG are grid values. They are not estimated from `analysis_effects.csv`.
- The two Task 3 corners are sensitivity bounds for this analysis, not published parameter estimates.
- The model sets high-stakes observed ability equal to G. Incomplete applicant effort would move the high-stakes correlation away from rho0.
- The model leaves observed Conscientiousness equal to C. Personality-score distortion is outside this rival.
- corr(M, G) = 0 is the primary case. The r_MG = .10 variant changes predicted contrasts only slightly.
- Bare-bones estimates are uncorrected for measurement error and range restriction.
- Subgroup z tests use independent-sample bare-bones standard errors.
- Non-US is coded as country other than "United States of America". One C applicant sample and three C incumbent samples have country "<Not Reported>" and enter the non-US pool. Two C incumbent samples are US-Canada combinations and also enter non-US.
- Military is mixed stakes and is excluded from the pooled low-stakes comparison.
- Other/unreported stakes rows are unused.
- Task 2 C vs community p = .051 and C vs pooled p = .063 are not significant at .05.
- Reproducing the overall contrast on the grid still requires predicted low-stakes r of about +.11 to +.16, whereas observed incumbent r is +.032 and observed pooled low-stakes r is -.007.
- Simulation Monte Carlo error at N = 1,000,000 is on the order of .001.

## Rerun from the original database (December 24, 2026)

The analysis was rerun from the original database file `Stanek and Ones - Personality Traits and Cognitive Abilities Relations Database 2023-05-16.xlsx`, sheet `Public Database`. The file MD5 was 7a44a211ba21e5c768961ce2f3a13697 and the sheet shape was 60,690 rows by 20 columns.

Rows were kept when the cognitive construct was g and the personality construct was one of the Big Five. Correlations were reversed when the database marked a personality or cognitive reversal. Rows with missing aligned r or N, and rows with N below 10, were dropped. Stakes were coded from sample type. Percent male and mean age were converted to numbers after removal of a trailing question mark. Year was the first four-digit number in the Year field. Dependent effects were composited by Meta-Analysis Sample ID and trait: mean aligned r, median N, count of effects, first mode of stakes, sample type, and country, median year, percent male, and mean age, and the first author string. This produced 3,618 effect rows and 2,158 independent sample-by-trait rows. The preparation code did not write an intermediate data file.

The prepared dataset was compared with the earlier reference file of 2,158 rows. Row counts matched. No sample-by-trait key was present in only one file. The maximum absolute difference in r was 0. The maximum absolute difference in N was 0. There were 0 mismatches in stakes, sample type, country, and first author.

Twenty-three analysis CSV files and `run_summary.txt` were compared with the earlier outputs of the same names. All 24 files had the same shape and columns. Every numeric difference was 0. Every non-numeric cell matched. `run_summary.txt` matched line by line. The 5 × 4 summary table (`task2_table_5x4.csv`) had no generating code in the first run; the script now writes it from the contrasts, and the regenerated table matched the earlier one.

No number reported above changed.
