# Range-restriction sensitivity: applicant vs incumbent personality–g correlations

All files for this analysis are in `W\rev\range_restriction\`. Numbers below are as estimated. Task 2 uses the published rounded inputs specified in the request. Task 3 uses unrounded meta-analytic means from `analysis_effects.csv`.

## Reproduction check

Conscientiousness bare-bones means from `analysis_effects.csv`:

- Applicants: mean r = −0.074202 (k = 20, N = 20,757), 95% CI [−0.144, −0.004]
- Incumbents: mean r = +0.032410 (k = 71, N = 18,242), 95% CI [+0.005, +0.060]
- Contrast = −0.106612, z = −2.782, p = 0.00540

Rounded to three decimals these match the published −.074 and +.032. Region coding (`country == "United States of America"` vs otherwise) reproduced US applicants +.007081 / incumbents +.013031 and non-US applicants −.271794 / incumbents +.054246.

## (i) Key numbers

### Task 1. Selected-group r(g, C) after top-down selection

Closed-form Pearson–Lawley truncation. Full grid: `task1_closed_form.csv`. Illustration at unrestricted rho = .03:

| Scenario | SR=.10 r_sel | u_g | u_C | SR=.30 r_sel | SR=.50 r_sel |
|---|---:|---:|---:|---:|---:|
| a. direct g | .0123 | .411 | 1.000 | .0154 | .0181 |
| b. direct C | .0123 | 1.000 | .411 | .0154 | .0181 |
| c. composite w=.25 | −.5035 | .950 | .501 | −.3760 | −.2812 |
| c. composite w=.50 | −.6955 | .756 | .756 | −.5614 | −.4431 |
| c. composite w=.75 | −.5035 | .501 | .950 | −.3760 | −.2812 |
| d. indirect (.31, .19) | −.0200 | .959 | .985 | −.0140 | −.0078 |
| d. weak (.15, .10) | .0178 | .991 | .996 | .0192 | .0207 |
| d. strong (.50, .30) | −.1105 | .890 | .962 | −.0920 | −.0736 |
| e. difference g−C | .7252 | .773 | .773 | .6011 | .4901 |

Direct selection on g or on C attenuates r toward zero. Top-down selection on a positively weighted g+C composite drives the selected-group correlation negative. Indirect selection on Z with corr(Z,g) > corr(Z,C) also moves r downward. Top-down selection on g−C drives the selected-group correlation upward (more positive). That is the selection pattern that raises r(g, C) among those hired.

Monte Carlo: 12 cells, 2,000,000 draws each, seed 20261224 (`task1_monte_carlo_checks.csv`). Eleven cells agreed with the closed form within .005 on r, u_g, and u_C. One cell disagreed on r: difference-score selection, rho = −.10, SR = .05, closed r = .711215, MC r = .704599, |diff| = .006616. Rechecks of that cell (`task1_mc_recheck_difference_sr05.csv`, `03_diagnostics.py`) with a theoretical cutoff, a second seed, and 8,000,000 draws all agreed within .005 (8e6 |diff| = .000443). The original .0066 gap is Monte Carlo sampling error at n_selected = 100,000.

### Task 2. Unrestricted rho implied by the observed incumbent r, and corrected contrasts

Observed incumbent r treated as the selected-group correlation: overall +.032, US +.013, non-US +.054. Corrected contrast = applicant r − inverted unrestricted rho. Uncorrected contrasts: overall −.106, US −.006, non-US −.326. Full grid: `task2_inversion_contrasts.csv`. All 189 inversions succeeded and were monotonic on the rho grid.

Corrected applicant-minus-incumbent contrast:

| Scenario | Overall SR .10 | .30 | .50 | US .10 | .30 | .50 | non-US .10 | .30 | .50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a. direct g | −.1516 | −.1361 | −.1270 | −.0246 | −.0183 | −.0146 | −.4024 | −.3766 | −.3614 |
| b. direct C | −.1516 | −.1361 | −.1270 | −.0246 | −.0183 | −.0146 | −.4024 | −.3766 | −.3614 |
| c. w=.25 | −.7319 | −.5924 | −.4771 | −.6379 | −.4946 | −.3771 | −.9445 | −.8093 | −.6966 |
| c. w=.50 | −.8002 | −.6764 | −.5656 | −.7100 | −.5831 | −.4700 | −1.0084 | −.8882 | −.7801 |
| c. w=.75 | −.7319 | −.5924 | −.4771 | −.6379 | −.4946 | −.3771 | −.9445 | −.8093 | −.6966 |
| d. (.31, .19) | −.1532 | −.1478 | −.1421 | −.0542 | −.0487 | −.0429 | −.3720 | −.3667 | −.3612 |
| d. weak | −.1180 | −.1166 | −.1152 | −.0183 | −.0169 | −.0154 | −.3377 | −.3364 | −.3350 |
| d. strong | −.2260 | −.2123 | −.1980 | −.1288 | −.1147 | −.1001 | −.4429 | −.4295 | −.4156 |
| e. g−C | +.6205 | +.4860 | +.3675 | +.7112 | +.5799 | +.4637 | +.4109 | +.2727 | +.1516 |

Magnitude relative to the uncorrected contrast, overall:

- Direct g, direct C, all three composites, and all three indirect scenarios: contrast larger in magnitude at every SR in the grid. At SR = .10 the overall magnitude increase is .046 (direct), .012 (weak indirect), .047 (baseline indirect), .120 (strong indirect), .626 (w=.25/.75), and .694 (w=.50).
- Difference-score selection: overall magnitude larger at SR = .05 through .70, and smaller at SR = .90 (corrected contrast +.0629 vs uncorrected −.106). The sign reverses in every difference-score cell.
- US: every scenario at every SR made the contrast larger in magnitude.
- non-US: every scenario except some difference-score cells made the contrast larger. Difference-score non-US magnitude was smaller at SR = .30, .50, .70, and .90.

No scenario in the grid shrinks the overall contrast to zero. The overall corrected contrast closest to zero is difference-score selection at SR = .90: +.0629.

Implied unrestricted overall rho at SR = .10: direct +.0776; weak indirect +.0440; baseline indirect +.0792; strong indirect +.1520; composite w=.50 +.7262; difference score −.6945.

### Task 3. Case II correction of each incumbent sample

Case II applied to the whole correlation treats u as the restriction on g. Applicants are uncorrected. Weights = N × A² with A = r / r_c and A = u when r = 0. SE of the mean = sqrt(weighted variance / k). Full table: `task3_caseII_meta.csv`. At u = 1.00 the incumbent means recover the uncorrected bare-bones values.

Conscientiousness, overall (applicant mean r = −0.074202):

| u | Incumbent mean | 95% CI | Contrast | 95% CI | z | p |
|---|---:|---|---:|---|---:|---:|
| 1.00 | .0324 | [.0053, .0595] | −.1066 | [−.1817, −.0315] | −2.782 | .00540 |
| 0.90 | .0361 | [.0061, .0662] | −.1103 | [−.1866, −.0341] | −2.837 | .00455 |
| 0.80 | .0408 | [.0071, .0745] | −.1150 | [−.1928, −.0373] | −2.900 | .00373 |
| 0.70 | .0469 | [.0086, .0853] | −.1212 | [−.2010, −.0413] | −2.973 | .00295 |
| 0.60 | .0553 | [.0108, .0997] | −.1295 | [−.2124, −.0465] | −3.058 | .00223 |

Conscientiousness, US (applicant +.007081): contrast −.0060 (p = .851) at u = 1.00; −.0075, −.0094, −.0120, −.0156 at u = .90, .80, .70, .60. All US CIs include zero (u = .60: [−.0886, .0575], p = .676).

Conscientiousness, non-US (applicant −.271794): contrast −.3260 (p = 1.47e−12) at u = 1.00; −.3322, −.3399, −.3499, −.3634 at u = .90, .80, .70, .60. All non-US p values remain < 1e−9.

Other traits at u = .70 (uncorrected contrast in parentheses):

| Trait | Applicant | Corrected incumbent | Contrast | 95% CI | z | p |
|---|---:|---:|---:|---|---:|---:|
| Neuroticism | −.1111 | −.1409 | +.0299 (−.0130) | [−.0185, .0783] | 1.210 | .226 |
| Extraversion | +.0163 | +.0430 | −.0267 (−.0137) | [−.0768, .0235] | −1.042 | .297 |
| Openness | +.1428 | +.2073 | −.0645 (−.0032) | [−.1153, −.0136] | −2.484 | .0130 |
| Agreeableness | +.0195 | −.0045 | +.0240 (+.0229) | [−.0259, .0739] | 0.944 | .345 |

At u = .60, Neuroticism contrast = +.0539, 95% CI [.0015, .1063], p = .0438. Openness contrast at u = .60 = −.0978, p = .000592. Extraversion and Agreeableness contrasts remain nonsignificant at every u in {1.00, .90, .80, .70, .60}.

## (ii) Factual statement

Direct or indirect range restriction among incumbents attenuates a positive incumbent Conscientiousness–g correlation toward zero, so the unrestricted incumbent correlation that would produce the observed +.032 is larger than +.032, and the applicant-minus-incumbent contrast becomes more negative. In the Case II meta-analysis the overall Conscientiousness contrast moves from −.107 at u = 1.00 to −.129 at u = .60 and remains different from zero at every u tested; the US contrast stays near zero and the non-US contrast stays large. No selection scenario in the Task 1–2 grid reduces the overall Conscientiousness contrast to zero. Top-down selection on a positively weighted g + C composite moves the hired-group correlation negative, so matching an incumbent r of +.032 requires a large positive unrestricted rho and a much larger contrast. Top-down selection on g − C is the scenario that raises the hired-group correlation; inverting it implies a negative unrestricted rho and a positive applicant-minus-incumbent contrast. For the other four traits, Case II correction with u = .70 leaves Neuroticism, Extraversion, and Agreeableness contrasts nonsignificant and makes the Openness contrast significant (−.064, p = .013).

## (iii) Caveats and items that did not work

- The database has no SDs, so u is a sensitivity parameter, not an estimated restriction ratio.
- Task 2 inversion assumes bivariate (or trivariate) normality, top-down truncation, and that the observed incumbent mean r is the selected-group correlation. It uses the published rounded inputs (−.074, +.032, +.007, +.013, −.272, +.054), not the unrounded Task 3 means.
- Task 2 contrasts have no sampling SE or CI. They are point inversions.
- Direct selection on g and direct selection on C produced identical selected-group correlations and identical inversions, as required by bivariate symmetry.
- Composite weights w = .25 and w = .75 likewise matched by symmetry.
- One Task 2 corrected contrast exceeded 1 in absolute value: non-US, composite w = .50, SR = .10, contrast = −1.0084. That is a difference of two correlations, not a correlation.
- Case II applied to the whole correlation treats u as restriction on g. It is not a multivariate correction that uses separate u_g and u_C.
- Case II used one common u for every incumbent sample. Sample-specific u values are unknown.
- Hunter–Schmidt individually corrected SEs follow `meta_lib.bare_bones`: sqrt(weighted between-sample variance / k). They are not artifact-distribution SEs with a separate sampling-error correction.
- Task 3 is bare-bones: no correction for measurement error.
- Applicants were treated as unrestricted, as specified.
- US vs non-US: US if `country == "United States of America"`; every other value, including `<Not Reported>`, is non-US. That rule reproduced the published region means.
- Military samples were not included.
- Monte Carlo used the sample quantile of the selection variable to retain the top SR. One of 12 original cells differed from the closed form by .0066 on r; rechecks of that cell agreed within .005. No closed-form vs Monte Carlo disagreement on u_g or u_C exceeded .005.
- No inversion failed. No Case II corrected incumbent r had absolute value ≥ 1 (maximum |r_c| among Conscientiousness incumbents = .600 at u = .60).
- Nothing in the repo was edited. Numbered repo scripts were not executed.

## Rerun from the original database (December 24, 2026)

The rerun read only the original workbook `Stanek and Ones - Personality Traits and Cognitive Abilities Relations Database 2023-05-16.xlsx`, sheet `Public Database`. The file MD5 was `7a44a211ba21e5c768961ce2f3a13697` and the sheet shape was 60,690 rows by 20 columns. Preparation kept g by Big Five rows, aligned r for reverse-coded constructs, dropped missing r or N and N below 10, coded stakes from Sample Type, parsed `% Male`, `Age Mean`, and `Year`, and composited by Meta-Analysis Sample ID and personality trait. That produced 3,618 effect-size rows before compositing and 2,158 sample-by-trait rows after compositing. Meta-analysis functions were copied unchanged into a local module. Scripts 01-04 were rerun with the same settings and random seed as the earlier analysis.

The prepared dataset was compared with the earlier reference file of 2,158 rows. Row counts matched, no sample-by-trait key was present in only one file, the maximum absolute differences in r and in N were 0, and stakes, sample_type, country, and first_author had 0 mismatches. Seven output CSV files were compared with the earlier baseline: six aggregate files in this folder and the sample-level Case II file. All seven had the same shape and columns, maximum absolute numeric difference 0, and 0 differing non-numeric cells.

No number reported above changed.
