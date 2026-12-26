# Study 2 rerun with published inputs (sim_v4)

Seeds 2026–2050. Each pool had 200,000 applicants. The honest-score correlation matrices were positive definite in all three scenarios for both honesty-humility sources before any pool was drawn.

## Smallest eigenvalues

Honest-score correlation matrix eigenvalues

howard US: min=0.304486 PD=True eigs=[0.304486, 0.497163, 0.579250, 0.996582, 1.185070, 2.437449]
howard Pooled: min=0.304115 PD=True eigs=[0.304115, 0.496982, 0.579331, 0.996436, 1.185346, 2.437789]
howard Non-US: min=0.303617 PD=True eigs=[0.303617, 0.496613, 0.578103, 0.997636, 1.185700, 2.438332]
overt US: min=0.297638 PD=True eigs=[0.297638, 0.533889, 0.648491, 0.987008, 1.047865, 2.485109]
overt Pooled: min=0.297155 PD=True eigs=[0.297155, 0.533745, 0.648444, 0.988854, 1.046340, 2.485463]
overt Non-US: min=0.296466 PD=True eigs=[0.296466, 0.532335, 0.648403, 0.991925, 1.044848, 2.486023]

## Pool counts

| Analysis | Pools | Seeds |
|---|---|---|
| Primary conditions, both honesty-humility sources, both models | 25 | 2026–2050 |
| Observed Conscientiousness validity, trait-driven model | 25 | 2026–2050 |
| Validity grid, trait-driven model | 5 | 2026–2030 |
| Censored form, both honesty-humility sources | 25 | 2026–2050 |
| Freed-skill form, both honesty-humility sources | 25 | 2026–2050 |
| Who fakes: field, field with nonsignificant correlations set to zero, laboratory | 25 | 2026–2050 |
| Prevalence sweep of the trait-driven model | 25 | 2026–2050 |
| Social-desirability model | 25 | 2026–2050 |
| Noise SD and need-weight sensitivity | 5 | 2026–2030 |

One primary replication took 8.2 s. One censored replication took 29.3 s, and 25 pools took 12.2 min before parallel load, so 25 pools were used. The same rule was applied to the other forms and sensitivity sets.

## Analyses left unchanged

`sim_sensitivity/model.py` draws only GMA and Conscientiousness. It uses validities .31 and .19, Black–White differences 0.79 and −0.07, minority proportion 1/6, and the scenario Conscientiousness–GMA correlations. It does not import the self-esteem, Emotional Stability, Agreeableness, honesty-humility, or social-desirability inputs that changed. `sim_sensitivity/run_tasks_1_to_3.py` imports only those two-trait constants. `sim_v3/taskA_run.py` uses `sim_v3/model.py`, which has the same two-trait constants. `sim_v3/taskB_closed_form.py` uses V_G, V_C, D_G, D_C, and P_MIN only. Those files were left as they are.

The six-trait random-faker benchmark uses the same pools as the trait-driven model. Its calibration uses only the Conscientiousness–GMA targets, but the realized GMA, Conscientiousness, and honesty-humility draws change when the correlation matrix changes. Across both honesty-humility sources, random-faker means moved by at most 0.130 percentage points for hires changed, 0.384 percentage points for performance loss, 0.0027 for the adverse impact ratio, and 0.0053 for the honesty-humility difference.

## Primary outcomes, HEXACO

Trait-driven model:

| Scenario | Selection ratio | Hires changed (%) | Performance loss (%) | AIR honest | AIR faked | H gap |
|---|---|---|---|---|---|---|
| US | .10 | 34.8 | 9.6 | .38 | .37 | −0.20 |
| US | .30 | 21.3 | 8.2 | .52 | .51 | −0.18 |
| All applicants | .10 | 29.2 | 7.7 | .38 | .36 | −0.21 |
| All applicants | .30 | 21.6 | 9.5 | .52 | .52 | −0.19 |
| Non-US | .10 | 19.8 | 9.1 | .39 | .36 | −0.42 |
| Non-US | .30 | 25.2 | 17.9 | .53 | .53 | −0.30 |

Random-faker model on the same pools:

| Scenario | Selection ratio | Hires changed (%) | Performance loss (%) | AIR honest | AIR faked | H gap |
|---|---|---|---|---|---|---|
| US | .10 | 35.5 | 9.7 | .38 | .39 | −0.17 |
| US | .30 | 22.4 | 8.6 | .52 | .52 | −0.17 |
| All applicants | .10 | 32.1 | 9.7 | .38 | .42 | −0.10 |
| All applicants | .30 | 22.5 | 10.3 | .52 | .55 | −0.12 |
| Non-US | .10 | 30.9 | 16.2 | .39 | .55 | 0.00 |
| Non-US | .30 | 25.9 | 19.8 | .53 | .66 | −0.05 |

## Primary outcomes, overt integrity-test correlations

Trait-driven model:

| Scenario | Selection ratio | Hires changed (%) | Performance loss (%) | AIR honest | AIR faked | H gap |
|---|---|---|---|---|---|---|
| US | .10 | 34.8 | 9.8 | .38 | .37 | −0.30 |
| US | .30 | 21.3 | 8.3 | .52 | .51 | −0.28 |
| All applicants | .10 | 29.3 | 7.8 | .39 | .37 | −0.34 |
| All applicants | .30 | 21.6 | 9.6 | .52 | .52 | −0.28 |
| Non-US | .10 | 19.8 | 9.1 | .39 | .36 | −0.68 |
| Non-US | .30 | 25.2 | 17.9 | .53 | .53 | −0.47 |

Random-faker model on the same pools:

| Scenario | Selection ratio | Hires changed (%) | Performance loss (%) | AIR honest | AIR faked | H gap |
|---|---|---|---|---|---|---|
| US | .10 | 35.5 | 9.4 | .38 | .39 | −0.26 |
| US | .30 | 22.4 | 8.7 | .52 | .52 | −0.26 |
| All applicants | .10 | 32.1 | 9.6 | .39 | .42 | −0.17 |
| All applicants | .30 | 22.5 | 10.5 | .52 | .55 | −0.19 |
| Non-US | .10 | 30.9 | 16.1 | .39 | .54 | 0.00 |
| Non-US | .30 | 26.0 | 20.0 | .53 | .66 | −0.08 |

## Fitted values, HEXACO linear form, 25-pool means

| Scenario | C d | ES d | Applicant C–GMA r | SE–GMA difference | SD ratio | ES–GMA difference | r(y, C obs) | Random-faker SD ratio |
|---|---|---|---|---|---|---|---|---|
| US | 0.40 | 0.44 | .00 | .19 | 1.11 | −.02 | .15 | 1.22 |
| All applicants | 0.42 | 0.44 | −.08 | .18 | 1.05 | −.10 | .12 | 1.24 |
| Non-US | 0.43 | 0.44 | −.27 | .17 | 1.05 | −.27 | .02 | 1.46 |

## Old versus new primary outcomes

Differences are new mean minus old mean. Full precision is in `old_vs_new_primary.csv`.

| Model | Scenario | Selection ratio | Outcome | Old mean | New mean | Difference |
|---|---|---|---|---|---|---|
| Trait-driven, HEXACO | US | .10 | Hires changed (%) | 34.8278 | 34.8360 | 0.0082 |
| Trait-driven, HEXACO | US | .10 | Performance loss (%) | 9.7260 | 9.5768 | -0.1492 |
| Trait-driven, HEXACO | US | .10 | AIR honest | 0.3800 | 0.3797 | -0.0003 |
| Trait-driven, HEXACO | US | .10 | AIR faked | 0.3701 | 0.3703 | 0.0001 |
| Trait-driven, HEXACO | US | .10 | H gap | -0.1933 | -0.1962 | -0.0029 |
| Trait-driven, overt | US | .10 | Hires changed (%) | 34.8254 | 34.8432 | 0.0178 |
| Trait-driven, overt | US | .10 | Performance loss (%) | 9.7096 | 9.7972 | 0.0877 |
| Trait-driven, overt | US | .10 | AIR honest | 0.3813 | 0.3792 | -0.0021 |
| Trait-driven, overt | US | .10 | AIR faked | 0.3725 | 0.3705 | -0.0019 |
| Trait-driven, overt | US | .10 | H gap | -0.3135 | -0.3025 | 0.0110 |
| Random-faker, HEXACO | US | .10 | Hires changed (%) | 35.5240 | 35.4634 | -0.0606 |
| Random-faker, HEXACO | US | .10 | Performance loss (%) | 9.6900 | 9.7014 | 0.0114 |
| Random-faker, HEXACO | US | .10 | AIR honest | 0.3800 | 0.3797 | -0.0003 |
| Random-faker, HEXACO | US | .10 | AIR faked | 0.3855 | 0.3855 | 0.0000 |
| Random-faker, HEXACO | US | .10 | H gap | -0.1709 | -0.1741 | -0.0032 |
| Random-faker, overt | US | .10 | Hires changed (%) | 35.5112 | 35.4500 | -0.0612 |
| Random-faker, overt | US | .10 | Performance loss (%) | 9.2586 | 9.4288 | 0.1701 |
| Random-faker, overt | US | .10 | AIR honest | 0.3813 | 0.3792 | -0.0021 |
| Random-faker, overt | US | .10 | AIR faked | 0.3864 | 0.3857 | -0.0007 |
| Random-faker, overt | US | .10 | H gap | -0.2605 | -0.2641 | -0.0037 |
| Trait-driven, HEXACO | US | .30 | Hires changed (%) | 21.3367 | 21.3226 | -0.0141 |
| Trait-driven, HEXACO | US | .30 | Performance loss (%) | 8.2422 | 8.2026 | -0.0396 |
| Trait-driven, HEXACO | US | .30 | AIR honest | 0.5204 | 0.5207 | 0.0003 |
| Trait-driven, HEXACO | US | .30 | AIR faked | 0.5131 | 0.5132 | 0.0001 |
| Trait-driven, HEXACO | US | .30 | H gap | -0.1832 | -0.1783 | 0.0048 |
| Trait-driven, overt | US | .30 | Hires changed (%) | 21.3931 | 21.3245 | -0.0686 |
| Trait-driven, overt | US | .30 | Performance loss (%) | 8.4240 | 8.3344 | -0.0896 |
| Trait-driven, overt | US | .30 | AIR honest | 0.5213 | 0.5204 | -0.0009 |
| Trait-driven, overt | US | .30 | AIR faked | 0.5114 | 0.5120 | 0.0006 |
| Trait-driven, overt | US | .30 | H gap | -0.2795 | -0.2807 | -0.0012 |
| Random-faker, HEXACO | US | .30 | Hires changed (%) | 22.3497 | 22.3566 | 0.0069 |
| Random-faker, HEXACO | US | .30 | Performance loss (%) | 8.5917 | 8.5895 | -0.0022 |
| Random-faker, HEXACO | US | .30 | AIR honest | 0.5204 | 0.5207 | 0.0003 |
| Random-faker, HEXACO | US | .30 | AIR faked | 0.5222 | 0.5214 | -0.0008 |
| Random-faker, HEXACO | US | .30 | H gap | -0.1715 | -0.1703 | 0.0012 |
| Random-faker, overt | US | .30 | Hires changed (%) | 22.3975 | 22.4279 | 0.0305 |
| Random-faker, overt | US | .30 | Performance loss (%) | 8.5852 | 8.7470 | 0.1617 |
| Random-faker, overt | US | .30 | AIR honest | 0.5213 | 0.5204 | -0.0009 |
| Random-faker, overt | US | .30 | AIR faked | 0.5225 | 0.5231 | 0.0006 |
| Random-faker, overt | US | .30 | H gap | -0.2578 | -0.2624 | -0.0046 |
| Trait-driven, HEXACO | All applicants | .10 | Hires changed (%) | 29.1612 | 29.1966 | 0.0354 |
| Trait-driven, HEXACO | All applicants | .10 | Performance loss (%) | 7.6189 | 7.6849 | 0.0660 |
| Trait-driven, HEXACO | All applicants | .10 | AIR honest | 0.3820 | 0.3802 | -0.0018 |
| Trait-driven, HEXACO | All applicants | .10 | AIR faked | 0.3649 | 0.3638 | -0.0011 |
| Trait-driven, HEXACO | All applicants | .10 | H gap | -0.2189 | -0.2126 | 0.0063 |
| Trait-driven, overt | All applicants | .10 | Hires changed (%) | 29.2304 | 29.2746 | 0.0442 |
| Trait-driven, overt | All applicants | .10 | Performance loss (%) | 7.5859 | 7.7814 | 0.1955 |
| Trait-driven, overt | All applicants | .10 | AIR honest | 0.3827 | 0.3854 | 0.0027 |
| Trait-driven, overt | All applicants | .10 | AIR faked | 0.3662 | 0.3664 | 0.0003 |
| Trait-driven, overt | All applicants | .10 | H gap | -0.3394 | -0.3386 | 0.0008 |
| Random-faker, HEXACO | All applicants | .10 | Hires changed (%) | 32.0964 | 32.1144 | 0.0180 |
| Random-faker, HEXACO | All applicants | .10 | Performance loss (%) | 9.6082 | 9.6805 | 0.0722 |
| Random-faker, HEXACO | All applicants | .10 | AIR honest | 0.3820 | 0.3802 | -0.0018 |
| Random-faker, HEXACO | All applicants | .10 | AIR faked | 0.4178 | 0.4185 | 0.0008 |
| Random-faker, HEXACO | All applicants | .10 | H gap | -0.1053 | -0.1008 | 0.0045 |
| Random-faker, overt | All applicants | .10 | Hires changed (%) | 32.0136 | 32.1436 | 0.1300 |
| Random-faker, overt | All applicants | .10 | Performance loss (%) | 9.5393 | 9.6321 | 0.0927 |
| Random-faker, overt | All applicants | .10 | AIR honest | 0.3827 | 0.3854 | 0.0027 |
| Random-faker, overt | All applicants | .10 | AIR faked | 0.4195 | 0.4196 | 0.0001 |
| Random-faker, overt | All applicants | .10 | H gap | -0.1764 | -0.1731 | 0.0033 |
| Trait-driven, HEXACO | All applicants | .30 | Hires changed (%) | 21.6135 | 21.5650 | -0.0485 |
| Trait-driven, HEXACO | All applicants | .30 | Performance loss (%) | 9.5914 | 9.4574 | -0.1339 |
| Trait-driven, HEXACO | All applicants | .30 | AIR honest | 0.5210 | 0.5220 | 0.0010 |
| Trait-driven, HEXACO | All applicants | .30 | AIR faked | 0.5174 | 0.5178 | 0.0004 |
| Trait-driven, HEXACO | All applicants | .30 | H gap | -0.1851 | -0.1862 | -0.0011 |
| Trait-driven, overt | All applicants | .30 | Hires changed (%) | 21.6109 | 21.5812 | -0.0297 |
| Trait-driven, overt | All applicants | .30 | Performance loss (%) | 9.3439 | 9.5878 | 0.2439 |
| Trait-driven, overt | All applicants | .30 | AIR honest | 0.5240 | 0.5216 | -0.0024 |
| Trait-driven, overt | All applicants | .30 | AIR faked | 0.5193 | 0.5180 | -0.0013 |
| Trait-driven, overt | All applicants | .30 | H gap | -0.2870 | -0.2844 | 0.0026 |
| Random-faker, HEXACO | All applicants | .30 | Hires changed (%) | 22.5449 | 22.4797 | -0.0653 |
| Random-faker, HEXACO | All applicants | .30 | Performance loss (%) | 10.3138 | 10.3108 | -0.0030 |
| Random-faker, HEXACO | All applicants | .30 | AIR honest | 0.5210 | 0.5220 | 0.0010 |
| Random-faker, HEXACO | All applicants | .30 | AIR faked | 0.5515 | 0.5517 | 0.0002 |
| Random-faker, HEXACO | All applicants | .30 | H gap | -0.1206 | -0.1228 | -0.0022 |
| Random-faker, overt | All applicants | .30 | Hires changed (%) | 22.5350 | 22.5418 | 0.0068 |
| Random-faker, overt | All applicants | .30 | Performance loss (%) | 10.1161 | 10.5004 | 0.3843 |
| Random-faker, overt | All applicants | .30 | AIR honest | 0.5240 | 0.5216 | -0.0024 |
| Random-faker, overt | All applicants | .30 | AIR faked | 0.5529 | 0.5519 | -0.0009 |
| Random-faker, overt | All applicants | .30 | H gap | -0.1931 | -0.1929 | 0.0002 |
| Trait-driven, HEXACO | Non-US | .10 | Hires changed (%) | 19.9256 | 19.8452 | -0.0804 |
| Trait-driven, HEXACO | Non-US | .10 | Performance loss (%) | 9.0695 | 9.1165 | 0.0470 |
| Trait-driven, HEXACO | Non-US | .10 | AIR honest | 0.3902 | 0.3901 | -0.0001 |
| Trait-driven, HEXACO | Non-US | .10 | AIR faked | 0.3629 | 0.3631 | 0.0002 |
| Trait-driven, HEXACO | Non-US | .10 | H gap | -0.4320 | -0.4248 | 0.0073 |
| Trait-driven, overt | Non-US | .10 | Hires changed (%) | 19.8688 | 19.8148 | -0.0540 |
| Trait-driven, overt | Non-US | .10 | Performance loss (%) | 9.2640 | 9.1339 | -0.1301 |
| Trait-driven, overt | Non-US | .10 | AIR honest | 0.3878 | 0.3897 | 0.0018 |
| Trait-driven, overt | Non-US | .10 | AIR faked | 0.3608 | 0.3636 | 0.0029 |
| Trait-driven, overt | Non-US | .10 | H gap | -0.6760 | -0.6762 | -0.0002 |
| Random-faker, HEXACO | Non-US | .10 | Hires changed (%) | 30.9026 | 30.8864 | -0.0162 |
| Random-faker, HEXACO | Non-US | .10 | Performance loss (%) | 16.0270 | 16.1579 | 0.1309 |
| Random-faker, HEXACO | Non-US | .10 | AIR honest | 0.3902 | 0.3901 | -0.0001 |
| Random-faker, HEXACO | Non-US | .10 | AIR faked | 0.5457 | 0.5471 | 0.0014 |
| Random-faker, HEXACO | Non-US | .10 | H gap | 0.0062 | 0.0031 | -0.0032 |
| Random-faker, overt | Non-US | .10 | Hires changed (%) | 30.8988 | 30.8682 | -0.0306 |
| Random-faker, overt | Non-US | .10 | Performance loss (%) | 16.2589 | 16.1458 | -0.1131 |
| Random-faker, overt | Non-US | .10 | AIR honest | 0.3878 | 0.3897 | 0.0018 |
| Random-faker, overt | Non-US | .10 | AIR faked | 0.5420 | 0.5428 | 0.0009 |
| Random-faker, overt | Non-US | .10 | H gap | 0.0096 | 0.0044 | -0.0053 |
| Trait-driven, HEXACO | Non-US | .30 | Hires changed (%) | 25.2910 | 25.2337 | -0.0573 |
| Trait-driven, HEXACO | Non-US | .30 | Performance loss (%) | 18.2173 | 17.8964 | -0.3209 |
| Trait-driven, HEXACO | Non-US | .30 | AIR honest | 0.5268 | 0.5287 | 0.0019 |
| Trait-driven, HEXACO | Non-US | .30 | AIR faked | 0.5246 | 0.5271 | 0.0025 |
| Trait-driven, HEXACO | Non-US | .30 | H gap | -0.3052 | -0.3028 | 0.0023 |
| Trait-driven, overt | Non-US | .30 | Hires changed (%) | 25.3043 | 25.2331 | -0.0712 |
| Trait-driven, overt | Non-US | .30 | Performance loss (%) | 18.2482 | 17.8953 | -0.3529 |
| Trait-driven, overt | Non-US | .30 | AIR honest | 0.5269 | 0.5270 | 0.0001 |
| Trait-driven, overt | Non-US | .30 | AIR faked | 0.5251 | 0.5253 | 0.0003 |
| Trait-driven, overt | Non-US | .30 | H gap | -0.4664 | -0.4701 | -0.0037 |
| Random-faker, HEXACO | Non-US | .30 | Hires changed (%) | 25.9255 | 25.9475 | 0.0221 |
| Random-faker, HEXACO | Non-US | .30 | Performance loss (%) | 19.9647 | 19.7590 | -0.2057 |
| Random-faker, HEXACO | Non-US | .30 | AIR honest | 0.5268 | 0.5287 | 0.0019 |
| Random-faker, HEXACO | Non-US | .30 | AIR faked | 0.6611 | 0.6622 | 0.0011 |
| Random-faker, HEXACO | Non-US | .30 | H gap | -0.0535 | -0.0519 | 0.0017 |
| Random-faker, overt | Non-US | .30 | Hires changed (%) | 26.0273 | 26.0173 | -0.0099 |
| Random-faker, overt | Non-US | .30 | Performance loss (%) | 20.3285 | 20.0253 | -0.3033 |
| Random-faker, overt | Non-US | .30 | AIR honest | 0.5269 | 0.5270 | 0.0001 |
| Random-faker, overt | Non-US | .30 | AIR faked | 0.6613 | 0.6623 | 0.0010 |
| Random-faker, overt | Non-US | .30 | H gap | -0.0753 | -0.0769 | -0.0016 |

## Functional forms, 25-pool means

| Source | Scenario | Form | Selection ratio | Hires changed (%) | Performance loss (%) | AIR honest | AIR faked | H gap | SD ratio |
|---|---|---|---|---|---|---|---|---|---|
| HEXACO | US | censored | .10 | 38.1 | 17.3 | .38 | .33 | −0.42 | 1.01 |
| HEXACO | US | censored | .30 | 25.5 | 15.2 | .52 | .48 | −0.33 | 1.01 |
| HEXACO | All applicants | censored | .10 | 30.6 | 16.4 | .38 | .34 | −0.48 | 1.00 |
| HEXACO | All applicants | censored | .30 | 25.3 | 17.8 | .52 | .49 | −0.36 | 1.00 |
| HEXACO | Non-US | censored | .10 | 16.5 | 20.4 | .39 | .40 | −0.79 | 1.12 |
| HEXACO | Non-US | censored | .30 | 23.5 | 29.5 | .53 | .56 | −0.49 | 1.12 |
| HEXACO | US | free_skill | .10 | 41.0 | 17.3 | .38 | .32 | −0.40 | 1.00 |
| HEXACO | US | free_skill | .30 | 28.1 | 16.9 | .52 | .48 | −0.33 | 1.00 |
| HEXACO | All applicants | free_skill | .10 | 34.9 | 14.3 | .38 | .33 | −0.40 | 0.99 |
| HEXACO | All applicants | free_skill | .30 | 27.4 | 17.0 | .52 | .49 | −0.33 | 0.99 |
| HEXACO | Non-US | free_skill | .10 | 21.0 | 10.6 | .39 | .36 | −0.46 | 1.05 |
| HEXACO | Non-US | free_skill | .30 | 26.4 | 19.8 | .53 | .52 | −0.33 | 1.05 |
| Overt | US | censored | .10 | 38.2 | 17.1 | .38 | .33 | −0.65 | 1.01 |
| Overt | US | censored | .30 | 25.5 | 15.4 | .52 | .48 | −0.52 | 1.01 |
| Overt | All applicants | censored | .10 | 30.7 | 16.3 | .39 | .34 | −0.75 | 1.00 |
| Overt | All applicants | censored | .30 | 25.3 | 17.9 | .52 | .49 | −0.57 | 1.00 |
| Overt | Non-US | censored | .10 | 16.5 | 20.5 | .39 | .40 | −1.24 | 1.12 |
| Overt | Non-US | censored | .30 | 23.5 | 29.3 | .53 | .56 | −0.76 | 1.12 |
| Overt | US | free_skill | .10 | 41.1 | 17.3 | .38 | .32 | −0.62 | 1.00 |
| Overt | US | free_skill | .30 | 28.0 | 17.1 | .52 | .48 | −0.52 | 1.00 |
| Overt | All applicants | free_skill | .10 | 35.0 | 14.2 | .39 | .33 | −0.64 | 0.99 |
| Overt | All applicants | free_skill | .30 | 27.4 | 17.0 | .52 | .49 | −0.51 | 0.99 |
| Overt | Non-US | free_skill | .10 | 20.9 | 10.5 | .39 | .36 | −0.73 | 1.05 |
| Overt | Non-US | free_skill | .30 | 26.4 | 19.8 | .53 | .52 | −0.51 | 1.05 |

## Who fakes, 25-pool means

| Scenario | Estimates | Weighted distance | Hires changed, SR .10 (%) | Hires changed, SR .30 (%) | Loss, SR .10 (%) | Loss, SR .30 (%) |
|---|---|---|---|---|---|---|
| US | field_ns0 | 6.27 | 34.8 | 21.3 | 9.6 | 8.2 |
| US | field | 8.27 | 33.1 | 19.7 | 10.3 | 8.6 |
| US | lab | 3.80 | 31.0 | 24.6 | 6.1 | 7.0 |
| All applicants | field_ns0 | 4.97 | 29.2 | 21.6 | 7.7 | 9.5 |
| All applicants | field | 6.58 | 29.5 | 20.7 | 8.5 | 10.3 |
| All applicants | lab | 3.80 | 29.1 | 27.3 | 11.0 | 12.4 |
| Non-US | field_ns0 | 4.87 | 19.8 | 25.2 | 9.1 | 17.9 |
| Non-US | field | 6.63 | 25.8 | 25.9 | 10.6 | 19.2 |
| Non-US | lab | 6.40 | 37.8 | 41.4 | 38.7 | 48.0 |

## Prevalence sweep, trait-driven model, 25-pool means

| Scenario | Selection ratio | Hires .20 | Hires .30 | Hires .40 | Hires .50 | Loss .20 | Loss .30 | Loss .40 | Loss .50 |
|---|---|---|---|---|---|---|---|---|---|
| US | .10 | 38.6 | 37.9 | 34.8 | 31.7 | 17.0 | 12.9 | 9.6 | 7.9 |
| US | .30 | 19.8 | 21.7 | 21.3 | 20.2 | 10.4 | 9.5 | 8.2 | 6.9 |
| All applicants | .10 | 34.2 | 31.9 | 29.2 | 27.4 | 14.8 | 10.2 | 7.7 | 6.6 |
| All applicants | .30 | 22.2 | 22.6 | 21.6 | 20.3 | 14.0 | 11.5 | 9.5 | 8.2 |
| Non-US | .10 | 26.4 | 21.8 | 19.8 | 21.2 | 24.8 | 12.7 | 9.1 | 8.7 |
| Non-US | .30 | 29.6 | 28.2 | 25.2 | 23.4 | 36.1 | 26.2 | 17.9 | 14.5 |

## Social-desirability model, 25-pool mean weighted distances

| Estimates | Trait US | Trait all | Trait non-US | Desirability US | Desirability all | Desirability non-US |
|---|---|---|---|---|---|---|
| field | 8.27 | 6.58 | 6.63 | 11.50 | 24.51 | 68.79 |
| field_ns0 | 6.27 | 4.97 | 4.87 | 10.54 | 23.04 | 64.63 |
| lab | 3.80 | 3.80 | 6.40 | 10.14 | 22.17 | 63.17 |

## Validity grid, trait-driven model, 5 pools

| Scenario | Selection ratio | Loss min (%) | Loss max (%) | Hires changed (%) | Selection outcomes invariant | Any negative loss |
|---|---|---|---|---|---|---|
| US | .10 | 5.9 | 13.4 | 34.8 | yes | no |
| US | .30 | 4.9 | 11.3 | 21.3 | yes | no |
| All applicants | .10 | 4.6 | 12.0 | 29.0 | yes | no |
| All applicants | .30 | 6.2 | 12.2 | 21.6 | yes | no |
| Non-US | .10 | 3.4 | 14.6 | 19.6 | yes | no |
| Non-US | .30 | 11.0 | 23.2 | 25.2 | yes | no |

## Sensitivity to the noise SD and the need weights, 5 pools

| Setting | Scenario | Selection ratio | Hires changed (%) | Performance loss (%) | AIR honest | AIR faked | H gap |
|---|---|---|---|---|---|---|---|
| noise_sd_0.25 | US | .10 | 32.6 | 7.4 | .38 | .37 | −0.16 |
| noise_sd_0.25 | US | .30 | 20.3 | 6.8 | .53 | .51 | −0.16 |
| noise_sd_0.25 | All applicants | .10 | 24.7 | 4.1 | .38 | .35 | −0.19 |
| noise_sd_0.25 | All applicants | .30 | 19.9 | 6.9 | .52 | .51 | −0.15 |
| noise_sd_0.25 | Non-US | .10 | 17.4 | 3.0 | .40 | .36 | −0.35 |
| noise_sd_0.25 | Non-US | .30 | 20.8 | 9.7 | .53 | .49 | −0.30 |
| noise_sd_1.00 | US | .10 | 41.4 | 17.5 | .38 | .40 | −0.25 |
| noise_sd_1.00 | US | .30 | 24.1 | 12.5 | .53 | .52 | −0.23 |
| noise_sd_1.00 | All applicants | .10 | 39.0 | 17.6 | .38 | .38 | −0.27 |
| noise_sd_1.00 | All applicants | .30 | 25.5 | 15.9 | .52 | .53 | −0.25 |
| noise_sd_1.00 | Non-US | .10 | 35.3 | 25.3 | .40 | .42 | −0.42 |
| noise_sd_1.00 | Non-US | .30 | 30.7 | 30.4 | .53 | .57 | −0.33 |
| need_0.75_0.25 | US | .10 | 35.9 | 10.4 | .38 | .39 | −0.16 |
| need_0.75_0.25 | US | .30 | 20.8 | 7.6 | .53 | .52 | −0.16 |
| need_0.75_0.25 | All applicants | .10 | 29.8 | 8.1 | .38 | .39 | −0.13 |
| need_0.75_0.25 | All applicants | .30 | 20.2 | 8.4 | .52 | .54 | −0.13 |
| need_0.75_0.25 | Non-US | .10 | 17.9 | 6.2 | .40 | .43 | −0.09 |
| need_0.75_0.25 | Non-US | .30 | 19.4 | 11.9 | .53 | .60 | −0.07 |
| need_0.25_0.75 | US | .10 | 36.2 | 11.8 | .38 | .34 | −0.30 |
| need_0.25_0.75 | US | .30 | 24.5 | 11.7 | .53 | .49 | −0.26 |
| need_0.25_0.75 | All applicants | .10 | 37.1 | 17.2 | .38 | .32 | −0.44 |
| need_0.25_0.75 | All applicants | .30 | 29.0 | 19.3 | .52 | .49 | −0.36 |
| need_0.25_0.75 | Non-US | .10 | 43.1 | 37.8 | .40 | .36 | −0.63 |
| need_0.25_0.75 | Non-US | .30 | 38.0 | 42.9 | .53 | .53 | −0.47 |

