# Revision analyses (December 2026)

This folder holds analysis and simulation code and aggregate outputs added for the December 2026 revision.

## Subfolders

- `broader_constructs/`: applicant versus incumbent meta-analysis extended to additional ability constructs, with aggregate tables.
- `motivation_rival/`: closed-form and Monte Carlo checks of a test-taking motivation account, plus aggregate meta-analytic tables.
- `range_restriction/`: range-restriction sensitivity analyses for applicant versus incumbent personality-g correlations.
- `r_crosscheck/`: independent metafor and clubSandwich re-estimation of the Study 1 contrasts.
- `schilling_s7/`: sensitivity analysis that adds operational samples transcribed from Schilling et al. (2021) Table S7.
- `sim_sensitivity/`: Monte Carlo sensitivity of the selection-consequence simulation to validity, prevalence, and magnitude.
- `sim_v3/`: Study 2 simulation replications and table checks under the earlier input set.
- `sim_v4/`: Study 2 simulation rerun with published inputs.
- `verify/`: checks of the original database files and independent recomputation of headline numbers.

## How to run

Use Python 3.14 with NumPy, pandas, SciPy, statsmodels, and Matplotlib. The R cross-check uses R 4.6.2 with metafor and clubSandwich.

The Stanek and Ones (2023) database must be obtained from https://doi.org/10.13020/7YS8-ET75 and placed locally. It is not redistributed here. Place the workbook in `database/` at the top of the repository, as described in `database/README.md`. Scripts that read it write their sample-level files to `data/`, which is git-ignored. Sample-level outputs are not included for the same reason.
