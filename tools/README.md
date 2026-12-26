# Guardrails and smoke test

`tools/guardrails.py` runs before every push (git pre-push hook) and on every push and pull request (GitHub Actions, `.github/workflows/guardrails.yml`). A push is blocked when any check fails.

## What is checked

| Check | Blocks |
|---|---|
| G1 | Any tracked file under `data/` or `database/` other than their README files, a `.gitignore` that does not ignore both folders, and any file named like the Stanek and Ones (2023) database |
| G2 | Any tracked file larger than 20 MB |
| G3 | New Word, PDF, Excel, SPSS, R data, Parquet, pickle, or archive files |
| G4 | New manuscript, supplement, title page, cover letter, or response text |
| G5 | New CSV or TSV files whose rows look like individual samples (a study, sample, or source identifier together with a correlation and a sample size) |
| G6 | Local user paths, tokens, keys, or passwords in new text files |
| S1 | Python files that do not compile |
| S2 | A bare-bones meta-analysis function that does not return a known answer |
| S3 | A two-trait simulation that does not run on a small pool or misses its fitting targets |
| S4 | A six-trait simulation that does not run on a small pool or returns values out of range |

G1 and G2 apply to every tracked file. G3 to G6 apply to the files added or changed in the commits being pushed. The database is licensed CC BY-NC-ND and is not redistributed, which is the reason for G1 and G5.

## Setup in a new clone

```
git config core.hooksPath .githooks
git config guardrails.python <path to a Python with NumPy, pandas, and SciPy>
```

The second line is needed only when `python` on the path lacks those packages.

## Running by hand

```
python tools/guardrails.py               # commits not yet on origin/main
python tools/guardrails.py --all         # every tracked file
python tools/guardrails.py --skip-smoke  # guardrails only
```

Do not bypass the hook with `git push --no-verify`. If a check blocks a file that should be public, add its path to `tools/guardrails_allow.txt` in a separate commit that states the reason.
