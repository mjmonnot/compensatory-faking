"""Compare the original-database rerun with the earlier baseline outputs.

This script may read the Temp baseline folder and the reference prepared dataset.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(HERE))
from prepare_from_original import PREP_STATS, prepare_from_original  # noqa: E402

BASELINE = Path(r"revision_baseline/range_restriction")
REFERENCE = Path(r"data/analysis_effects.csv")
SAMPLE_NEW = P / "data" / "range_restriction" / "task3_conscientiousness_incumbent_corrected_samples.csv"
SAMPLE_BASE = BASELINE / "task3_conscientiousness_incumbent_corrected_samples.csv"
TOL = 1e-9

AGGREGATE_FILES = [
    "reproduction_bare_bones.csv",
    "task1_closed_form.csv",
    "task1_monte_carlo_checks.csv",
    "task1_mc_recheck_difference_sr05.csv",
    "task2_inversion_contrasts.csv",
    "task3_caseII_meta.csv",
]


def _as_numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    mapped = s.replace({"True": 1.0, "False": 0.0, "true": 1.0, "false": 0.0})
    return pd.to_numeric(mapped, errors="coerce")


def _is_numeric_series(s: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return True
    converted = _as_numeric(s)
    non_null = s.notna()
    if non_null.sum() == 0:
        return False
    return bool(converted[non_null].notna().all())


def compare_frames(new: pd.DataFrame, base: pd.DataFrame) -> dict:
    same_shape = new.shape == base.shape
    same_columns = list(new.columns) == list(base.columns)
    max_abs = 0.0
    n_nonnumeric_diff = 0
    n_numeric_diff_gt_tol = 0
    notes = []

    if not same_columns:
        notes.append(
            "column mismatch: new="
            + ",".join(map(str, new.columns))
            + " base="
            + ",".join(map(str, base.columns))
        )
        common = [c for c in new.columns if c in base.columns]
    else:
        common = list(new.columns)

    n = min(len(new), len(base))
    if len(new) != len(base):
        notes.append(f"row count new={len(new)} base={len(base)}")

    for col in common:
        a = new[col].iloc[:n].reset_index(drop=True)
        b = base[col].iloc[:n].reset_index(drop=True)
        if _is_numeric_series(a) and _is_numeric_series(b):
            an = _as_numeric(a)
            bn = _as_numeric(b)
            both_nan = an.isna() & bn.isna()
            one_nan = an.isna() ^ bn.isna()
            diff = (an - bn).abs()
            diff = diff.mask(both_nan, 0.0)
            if one_nan.any():
                n_numeric_diff_gt_tol += int(one_nan.sum())
                max_abs = max(max_abs, float("inf"))
            finite = diff[~one_nan]
            if len(finite):
                col_max = float(finite.max()) if finite.notna().any() else 0.0
                if np.isnan(col_max):
                    col_max = 0.0
                max_abs = max(max_abs, col_max)
                n_numeric_diff_gt_tol += int((finite > TOL).sum())
        else:
            a_s = a.astype(str).fillna("<NA>")
            b_s = b.astype(str).fillna("<NA>")
            # pandas NA vs nan string
            a_s = a.where(a.notna(), other="<NA>").astype(str)
            b_s = b.where(b.notna(), other="<NA>").astype(str)
            n_nonnumeric_diff += int((a_s != b_s).sum())

    identical = (
        same_shape
        and same_columns
        and n_nonnumeric_diff == 0
        and n_numeric_diff_gt_tol == 0
        and max_abs == 0.0
    )
    within = (
        same_shape
        and same_columns
        and n_nonnumeric_diff == 0
        and n_numeric_diff_gt_tol == 0
        and max_abs <= TOL
    )
    return {
        "same_shape": same_shape,
        "same_columns": same_columns,
        "n_rows_new": int(new.shape[0]),
        "n_cols_new": int(new.shape[1]),
        "n_rows_base": int(base.shape[0]),
        "n_cols_base": int(base.shape[1]),
        "max_abs_numeric_diff": max_abs if np.isfinite(max_abs) else np.nan,
        "n_numeric_cells_diff_gt_1e-9": n_numeric_diff_gt_tol,
        "n_nonnumeric_diff": n_nonnumeric_diff,
        "identical": identical,
        "within_1e-9": within,
        "notes": "; ".join(notes),
    }


def compare_dataset() -> dict:
    built = prepare_from_original()
    ref = pd.read_csv(REFERENCE)
    keys = ["Meta-Analysis Sample ID", "trait"]
    built_keys = set(zip(built[keys[0]], built[keys[1]]))
    ref_keys = set(zip(ref[keys[0]], ref[keys[1]]))
    only_built = sorted(built_keys - ref_keys)
    only_ref = sorted(ref_keys - built_keys)

    merged = built.merge(ref, on=keys, how="inner", suffixes=("_new", "_ref"))
    max_r = float((merged["r_new"] - merged["r_ref"]).abs().max()) if len(merged) else np.nan
    max_n = float((merged["N_new"] - merged["N_ref"]).abs().max()) if len(merged) else np.nan

    mismatch = {}
    for col in ["stakes", "sample_type", "country", "first_author"]:
        a = merged[f"{col}_new"].astype(str)
        b = merged[f"{col}_ref"].astype(str)
        mismatch[col] = int((a != b).sum())

    print("=== Dataset comparison ===")
    print("xlsx rows x cols:", PREP_STATS.get("n_xlsx_rows"), PREP_STATS.get("n_xlsx_cols"))
    print("MD5:", PREP_STATS.get("md5"))
    print("effect-size rows before compositing:", PREP_STATS.get("n_effect_rows"))
    print("sample x trait rows after compositing:", PREP_STATS.get("n_sample_trait_rows"))
    print("reference rows:", len(ref))
    print("keys only in built:", len(only_built))
    print("keys only in reference:", len(only_ref))
    if only_built[:10]:
        print("  examples only built:", only_built[:10])
    if only_ref[:10]:
        print("  examples only ref:", only_ref[:10])
    print("max |r_new - r_ref|:", max_r)
    print("max |N_new - N_ref|:", max_n)
    print("mismatches:", mismatch)

    # Extra numeric columns that should also match if preparation is the same.
    extra_max = {}
    for col in ["n_effects", "year", "pct_male", "age_mean"]:
        if f"{col}_new" in merged.columns:
            an = pd.to_numeric(merged[f"{col}_new"], errors="coerce")
            bn = pd.to_numeric(merged[f"{col}_ref"], errors="coerce")
            both_nan = an.isna() & bn.isna()
            d = (an - bn).abs().mask(both_nan, 0.0)
            extra_max[col] = float(d.max()) if len(d) else np.nan
    print("max abs diffs other numeric columns:", extra_max)

    return {
        "file": "prepared_dataset_vs_reference",
        "new_path": "prepare_from_original()",
        "baseline_path": str(REFERENCE),
        "same_shape": len(built) == len(ref),
        "same_columns": list(built.columns) == list(ref.columns),
        "n_rows_new": int(len(built)),
        "n_cols_new": int(built.shape[1]),
        "n_rows_base": int(len(ref)),
        "n_cols_base": int(ref.shape[1]),
        "max_abs_numeric_diff": max(max_r, max_n) if np.isfinite(max_r) and np.isfinite(max_n) else np.nan,
        "n_numeric_cells_diff_gt_1e-9": int(
            ((merged["r_new"] - merged["r_ref"]).abs() > TOL).sum()
            + ((merged["N_new"] - merged["N_ref"]).abs() > TOL).sum()
        )
        if len(merged)
        else np.nan,
        "n_nonnumeric_diff": int(sum(mismatch.values())),
        "identical": (
            len(built) == len(ref)
            and len(only_built) == 0
            and len(only_ref) == 0
            and max_r <= TOL
            and max_n <= TOL
            and sum(mismatch.values()) == 0
        ),
        "within_1e-9": (
            len(built) == len(ref)
            and len(only_built) == 0
            and len(only_ref) == 0
            and max_r <= TOL
            and max_n <= TOL
            and sum(mismatch.values()) == 0
        ),
        "notes": (
            f"effect_rows={PREP_STATS.get('n_effect_rows')}; "
            f"keys_only_built={len(only_built)}; keys_only_ref={len(only_ref)}; "
            f"max_r={max_r}; max_N={max_n}; mismatches={mismatch}"
        ),
        "only_built": only_built,
        "only_ref": only_ref,
        "mismatch": mismatch,
        "max_r": max_r,
        "max_n": max_n,
        "n_effect_rows": PREP_STATS.get("n_effect_rows"),
    }


def main() -> None:
    rows = []
    ds = compare_dataset()
    rows.append({k: v for k, v in ds.items() if k not in {"only_built", "only_ref", "mismatch", "max_r", "max_n", "n_effect_rows"}})

    print("\n=== Output CSV comparison ===")
    for name in AGGREGATE_FILES:
        new_path = HERE / name
        base_path = BASELINE / name
        new = pd.read_csv(new_path)
        base = pd.read_csv(base_path)
        cmp = compare_frames(new, base)
        rec = {
            "file": name,
            "new_path": str(new_path),
            "baseline_path": str(base_path),
            **cmp,
        }
        rows.append(rec)
        print(
            f"{name}: shape {new.shape} vs {base.shape}; "
            f"max_abs={cmp['max_abs_numeric_diff']}; "
            f"nonnumeric_diff={cmp['n_nonnumeric_diff']}; "
            f"identical={cmp['identical']}; within_1e-9={cmp['within_1e-9']}"
        )

    new = pd.read_csv(SAMPLE_NEW)
    base = pd.read_csv(SAMPLE_BASE)
    cmp = compare_frames(new, base)
    rec = {
        "file": "task3_conscientiousness_incumbent_corrected_samples.csv",
        "new_path": str(SAMPLE_NEW),
        "baseline_path": str(SAMPLE_BASE),
        **cmp,
    }
    rows.append(rec)
    print(
        f"task3_conscientiousness_incumbent_corrected_samples.csv: "
        f"shape {new.shape} vs {base.shape}; "
        f"max_abs={cmp['max_abs_numeric_diff']}; "
        f"nonnumeric_diff={cmp['n_nonnumeric_diff']}; "
        f"identical={cmp['identical']}; within_1e-9={cmp['within_1e-9']}"
    )

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "rerun_from_original_comparison.csv", index=False)
    print("\nWrote", HERE / "rerun_from_original_comparison.csv")

    output_rows = out[out.file != "prepared_dataset_vs_reference"]
    n_files = len(output_rows)
    n_identical = int(output_rows.identical.sum())
    n_within = int((output_rows["within_1e-9"] & ~output_rows.identical).sum())
    n_diff = int((~output_rows["within_1e-9"]).sum())
    print(f"output files compared: {n_files}")
    print(f"identical: {n_identical}")
    print(f"within 1e-9 but not identical: {n_within}")
    print(f"differed beyond 1e-9: {n_diff}")
    if n_diff:
        print(output_rows.loc[~output_rows["within_1e-9"]].to_string(index=False))


if __name__ == "__main__":
    main()
