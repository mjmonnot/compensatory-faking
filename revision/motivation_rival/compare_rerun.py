"""Compare the original-database rerun with the earlier baseline outputs.

This comparison script may read the Temp baseline and the reference prepared dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from prepare_from_original import prepare_from_original

HERE = Path(__file__).resolve().parent
BASELINE = Path(r"revision_baseline/motivation_rival")
REFERENCE = Path(r"data/analysis_effects.csv")
TOL = 1e-9

OUTPUT_CSVS = [
    "task1_predicted_grid.csv",
    "task1_contrast_grid_rho0_0.00_rMG_0.csv",
    "task1_contrast_grid_rho0_0.03_rMG_0.csv",
    "task1_contrast_grid_rho0_0.05_rMG_0.csv",
    "task1_rlow_grid_rho0_0.00_rMG_0.csv",
    "task1_rlow_grid_rho0_0.03_rMG_0.csv",
    "task1_rlow_grid_rho0_0.05_rMG_0.csv",
    "task1_contrast_grid_rho0_0.00_rMG_0.10.csv",
    "task1_contrast_grid_rho0_0.03_rMG_0.10.csv",
    "task1_contrast_grid_rho0_0.05_rMG_0.10.csv",
    "task1_simulation_checks.csv",
    "task1_trait_specificity.csv",
    "task1_cells_reaching_overall_contrast.csv",
    "task1_cells_reaching_nonUS_contrast.csv",
    "task1_cells_near_overall_contrast.csv",
    "task1_cells_near_nonUS_contrast.csv",
    "task2_confirmation.csv",
    "task2_means_by_stakes.csv",
    "task2_contrasts.csv",
    "task2_conscientiousness_by_region.csv",
    "task2_conscientiousness_ordering.csv",
    "task3_corners.csv",
    "task2_table_5x4.csv",
]


def _is_numeric_series(s: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(s):
        return False
    if pd.api.types.is_numeric_dtype(s):
        return True
    converted = pd.to_numeric(s, errors="coerce")
    nonempty = s.notna() & (s.astype(str).str.strip() != "")
    if nonempty.sum() == 0:
        return False
    return bool(converted[nonempty].notna().all())


def compare_frames(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    same_shape = new.shape == old.shape
    same_columns = list(new.columns) == list(old.columns)
    max_abs = 0.0
    n_num_diff = 0
    n_nonnum_diff = 0
    notes = []
    if not same_shape:
        notes.append(f"shape {new.shape} vs {old.shape}")
    if not same_columns:
        notes.append(f"columns {list(new.columns)} vs {list(old.columns)}")
        return {
            "same_shape": same_shape,
            "same_columns": same_columns,
            "max_abs_diff_numeric": np.nan,
            "n_numeric_cells_diff_gt_tol": np.nan,
            "n_nonnumeric_cells_diff": np.nan,
            "identical": False,
            "within_tol": False,
            "notes": "; ".join(notes),
        }

    n_rows = min(len(new), len(old))
    new_c = new.iloc[:n_rows].reset_index(drop=True)
    old_c = old.iloc[:n_rows].reset_index(drop=True)
    for col in new.columns:
        a = new_c[col]
        b = old_c[col]
        if _is_numeric_series(a) and _is_numeric_series(b):
            an = pd.to_numeric(a, errors="coerce")
            bn = pd.to_numeric(b, errors="coerce")
            both_na = an.isna() & bn.isna()
            one_na = an.isna() ^ bn.isna()
            diff = (an - bn).abs()
            diff = diff.mask(both_na, 0.0)
            if one_na.any():
                n_num_diff += int(one_na.sum())
                max_abs = max(max_abs, np.inf)
            finite = diff[diff.notna() & ~one_na]
            if len(finite):
                col_max = float(finite.max())
                if col_max > max_abs:
                    max_abs = col_max
                n_num_diff += int((finite > TOL).sum())
        else:
            a_s = a.astype(str).fillna("<NA>")
            b_s = b.astype(str).fillna("<NA>")
            # Treat actual NA consistently
            a_s = a.where(a.notna(), other="<NA>").astype(str)
            b_s = b.where(b.notna(), other="<NA>").astype(str)
            n_nonnum_diff += int((a_s != b_s).sum())

    identical = (
        same_shape
        and same_columns
        and n_num_diff == 0
        and n_nonnum_diff == 0
        and (max_abs == 0.0 or np.isnan(max_abs))
    )
    within_tol = (
        same_shape
        and same_columns
        and n_nonnum_diff == 0
        and n_num_diff == 0
        and (np.isnan(max_abs) or max_abs <= TOL)
    )
    return {
        "same_shape": same_shape,
        "same_columns": same_columns,
        "max_abs_diff_numeric": max_abs,
        "n_numeric_cells_diff_gt_tol": n_num_diff,
        "n_nonnumeric_cells_diff": n_nonnum_diff,
        "identical": identical,
        "within_tol": within_tol,
        "notes": "; ".join(notes),
    }


def compare_dataset() -> dict:
    built = prepare_from_original()
    ref = pd.read_csv(REFERENCE)
    keys_built = set(zip(built["Meta-Analysis Sample ID"], built["trait"]))
    keys_ref = set(zip(ref["Meta-Analysis Sample ID"], ref["trait"]))
    only_built = sorted(keys_built - keys_ref)
    only_ref = sorted(keys_ref - keys_built)

    merged = built.merge(
        ref,
        on=["Meta-Analysis Sample ID", "trait"],
        how="inner",
        suffixes=("_new", "_ref"),
    )
    max_abs_r = float((merged["r_new"] - merged["r_ref"]).abs().max()) if len(merged) else np.nan
    max_abs_N = float((merged["N_new"] - merged["N_ref"]).abs().max()) if len(merged) else np.nan

    def n_mismatch(col: str) -> int:
        a = merged[f"{col}_new"]
        b = merged[f"{col}_ref"]
        a_s = a.where(a.notna(), other="<NA>").astype(str)
        b_s = b.where(b.notna(), other="<NA>").astype(str)
        return int((a_s != b_s).sum())

    extra_num = {}
    for col in ["n_effects", "year", "pct_male", "age_mean"]:
        if f"{col}_new" in merged.columns:
            an = pd.to_numeric(merged[f"{col}_new"], errors="coerce")
            bn = pd.to_numeric(merged[f"{col}_ref"], errors="coerce")
            both_na = an.isna() & bn.isna()
            diff = (an - bn).abs().mask(both_na, 0.0)
            extra_num[f"max_abs_{col}"] = float(diff.max()) if len(diff) else np.nan
            extra_num[f"n_mismatch_{col}"] = int(((diff > TOL) | (an.isna() ^ bn.isna())).sum())

    return {
        "file": "prepared_dataset_vs_reference",
        "n_rows_new": int(len(built)),
        "n_rows_baseline": int(len(ref)),
        "n_rows_before_compositing": built.attrs.get("n_rows_before_compositing"),
        "n_keys_only_new": len(only_built),
        "n_keys_only_baseline": len(only_ref),
        "keys_only_new": ";".join(f"{k[0]}|{k[1]}" for k in only_built[:20]),
        "keys_only_baseline": ";".join(f"{k[0]}|{k[1]}" for k in only_ref[:20]),
        "max_abs_diff_r": max_abs_r,
        "max_abs_diff_N": max_abs_N,
        "n_mismatch_stakes": n_mismatch("stakes"),
        "n_mismatch_sample_type": n_mismatch("sample_type"),
        "n_mismatch_country": n_mismatch("country"),
        "n_mismatch_first_author": n_mismatch("first_author"),
        **extra_num,
        "same_shape": len(built) == len(ref) and list(built.columns) == list(ref.columns),
        "same_columns": list(built.columns) == list(ref.columns),
        "max_abs_diff_numeric": max(max_abs_r, max_abs_N) if pd.notna(max_abs_r) else np.nan,
        "n_numeric_cells_diff_gt_tol": np.nan,
        "n_nonnumeric_cells_diff": (
            n_mismatch("stakes")
            + n_mismatch("sample_type")
            + n_mismatch("country")
            + n_mismatch("first_author")
        ),
        "identical": (
            len(built) == len(ref)
            and len(only_built) == 0
            and len(only_ref) == 0
            and max_abs_r == 0.0
            and max_abs_N == 0.0
            and n_mismatch("stakes") == 0
            and n_mismatch("sample_type") == 0
            and n_mismatch("country") == 0
            and n_mismatch("first_author") == 0
        ),
        "within_tol": (
            len(built) == len(ref)
            and len(only_built) == 0
            and len(only_ref) == 0
            and max_abs_r <= TOL
            and max_abs_N <= TOL
            and n_mismatch("stakes") == 0
            and n_mismatch("sample_type") == 0
            and n_mismatch("country") == 0
            and n_mismatch("first_author") == 0
        ),
        "notes": "",
    }


def compare_summary() -> dict:
    new_path = HERE / "run_summary.txt"
    old_path = BASELINE / "run_summary.txt"
    new_lines = new_path.read_text(encoding="utf-8").splitlines()
    old_lines = old_path.read_text(encoding="utf-8").splitlines()
    n = max(len(new_lines), len(old_lines))
    n_diff = 0
    diffs = []
    for i in range(n):
        a = new_lines[i] if i < len(new_lines) else "<MISSING>"
        b = old_lines[i] if i < len(old_lines) else "<MISSING>"
        if a != b:
            n_diff += 1
            if len(diffs) < 10:
                diffs.append(f"L{i+1}: [{a}] vs [{b}]")
    identical = n_diff == 0 and len(new_lines) == len(old_lines)
    return {
        "file": "run_summary.txt",
        "n_rows_new": len(new_lines),
        "n_rows_baseline": len(old_lines),
        "same_shape": len(new_lines) == len(old_lines),
        "same_columns": True,
        "max_abs_diff_numeric": np.nan,
        "n_numeric_cells_diff_gt_tol": np.nan,
        "n_nonnumeric_cells_diff": n_diff,
        "identical": identical,
        "within_tol": identical,
        "notes": " | ".join(diffs),
    }


def main() -> None:
    rows = [compare_dataset()]
    for name in OUTPUT_CSVS:
        new_path = HERE / name
        old_path = BASELINE / name
        row = {"file": name}
        if not new_path.exists():
            row.update(
                {
                    "identical": False,
                    "within_tol": False,
                    "notes": "missing rerun file",
                }
            )
            rows.append(row)
            continue
        if not old_path.exists():
            row.update(
                {
                    "identical": False,
                    "within_tol": False,
                    "notes": "missing baseline file",
                }
            )
            rows.append(row)
            continue
        new = pd.read_csv(new_path)
        old = pd.read_csv(old_path)
        cmp = compare_frames(new, old)
        row.update(cmp)
        row["n_rows_new"] = int(new.shape[0])
        row["n_rows_baseline"] = int(old.shape[0])
        rows.append(row)

    rows.append(compare_summary())
    out = pd.DataFrame(rows)
    out_path = HERE / "rerun_from_original_comparison.csv"
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
