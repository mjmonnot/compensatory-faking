"""Compare the xlsx rerun with the earlier baseline outputs and the reference g x Big Five file.

This comparison script may read the Temp baseline folder and the reference
analysis_effects.csv. The analysis script itself does not.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[2]  # repository root
DATA_DIR = PROJECT / "data" / "broader_constructs"
BASELINE = Path(r"revision_baseline/broader_constructs")
REFERENCE = Path(r"data/analysis_effects.csv")
OUT_CSV = HERE / "rerun_from_original_comparison.csv"
TOL = 1e-9

AGGREGATE_FILES = [
    "task0_reproduction.csv",
    "task1_inventory_counts.csv",
    "task1_eligible_abilities.csv",
    "task2_ability_trait_contrasts.csv",
    "task2_pooled_contrasts.csv",
    "task3_cluster_counts.csv",
    "task3_cluster_composited_contrasts.csv",
    "task3_cluster_bootstrap.csv",
    "task4_instrument_family_counts.csv",
    "task4_raw_measure_counts.csv",
    "task4_instrument_overlap.csv",
    "task4_within_family_contrasts.csv",
    "task4_grouping_rules.json",
    "run_summary.json",
]
SAMPLE_FILES = [
    "SAMPLE_LEVEL_g_bigfive_independent.csv",
    "SAMPLE_LEVEL_independent_sample_x_trait_x_ability.csv",
    "SAMPLE_LEVEL_pooled_nong_sample_x_trait.csv",
    "SAMPLE_LEVEL_pooled_all_abilities_sample_x_trait.csv",
    "SAMPLE_LEVEL_gC_applicant_incumbent.csv",
    "SAMPLE_LEVEL_gC_cluster_membership.csv",
    "SAMPLE_LEVEL_gC_with_instrument_families.csv",
]


def _is_numeric_series(s: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(s):
        return False
    if pd.api.types.is_numeric_dtype(s):
        return True
    converted = pd.to_numeric(s, errors="coerce")
    # Treat as numeric only if every non-missing value converts.
    mask = s.notna() & (s.astype(str).str.strip() != "")
    if not mask.any():
        return False
    return bool(converted[mask].notna().all())


def compare_csv(new_path: Path, old_path: Path) -> dict:
    rec = {
        "file": new_path.name,
        "kind": "csv",
        "new_exists": new_path.is_file(),
        "baseline_exists": old_path.is_file(),
        "same_shape": False,
        "same_columns": False,
        "n_rows_new": np.nan,
        "n_rows_baseline": np.nan,
        "n_cols_new": np.nan,
        "n_cols_baseline": np.nan,
        "max_abs_numeric_diff": np.nan,
        "n_numeric_cells_over_tol": np.nan,
        "n_differing_nonnumeric_cells": np.nan,
        "status": "missing",
        "notes": "",
    }
    if not new_path.is_file() or not old_path.is_file():
        rec["notes"] = "one or both files missing"
        return rec

    new = pd.read_csv(new_path)
    old = pd.read_csv(old_path)
    rec["n_rows_new"] = int(len(new))
    rec["n_rows_baseline"] = int(len(old))
    rec["n_cols_new"] = int(new.shape[1])
    rec["n_cols_baseline"] = int(old.shape[1])
    rec["same_shape"] = new.shape == old.shape
    rec["same_columns"] = list(new.columns) == list(old.columns)
    notes = []
    if not rec["same_columns"]:
        notes.append(
            "column mismatch: new="
            + ",".join(map(str, new.columns))
            + " baseline="
            + ",".join(map(str, old.columns))
        )
        rec["status"] = "differed"
        rec["notes"] = "; ".join(notes)
        return rec
    if not rec["same_shape"]:
        notes.append("shape mismatch")
        rec["status"] = "differed"
        rec["notes"] = "; ".join(notes)
        return rec

    max_diff = 0.0
    n_over = 0
    n_nonnum = 0
    for col in new.columns:
        a = new[col]
        b = old[col]
        if _is_numeric_series(a) and _is_numeric_series(b):
            an = pd.to_numeric(a, errors="coerce")
            bn = pd.to_numeric(b, errors="coerce")
            both_na = an.isna() & bn.isna()
            one_na = an.isna() ^ bn.isna()
            if int(one_na.sum()):
                n_over += int(one_na.sum())
                max_diff = np.inf
            diff = (an - bn).abs()
            diff = diff[~both_na & ~one_na]
            if len(diff):
                col_max = float(diff.max())
                if col_max > max_diff:
                    max_diff = col_max
                n_over += int((diff > TOL).sum())
        else:
            a_s = a.astype(str).where(a.notna(), "<NA>")
            b_s = b.astype(str).where(b.notna(), "<NA>")
            n_nonnum += int((a_s != b_s).sum())

    rec["max_abs_numeric_diff"] = float(max_diff) if np.isfinite(max_diff) else max_diff
    rec["n_numeric_cells_over_tol"] = int(n_over)
    rec["n_differing_nonnumeric_cells"] = int(n_nonnum)
    if n_over == 0 and n_nonnum == 0 and (not np.isfinite(max_diff) or max_diff == 0.0):
        rec["status"] = "identical"
    elif n_over == 0 and n_nonnum == 0 and max_diff <= TOL:
        rec["status"] = "within_1e-9"
    else:
        rec["status"] = "differed"
        if n_nonnum:
            notes.append(f"{n_nonnum} non-numeric cells differed")
        if n_over:
            notes.append(f"{n_over} numeric cells exceeded {TOL}")
    rec["notes"] = "; ".join(notes)
    return rec


def _json_normalize(obj):
    if isinstance(obj, dict):
        return {k: _json_normalize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_normalize(v) for v in obj]
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def compare_json(new_path: Path, old_path: Path) -> dict:
    rec = {
        "file": new_path.name,
        "kind": "json",
        "new_exists": new_path.is_file(),
        "baseline_exists": old_path.is_file(),
        "same_shape": False,
        "same_columns": False,
        "n_rows_new": np.nan,
        "n_rows_baseline": np.nan,
        "n_cols_new": np.nan,
        "n_cols_baseline": np.nan,
        "max_abs_numeric_diff": np.nan,
        "n_numeric_cells_over_tol": np.nan,
        "n_differing_nonnumeric_cells": np.nan,
        "status": "missing",
        "notes": "",
    }
    if not new_path.is_file() or not old_path.is_file():
        rec["notes"] = "one or both files missing"
        return rec
    new = _json_normalize(json.loads(new_path.read_text(encoding="utf-8")))
    old = _json_normalize(json.loads(old_path.read_text(encoding="utf-8")))
    rec["same_shape"] = True
    rec["same_columns"] = set(new) == set(old) if isinstance(new, dict) and isinstance(old, dict) else new == old
    rec["n_rows_new"] = len(new) if hasattr(new, "__len__") else np.nan
    rec["n_rows_baseline"] = len(old) if hasattr(old, "__len__") else np.nan

    max_diff = 0.0
    n_over = 0
    n_nonnum = 0
    notes = []

    def walk(a, b, path):
        nonlocal max_diff, n_over, n_nonnum
        if isinstance(a, dict) and isinstance(b, dict):
            keys = set(a) | set(b)
            for k in sorted(keys, key=str):
                if k not in a or k not in b:
                    n_nonnum += 1
                    notes.append(f"key {path + str(k)} present in only one file")
                    continue
                walk(a[k], b[k], path + str(k) + ".")
            return
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                n_nonnum += 1
                notes.append(f"list length differs at {path[:-1]}")
            for i, (ai, bi) in enumerate(zip(a, b)):
                walk(ai, bi, path + f"[{i}].")
            return
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            d = abs(float(a) - float(b))
            if d > max_diff:
                max_diff = d
            if d > TOL:
                n_over += 1
                notes.append(f"{path[:-1]} numeric diff {d}")
            return
        if a != b:
            n_nonnum += 1
            notes.append(f"{path[:-1]} differed")

    walk(new, old, "")
    rec["max_abs_numeric_diff"] = float(max_diff)
    rec["n_numeric_cells_over_tol"] = int(n_over)
    rec["n_differing_nonnumeric_cells"] = int(n_nonnum)
    if n_over == 0 and n_nonnum == 0 and max_diff == 0.0:
        rec["status"] = "identical"
    elif n_over == 0 and n_nonnum == 0 and max_diff <= TOL:
        rec["status"] = "within_1e-9"
    else:
        rec["status"] = "differed"
    rec["notes"] = "; ".join(notes[:12])
    return rec


def compare_reference() -> dict:
    rebuilt = pd.read_csv(DATA_DIR / "SAMPLE_LEVEL_g_bigfive_independent.csv")
    ref = pd.read_csv(REFERENCE)
    keys = ["Meta-Analysis Sample ID", "trait"]
    rec = {
        "file": "REFERENCE_g_x_Big_Five_vs_analysis_effects.csv",
        "kind": "reference",
        "new_exists": True,
        "baseline_exists": REFERENCE.is_file(),
        "same_shape": False,
        "same_columns": False,
        "n_rows_new": int(len(rebuilt)),
        "n_rows_baseline": int(len(ref)),
        "n_cols_new": int(rebuilt.shape[1]),
        "n_cols_baseline": int(ref.shape[1]),
        "max_abs_numeric_diff": np.nan,
        "n_numeric_cells_over_tol": np.nan,
        "n_differing_nonnumeric_cells": np.nan,
        "status": "missing",
        "notes": "",
    }
    merged = rebuilt.merge(ref, on=keys, how="outer", suffixes=("_new", "_ref"), indicator=True)
    only_new = int((merged["_merge"] == "left_only").sum())
    only_ref = int((merged["_merge"] == "right_only").sum())
    both = merged[merged["_merge"] == "both"]
    max_r = float((both["r_new"] - both["r_ref"]).abs().max()) if len(both) else np.nan
    max_n = float((both["N_new"] - both["N_ref"]).abs().max()) if len(both) else np.nan
    mismatches = {}
    for col in ["stakes", "sample_type", "country", "first_author"]:
        left = f"{col}_new" if f"{col}_new" in both.columns else col
        right = f"{col}_ref" if f"{col}_ref" in both.columns else col
        if left in both.columns and right in both.columns:
            a = both[left].astype(str).where(both[left].notna(), "<NA>")
            b = both[right].astype(str).where(both[right].notna(), "<NA>")
            mismatches[col] = int((a != b).sum())
        else:
            mismatches[col] = -1
    # The reference file stores the full Author string in first_author.
    # The rebuilt file stores the parsed first-author token in first_author
    # and the full Author string in author_full.
    author_full_vs_ref = -1
    if "author_full" in both.columns:
        a = both["author_full"].astype(str).where(both["author_full"].notna(), "<NA>")
        b = both["first_author_ref"].astype(str).where(both["first_author_ref"].notna(), "<NA>")
        author_full_vs_ref = int((a != b).sum())
    rec["same_shape"] = len(rebuilt) == len(ref)
    rec["same_columns"] = only_new == 0 and only_ref == 0
    rec["max_abs_numeric_diff"] = float(np.nanmax([max_r, max_n]))
    rec["n_numeric_cells_over_tol"] = int(
        ((both["r_new"] - both["r_ref"]).abs() > TOL).sum()
        + ((both["N_new"] - both["N_ref"]).abs() > TOL).sum()
    ) if len(both) else 0
    rec["n_differing_nonnumeric_cells"] = int(sum(v for v in mismatches.values() if v > 0))
    notes = [
        f"rebuilt_rows={len(rebuilt)}",
        f"reference_rows={len(ref)}",
        f"keys_only_in_rebuild={only_new}",
        f"keys_only_in_reference={only_ref}",
        f"max_abs_r={max_r}",
        f"max_abs_N={max_n}",
        f"stakes_mismatches={mismatches['stakes']}",
        f"sample_type_mismatches={mismatches['sample_type']}",
        f"country_mismatches={mismatches['country']}",
        f"first_author_mismatches={mismatches['first_author']}",
        f"author_full_vs_reference_first_author_mismatches={author_full_vs_ref}",
    ]
    core_ok = (
        only_new == 0
        and only_ref == 0
        and max_r <= TOL
        and max_n <= TOL
        and mismatches["stakes"] == 0
        and mismatches["sample_type"] == 0
        and mismatches["country"] == 0
        and author_full_vs_ref == 0
    )
    if core_ok and mismatches["first_author"] == 0:
        rec["status"] = "identical" if max_r == 0.0 and max_n == 0.0 else "within_1e-9"
    elif core_ok:
        rec["status"] = "matched_except_first_author_definition"
        notes.append(
            "reference first_author stores the full Author string; rebuilt first_author stores the parsed first-author token"
        )
    else:
        rec["status"] = "differed"
    rec["notes"] = "; ".join(notes)
    rec["keys_only_in_rebuild"] = only_new
    rec["keys_only_in_reference"] = only_ref
    rec["max_abs_r"] = max_r
    rec["max_abs_N"] = max_n
    rec["stakes_mismatches"] = mismatches["stakes"]
    rec["sample_type_mismatches"] = mismatches["sample_type"]
    rec["country_mismatches"] = mismatches["country"]
    rec["first_author_mismatches"] = mismatches["first_author"]
    rec["author_full_vs_reference_first_author_mismatches"] = author_full_vs_ref
    return rec


def main() -> None:
    rows = [compare_reference()]
    for name in AGGREGATE_FILES:
        new_path = HERE / name
        old_path = BASELINE / name
        if name.endswith(".json"):
            rows.append(compare_json(new_path, old_path))
        else:
            rows.append(compare_csv(new_path, old_path))
    for name in SAMPLE_FILES:
        rows.append(compare_csv(DATA_DIR / name, BASELINE / name))

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(out[["file", "status", "max_abs_numeric_diff", "n_differing_nonnumeric_cells", "notes"]].to_string(index=False))
    print()
    print("status counts:")
    print(out["status"].value_counts().to_string())
    ref = rows[0]
    print()
    print("REFERENCE CHECK")
    print(ref["notes"])


if __name__ == "__main__":
    main()
