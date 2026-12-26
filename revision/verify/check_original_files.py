"""Check the original Stanek and Ones (2023) database files against each other.

1. The Excel file (sheet "Public Database") has the expected checksum and shape.
2. The CSV version in the same repository record holds the same data, cell by cell.
3. If a pickled copy used by the earlier runs is given, it equals the Excel sheet.

Usage: python check_original_files.py [path_to_db.pkl]
Inputs: database/ in the project folder (original files, not redistributed).
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[2]  # repository root
D = P / "database"
STEM = "Stanek and Ones - Personality Traits and Cognitive Abilities Relations Database 2023-05-16"
XLSX = D / f"{STEM}.xlsx"
CSV = D / f"CSV_{STEM}.csv"
MD5_XLSX = "7a44a211ba21e5c768961ce2f3a13697"
MD5_CSV = "daebb960069cee4328716b4fa3c72712"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path):
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False), enc
        except UnicodeDecodeError:
            continue
    raise SystemExit("Could not decode the CSV file.")


def as_text(s: pd.Series) -> pd.Series:
    """Strings with surrounding whitespace removed; missing values as empty strings."""
    out = s.astype("string").str.strip()
    return out.fillna("")


def compare(a: pd.DataFrame, b: pd.DataFrame, label: str) -> int:
    print(f"\n{label}")
    print(f"  shapes: {a.shape} vs {b.shape}")
    if list(a.columns) != list(b.columns):
        print("  column names differ:")
        for ca, cb in zip(a.columns, b.columns):
            if ca != cb:
                print(f"    {ca!r} vs {cb!r}")
    if a.shape != b.shape:
        return -1
    total = 0
    for ca, cb in zip(a.columns, b.columns):
        na = pd.to_numeric(a[ca], errors="coerce")
        nb = pd.to_numeric(b[cb], errors="coerce")
        both_num = na.notna() & nb.notna()
        num_diff = int((np.abs(na[both_num].to_numpy() - nb[both_num].to_numpy()) > 1e-9).sum())
        rest = ~both_num
        ta, tb = as_text(a.loc[rest, ca]), as_text(b.loc[rest, cb])
        # A value that is numeric in one file and text in the other counts as a difference
        # unless the text forms are equal.
        txt_diff = int((ta.to_numpy() != tb.to_numpy()).sum())
        n = num_diff + txt_diff
        total += n
        if n:
            print(f"  {ca}: {num_diff} numeric and {txt_diff} text cells differ")
            idx = a.index[rest][ta.to_numpy() != tb.to_numpy()][:3]
            for i in idx:
                print(f"    row {i}: {a.at[i, ca]!r} vs {b.at[i, cb]!r}")
    print(f"  differing cells: {total} of {a.size}")
    return total


def main() -> None:
    print(f"Excel MD5 matches repository: {md5(XLSX) == MD5_XLSX}")
    print(f"CSV   MD5 matches repository: {md5(CSV) == MD5_CSV}")

    x = pd.read_excel(XLSX, sheet_name="Public Database")
    print(f"Excel sheet 'Public Database': {x.shape[0]} rows x {x.shape[1]} columns")

    c, enc = read_csv(CSV)
    print(f"CSV read with encoding {enc}")
    compare(x, c, "Excel sheet vs CSV version")

    key = ["r", "N"]
    for col in key:
        xa, ca = pd.to_numeric(x[col], errors="coerce"), pd.to_numeric(c[col], errors="coerce")
        same_na = bool((xa.isna() == ca.isna()).all())
        d = float(np.nanmax(np.abs(xa.to_numpy() - ca.to_numpy())))
        print(f"  {col}: missing pattern equal = {same_na}; largest absolute difference = {d:.3g}")

    if len(sys.argv) > 1:
        pk = pd.read_pickle(sys.argv[1])
        print(f"\nPickled copy used by the earlier runs equals the Excel sheet: {pk.equals(x)}")
        if not pk.equals(x):
            compare(x, pk, "Excel sheet vs pickled copy")


if __name__ == "__main__":
    main()
