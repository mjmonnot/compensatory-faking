"""Build the independent sample x trait dataset from the original Stanek and Ones xlsx.

Reads only the original database file. Does not read or write any intermediate data file.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]  # repository root
DB_PATH = (
    PROJECT
    / "database"
    / "Stanek and Ones - Personality Traits and Cognitive Abilities Relations Database 2023-05-16.xlsx"
)
EXPECTED_MD5 = "7a44a211ba21e5c768961ce2f3a13697"
EXPECTED_SHAPE = (60690, 20)

BIG_FIVE = [
    "Neuroticism",
    "Extraversion",
    "Openness",
    "Agreeableness",
    "Conscientiousness",
]
STAKES_MAP = {
    "Applicant": "High stakes (applicants)",
    "Employee": "Low stakes (incumbents)",
    "Student": "Low stakes (students)",
    "Community": "Low stakes (community)",
    "Military": "Military (mixed stakes)",
}


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_trailing_question(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace(r"\?$", "", regex=True)


def prepare_from_original(db_path: Path | None = None) -> pd.DataFrame:
    """Return one row per Meta-Analysis Sample ID x trait."""
    path = Path(db_path) if db_path is not None else DB_PATH
    md5 = file_md5(path)
    if md5 != EXPECTED_MD5:
        raise SystemExit(f"MD5 mismatch: got {md5}, expected {EXPECTED_MD5}")

    db = pd.read_excel(path, sheet_name="Public Database")
    if db.shape != EXPECTED_SHAPE:
        raise SystemExit(f"Shape mismatch: got {db.shape}, expected {EXPECTED_SHAPE}")

    sub = db[
        (db["Meta-Analyzed Cognitive Ability Construct"] == "g")
        & (db["Meta-Analyzed Personality Construct"].isin(BIG_FIVE))
    ].copy()

    flip_p = (
        sub["Personality Construct Require Reversal?"].astype(str).str.strip().str.lower()
        == "reverse"
    )
    flip_c = (
        sub["Cognitive Ability Construct Require Reversal?"].astype(str).str.strip().str.lower()
        == "reverse"
    )
    sub["r_aligned"] = sub["r"] * np.where(flip_p, -1, 1) * np.where(flip_c, -1, 1)

    sub = sub.dropna(subset=["r_aligned", "N"])
    sub = sub[sub["N"] >= 10]

    sub["stakes"] = sub["Sample Type"].map(STAKES_MAP).fillna("Other/unreported")
    sub["pct_male"] = pd.to_numeric(_strip_trailing_question(sub["% Male"]), errors="coerce")
    sub["age_mean"] = pd.to_numeric(_strip_trailing_question(sub["Age Mean"]), errors="coerce")
    sub["year_num"] = pd.to_numeric(
        sub["Year"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce"
    )

    n_before = int(len(sub))
    grp_cols = ["Meta-Analysis Sample ID", "Meta-Analyzed Personality Construct"]
    agg = (
        sub.groupby(grp_cols)
        .agg(
            r=("r_aligned", "mean"),
            N=("N", "median"),
            n_effects=("r_aligned", "size"),
            stakes=("stakes", lambda x: x.mode().iat[0]),
            sample_type=("Sample Type", lambda x: x.mode().iat[0]),
            country=("Country", lambda x: x.mode().iat[0]),
            year=("year_num", "median"),
            pct_male=("pct_male", "median"),
            age_mean=("age_mean", "median"),
            first_author=("Author", "first"),
        )
        .reset_index()
        .rename(columns={"Meta-Analyzed Personality Construct": "trait"})
    )
    agg.attrs["n_rows_before_compositing"] = n_before
    agg.attrs["n_rows_after_compositing"] = int(len(agg))
    agg.attrs["source_md5"] = md5
    agg.attrs["source_shape"] = tuple(db.shape)
    return agg


if __name__ == "__main__":
    out = prepare_from_original()
    print(f"MD5 {out.attrs['source_md5']}")
    print(f"shape {out.attrs['source_shape']}")
    print(f"rows before compositing: {out.attrs['n_rows_before_compositing']}")
    print(f"rows after compositing: {out.attrs['n_rows_after_compositing']}")
