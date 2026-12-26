"""Build the independent sample x trait dataset from the original Stanek and Ones workbook.

Reads only the original xlsx. Does not read or write any intermediate data file.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[2]  # repository root
XLSX = (
    P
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

PREP_STATS: dict[str, int] = {}


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_from_original() -> pd.DataFrame:
    """Return one row per Meta-Analysis Sample ID x Big Five trait."""
    if not XLSX.is_file():
        raise FileNotFoundError(f"Original database not found: {XLSX}")

    md5 = _file_md5(XLSX)
    if md5.lower() != EXPECTED_MD5.lower():
        raise SystemExit(
            f"MD5 mismatch for original database: got {md5}, expected {EXPECTED_MD5}"
        )

    db = pd.read_excel(XLSX, sheet_name="Public Database")
    if db.shape != EXPECTED_SHAPE:
        raise SystemExit(
            f"Shape mismatch for original database: got {db.shape}, expected {EXPECTED_SHAPE}"
        )

    sub = db[
        (db["Meta-Analyzed Cognitive Ability Construct"] == "g")
        & (db["Meta-Analyzed Personality Construct"].isin(BIG_FIVE))
    ].copy()

    flip_p = (
        sub["Personality Construct Require Reversal?"]
        .astype(str)
        .str.strip()
        .str.lower()
        == "reverse"
    )
    flip_c = (
        sub["Cognitive Ability Construct Require Reversal?"]
        .astype(str)
        .str.strip()
        .str.lower()
        == "reverse"
    )
    sub["r_aligned"] = sub["r"] * np.where(flip_p, -1, 1) * np.where(flip_c, -1, 1)

    sub = sub.dropna(subset=["r_aligned", "N"])
    sub = sub[sub["N"] >= 10]

    sub["stakes"] = sub["Sample Type"].map(STAKES_MAP).fillna("Other/unreported")

    pm = sub["% Male"].astype(str).str.rstrip("?")
    sub["pct_male"] = pd.to_numeric(pm, errors="coerce")
    sub["age_mean"] = pd.to_numeric(
        sub["Age Mean"].astype(str).str.rstrip("?"), errors="coerce"
    )
    sub["year_num"] = pd.to_numeric(
        sub["Year"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce"
    )

    PREP_STATS["n_effect_rows"] = int(len(sub))
    PREP_STATS["n_xlsx_rows"] = int(db.shape[0])
    PREP_STATS["n_xlsx_cols"] = int(db.shape[1])
    PREP_STATS["md5"] = md5.lower()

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
    PREP_STATS["n_sample_trait_rows"] = int(len(agg))
    return agg
