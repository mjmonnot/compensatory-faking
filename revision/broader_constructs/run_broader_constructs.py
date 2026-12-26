"""Broader-construct applicant vs incumbent meta-analytic extension.

Reads the original Stanek and Ones spreadsheet, applies the paper's preparation
rules in this file, then:
  Task 0  reproduce g x Big Five C applicant/incumbent means
  Task 1  inventory of ability construct x Big Five independent samples
  Task 2  applicant-incumbent contrasts for eligible non-g cells + pooled composites
  Task 3  source-dependence checks for the focal g-C contrast
  Task 4  instrument overlap for g-C rows
  Task 5  RESULTS.md

Sample-level listings use the SAMPLE_LEVEL_ filename prefix and are written to
the project data folder.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from meta_functions import bare_bones, subgroup_contrast

HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[2]  # repository root
OUT = HERE
DATA_OUT = PROJECT / "data" / "broader_constructs"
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
APP = "Applicant"
INC = "Employee"
MIN_K = 5
BOOT_DRAWS = 10_000
BOOT_SEED = 20261224
Z95 = float(stats.norm.ppf(0.975))


def mode_first(x: pd.Series):
    m = x.mode()
    if len(m) == 0:
        return np.nan
    return m.iat[0]


def apply_reversals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    flip_p = (
        out["Personality Construct Require Reversal?"].astype(str).str.strip().str.lower()
        == "reverse"
    )
    flip_c = (
        out["Cognitive Ability Construct Require Reversal?"]
        .astype(str)
        .str.strip()
        .str.lower()
        == "reverse"
    )
    out["r_aligned"] = out["r"] * np.where(flip_p, -1, 1) * np.where(flip_c, -1, 1)
    out = out.dropna(subset=["r_aligned", "N"])
    out = out[out["N"] >= 10]
    return out


def add_aux_fields(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["stakes"] = out["Sample Type"].map(STAKES_MAP).fillna("Other/unreported")
    pm = out["% Male"].astype(str).str.rstrip("?")
    out["pct_male"] = pd.to_numeric(pm, errors="coerce")
    out["age_mean"] = pd.to_numeric(
        out["Age Mean"].astype(str).str.rstrip("?"), errors="coerce"
    )
    out["year_num"] = pd.to_numeric(
        out["Year"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce"
    )
    out["us"] = np.where(out["Country"] == "United States of America", "US", "non-US")
    out["first_author"] = out["Author"].map(extract_first_author)
    out["source_name_raw"] = out["Source Name"].astype(str)
    out["source_name_norm"] = out["Source Name"].map(normalize_source)
    return out


def extract_first_author(author) -> str:
    """First listed author token from the Author field.

    Split on the first comma when present; otherwise split on ' & ' or ' and '.
    """
    s = "" if pd.isna(author) else str(author).strip()
    if s == "" or s.lower() == "nan":
        return "<missing>"
    if "," in s:
        return s.split(",", 1)[0].strip()
    if " & " in s:
        return s.split(" & ", 1)[0].strip()
    if " and " in s.lower():
        # case-insensitive split on ' and '
        m = re.split(r"\s+and\s+", s, maxsplit=1, flags=re.IGNORECASE)
        return m[0].strip()
    return s


def normalize_source(src) -> str:
    s = "" if pd.isna(src) else str(src).strip()
    if s == "" or s.lower() == "nan":
        return "<missing>"
    return re.sub(r"\s+", " ", s).casefold()


def composite_independent(
    sub: pd.DataFrame, grp_cols: list[str], extra_aggs: dict | None = None
) -> pd.DataFrame:
    """Composite dependent correlations: mean r, median N, modal categoricals."""
    aggs = {
        "r": ("r_aligned", "mean"),
        "N": ("N", "median"),
        "n_effects": ("r_aligned", "size"),
        "stakes": ("stakes", mode_first),
        "sample_type": ("Sample Type", mode_first),
        "country": ("Country", mode_first),
        "us": ("us", mode_first),
        "year": ("year_num", "median"),
        "pct_male": ("pct_male", "median"),
        "age_mean": ("age_mean", "median"),
        "first_author": ("first_author", "first"),
        "author_full": ("Author", "first"),
        "source_name_raw": ("source_name_raw", "first"),
        "source_name_norm": ("source_name_norm", mode_first),
        "cog_measure": ("Cognitive Ability Measure and Scale", mode_first),
        "pers_measure": ("Personality Measure and Scale", mode_first),
        "n_cog_measures": ("Cognitive Ability Measure and Scale", "nunique"),
        "n_pers_measures": ("Personality Measure and Scale", "nunique"),
    }
    if extra_aggs:
        aggs.update(extra_aggs)
    named = {k: pd.NamedAgg(column=v[0], aggfunc=v[1]) for k, v in aggs.items()}
    return sub.groupby(grp_cols, dropna=False).agg(**named).reset_index()


def contrast_ci(bb_a, bb_e) -> dict:
    diff, z, p = subgroup_contrast(bb_a, bb_e)
    se = float(np.sqrt(bb_a.se_mean**2 + bb_e.se_mean**2))
    return {
        "diff": float(diff),
        "z": float(z),
        "p": float(p),
        "se": se,
        "ci_lo": float(diff - Z95 * se),
        "ci_hi": float(diff + Z95 * se),
    }


def bb_row(bb, prefix: str) -> dict:
    return {
        f"{prefix}_k": int(bb.k),
        f"{prefix}_N": float(bb.total_n),
        f"{prefix}_mean_r": float(bb.mean_r),
        f"{prefix}_sd_r": float(bb.sd_r),
        f"{prefix}_sd_res": float(bb.sd_res),
        f"{prefix}_se": float(bb.se_mean),
        f"{prefix}_ci_lo": float(bb.ci_lo),
        f"{prefix}_ci_hi": float(bb.ci_hi),
    }


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * n / (np.arange(1, n + 1))
    # enforce monotonicity from the largest p downward
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(n, dtype=float)
    out[order] = adj
    return out


def cognitive_family(measure) -> str:
    s = "" if pd.isna(measure) else str(measure)
    sl = s.casefold()
    rules = [
        ("Wonderlic Personnel Test", ["wonderlic"]),
        ("General Reasoning Test (Budd)", ["general reasoning test"]),
        ("Static Vector/Continuous Memory Test", ["static vector"]),
        ("Canadian Forces General Classification Test", ["canadian forces general classification"]),
        ("General Ability Battery (GAB)", ["general ability battery"]),
        ("Air Force Officer Qualifying Test", ["air force officer qualifying"]),
        ("ASVAB", ["asvab", "armed services vocational aptitude"]),
        ("Basic Skills Test (BST)", ["basic skills test"]),
        ("GATB", ["general aptitude test battery", "gatb"]),
        ("ACT/SAT/PSAT", ["american college test", "scholastic aptitude test", "psat", " sat)", "(act)", "act)"]),
        ("Employee Aptitude Survey (EAS)", ["employee aptitude survey"]),
        ("Hogan Business Reasoning Inventory", ["hogan business reasoning"]),
        ("School and College Ability Test (SCAT)", ["school and college ability test", "scat)"]),
        ("Thurstone Test of Mental Alertness", ["thurstone test of mental alertness"]),
        ("Wechsler", ["wechsler"]),
        ("Raven/Mill Hill", ["raven", "mill hill"]),
        ("Multidimensional Aptitude Battery", ["multidimensional aptitude battery"]),
        ("Intelligence Structure Test", ["intelligence structure test"]),
        ("WorkKeys cognitive", ["workkeys foundational"]),
        ("Mental Dexterity Test", ["mental dexterity test"]),
        ("GMAT", ["graduate management admission"]),
        ("ACER Higher Test", ["australian council for educational research", "acer)"]),
        ("Entry-level LEO cognitive test", ["entry-level law enforcement officer cognitive"]),
        ("University entrance exam", ["university entrance exam"]),
        ("Cooperative Personnel Service written test", ["cooperative personnel service"]),
        ("Homemade/proprietary/unreported", ["homemade", "proprietary", "no citation", "<not reported>"]),
    ]
    for family, keys in rules:
        if any(k in sl for k in keys):
            return family
    if sl.strip() == "" or sl == "nan":
        return "<missing>"
    # fallback: instrument name before '---'
    return s.split("---", 1)[0].strip() or s


def personality_family(measure) -> str:
    s = "" if pd.isna(measure) else str(measure)
    sl = s.casefold()
    rules = [
        ("NEO (including IPIP-NEO)", ["neo--", "ipip (neo)", "international personality item pool (neo)"]),
        ("Big Five Inventory (BFI)", ["big five inventory"]),
        ("Big Five Factor Markers / Mini-Markers / IPIP Goldberg markers", [
            "big five factor mini-markers",
            "big five factor markers",
            "international personality item pool (ipip) version of the big five factor markers",
            "50 item international personality item pool",
        ]),
        ("Personal Characteristics Inventory (PCI)", ["personal characteristics inventory"]),
        ("15FQ / 15FQ+", ["15 factor questionnaire", "15fq"]),
        ("16PF / HSPQ / CPQ", ["16 personality factor", "16pf"]),
        ("Global Personality Inventory (GPI)", ["global personality inventory"]),
        ("Hogan Personality Inventory (HPI)", ["hogan personality inventory"]),
        ("ABLE", ["assessment of background and life experiences", "able)--"]),
        ("Occupational Personality Profile (OPP)", ["occupational personality profile"]),
        ("California Psychological Inventory (CPI)", ["california psychological inventory"]),
        ("MMPI", ["minnesota multiphasic"]),
        ("WorkKeys Talent", ["workkeys talent"]),
        ("Employee Reliability Inventory", ["employee reliability inventory"]),
        ("Self-Perception Test (Thumin)", ["self-perception test"]),
        ("Personal Preferences Inventory", ["personal preferences inventory"]),
        ("Entry-level LEO personality test", ["entry-level law enforcement officer personality"]),
        ("Salesview", ["salesview"]),
        ("Performance Perspectives Inventory", ["performance perspectives inventory"]),
        ("IPIP unspecified / other IPIP", ["international personality item pool"]),
        ("Homemade/proprietary/unreported/composite", [
            "homemade", "proprietary", "composite personality", "<not reported>",
            "conscientiousness measure", "personality measure based on the big five",
        ]),
    ]
    for family, keys in rules:
        if any(k in sl for k in keys):
            return family
    if sl.strip() == "" or sl == "nan":
        return "<missing>"
    return s.split("--", 1)[0].strip() or s


def n_weighted_cluster_effects(df: pd.DataFrame, cluster_col: str) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(cluster_col, dropna=False):
        n = g["N"].to_numpy(dtype=float)
        r = g["r"].to_numpy(dtype=float)
        rows.append(
            {
                cluster_col: key,
                "k_samples": int(len(g)),
                "N": float(n.sum()),
                "r": float(np.sum(n * r) / np.sum(n)),
            }
        )
    return pd.DataFrame(rows)


def _cluster_arrays(df: pd.DataFrame, cluster_col: str) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    clusters = df[cluster_col].drop_duplicates().to_numpy()
    r_lists = []
    n_lists = []
    grouped = {c: g for c, g in df.groupby(cluster_col, dropna=False)}
    for c in clusters:
        g = grouped[c]
        r_lists.append(g["r"].to_numpy(dtype=float))
        n_lists.append(g["N"].to_numpy(dtype=float))
    return clusters, r_lists, n_lists


def _n_weighted_mean(r: np.ndarray, n: np.ndarray) -> float:
    return float(np.sum(n * r) / np.sum(n))


def cluster_bootstrap_contrast(
    app: pd.DataFrame,
    inc: pd.DataFrame,
    cluster_col: str,
    draws: int,
    seed: int,
) -> dict:
    """Resample clusters with replacement; each drawn cluster contributes all its samples.

    Mean r is the N-weighted bare-bones mean. The contrast is applicant minus incumbent.
    """
    rng = np.random.default_rng(seed)
    app_clusters, app_r, app_n = _cluster_arrays(app, cluster_col)
    inc_clusters, inc_r, inc_n = _cluster_arrays(inc, cluster_col)
    n_app_c = len(app_clusters)
    n_inc_c = len(inc_clusters)

    diffs = np.empty(draws, dtype=float)
    app_means = np.empty(draws, dtype=float)
    inc_means = np.empty(draws, dtype=float)
    n_fail = 0
    for i in range(draws):
        a_idx = rng.integers(0, n_app_c, size=n_app_c)
        e_idx = rng.integers(0, n_inc_c, size=n_inc_c)
        a_r = np.concatenate([app_r[j] for j in a_idx])
        a_n = np.concatenate([app_n[j] for j in a_idx])
        e_r = np.concatenate([inc_r[j] for j in e_idx])
        e_n = np.concatenate([inc_n[j] for j in e_idx])
        if len(a_r) < 2 or len(e_r) < 2:
            diffs[i] = np.nan
            app_means[i] = np.nan
            inc_means[i] = np.nan
            n_fail += 1
            continue
        app_means[i] = _n_weighted_mean(a_r, a_n)
        inc_means[i] = _n_weighted_mean(e_r, e_n)
        diffs[i] = app_means[i] - inc_means[i]

    ok = np.isfinite(diffs)
    d = diffs[ok]
    return {
        "n_app_clusters": int(n_app_c),
        "n_inc_clusters": int(n_inc_c),
        "draws_requested": draws,
        "draws_valid": int(ok.sum()),
        "draws_failed": n_fail,
        "boot_mean_app": float(np.mean(app_means[ok])),
        "boot_mean_inc": float(np.mean(inc_means[ok])),
        "boot_mean_diff": float(np.mean(d)),
        "boot_diff_ci_lo": float(np.percentile(d, 2.5)),
        "boot_diff_ci_hi": float(np.percentile(d, 97.5)),
        "boot_app_ci_lo": float(np.percentile(app_means[ok], 2.5)),
        "boot_app_ci_hi": float(np.percentile(app_means[ok], 97.5)),
        "boot_inc_ci_lo": float(np.percentile(inc_means[ok], 2.5)),
        "boot_inc_ci_hi": float(np.percentile(inc_means[ok], 97.5)),
        "seed": seed,
    }


def largest_cluster_shares(df: pd.DataFrame, cluster_col: str) -> dict:
    if len(df) == 0:
        return {
            "n_clusters": 0,
            "total_N": 0.0,
            "largest_cluster": None,
            "largest_N": 0.0,
            "largest_share": np.nan,
            "top3_N": 0.0,
            "top3_share": np.nan,
            "top3_clusters": "",
        }
    g = (
        df.groupby(cluster_col, dropna=False)
        .agg(k=("r", "size"), N=("N", "sum"))
        .sort_values(["N", "k"], ascending=False)
    )
    total_n = float(df["N"].sum())
    top3 = g.head(3)
    return {
        "n_clusters": int(len(g)),
        "total_N": total_n,
        "largest_cluster": str(g.index[0]),
        "largest_k": int(g.iloc[0]["k"]),
        "largest_N": float(g.iloc[0]["N"]),
        "largest_share": float(g.iloc[0]["N"] / total_n) if total_n else np.nan,
        "top3_N": float(top3["N"].sum()),
        "top3_share": float(top3["N"].sum() / total_n) if total_n else np.nan,
        "top3_clusters": " | ".join(str(x) for x in top3.index.tolist()),
    }


def fmt_r(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NA"
    return f"{x:.{d}f}"


def fmt_p(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NA"
    if x < 0.0001:
        return f"{x:.2e}"
    return f"{x:.4f}"


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sample_level(df: pd.DataFrame, name: str) -> None:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_OUT / name, index=False)


def main() -> None:
    caveats: list[str] = []
    if not DB_PATH.is_file():
        raise SystemExit(f"Database file not found: {DB_PATH}")
    md5 = file_md5(DB_PATH)
    if md5.lower() != EXPECTED_MD5:
        raise SystemExit(
            f"Database MD5 mismatch: got {md5}, expected {EXPECTED_MD5}"
        )
    db = pd.read_excel(DB_PATH, sheet_name="Public Database")
    if tuple(db.shape) != EXPECTED_SHAPE:
        raise SystemExit(
            f"Database shape mismatch: got {tuple(db.shape)}, expected {EXPECTED_SHAPE}"
        )
    print(f"Input check passed: MD5 {md5}, shape {db.shape[0]} x {db.shape[1]}", flush=True)

    # ------------------------------------------------------------------ Task 0
    gbf = db[
        (db["Meta-Analyzed Cognitive Ability Construct"] == "g")
        & (db["Meta-Analyzed Personality Construct"].isin(BIG_FIVE))
    ].copy()
    n_gbf_before = int(len(gbf))
    gbf = apply_reversals(gbf)
    n_gbf_after_filter = int(len(gbf))
    gbf = add_aux_fields(gbf)
    gbf_ind = composite_independent(
        gbf, ["Meta-Analysis Sample ID", "Meta-Analyzed Personality Construct"]
    ).rename(columns={"Meta-Analyzed Personality Construct": "trait"})
    n_gbf_after = int(len(gbf_ind))
    print(
        f"g x Big Five rows: selected {n_gbf_before}, after reversal/filter {n_gbf_after_filter}, "
        f"after compositing {n_gbf_after}",
        flush=True,
    )

    repro_rows = []
    stop = False
    for trait in BIG_FIVE:
        for st, label in [(APP, "applicants"), (INC, "incumbents")]:
            d = gbf_ind[(gbf_ind.trait == trait) & (gbf_ind.sample_type == st)]
            bb = bare_bones(d.r.values, d.N.values)
            repro_rows.append(
                {
                    "trait": trait,
                    "group": label,
                    "k": bb.k,
                    "N": bb.total_n,
                    "mean_r": bb.mean_r,
                    "mean_r_3dp": round(bb.mean_r, 3),
                    "ci_lo": bb.ci_lo,
                    "ci_hi": bb.ci_hi,
                }
            )
    repro = pd.DataFrame(repro_rows)
    c_app = repro[(repro.trait == "Conscientiousness") & (repro.group == "applicants")].iloc[0]
    c_inc = repro[(repro.trait == "Conscientiousness") & (repro.group == "incumbents")].iloc[0]
    repro_ok = (
        int(c_app.k) == 20
        and int(c_inc.k) == 71
        and round(float(c_app.mean_r), 3) == -0.074
        and round(float(c_inc.mean_r), 3) == 0.032
        and abs(float(c_app.N) - 20757) < 1.0
    )
    repro.to_csv(OUT / "task0_reproduction.csv", index=False)
    write_sample_level(gbf_ind, "SAMPLE_LEVEL_g_bigfive_independent.csv")

    if not repro_ok:
        msg = (
            "TASK 0 FAILED. Rebuilt Conscientiousness means did not match the required "
            f"check: applicants k={int(c_app.k)} N={c_app.N} r={c_app.mean_r}; "
            f"incumbents k={int(c_inc.k)} N={c_inc.N} r={c_inc.mean_r}."
        )
        (OUT / "RESULTS.md").write_text(msg + "\n", encoding="utf-8")
        print(msg)
        raise SystemExit(1)
    print("Task 0 passed", flush=True)

    # ------------------------------------------------------------------ broader independent file
    bf = db[db["Meta-Analyzed Personality Construct"].isin(BIG_FIVE)].copy()
    bf = apply_reversals(bf)
    bf = add_aux_fields(bf)
    ind = composite_independent(
        bf,
        [
            "Meta-Analysis Sample ID",
            "Meta-Analyzed Personality Construct",
            "Meta-Analyzed Cognitive Ability Construct",
        ],
    ).rename(
        columns={
            "Meta-Analyzed Personality Construct": "trait",
            "Meta-Analyzed Cognitive Ability Construct": "ability",
        }
    )
    write_sample_level(ind, "SAMPLE_LEVEL_independent_sample_x_trait_x_ability.csv")

    # mixed sample type within sample x trait x ability?
    mixed = (
        bf.groupby(
            [
                "Meta-Analysis Sample ID",
                "Meta-Analyzed Personality Construct",
                "Meta-Analyzed Cognitive Ability Construct",
            ]
        )["Sample Type"]
        .nunique()
    )
    n_mixed = int((mixed > 1).sum())
    if n_mixed:
        caveats.append(
            f"{n_mixed} sample x trait x ability groups contained more than one Sample Type; "
            "modal Sample Type was used, matching 01_prepare_data.py."
        )

    # ------------------------------------------------------------------ Task 1 inventory
    app_inc = ind[ind.sample_type.isin([APP, INC])].copy()
    abilities = sorted(ind["ability"].dropna().unique().tolist())
    inv_rows = []
    for ability in abilities:
        for trait in BIG_FIVE:
            d = app_inc[(app_inc.ability == ability) & (app_inc.trait == trait)]
            k_app = int((d.sample_type == APP).sum())
            k_inc = int((d.sample_type == INC).sum())
            n_app = float(d.loc[d.sample_type == APP, "N"].sum()) if k_app else 0.0
            n_inc = float(d.loc[d.sample_type == INC, "N"].sum()) if k_inc else 0.0
            inv_rows.append(
                {
                    "ability": ability,
                    "trait": trait,
                    "k_applicant": k_app,
                    "k_incumbent": k_inc,
                    "N_applicant": n_app,
                    "N_incumbent": n_inc,
                    "eligible_k5": bool(k_app >= MIN_K and k_inc >= MIN_K),
                }
            )
    inventory = pd.DataFrame(inv_rows)
    inventory.to_csv(OUT / "task1_inventory_counts.csv", index=False)

    eligible_abilities = sorted(
        inventory.loc[inventory.eligible_k5, "ability"].unique().tolist()
    )
    elig_tbl = (
        inventory[inventory.ability.isin(eligible_abilities)]
        .pivot(index="ability", columns="trait", values=["k_applicant", "k_incumbent"])
    )
    # flatten for a readable eligible-construct table
    elig_rows = []
    for ability in eligible_abilities:
        row = {"ability": ability}
        sub = inventory[inventory.ability == ability]
        traits_ok = []
        for trait in BIG_FIVE:
            rec = sub[sub.trait == trait].iloc[0]
            row[f"{trait}_k_app"] = int(rec.k_applicant)
            row[f"{trait}_k_inc"] = int(rec.k_incumbent)
            if rec.eligible_k5:
                traits_ok.append(trait)
        row["traits_meeting_k5"] = "; ".join(traits_ok)
        elig_rows.append(row)
    eligible_df = pd.DataFrame(elig_rows)
    eligible_df.to_csv(OUT / "task1_eligible_abilities.csv", index=False)
    print(f"Task 1 done; eligible abilities = {len(eligible_abilities)}", flush=True)

    # ------------------------------------------------------------------ Task 2 contrasts
    contrast_rows = []
    for _, rec in inventory[inventory.eligible_k5].iterrows():
        ability, trait = rec.ability, rec.trait
        d = app_inc[(app_inc.ability == ability) & (app_inc.trait == trait)]
        a = d[d.sample_type == APP]
        e = d[d.sample_type == INC]
        bb_a = bare_bones(a.r.values, a.N.values)
        bb_e = bare_bones(e.r.values, e.N.values)
        ct = contrast_ci(bb_a, bb_e)
        row = {"ability": ability, "trait": trait, "is_g": ability == "g"}
        row.update(bb_row(bb_a, "app"))
        row.update(bb_row(bb_e, "inc"))
        row.update(ct)
        contrast_rows.append(row)
    contrasts = pd.DataFrame(contrast_rows)
    non_g_mask = ~contrasts["is_g"]
    contrasts.loc[non_g_mask, "p_fdr_bh"] = bh_fdr(contrasts.loc[non_g_mask, "p"].to_numpy())
    contrasts.loc[~non_g_mask, "p_fdr_bh"] = np.nan
    contrasts.to_csv(OUT / "task2_ability_trait_contrasts.csv", index=False)

    # Pooled composites: average r across ability constructs within sample x trait
    def pool_within_sample(df_ind: pd.DataFrame, ability_filter) -> pd.DataFrame:
        d = df_ind[ability_filter(df_ind["ability"])].copy()
        pooled = (
            d.groupby(["Meta-Analysis Sample ID", "trait"], dropna=False)
            .agg(
                r=("r", "mean"),
                N=("N", "median"),
                n_abilities=("ability", "nunique"),
                sample_type=("sample_type", mode_first),
                country=("country", mode_first),
                us=("us", mode_first),
                first_author=("first_author", "first"),
                source_name_norm=("source_name_norm", mode_first),
            )
            .reset_index()
        )
        return pooled

    pooled_nong = pool_within_sample(ind, lambda s: s != "g")
    pooled_all = pool_within_sample(ind, lambda s: pd.Series(True, index=s.index))
    write_sample_level(pooled_nong, "SAMPLE_LEVEL_pooled_nong_sample_x_trait.csv")
    write_sample_level(pooled_all, "SAMPLE_LEVEL_pooled_all_abilities_sample_x_trait.csv")

    def pooled_contrasts(pooled: pd.DataFrame, label: str) -> pd.DataFrame:
        rows = []
        for trait in BIG_FIVE:
            d = pooled[(pooled.trait == trait) & (pooled.sample_type.isin([APP, INC]))]
            a = d[d.sample_type == APP]
            e = d[d.sample_type == INC]
            rec = {"pool": label, "trait": trait}
            if len(a) < 2 or len(e) < 2:
                rec["note"] = f"insufficient k (app={len(a)}, inc={len(e)})"
                rows.append(rec)
                continue
            bb_a = bare_bones(a.r.values, a.N.values)
            bb_e = bare_bones(e.r.values, e.N.values)
            rec.update(bb_row(bb_a, "app"))
            rec.update(bb_row(bb_e, "inc"))
            rec.update(contrast_ci(bb_a, bb_e))
            rec["mean_n_abilities_app"] = float(a.n_abilities.mean())
            rec["mean_n_abilities_inc"] = float(e.n_abilities.mean())
            rows.append(rec)
        return pd.DataFrame(rows)

    pooled_res = pd.concat(
        [
            pooled_contrasts(pooled_nong, "non-g abilities only"),
            pooled_contrasts(pooled_all, "all abilities including g"),
        ],
        ignore_index=True,
    )
    pooled_res.to_csv(OUT / "task2_pooled_contrasts.csv", index=False)
    print("Task 2 done", flush=True)

    # ------------------------------------------------------------------ Task 3 source dependence
    gc = gbf_ind[gbf_ind.trait == "Conscientiousness"].copy()
    gc_ai = gc[gc.sample_type.isin([APP, INC])].copy()
    write_sample_level(gc_ai, "SAMPLE_LEVEL_gC_applicant_incumbent.csv")

    # Author-full as additional cluster definition (sensitivity, not a substitute)
    cluster_defs = [
        ("first_author", "first_author"),
        ("source_name_norm", "Source Name (whitespace/case normalized)"),
        ("source_name_raw", "Source Name (raw)"),
        ("author_full", "Author field (full string)"),
    ]

    dep_count_rows = []
    dep_comp_rows = []
    dep_boot_rows = []

    regions = [
        ("overall", gc_ai),
        ("US", gc_ai[gc_ai.us == "US"]),
        ("non-US", gc_ai[gc_ai.us == "non-US"]),
    ]

    for region_name, region_df in regions:
        app = region_df[region_df.sample_type == APP]
        inc = region_df[region_df.sample_type == INC]
        # unclustered baseline within region
        if len(app) >= 2 and len(inc) >= 2:
            bb_a = bare_bones(app.r.values, app.N.values)
            bb_e = bare_bones(inc.r.values, inc.N.values)
            ct = contrast_ci(bb_a, bb_e)
            dep_comp_rows.append(
                {
                    "region": region_name,
                    "cluster_def": "none (independent samples)",
                    "method": "unclustered bare-bones",
                    **bb_row(bb_a, "app"),
                    **bb_row(bb_e, "inc"),
                    **ct,
                }
            )
        elif len(app) >= 1 or len(inc) >= 1:
            caveats.append(
                f"Task 3 region {region_name}: unclustered contrast not computed "
                f"(applicant k={len(app)}, incumbent k={len(inc)})."
            )

        for col, label in cluster_defs:
            for grp_name, grp_df in [("applicant", app), ("incumbent", inc)]:
                sh = largest_cluster_shares(grp_df, col)
                dep_count_rows.append(
                    {
                        "region": region_name,
                        "cluster_def": label,
                        "group": grp_name,
                        "k_samples": int(len(grp_df)),
                        **sh,
                    }
                )

            # (a) composite to one N-weighted effect per cluster, separately by group
            if len(app) >= 1 and len(inc) >= 1:
                app_c = n_weighted_cluster_effects(app, col)
                inc_c = n_weighted_cluster_effects(inc, col)
                if len(app_c) >= 2 and len(inc_c) >= 2:
                    bb_a = bare_bones(app_c.r.values, app_c.N.values)
                    bb_e = bare_bones(inc_c.r.values, inc_c.N.values)
                    ct = contrast_ci(bb_a, bb_e)
                    dep_comp_rows.append(
                        {
                            "region": region_name,
                            "cluster_def": label,
                            "method": "N-weighted composite per cluster; cluster N = sum of sample N",
                            **bb_row(bb_a, "app"),
                            **bb_row(bb_e, "inc"),
                            **ct,
                        }
                    )
                else:
                    caveats.append(
                        f"Task 3 {region_name} / {label}: cluster-composited contrast skipped "
                        f"(applicant clusters={len(app_c)}, incumbent clusters={len(inc_c)}; need >=2 each)."
                    )

            # (b) cluster bootstrap on original independent samples
            if len(app) >= 2 and len(inc) >= 2:
                n_app_cl = app[col].nunique()
                n_inc_cl = inc[col].nunique()
                if n_app_cl >= 2 and n_inc_cl >= 2:
                    print(
                        f"Bootstrap {region_name} / {label} "
                        f"(app clusters={n_app_cl}, inc clusters={n_inc_cl})",
                        flush=True,
                    )
                    boot = cluster_bootstrap_contrast(
                        app, inc, col, BOOT_DRAWS, BOOT_SEED
                    )
                    dep_boot_rows.append(
                        {
                            "region": region_name,
                            "cluster_def": label,
                            **boot,
                        }
                    )
                else:
                    caveats.append(
                        f"Task 3 {region_name} / {label}: cluster bootstrap skipped "
                        f"(applicant clusters={n_app_cl}, incumbent clusters={n_inc_cl})."
                    )

    dep_counts = pd.DataFrame(dep_count_rows)
    dep_comp = pd.DataFrame(dep_comp_rows)
    dep_boot = pd.DataFrame(dep_boot_rows)
    dep_counts.to_csv(OUT / "task3_cluster_counts.csv", index=False)
    dep_comp.to_csv(OUT / "task3_cluster_composited_contrasts.csv", index=False)
    dep_boot.to_csv(OUT / "task3_cluster_bootstrap.csv", index=False)

    # cluster membership listing (sample-level)
    memb = gc_ai[
        [
            "Meta-Analysis Sample ID",
            "sample_type",
            "us",
            "country",
            "r",
            "N",
            "first_author",
            "author_full",
            "source_name_raw",
            "source_name_norm",
            "cog_measure",
            "pers_measure",
        ]
    ].copy()
    write_sample_level(memb, "SAMPLE_LEVEL_gC_cluster_membership.csv")
    print("Task 3 done", flush=True)

    # ------------------------------------------------------------------ Task 4 instruments
    # Use independent g-C samples. Modal measure after compositing; also flag multi-measure samples.
    gc_ai = gc_ai.copy()
    gc_ai["cog_family"] = gc_ai["cog_measure"].map(cognitive_family)
    gc_ai["pers_family"] = gc_ai["pers_measure"].map(personality_family)
    n_multi_cog = int((gc_ai.n_cog_measures > 1).sum())
    n_multi_pers = int((gc_ai.n_pers_measures > 1).sum())
    if n_multi_cog or n_multi_pers:
        caveats.append(
            f"Task 4: {n_multi_cog} independent g-C applicant/incumbent samples used more than one "
            f"cognitive measure string and {n_multi_pers} used more than one personality measure string. "
            "Family assignment used the modal measure string within the sample."
        )

    def family_table(df: pd.DataFrame, family_col: str, measure_col: str) -> pd.DataFrame:
        rows = []
        for region_name, region_df in [
            ("overall", df),
            ("US", df[df.us == "US"]),
            ("non-US", df[df.us == "non-US"]),
        ]:
            for grp, st in [("applicant", APP), ("incumbent", INC)]:
                g = region_df[region_df.sample_type == st]
                if len(g) == 0:
                    continue
                tab = (
                    g.groupby(family_col, dropna=False)
                    .agg(k=("r", "size"), N=("N", "sum"))
                    .reset_index()
                    .rename(columns={family_col: "family"})
                )
                tab["region"] = region_name
                tab["group"] = grp
                tab["measure_side"] = family_col
                rows.append(tab)
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    cog_fam = family_table(gc_ai, "cog_family", "cog_measure")
    pers_fam = family_table(gc_ai, "pers_family", "pers_measure")
    fam_tbl = pd.concat([cog_fam, pers_fam], ignore_index=True)
    fam_tbl.to_csv(OUT / "task4_instrument_family_counts.csv", index=False)

    # raw measure strings (aggregate counts, not sample-level)
    raw_rows = []
    for side, col in [("cognitive", "cog_measure"), ("personality", "pers_measure")]:
        for region_name, region_df in [
            ("overall", gc_ai),
            ("non-US", gc_ai[gc_ai.us == "non-US"]),
        ]:
            for grp, st in [("applicant", APP), ("incumbent", INC)]:
                g = region_df[region_df.sample_type == st]
                tab = (
                    g.groupby(col, dropna=False)
                    .agg(k=("r", "size"), N=("N", "sum"))
                    .reset_index()
                    .rename(columns={col: "measure"})
                )
                tab["side"] = side
                tab["region"] = region_name
                tab["group"] = grp
                raw_rows.append(tab)
    raw_tbl = pd.concat(raw_rows, ignore_index=True)
    raw_tbl.to_csv(OUT / "task4_raw_measure_counts.csv", index=False)

    def overlap_summary(df: pd.DataFrame, family_col: str, region_name: str) -> dict:
        a = df[df.sample_type == APP]
        e = df[df.sample_type == INC]
        fa = set(a[family_col].dropna().unique())
        fe = set(e[family_col].dropna().unique())
        shared = sorted(fa & fe)
        k_app_shared = int(a[family_col].isin(shared).sum())
        k_inc_shared = int(e[family_col].isin(shared).sum())
        n_app_shared = float(a.loc[a[family_col].isin(shared), "N"].sum()) if len(a) else 0.0
        n_inc_shared = float(e.loc[e[family_col].isin(shared), "N"].sum()) if len(e) else 0.0
        return {
            "region": region_name,
            "side": family_col,
            "n_families_applicant": len(fa),
            "n_families_incumbent": len(fe),
            "n_families_shared": len(shared),
            "shared_families": " | ".join(shared),
            "k_applicant": int(len(a)),
            "k_incumbent": int(len(e)),
            "k_applicant_on_shared_family": k_app_shared,
            "k_incumbent_on_shared_family": k_inc_shared,
            "share_k_applicant_on_shared": (k_app_shared / len(a)) if len(a) else np.nan,
            "share_k_incumbent_on_shared": (k_inc_shared / len(e)) if len(e) else np.nan,
            "N_applicant": float(a.N.sum()) if len(a) else 0.0,
            "N_incumbent": float(e.N.sum()) if len(e) else 0.0,
            "N_applicant_on_shared_family": n_app_shared,
            "N_incumbent_on_shared_family": n_inc_shared,
            "share_N_applicant_on_shared": (n_app_shared / float(a.N.sum())) if len(a) and a.N.sum() else np.nan,
            "share_N_incumbent_on_shared": (n_inc_shared / float(e.N.sum())) if len(e) and e.N.sum() else np.nan,
        }

    overlap_rows = []
    for region_name, region_df in [
        ("overall", gc_ai),
        ("US", gc_ai[gc_ai.us == "US"]),
        ("non-US", gc_ai[gc_ai.us == "non-US"]),
    ]:
        overlap_rows.append(overlap_summary(region_df, "cog_family", region_name))
        overlap_rows.append(overlap_summary(region_df, "pers_family", region_name))
    overlap = pd.DataFrame(overlap_rows)
    overlap.to_csv(OUT / "task4_instrument_overlap.csv", index=False)

    # within-family contrasts when both groups have k>=5; also report k>=3 as descriptive
    within_rows = []
    for side, col in [("cognitive", "cog_family"), ("personality", "pers_family")]:
        for region_name, region_df in [
            ("overall", gc_ai),
            ("non-US", gc_ai[gc_ai.us == "non-US"]),
        ]:
            families = sorted(region_df[col].dropna().unique())
            for fam in families:
                a = region_df[(region_df.sample_type == APP) & (region_df[col] == fam)]
                e = region_df[(region_df.sample_type == INC) & (region_df[col] == fam)]
                rec = {
                    "side": side,
                    "region": region_name,
                    "family": fam,
                    "k_app": int(len(a)),
                    "k_inc": int(len(e)),
                    "N_app": float(a.N.sum()) if len(a) else 0.0,
                    "N_inc": float(e.N.sum()) if len(e) else 0.0,
                }
                if len(a) >= MIN_K and len(e) >= MIN_K:
                    bb_a = bare_bones(a.r.values, a.N.values)
                    bb_e = bare_bones(e.r.values, e.N.values)
                    rec.update(bb_row(bb_a, "app"))
                    rec.update(bb_row(bb_e, "inc"))
                    rec.update(contrast_ci(bb_a, bb_e))
                    rec["contrast_computed"] = True
                    rec["threshold"] = "k>=5 both groups"
                elif len(a) >= 3 and len(e) >= 3:
                    bb_a = bare_bones(a.r.values, a.N.values)
                    bb_e = bare_bones(e.r.values, e.N.values)
                    rec.update(bb_row(bb_a, "app"))
                    rec.update(bb_row(bb_e, "inc"))
                    rec.update(contrast_ci(bb_a, bb_e))
                    rec["contrast_computed"] = True
                    rec["threshold"] = "k>=3 both groups (below primary k>=5)"
                    caveats.append(
                        f"Task 4 within-family contrast for {side} / {region_name} / {fam} "
                        f"used k_app={len(a)}, k_inc={len(e)}, below the k>=5 rule used elsewhere."
                    )
                else:
                    rec["contrast_computed"] = False
                    rec["threshold"] = "not enough samples in both groups"
                within_rows.append(rec)
    within = pd.DataFrame(within_rows)
    within.to_csv(OUT / "task4_within_family_contrasts.csv", index=False)

    write_sample_level(gc_ai, "SAMPLE_LEVEL_gC_with_instrument_families.csv")
    print("Task 4 done", flush=True)

    # grouping rule note
    grouping_note = {
        "cognitive_rule": (
            "Family = instrument name before the scale suffix, with obvious variants collapsed: "
            "all Wonderlic strings; ACT, SAT, and PSAT as one college-admissions family; "
            "EAS scale composites together; Hogan Business Reasoning Inventory Total and unreported scale together; "
            "SCAT Quantitative and Total together; Thurstone Linguistic/Quantitative composites together; "
            "homemade, proprietary, no-citation, and <Not Reported> cognitive measures as one residual family. "
            "Unlisted instruments keep the raw instrument name."
        ),
        "personality_rule": (
            "Family collapses scale variants of the same inventory: NEO and IPIP-NEO together; "
            "BFI; Goldberg Big Five markers including Mini-Markers, short markers, and the 50-item IPIP markers; "
            "PCI; 15FQ and 15FQ+; 16PF/HSPQ/CPQ; GPI Conscientiousness and Work Focus; "
            "HPI Prudence and Conscientiousness; ABLE Conscientiousness and Dependability; "
            "CPI scales together; remaining IPIP strings as other IPIP; homemade, proprietary, "
            "unreported, and study-specific composites as one residual family. "
            "Unlisted instruments keep the raw instrument name."
        ),
        "assignment": (
            "Independent-sample family = family of the modal Cognitive Ability Measure and Scale "
            "or Personality Measure and Scale string within the composited sample."
        ),
    }
    (OUT / "task4_grouping_rules.json").write_text(
        json.dumps(grouping_note, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------ Task 5 RESULTS.md
    # Pattern statements
    c_nong = contrasts[(contrasts.trait == "Conscientiousness") & (~contrasts.is_g)].copy()
    g_c = contrasts[(contrasts.trait == "Conscientiousness") & (contrasts.is_g)]

    def pattern_for_c(df: pd.DataFrame) -> str:
        if len(df) == 0:
            return "No non-g ability construct had at least 5 applicant and 5 incumbent Conscientiousness samples."
        bits = []
        n_neg_shift = int((df["diff"] < 0).sum())
        n_pos_shift = int((df["diff"] > 0).sum())
        n_sig_neg = int(((df["diff"] < 0) & (df["p"] < 0.05)).sum())
        n_fdr_neg = int(((df["diff"] < 0) & (df["p_fdr_bh"] < 0.05)).sum())
        bits.append(
            f"Among {len(df)} eligible non-g Conscientiousness cells, the applicant-minus-incumbent "
            f"contrast was negative in {n_neg_shift} cells and positive in {n_pos_shift} cells; "
            f"{n_sig_neg} negative contrasts had unadjusted p < .05 and {n_fdr_neg} had BH-FDR p < .05."
        )
        return " ".join(bits)

    other_trait_lines = []
    for trait in BIG_FIVE:
        if trait == "Conscientiousness":
            continue
        df = contrasts[(contrasts.trait == trait) & (~contrasts.is_g)]
        if len(df) == 0:
            other_trait_lines.append(f"{trait}: no eligible non-g cells.")
            continue
        n_neg = int((df["diff"] < 0).sum())
        n_pos = int((df["diff"] > 0).sum())
        n_sig = int((df["p"] < 0.05).sum())
        n_fdr = int((df["p_fdr_bh"] < 0.05).sum())
        other_trait_lines.append(
            f"{trait}: {len(df)} eligible non-g cells; contrast negative in {n_neg}, positive in {n_pos}; "
            f"{n_sig} with unadjusted p < .05; {n_fdr} with BH-FDR p < .05."
        )

    # Write RESULTS.md with exact estimates
    lines: list[str] = []
    lines.append("# Broader-construct applicant vs incumbent extension")
    lines.append("")
    lines.append("All estimates are Hunter-Schmidt bare-bones N-weighted means from `meta_functions.bare_bones`.")
    lines.append("Contrasts are applicant mean r minus incumbent mean r from `meta_functions.subgroup_contrast`.")
    lines.append("95% CIs for means use the bare-bones SE. 95% CIs for contrasts use SE = sqrt(SE_app^2 + SE_inc^2) and z = 1.95996398454.")
    lines.append("Preparation rules: reversal flags as sign flips, drop missing r/N and N < 10, stakes from Sample Type, composite within sample x construct pair by mean r and median N, modal sample type.")
    lines.append("US vs non-US: US iff Country == `United States of America`.")
    lines.append("Independent samples for Tasks 1-2 are composited within Meta-Analysis Sample ID x personality construct x cognitive ability construct.")
    lines.append("")

    lines.append("## Task 0. Reproduction")
    lines.append("")
    lines.append(
        "Rebuilt g x Big Five independent-sample file from the original spreadsheet "
        "(sheet Public Database). Comparison with the earlier prepared reference file "
        "is reported in the rerun section and in `rerun_from_original_comparison.csv`."
    )
    lines.append(
        f"Conscientiousness applicants: mean r = {c_app.mean_r:.6f} (rounds to {c_app.mean_r_3dp:+.3f}), "
        f"k = {int(c_app.k)}, N = {c_app.N:.1f}."
    )
    lines.append(
        f"Conscientiousness incumbents: mean r = {c_inc.mean_r:.6f} (rounds to {c_inc.mean_r_3dp:+.3f}), "
        f"k = {int(c_inc.k)}, N = {c_inc.N:.1f}."
    )
    d_app = gbf_ind[(gbf_ind.trait == "Conscientiousness") & (gbf_ind.sample_type == APP)]
    d_inc = gbf_ind[(gbf_ind.trait == "Conscientiousness") & (gbf_ind.sample_type == INC)]
    bb_a = bare_bones(d_app.r.values, d_app.N.values)
    bb_e = bare_bones(d_inc.r.values, d_inc.N.values)
    ct = contrast_ci(bb_a, bb_e)
    lines.append(
        f"Focal contrast (applicant - incumbent) = {ct['diff']:.6f}, 95% CI [{ct['ci_lo']:.6f}, {ct['ci_hi']:.6f}], "
        f"z = {ct['z']:.4f}, p = {ct['p']:.6f}."
    )
    lines.append("Reproduction check: PASSED.")
    lines.append("")
    lines.append("| trait | group | k | N | mean r | 95% CI |")
    lines.append("|---|---|---:|---:|---:|---|")
    for _, r in repro.iterrows():
        lines.append(
            f"| {r.trait} | {r.group} | {int(r.k)} | {r.N:.0f} | {r.mean_r:.4f} | [{r.ci_lo:.4f}, {r.ci_hi:.4f}] |"
        )
    lines.append("")

    lines.append("## Task 1. Inventory")
    lines.append("")
    lines.append(
        f"Cognitive ability constructs in the Big Five subset after preparation: {len(abilities)}. "
        f"Full count table: `task1_inventory_counts.csv` ({len(inventory)} ability x trait rows)."
    )
    lines.append(
        f"Ability constructs with at least 5 applicant AND at least 5 incumbent independent samples "
        f"for at least one Big Five trait: {len(eligible_abilities)}."
    )
    lines.append("")
    lines.append("| ability | traits meeting k>=5 | C k app/inc | N k app/inc | E k app/inc | O k app/inc | A k app/inc |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in eligible_df.iterrows():
        lines.append(
            f"| {r.ability} | {r.traits_meeting_k5} | "
            f"{r.Conscientiousness_k_app}/{r.Conscientiousness_k_inc} | "
            f"{r.Neuroticism_k_app}/{r.Neuroticism_k_inc} | "
            f"{r.Extraversion_k_app}/{r.Extraversion_k_inc} | "
            f"{r.Openness_k_app}/{r.Openness_k_inc} | "
            f"{r.Agreeableness_k_app}/{r.Agreeableness_k_inc} |"
        )
    lines.append("")
    lines.append("Eligible ability names, exact:")
    for name in eligible_abilities:
        lines.append(f"- {name}")
    lines.append("")

    lines.append("## Task 2. Contrasts beyond g")
    lines.append("")
    n_nong_cells = int((~contrasts.is_g).sum())
    n_g_cells = int(contrasts.is_g.sum())
    lines.append(
        f"Eligible cells: {len(contrasts)} total ({n_g_cells} g cells, {n_nong_cells} non-g cells). "
        "BH-FDR adjustment was applied across all non-g cells only."
    )
    lines.append("")
    lines.append("### Conscientiousness, eligible non-g constructs")
    lines.append("")
    lines.append("| ability | app r (k, N) [CI] | inc r (k, N) [CI] | contrast [CI] | z | p | FDR p |")
    lines.append("|---|---|---|---|---:|---:|---:|")
    if len(c_nong) == 0:
        lines.append("| none | | | | | | |")
    for _, r in c_nong.sort_values("ability").iterrows():
        lines.append(
            f"| {r.ability} | {r.app_mean_r:.4f} (k={int(r.app_k)}, N={r.app_N:.0f}) "
            f"[{r.app_ci_lo:.4f}, {r.app_ci_hi:.4f}] | "
            f"{r.inc_mean_r:.4f} (k={int(r.inc_k)}, N={r.inc_N:.0f}) "
            f"[{r.inc_ci_lo:.4f}, {r.inc_ci_hi:.4f}] | "
            f"{r['diff']:.4f} [{r.ci_lo:.4f}, {r.ci_hi:.4f}] | {r.z:.3f} | {fmt_p(r.p)} | {fmt_p(r.p_fdr_bh)} |"
        )
    lines.append("")
    lines.append(pattern_for_c(c_nong))
    if len(g_c):
        gr = g_c.iloc[0]
        lines.append(
            f"For comparison, the g x Conscientiousness cell in this same table is "
            f"applicant {gr.app_mean_r:.4f} (k={int(gr.app_k)}) vs incumbent {gr.inc_mean_r:.4f} (k={int(gr.inc_k)}), "
            f"contrast {gr['diff']:.4f}, p = {fmt_p(gr.p)}."
        )
    lines.append("")
    lines.append("### Other traits, eligible non-g cells")
    lines.append("")
    for t in other_trait_lines:
        lines.append(f"- {t}")
    lines.append("")
    lines.append("Full cell-level table: `task2_ability_trait_contrasts.csv`.")
    lines.append("")
    lines.append("### Pooled composites")
    lines.append("")
    lines.append(
        "Pooled non-g: within each sample x trait, average r across all non-g ability constructs present; N = median of those ability-level median Ns. "
        "Pooled all: same, including g when present."
    )
    lines.append("")
    lines.append("| pool | trait | app r (k, N) [CI] | inc r (k, N) [CI] | contrast [CI] | z | p |")
    lines.append("|---|---|---|---|---|---:|---:|")
    for _, r in pooled_res.iterrows():
        if pd.isna(r.get("diff", np.nan)):
            lines.append(f"| {r.pool} | {r.trait} | insufficient k | | | | |")
            continue
        lines.append(
            f"| {r.pool} | {r.trait} | {r.app_mean_r:.4f} (k={int(r.app_k)}, N={r.app_N:.0f}) "
            f"[{r.app_ci_lo:.4f}, {r.app_ci_hi:.4f}] | "
            f"{r.inc_mean_r:.4f} (k={int(r.inc_k)}, N={r.inc_N:.0f}) "
            f"[{r.inc_ci_lo:.4f}, {r.inc_ci_hi:.4f}] | "
            f"{r['diff']:.4f} [{r.ci_lo:.4f}, {r.ci_hi:.4f}] | {r.z:.3f} | {fmt_p(r.p)} |"
        )
    lines.append("")

    lines.append("## Task 3. Source dependence for g-Conscientiousness")
    lines.append("")
    lines.append(
        "Primary cluster definitions: (1) first author extracted from Author; "
        "(2) Source Name after stripping, collapsing internal whitespace, and case-folding. "
        "Raw Source Name and the full Author string are also reported."
    )
    lines.append(
        "Cluster composite: N-weighted mean r within cluster and group; cluster N = sum of independent-sample N. "
        f"Cluster bootstrap: resample clusters with replacement within applicant and within incumbent groups, "
        f"{BOOT_DRAWS} draws, seed {BOOT_SEED}; percentile 95% CI of the applicant-minus-incumbent contrast. "
        "Each drawn cluster contributes all of its independent samples."
    )
    lines.append("")
    lines.append("### Cluster counts and N shares")
    lines.append("")
    lines.append("| region | cluster def | group | k samples | n clusters | largest cluster | largest N share | top-3 N share |")
    lines.append("|---|---|---|---:|---:|---|---:|---:|")
    show_defs = {
        "first_author",
        "Source Name (whitespace/case normalized)",
    }
    for _, r in dep_counts.iterrows():
        if r.cluster_def not in show_defs:
            continue
        lines.append(
            f"| {r.region} | {r.cluster_def} | {r.group} | {int(r.k_samples)} | {int(r.n_clusters)} | "
            f"{r.largest_cluster} | {r.largest_share:.3f} | {r.top3_share:.3f} |"
        )
    lines.append("")
    lines.append("Full counts including raw Source Name and full Author string: `task3_cluster_counts.csv`.")
    lines.append("")
    lines.append("### Unclustered, cluster-composited, and bootstrap contrasts")
    lines.append("")
    lines.append("| region | cluster def | method | app r (k) | inc r (k) | contrast [analytic CI] | z | p |")
    lines.append("|---|---|---|---|---|---|---:|---:|")
    for _, r in dep_comp.iterrows():
        if r.cluster_def not in show_defs and r.cluster_def != "none (independent samples)":
            continue
        lines.append(
            f"| {r.region} | {r.cluster_def} | {r.method} | "
            f"{r.app_mean_r:.4f} (k={int(r.app_k)}) | {r.inc_mean_r:.4f} (k={int(r.inc_k)}) | "
            f"{r['diff']:.4f} [{r.ci_lo:.4f}, {r.ci_hi:.4f}] | {r.z:.3f} | {fmt_p(r.p)} |"
        )
    lines.append("")
    lines.append("| region | cluster def | boot contrast mean | percentile 95% CI | valid draws |")
    lines.append("|---|---|---:|---|---:|")
    for _, r in dep_boot.iterrows():
        if r.cluster_def not in show_defs:
            continue
        lines.append(
            f"| {r.region} | {r.cluster_def} | {r.boot_mean_diff:.4f} | "
            f"[{r.boot_diff_ci_lo:.4f}, {r.boot_diff_ci_hi:.4f}] | {int(r.draws_valid)} |"
        )
    lines.append("")
    lines.append("Additional cluster definitions: `task3_cluster_composited_contrasts.csv`, `task3_cluster_bootstrap.csv`.")
    lines.append("")

    lines.append("## Task 4. Instrument overlap for g-Conscientiousness")
    lines.append("")
    lines.append(grouping_note["cognitive_rule"])
    lines.append("")
    lines.append(grouping_note["personality_rule"])
    lines.append("")
    lines.append(grouping_note["assignment"])
    lines.append("")
    lines.append("| region | side | families app/inc/shared | k app/inc on shared family | share of k app/inc | share of N app/inc | shared families |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in overlap.iterrows():
        lines.append(
            f"| {r.region} | {r.side} | {int(r.n_families_applicant)}/{int(r.n_families_incumbent)}/{int(r.n_families_shared)} | "
            f"{int(r.k_applicant_on_shared_family)}/{int(r.k_incumbent_on_shared_family)} of {int(r.k_applicant)}/{int(r.k_incumbent)} | "
            f"{r.share_k_applicant_on_shared:.3f}/{r.share_k_incumbent_on_shared:.3f} | "
            f"{r.share_N_applicant_on_shared:.3f}/{r.share_N_incumbent_on_shared:.3f} | "
            f"{r.shared_families} |"
        )
    lines.append("")
    lines.append("Family counts: `task4_instrument_family_counts.csv`. Raw measure strings: `task4_raw_measure_counts.csv`.")
    lines.append("")
    lines.append("### Within-family contrasts")
    lines.append("")
    computed = within[within.contrast_computed == True]
    if len(computed) == 0:
        lines.append(
            "No cognitive or personality instrument family had at least 5 applicant and 5 incumbent independent g-C samples, "
            "and none reached the fallback of 3 and 3. Within-family applicant-incumbent contrasts were not estimated."
        )
    else:
        lines.append("| side | region | family | threshold | app r (k) | inc r (k) | contrast [CI] | p |")
        lines.append("|---|---|---|---|---|---|---|---:|")
        for _, r in computed.iterrows():
            lines.append(
                f"| {r.side} | {r.region} | {r.family} | {r.threshold} | "
                f"{r.app_mean_r:.4f} (k={int(r.app_k)}) | {r.inc_mean_r:.4f} (k={int(r.inc_k)}) | "
                f"{r['diff']:.4f} [{r.ci_lo:.4f}, {r.ci_hi:.4f}] | {fmt_p(r.p)} |"
            )
    lines.append("")
    lines.append("All family-level k counts, including families that did not meet the contrast threshold: `task4_within_family_contrasts.csv`.")
    lines.append("")

    lines.append("## Task 5. Caveats and failures")
    lines.append("")
    lines.append("- Bare-bones SEs treat independent samples as independent; Task 3 is the dependence check for the focal contrast only.")
    lines.append("- Cluster N shares use the sum of independent-sample median Ns after compositing.")
    lines.append("- First-author clustering uses a string parse of the Author field; spelling variants of the same person would be counted as different clusters.")
    lines.append("- Source Name case variants (for example journal-title capitalization) are collapsed in the normalized Source Name definition.")
    lines.append("- Country values other than `United States of America`, including `<Not Reported>` and combinations, are coded non-US.")
    lines.append("- Pooled composites average available ability constructs within sample; samples contribute different sets of ability constructs.")
    lines.append("- Instrument families are assigned from modal measure strings; multi-measure samples are flagged in the caveats list if present.")
    lines.append("- Sample-level files are named `SAMPLE_LEVEL_*` and must not be redistributed.")
    lines.append("- Sample-level files were written outside the analysis folder.")
    if caveats:
        lines.append("")
        lines.append("Run-specific notes:")
        for c in caveats:
            lines.append(f"- {c}")
    else:
        lines.append("- No additional run-specific failures.")
    lines.append("")

    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "repro_ok": True,
        "c_app_r": float(c_app.mean_r),
        "c_app_k": int(c_app.k),
        "c_app_N": float(c_app.N),
        "c_inc_r": float(c_inc.mean_r),
        "c_inc_k": int(c_inc.k),
        "c_inc_N": float(c_inc.N),
        "n_eligible_abilities": len(eligible_abilities),
        "eligible_abilities": eligible_abilities,
        "n_nong_cells": n_nong_cells,
        "caveats": caveats,
    }
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
