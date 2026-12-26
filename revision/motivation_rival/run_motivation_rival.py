"""Test-taking motivation rival account: formal predictions vs meta-analytic data.

Reads the original database through prepare_from_original.py.
Writes aggregate outputs to this folder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from meta_functions import bare_bones, subgroup_contrast
from prepare_from_original import prepare_from_original

HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[2]  # repository root
OUT = HERE
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261224
N_SIM = 1_000_000
Z95 = float(stats.norm.ppf(0.975))

RHO0_GRID = (0.0, 0.03, 0.05)
R_MC_GRID = (0.10, 0.20, 0.30, 0.40, 0.50)
S_GRID = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
R_MG_GRID = (0.0, 0.10)

TRAITS = [
    "Neuroticism",
    "Extraversion",
    "Openness",
    "Agreeableness",
    "Conscientiousness",
]
STAKES_GROUPS = [
    ("High stakes (applicants)", "applicants"),
    ("Low stakes (incumbents)", "incumbents"),
    ("Low stakes (students)", "students"),
    ("Low stakes (community)", "community"),
    ("Military (mixed stakes)", "military"),
]
LOW_STAKES_LABELS = [
    "Low stakes (incumbents)",
    "Low stakes (students)",
    "Low stakes (community)",
]
COMPARISON_GROUPS = [
    ("Low stakes (incumbents)", "incumbents"),
    ("Low stakes (students)", "students"),
    ("Low stakes (community)", "community"),
    ("Low stakes (all)", "low_stakes_pooled"),
]

OBS_OVERALL_CONTRAST_PAPER = -0.106
OBS_NONUS_CONTRAST_PAPER = -0.326
OBS_APP_OVERALL = -0.074
OBS_APP_NONUS = -0.272
OBS_APP_US = 0.007


def lambda_from_s(s: float, r_mg: float) -> float:
    """Solve s = lambda^2 / Var(G + lambda*M) for lambda > 0.

    Var(G + lambda*M) = 1 + lambda^2 + 2*lambda*r_mg, with Var(G)=Var(M)=1.
    When r_mg = 0 this reduces to s = lambda^2 / (1 + lambda^2).
    """
    if not (0.0 < s < 1.0):
        raise ValueError(f"s must be in (0, 1), got {s}")
    # lambda^2 * (1 - s) - 2*s*r_mg*lambda - s = 0
    a = 1.0 - s
    b = -2.0 * s * r_mg
    c = -s
    disc = b * b - 4.0 * a * c
    lam = (-b + np.sqrt(disc)) / (2.0 * a)
    return float(lam)


def var_gobs(lam: float, r_mg: float) -> float:
    return 1.0 + lam * lam + 2.0 * lam * r_mg


def corr_low(rho0: float, r_mc: float, s: float, r_mg: float) -> tuple[float, float, float]:
    lam = lambda_from_s(s, r_mg)
    v = var_gobs(lam, r_mg)
    cov = rho0 + lam * r_mc
    r_low = cov / np.sqrt(v)
    return float(r_low), lam, float(v)


def corr_high(rho0: float) -> float:
    return float(rho0)


def contrast_high_minus_low(rho0: float, r_mc: float, s: float, r_mg: float) -> float:
    r_low, _, _ = corr_low(rho0, r_mc, s, r_mg)
    return corr_high(rho0) - r_low


def simulate_cell(
    rho0: float,
    r_mc: float,
    s: float,
    r_mg: float,
    n: int,
    rng: np.random.Generator,
) -> dict:
    """Draw (G, C, M) from the specified correlation matrix and compute correlations."""
    corr = np.array(
        [
            [1.0, rho0, r_mg],
            [rho0, 1.0, r_mc],
            [r_mg, r_mc, 1.0],
        ],
        dtype=float,
    )
    eig = np.linalg.eigvalsh(corr)
    if np.min(eig) <= 0:
        raise ValueError(f"Correlation matrix not PD: {corr}, eig={eig}")
    draws = rng.multivariate_normal(mean=np.zeros(3), cov=corr, size=n)
    g, c, m = draws[:, 0], draws[:, 1], draws[:, 2]
    lam = lambda_from_s(s, r_mg)
    g_obs_low = g + lam * m
    r_high_sim = float(np.corrcoef(g, c)[0, 1])
    r_low_sim = float(np.corrcoef(g_obs_low, c)[0, 1])
    r_mg_sim = float(np.corrcoef(m, g)[0, 1])
    r_mc_sim = float(np.corrcoef(m, c)[0, 1])
    r_gc_sim = float(np.corrcoef(g, c)[0, 1])
    # Empirical effort share
    v_gobs = float(np.var(g_obs_low, ddof=1))
    s_emp = float((lam * lam) * np.var(m, ddof=1) / v_gobs)
    return {
        "r_high_sim": r_high_sim,
        "r_low_sim": r_low_sim,
        "contrast_sim": r_high_sim - r_low_sim,
        "r_mg_sim": r_mg_sim,
        "r_mc_sim": r_mc_sim,
        "r_gc_sim": r_gc_sim,
        "s_emp": s_emp,
        "lambda": lam,
    }


def contrast_ci(a, b) -> tuple[float, float, float, float, float]:
    diff, z, p = subgroup_contrast(a, b)
    se = float(np.sqrt(a.se_mean**2 + b.se_mean**2))
    return float(diff), float(diff - Z95 * se), float(diff + Z95 * se), float(z), float(p)


def subset_bb(df: pd.DataFrame, trait: str, stakes_value: str | None, pooled_low: bool = False):
    d = df[df.trait == trait]
    if pooled_low:
        d = d[d.stakes.isin(LOW_STAKES_LABELS)]
    else:
        d = d[d.stakes == stakes_value]
    if len(d) < 3:
        return None, d
    return bare_bones(d.r.values, d.N.values), d


def region_mask(df: pd.DataFrame, region: str) -> pd.Series:
    us = df.country == "United States of America"
    if region == "US":
        return us
    if region == "non-US":
        return ~us
    raise ValueError(region)


def main() -> None:
    rng = np.random.default_rng(SEED)

    # ------------------------------------------------------------------ Task 1
    grid_rows = []
    for r_mg in R_MG_GRID:
        for rho0 in RHO0_GRID:
            for r_mc in R_MC_GRID:
                for s in S_GRID:
                    r_low, lam, v = corr_low(rho0, r_mc, s, r_mg)
                    r_hi = corr_high(rho0)
                    delta = r_hi - r_low
                    grid_rows.append(
                        {
                            "r_MG": r_mg,
                            "rho0": rho0,
                            "r_MC": r_mc,
                            "s": s,
                            "lambda": lam,
                            "var_Gobs": v,
                            "r_high": r_hi,
                            "r_low": r_low,
                            "contrast_high_minus_low": delta,
                            "abs_contrast": abs(delta),
                            "reproduces_overall_0.106": abs(delta - OBS_OVERALL_CONTRAST_PAPER) <= 0.010,
                            "at_least_overall_0.106": delta <= OBS_OVERALL_CONTRAST_PAPER,
                            "reproduces_nonUS_0.326": abs(delta - OBS_NONUS_CONTRAST_PAPER) <= 0.010,
                            "at_least_nonUS_0.326": delta <= OBS_NONUS_CONTRAST_PAPER,
                        }
                    )
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(OUT / "task1_predicted_grid.csv", index=False)

    # Compact contrast tables for the primary r_MG=0 case
    for rho0 in RHO0_GRID:
        sub = grid[(grid.r_MG == 0.0) & (grid.rho0 == rho0)]
        piv = sub.pivot(index="r_MC", columns="s", values="contrast_high_minus_low")
        piv.to_csv(OUT / f"task1_contrast_grid_rho0_{rho0:.2f}_rMG_0.csv")
        piv_low = sub.pivot(index="r_MC", columns="s", values="r_low")
        piv_low.to_csv(OUT / f"task1_rlow_grid_rho0_{rho0:.2f}_rMG_0.csv")

    for rho0 in RHO0_GRID:
        sub = grid[(grid.r_MG == 0.10) & (grid.rho0 == rho0)]
        piv = sub.pivot(index="r_MC", columns="s", values="contrast_high_minus_low")
        piv.to_csv(OUT / f"task1_contrast_grid_rho0_{rho0:.2f}_rMG_0.10.csv")

    # Simulation checks: four cells
    sim_cells = [
        {"rho0": 0.03, "r_MC": 0.30, "s": 0.10, "r_MG": 0.00, "label": "generous_corner"},
        {"rho0": 0.05, "r_MC": 0.50, "s": 0.30, "r_MG": 0.00, "label": "extreme_corner"},
        {"rho0": 0.00, "r_MC": 0.20, "s": 0.05, "r_MG": 0.00, "label": "small_effect"},
        {"rho0": 0.03, "r_MC": 0.30, "s": 0.10, "r_MG": 0.10, "label": "generous_rMG_0.10"},
    ]
    sim_rows = []
    for cell in sim_cells:
        r_low, lam, v = corr_low(cell["rho0"], cell["r_MC"], cell["s"], cell["r_MG"])
        r_hi = corr_high(cell["rho0"])
        sim = simulate_cell(
            cell["rho0"], cell["r_MC"], cell["s"], cell["r_MG"], N_SIM, rng
        )
        sim_rows.append(
            {
                **cell,
                "n_draws": N_SIM,
                "seed": SEED,
                "lambda": lam,
                "r_high_closed": r_hi,
                "r_low_closed": r_low,
                "contrast_closed": r_hi - r_low,
                **sim,
                "r_high_abs_err": abs(sim["r_high_sim"] - r_hi),
                "r_low_abs_err": abs(sim["r_low_sim"] - r_low),
                "contrast_abs_err": abs(sim["contrast_sim"] - (r_hi - r_low)),
            }
        )
    sim_df = pd.DataFrame(sim_rows)
    sim_df.to_csv(OUT / "task1_simulation_checks.csv", index=False)

    # Trait-specificity illustration: r_MC near 0 vs positive, r_MG=0, rho0=.03, s=.10
    trait_rows = []
    for r_mc in (0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
        r_low, lam, v = corr_low(0.03, r_mc, 0.10, 0.0)
        trait_rows.append(
            {
                "rho0": 0.03,
                "s": 0.10,
                "r_MG": 0.0,
                "r_MC": r_mc,
                "r_high": 0.03,
                "r_low": r_low,
                "contrast_high_minus_low": 0.03 - r_low,
            }
        )
    pd.DataFrame(trait_rows).to_csv(OUT / "task1_trait_specificity.csv", index=False)

    # ------------------------------------------------------------------ Task 2
    df = prepare_from_original()
    print(
        "Prepared from original database: "
        f"MD5 {df.attrs.get('source_md5')}, shape {df.attrs.get('source_shape')}, "
        f"rows before compositing {df.attrs.get('n_rows_before_compositing')}, "
        f"rows after compositing {df.attrs.get('n_rows_after_compositing')}"
    )

    mean_rows = []
    bb_store = {}
    for trait in TRAITS:
        for stakes_value, short in STAKES_GROUPS:
            bb, d = subset_bb(df, trait, stakes_value)
            bb_store[(trait, short)] = bb
            mean_rows.append(
                {
                    "trait": trait,
                    "group": short,
                    "stakes": stakes_value,
                    "k": bb.k,
                    "N": bb.total_n,
                    "mean_r": bb.mean_r,
                    "se_mean": bb.se_mean,
                    "ci_lo": bb.ci_lo,
                    "ci_hi": bb.ci_hi,
                    "sd_res": bb.sd_res,
                }
            )
        bb_pool, _ = subset_bb(df, trait, None, pooled_low=True)
        bb_store[(trait, "low_stakes_pooled")] = bb_pool
        mean_rows.append(
            {
                "trait": trait,
                "group": "low_stakes_pooled",
                "stakes": "Low stakes (incumbents+students+community)",
                "k": bb_pool.k,
                "N": bb_pool.total_n,
                "mean_r": bb_pool.mean_r,
                "se_mean": bb_pool.se_mean,
                "ci_lo": bb_pool.ci_lo,
                "ci_hi": bb_pool.ci_hi,
                "sd_res": bb_pool.sd_res,
            }
        )
    means = pd.DataFrame(mean_rows)
    means.to_csv(OUT / "task2_means_by_stakes.csv", index=False)

    c_app = bb_store[("Conscientiousness", "applicants")]
    c_inc = bb_store[("Conscientiousness", "incumbents")]
    confirm = {
        "C_applicants_mean_r": c_app.mean_r,
        "C_applicants_rounded_3": round(c_app.mean_r, 3),
        "C_incumbents_mean_r": c_inc.mean_r,
        "C_incumbents_rounded_3": round(c_inc.mean_r, 3),
        "target_applicants": -0.074,
        "target_incumbents": 0.032,
        "applicants_match": round(c_app.mean_r, 3) == -0.074,
        "incumbents_match": round(c_inc.mean_r, 3) == 0.032,
    }
    pd.DataFrame([confirm]).to_csv(OUT / "task2_confirmation.csv", index=False)
    if not (confirm["applicants_match"] and confirm["incumbents_match"]):
        (OUT / "STOP.txt").write_text(
            "Confirmation failed: Conscientiousness applicants/incumbents did not "
            f"reproduce -.074 / +.032. Got {c_app.mean_r} / {c_inc.mean_r}.\n",
            encoding="utf-8",
        )
        raise SystemExit("STOP: confirmation failed")

    contrast_rows = []
    for trait in TRAITS:
        hi = bb_store[(trait, "applicants")]
        for stakes_value, short in COMPARISON_GROUPS:
            lo = bb_store[(trait, short)]
            diff, ci_lo, ci_hi, z, p = contrast_ci(hi, lo)
            contrast_rows.append(
                {
                    "trait": trait,
                    "comparison_group": short,
                    "k_applicant": hi.k,
                    "N_applicant": hi.total_n,
                    "r_applicant": hi.mean_r,
                    "ci_lo_applicant": hi.ci_lo,
                    "ci_hi_applicant": hi.ci_hi,
                    "k_comparison": lo.k,
                    "N_comparison": lo.total_n,
                    "r_comparison": lo.mean_r,
                    "ci_lo_comparison": lo.ci_lo,
                    "ci_hi_comparison": lo.ci_hi,
                    "diff_applicant_minus_comparison": diff,
                    "ci_lo_diff": ci_lo,
                    "ci_hi_diff": ci_hi,
                    "z": z,
                    "p": p,
                    "significant_05": p < 0.05,
                }
            )
    contrasts = pd.DataFrame(contrast_rows)
    contrasts.to_csv(OUT / "task2_contrasts.csv", index=False)

    # Compact 5 traits x 4 comparison groups table (same contrasts, six decimals).
    table_5x4 = contrasts[
        ["trait", "comparison_group", "r_applicant", "r_comparison",
         "diff_applicant_minus_comparison", "ci_lo_diff", "ci_hi_diff", "z", "p", "significant_05"]
    ].rename(columns={"diff_applicant_minus_comparison": "diff", "ci_lo_diff": "ci_lo", "ci_hi_diff": "ci_hi"})
    table_5x4.to_csv(OUT / "task2_table_5x4.csv", index=False, float_format="%.6f")

    # Regional C estimates used in Task 3 gaps (computed, not assumed)
    region_rows = []
    for region in ("US", "non-US"):
        dreg = df[region_mask(df, region)]
        for stakes_value, short in [
            ("High stakes (applicants)", "applicants"),
            ("Low stakes (incumbents)", "incumbents"),
        ]:
            d = dreg[
                (dreg.trait == "Conscientiousness") & (dreg.stakes == stakes_value)
            ]
            bb = bare_bones(d.r.values, d.N.values)
            region_rows.append(
                {
                    "region": region,
                    "group": short,
                    "k": bb.k,
                    "N": bb.total_n,
                    "mean_r": bb.mean_r,
                    "se_mean": bb.se_mean,
                    "ci_lo": bb.ci_lo,
                    "ci_hi": bb.ci_hi,
                }
            )
        app = dreg[
            (dreg.trait == "Conscientiousness")
            & (dreg.stakes == "High stakes (applicants)")
        ]
        inc = dreg[
            (dreg.trait == "Conscientiousness")
            & (dreg.stakes == "Low stakes (incumbents)")
        ]
        bb_a = bare_bones(app.r.values, app.N.values)
        bb_i = bare_bones(inc.r.values, inc.N.values)
        diff, ci_lo, ci_hi, z, p = contrast_ci(bb_a, bb_i)
        region_rows.append(
            {
                "region": region,
                "group": "applicant_minus_incumbent",
                "k": np.nan,
                "N": np.nan,
                "mean_r": diff,
                "se_mean": np.sqrt(bb_a.se_mean**2 + bb_i.se_mean**2),
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "z": z,
                "p": p,
            }
        )
    region_df = pd.DataFrame(region_rows)
    region_df.to_csv(OUT / "task2_conscientiousness_by_region.csv", index=False)

    # Observed contrasts used below: unrounded estimates
    obs_overall = float(
        contrasts[
            (contrasts.trait == "Conscientiousness")
            & (contrasts.comparison_group == "incumbents")
        ].diff_applicant_minus_comparison.iloc[0]
    )
    obs_nonus = float(
        region_df[
            (region_df.region == "non-US")
            & (region_df.group == "applicant_minus_incumbent")
        ].mean_r.iloc[0]
    )
    obs_us = float(
        region_df[
            (region_df.region == "US")
            & (region_df.group == "applicant_minus_incumbent")
        ].mean_r.iloc[0]
    )
    r_app_us = float(
        region_df[(region_df.region == "US") & (region_df.group == "applicants")].mean_r.iloc[0]
    )
    r_app_nonus = float(
        region_df[
            (region_df.region == "non-US") & (region_df.group == "applicants")
        ].mean_r.iloc[0]
    )
    r_inc_us = float(
        region_df[(region_df.region == "US") & (region_df.group == "incumbents")].mean_r.iloc[0]
    )
    r_inc_nonus = float(
        region_df[
            (region_df.region == "non-US") & (region_df.group == "incumbents")
        ].mean_r.iloc[0]
    )

    # ------------------------------------------------------------------ Task 3
    corners = [
        {
            "corner": "generous_but_defensible",
            "label": "sensitivity bound (not a literature value)",
            "r_MC": 0.30,
            "s": 0.10,
        },
        {
            "corner": "most_extreme_grid",
            "label": "sensitivity bound (not a literature value)",
            "r_MC": 0.50,
            "s": 0.30,
        },
    ]
    t3_rows = []
    for corner in corners:
        for r_mg in R_MG_GRID:
            for rho0 in RHO0_GRID:
                r_low, lam, v = corr_low(rho0, corner["r_MC"], corner["s"], r_mg)
                delta = rho0 - r_low
                t3_rows.append(
                    {
                        **corner,
                        "r_MG": r_mg,
                        "rho0": rho0,
                        "lambda": lam,
                        "r_high_predicted": rho0,
                        "r_low_predicted": r_low,
                        "contrast_predicted": delta,
                        "obs_overall_paper": OBS_OVERALL_CONTRAST_PAPER,
                        "obs_nonUS_paper": OBS_NONUS_CONTRAST_PAPER,
                        "obs_overall_estimated": obs_overall,
                        "obs_nonUS_estimated": obs_nonus,
                        "fraction_of_paper_overall": delta / OBS_OVERALL_CONTRAST_PAPER,
                        "fraction_of_paper_nonUS": delta / OBS_NONUS_CONTRAST_PAPER,
                        "fraction_of_estimated_overall": delta / obs_overall,
                        "fraction_of_estimated_nonUS": delta / obs_nonus,
                        "gap_applicant_overall_minus_rho0": OBS_APP_OVERALL - rho0,
                        "gap_applicant_nonUS_minus_rho0": OBS_APP_NONUS - rho0,
                        "gap_applicant_US_minus_rho0": OBS_APP_US - rho0,
                        "gap_applicant_overall_est_minus_rho0": c_app.mean_r - rho0,
                        "gap_applicant_nonUS_est_minus_rho0": r_app_nonus - rho0,
                        "gap_applicant_US_est_minus_rho0": r_app_us - rho0,
                    }
                )
    t3 = pd.DataFrame(t3_rows)
    t3.to_csv(OUT / "task3_corners.csv", index=False)

    # Largest-magnitude contrast on the full grid (primary r_MG=0)
    g0 = grid[grid.r_MG == 0.0]
    idx_max = g0.contrast_high_minus_low.idxmin()
    max_row = g0.loc[idx_max]

    # Cells that reach the paper contrasts
    reach_overall = g0[g0.contrast_high_minus_low <= OBS_OVERALL_CONTRAST_PAPER]
    reach_nonus = g0[g0.contrast_high_minus_low <= OBS_NONUS_CONTRAST_PAPER]
    close_overall = g0[
        (g0.contrast_high_minus_low - OBS_OVERALL_CONTRAST_PAPER).abs() <= 0.010
    ]
    close_nonus = g0[
        (g0.contrast_high_minus_low - OBS_NONUS_CONTRAST_PAPER).abs() <= 0.010
    ]
    reach_overall.to_csv(OUT / "task1_cells_reaching_overall_contrast.csv", index=False)
    reach_nonus.to_csv(OUT / "task1_cells_reaching_nonUS_contrast.csv", index=False)
    close_overall.to_csv(OUT / "task1_cells_near_overall_contrast.csv", index=False)
    close_nonus.to_csv(OUT / "task1_cells_near_nonUS_contrast.csv", index=False)

    # Ordering among C groups
    c_means = means[means.trait == "Conscientiousness"][
        ["group", "k", "N", "mean_r", "ci_lo", "ci_hi"]
    ].copy()
    c_means.to_csv(OUT / "task2_conscientiousness_ordering.csv", index=False)

    # Summary JSON-like text for RESULTS assembly
    summary_lines = []
    summary_lines.append("CONFIRMATION")
    summary_lines.append(
        f"C applicants mean_r={c_app.mean_r:.10f} rounded3={round(c_app.mean_r, 3)} "
        f"k={c_app.k} N={c_app.total_n:.0f} CI=[{c_app.ci_lo:.6f},{c_app.ci_hi:.6f}]"
    )
    summary_lines.append(
        f"C incumbents mean_r={c_inc.mean_r:.10f} rounded3={round(c_inc.mean_r, 3)} "
        f"k={c_inc.k} N={c_inc.total_n:.0f} CI=[{c_inc.ci_lo:.6f},{c_inc.ci_hi:.6f}]"
    )
    d, lo, hi, z, p = contrast_ci(c_app, c_inc)
    summary_lines.append(
        f"C applicant-incumbent diff={d:.10f} CI=[{lo:.6f},{hi:.6f}] z={z:.6f} p={p:.6g}"
    )
    summary_lines.append(
        f"US C app={r_app_us:.10f} inc={r_inc_us:.10f} diff={obs_us:.10f}"
    )
    summary_lines.append(
        f"nonUS C app={r_app_nonus:.10f} inc={r_inc_nonus:.10f} diff={obs_nonus:.10f}"
    )
    summary_lines.append("")
    summary_lines.append("SIMULATION")
    for _, row in sim_df.iterrows():
        summary_lines.append(
            f"{row['label']}: closed r_low={row['r_low_closed']:.6f} "
            f"sim={row['r_low_sim']:.6f} err={row['r_low_abs_err']:.6f}; "
            f"closed contrast={row['contrast_closed']:.6f} "
            f"sim={row['contrast_sim']:.6f} err={row['contrast_abs_err']:.6f}; "
            f"closed r_high={row['r_high_closed']:.6f} sim={row['r_high_sim']:.6f}"
        )
    summary_lines.append("")
    summary_lines.append("MAX CONTRAST r_MG=0")
    summary_lines.append(
        f"rho0={max_row.rho0} r_MC={max_row.r_MC} s={max_row.s} "
        f"contrast={max_row.contrast_high_minus_low:.6f} r_low={max_row.r_low:.6f}"
    )
    summary_lines.append(f"n cells reaching overall -.106: {len(reach_overall)}")
    summary_lines.append(f"n cells reaching nonUS -.326: {len(reach_nonus)}")
    summary_lines.append(f"n cells within .010 of overall -.106: {len(close_overall)}")
    summary_lines.append(f"n cells within .010 of nonUS -.326: {len(close_nonus)}")
    (OUT / "run_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("Wrote outputs to", OUT)
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
