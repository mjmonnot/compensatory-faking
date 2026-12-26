"""Range-restriction sensitivity analysis for applicant vs incumbent r(g, trait).

Task 1: closed-form selected-group correlations after multivariate-normal
truncation, with Monte Carlo checks.
Task 2: invert each selection scenario to the unrestricted correlation that
would produce the observed incumbent r, then recompute applicant-minus-incumbent
contrasts.
Task 3: Thorndike Case II correction of each incumbent sample, Hunter-Schmidt
individually-corrected meta-analysis, all five traits.

Aggregate outputs are written to this folder. The sample-level Case II file is
written to the project data folder for range restriction.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
P = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(HERE))
from meta_functions import bare_bones, subgroup_contrast  # noqa: E402
from prepare_from_original import prepare_from_original  # noqa: E402

OUT = HERE
SAMPLE_DIR = P / "data" / "range_restriction"
SAMPLE_FILE = SAMPLE_DIR / "task3_conscientiousness_incumbent_corrected_samples.csv"

SEED = 20261224
N_MC = 2_000_000
MC_TOL = 0.005

RHOS = [-0.10, -0.05, 0.0, 0.03, 0.05, 0.10]
SRS = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90]
US_U = [1.00, 0.90, 0.80, 0.70, 0.60]

# Published rounded values specified for Task 2 inversion and contrasts.
OBS_INC = {"overall": 0.032, "US": 0.013, "non-US": 0.054}
OBS_APP = {"overall": -0.074, "US": 0.007, "non-US": -0.272}

TRAITS = [
    "Neuroticism",
    "Extraversion",
    "Openness",
    "Agreeableness",
    "Conscientiousness",
]
APP = "High stakes (applicants)"
INC = "Low stakes (incumbents)"

# Selection scenarios: name -> dict with kind and parameters.
SCENARIOS = [
    {"scenario": "a_direct_g", "kind": "bivariate", "wg": 1.0, "wc": 0.0},
    {"scenario": "b_direct_C", "kind": "bivariate", "wg": 0.0, "wc": 1.0},
    {"scenario": "c_composite_w0.25", "kind": "bivariate", "wg": 0.25, "wc": 0.75},
    {"scenario": "c_composite_w0.50", "kind": "bivariate", "wg": 0.50, "wc": 0.50},
    {"scenario": "c_composite_w0.75", "kind": "bivariate", "wg": 0.75, "wc": 0.25},
    {
        "scenario": "d_indirect_rZg0.31_rZC0.19",
        "kind": "indirect",
        "rzg": 0.31,
        "rzc": 0.19,
    },
    {
        "scenario": "d_indirect_weak_rZg0.15_rZC0.10",
        "kind": "indirect",
        "rzg": 0.15,
        "rzc": 0.10,
    },
    {
        "scenario": "d_indirect_strong_rZg0.50_rZC0.30",
        "kind": "indirect",
        "rzg": 0.50,
        "rzc": 0.30,
    },
    {"scenario": "e_difference_g_minus_C", "kind": "bivariate", "wg": 1.0, "wc": -1.0},
]


def trunc_var_ratio(sr: float) -> tuple[float, float, float]:
    """Upper-tail truncation of a standard normal: cutoff, Mills lambda, var ratio k."""
    alpha = float(stats.norm.ppf(1.0 - sr))
    lam = float(stats.norm.pdf(alpha) / sr)
    k = 1.0 - lam * (lam - alpha)
    return alpha, lam, k


def is_pd(sigma: np.ndarray, tol: float = 1e-12) -> bool:
    eig = np.linalg.eigvalsh(sigma)
    return bool(np.all(eig > tol))


def selected_moments_linear(
    sigma: np.ndarray, c: np.ndarray, sr: float
) -> dict[str, float]:
    """Pearson-Lawley covariance after top-down truncation of S = c'X.

    X is multivariate normal with mean 0 and covariance sigma.
    Returns selected covariance of the first two coordinates (g, C),
    restriction ratios, and the selected correlation.
    """
    sigma = np.asarray(sigma, dtype=float)
    c = np.asarray(c, dtype=float)
    if not is_pd(sigma):
        raise ValueError("covariance matrix is not positive definite")
    var_s = float(c @ sigma @ c)
    if var_s <= 0:
        raise ValueError("selection composite has non-positive variance")
    _, _, k = trunc_var_ratio(sr)
    sigma_c = sigma @ c
    sigma_sel = sigma - (1.0 - k) * np.outer(sigma_c, sigma_c) / var_s
    vg = float(sigma_sel[0, 0])
    vc = float(sigma_sel[1, 1])
    cov = float(sigma_sel[0, 1])
    if vg <= 0 or vc <= 0:
        raise ValueError("non-positive selected variance")
    ug = float(np.sqrt(vg / sigma[0, 0]))
    uc = float(np.sqrt(vc / sigma[1, 1]))
    r_sel = cov / np.sqrt(vg * vc)
    return {
        "r_selected": float(r_sel),
        "u_g": ug,
        "u_C": uc,
        "var_g_sel": vg,
        "var_C_sel": vc,
        "cov_gC_sel": cov,
        "k_S": float(k),
        "var_S": var_s,
    }


def bivariate_sigma(rho: float) -> np.ndarray:
    return np.array([[1.0, rho], [rho, 1.0]], dtype=float)


def trivariate_sigma(rho: float, rzg: float, rzc: float) -> np.ndarray:
    return np.array(
        [[1.0, rho, rzg], [rho, 1.0, rzc], [rzg, rzc, 1.0]], dtype=float
    )


def scenario_selected(scenario: dict, rho: float, sr: float) -> dict[str, float]:
    if scenario["kind"] == "bivariate":
        sigma = bivariate_sigma(rho)
        c = np.array([scenario["wg"], scenario["wc"]], dtype=float)
        return selected_moments_linear(sigma, c, sr)
    if scenario["kind"] == "indirect":
        sigma = trivariate_sigma(rho, scenario["rzg"], scenario["rzc"])
        c = np.array([0.0, 0.0, 1.0], dtype=float)
        return selected_moments_linear(sigma, c, sr)
    raise ValueError(scenario["kind"])


def invert_rho(scenario: dict, sr: float, r_target: float) -> dict:
    """Solve r_selected(rho) = r_target for unrestricted rho in (-0.999, 0.999)."""
    grid = np.linspace(-0.999, 0.999, 401)
    vals = []
    ok_grid = []
    for rho in grid:
        try:
            r_sel = scenario_selected(scenario, float(rho), sr)["r_selected"]
            vals.append(r_sel)
            ok_grid.append(True)
        except ValueError:
            vals.append(np.nan)
            ok_grid.append(False)
    vals = np.asarray(vals, dtype=float)
    finite = np.isfinite(vals)
    if finite.sum() < 10:
        return {
            "rho_unrestricted": np.nan,
            "r_selected_at_solution": np.nan,
            "invert_ok": False,
            "note": "too few feasible rho values (correlation matrix not PD)",
            "r_sel_min": np.nan,
            "r_sel_max": np.nan,
            "monotonic": False,
        }
    rmin = float(np.nanmin(vals))
    rmax = float(np.nanmax(vals))
    diffs = np.diff(vals[finite])
    mono_inc = bool(np.all(diffs >= -1e-10))
    mono_dec = bool(np.all(diffs <= 1e-10))
    monotonic = mono_inc or mono_dec

    def f(rho: float) -> float:
        return scenario_selected(scenario, rho, sr)["r_selected"] - r_target

    # Bracket on the feasible grid.
    rho_star = np.nan
    note = ""
    invert_ok = False
    if r_target < rmin - 1e-12 or r_target > rmax + 1e-12:
        note = (
            f"target {r_target:.6f} outside selected-r range "
            f"[{rmin:.6f}, {rmax:.6f}] over feasible rho"
        )
    else:
        # Find a sign-change bracket.
        rho_f = grid[finite]
        v_f = vals[finite] - r_target
        sign_change = np.where(np.sign(v_f[:-1]) * np.sign(v_f[1:]) <= 0)[0]
        if len(sign_change) == 0:
            # Target equals an endpoint within tolerance.
            idx = int(np.nanargmin(np.abs(vals - r_target)))
            if abs(vals[idx] - r_target) < 1e-8:
                rho_star = float(grid[idx])
                invert_ok = True
                note = "matched grid point"
            else:
                note = "no sign change on rho grid"
        else:
            i = int(sign_change[0])
            a = float(rho_f[i])
            b = float(rho_f[i + 1])
            try:
                rho_star = float(brentq(f, a, b, xtol=1e-14, rtol=1e-12))
                invert_ok = True
                if len(sign_change) > 1:
                    note = f"multiple sign changes ({len(sign_change)}); used first bracket"
                elif not monotonic:
                    note = "grid not strictly monotonic; used first sign-change bracket"
                else:
                    note = "ok"
            except ValueError as exc:
                note = f"brentq failed: {exc}"

    r_at = np.nan
    u_g = np.nan
    u_c = np.nan
    if invert_ok:
        mom = scenario_selected(scenario, rho_star, sr)
        r_at = mom["r_selected"]
        u_g = mom["u_g"]
        u_c = mom["u_C"]
        if abs(r_at - r_target) > 1e-8:
            invert_ok = False
            note = f"solution residual {r_at - r_target:.3e} exceeds 1e-8"

    return {
        "rho_unrestricted": rho_star,
        "r_selected_at_solution": r_at,
        "u_g": u_g,
        "u_C": u_c,
        "invert_ok": invert_ok,
        "note": note,
        "r_sel_min": rmin,
        "r_sel_max": rmax,
        "monotonic": monotonic,
    }


def draw_bivariate(rng: np.random.Generator, n: int, rho: float) -> tuple[np.ndarray, np.ndarray]:
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    g = z1
    c = rho * z1 + np.sqrt(max(1.0 - rho * rho, 0.0)) * z2
    return g, c


def draw_trivariate(
    rng: np.random.Generator, n: int, rho: float, rzg: float, rzc: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sigma = trivariate_sigma(rho, rzg, rzc)
    if not is_pd(sigma):
        raise ValueError("trivariate sigma not PD")
    L = np.linalg.cholesky(sigma)
    z = rng.standard_normal((n, 3))
    x = z @ L.T
    return x[:, 0], x[:, 1], x[:, 2]


def monte_carlo_cell(scenario: dict, rho: float, sr: float, rng: np.random.Generator) -> dict:
    n = N_MC
    if scenario["kind"] == "bivariate":
        g, c = draw_bivariate(rng, n, rho)
        s = scenario["wg"] * g + scenario["wc"] * c
        z = None
    else:
        g, c, z = draw_trivariate(rng, n, rho, scenario["rzg"], scenario["rzc"])
        s = z
    cutoff = np.quantile(s, 1.0 - sr)
    # Keep the top SR. Ties at the cutoff: take scores >= cutoff, which can
    # slightly overshoot SR; with continuous scores the overshoot is negligible.
    mask = s >= cutoff
    g_s = g[mask]
    c_s = c[mask]
    r_mc = float(np.corrcoef(g_s, c_s)[0, 1])
    ug_mc = float(np.std(g_s, ddof=0) / np.std(g, ddof=0))
    uc_mc = float(np.std(c_s, ddof=0) / np.std(c, ddof=0))
    closed = scenario_selected(scenario, rho, sr)
    return {
        "scenario": scenario["scenario"],
        "rho": rho,
        "SR": sr,
        "n_draws": n,
        "n_selected": int(mask.sum()),
        "r_closed": closed["r_selected"],
        "r_mc": r_mc,
        "r_absdiff": abs(r_mc - closed["r_selected"]),
        "u_g_closed": closed["u_g"],
        "u_g_mc": ug_mc,
        "u_g_absdiff": abs(ug_mc - closed["u_g"]),
        "u_C_closed": closed["u_C"],
        "u_C_mc": uc_mc,
        "u_C_absdiff": abs(uc_mc - closed["u_C"]),
        "disagree_gt_0.005": bool(
            abs(r_mc - closed["r_selected"]) > MC_TOL
            or abs(ug_mc - closed["u_g"]) > MC_TOL
            or abs(uc_mc - closed["u_C"]) > MC_TOL
        ),
    }


def case2_correct(r: np.ndarray, u: float) -> tuple[np.ndarray, np.ndarray]:
    """Thorndike Case II. Returns (r_c, A) with A = r / r_c, A = u as r -> 0.

    A = u * sqrt(1 + r^2 * (1/u^2 - 1)), which is defined at r = 0.
    r_c = r / A.
    """
    r = np.asarray(r, dtype=float)
    if u <= 0:
        raise ValueError("u must be positive")
    A = u * np.sqrt(1.0 + r**2 * (1.0 / u**2 - 1.0))
    r_c = np.empty_like(r)
    zero = np.abs(A) < 1e-15
    r_c[zero] = 0.0
    r_c[~zero] = r[~zero] / A[~zero]
    # Guard: if |r| is tiny, force A to u for the weight, matching the limit.
    tiny = np.abs(r) < 1e-15
    A = np.where(tiny, u, A)
    r_c = np.where(tiny, 0.0, r_c)
    return r_c, A


def hs_corrected_mean(r_c: np.ndarray, n: np.ndarray, A: np.ndarray) -> dict:
    """Hunter-Schmidt individually-corrected mean.

    weight = N * A^2
    se = sqrt(weighted variance / k), matching meta_lib.bare_bones.
    """
    r_c = np.asarray(r_c, dtype=float)
    n = np.asarray(n, dtype=float)
    A = np.asarray(A, dtype=float)
    k = len(r_c)
    w = n * A**2
    mean_r = float(np.sum(w * r_c) / np.sum(w))
    var_r = float(np.sum(w * (r_c - mean_r) ** 2) / np.sum(w))
    se = float(np.sqrt(var_r / k))
    zcrit = float(stats.norm.ppf(0.975))
    return {
        "k": k,
        "total_n": float(np.sum(n)),
        "mean_r": mean_r,
        "sd_r": float(np.sqrt(var_r)),
        "se_mean": se,
        "ci_lo": mean_r - zcrit * se,
        "ci_hi": mean_r + zcrit * se,
        "sum_w": float(np.sum(w)),
    }


def contrast_from_means(mean_a, se_a, mean_b, se_b) -> tuple[float, float, float, float, float]:
    diff = mean_a - mean_b
    se = float(np.sqrt(se_a**2 + se_b**2))
    z = diff / se
    p = float(2 * stats.norm.sf(abs(z)))
    zcrit = float(stats.norm.ppf(0.975))
    return diff, se, z, p, zcrit


def us_region(country: pd.Series) -> pd.Series:
    return np.where(country.eq("United States of America"), "US", "non-US")


def run_task1() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for sc in SCENARIOS:
        for rho in RHOS:
            for sr in SRS:
                mom = scenario_selected(sc, rho, sr)
                rows.append(
                    {
                        "scenario": sc["scenario"],
                        "kind": sc["kind"],
                        "rho": rho,
                        "SR": sr,
                        "r_selected": mom["r_selected"],
                        "u_g": mom["u_g"],
                        "u_C": mom["u_C"],
                        "delta_r": mom["r_selected"] - rho,
                    }
                )
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "task1_closed_form.csv", index=False)

    mc_cells = [
        ("a_direct_g", -0.10, 0.10),
        ("a_direct_g", 0.00, 0.90),
        ("b_direct_C", 0.03, 0.30),
        ("b_direct_C", -0.05, 0.50),
        ("c_composite_w0.50", -0.05, 0.20),
        ("c_composite_w0.25", 0.10, 0.05),
        ("c_composite_w0.75", 0.05, 0.70),
        ("d_indirect_rZg0.31_rZC0.19", 0.05, 0.50),
        ("d_indirect_weak_rZg0.15_rZC0.10", 0.00, 0.70),
        ("d_indirect_strong_rZg0.50_rZC0.30", -0.10, 0.10),
        ("e_difference_g_minus_C", 0.03, 0.20),
        ("e_difference_g_minus_C", -0.10, 0.05),
    ]
    sc_map = {s["scenario"]: s for s in SCENARIOS}
    rng = np.random.default_rng(SEED)
    mc_rows = []
    for name, rho, sr in mc_cells:
        mc_rows.append(monte_carlo_cell(sc_map[name], rho, sr, rng))
        print(
            f"MC {name} rho={rho} SR={sr}: "
            f"r_closed={mc_rows[-1]['r_closed']:.6f} r_mc={mc_rows[-1]['r_mc']:.6f} "
            f"|d|={mc_rows[-1]['r_absdiff']:.6f}"
        )
    tmc = pd.DataFrame(mc_rows)
    tmc.to_csv(OUT / "task1_monte_carlo_checks.csv", index=False)
    return t1, tmc


def run_task2() -> pd.DataFrame:
    rows = []
    for sc in SCENARIOS:
        for sr in SRS:
            for region in ["overall", "US", "non-US"]:
                inv = invert_rho(sc, sr, OBS_INC[region])
                rho_u = inv["rho_unrestricted"]
                app = OBS_APP[region]
                contrast_unc = app - OBS_INC[region]
                if inv["invert_ok"]:
                    contrast_corr = app - rho_u
                    mag_unc = abs(contrast_unc)
                    mag_corr = abs(contrast_corr)
                    if mag_corr > mag_unc + 1e-12:
                        mag_change = "larger"
                    elif mag_corr < mag_unc - 1e-12:
                        mag_change = "smaller"
                    else:
                        mag_change = "unchanged"
                    mag_delta = mag_corr - mag_unc
                    shrinks_to_zero = abs(contrast_corr) < 5e-4  # rounds to .000 at 3 d.p.
                    # Also flag exact numerical zero within 0.0005 and CI-style near-zero.
                    near_zero = abs(contrast_corr) < 0.005
                else:
                    contrast_corr = np.nan
                    mag_change = "inversion_failed"
                    mag_delta = np.nan
                    shrinks_to_zero = False
                    near_zero = False
                rows.append(
                    {
                        "scenario": sc["scenario"],
                        "SR": sr,
                        "region": region,
                        "r_incumbent_observed": OBS_INC[region],
                        "r_applicant": app,
                        "rho_unrestricted": rho_u,
                        "u_g": inv["u_g"],
                        "u_C": inv["u_C"],
                        "invert_ok": inv["invert_ok"],
                        "invert_note": inv["note"],
                        "monotonic": inv["monotonic"],
                        "r_sel_min": inv["r_sel_min"],
                        "r_sel_max": inv["r_sel_max"],
                        "contrast_uncorrected": contrast_unc,
                        "contrast_corrected": contrast_corr,
                        "magnitude_change": mag_change,
                        "magnitude_delta": mag_delta,
                        "contrast_rounds_to_zero": shrinks_to_zero,
                        "contrast_abs_lt_0.005": near_zero,
                    }
                )
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "task2_inversion_contrasts.csv", index=False)
    return t2


def run_task3() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = prepare_from_original()
    df["region"] = us_region(df["country"])

    # Uncorrected reproduction already stored; recompute here for Task 3 table.
    rows = []
    sample_rows = []

    def add_block(trait: str, region: str, d_app: pd.DataFrame, d_inc: pd.DataFrame) -> None:
        bb_app = bare_bones(d_app.r.values, d_app.N.values)
        for u in US_U:
            r_c, A = case2_correct(d_inc.r.values, u)
            hs = hs_corrected_mean(r_c, d_inc.N.values, A)
            diff, se, z, p, zcrit = contrast_from_means(
                bb_app.mean_r, bb_app.se_mean, hs["mean_r"], hs["se_mean"]
            )
            rows.append(
                {
                    "trait": trait,
                    "region": region,
                    "u": u,
                    "k_applicant": bb_app.k,
                    "N_applicant": bb_app.total_n,
                    "mean_r_applicant": bb_app.mean_r,
                    "se_applicant": bb_app.se_mean,
                    "ci_lo_applicant": bb_app.ci_lo,
                    "ci_hi_applicant": bb_app.ci_hi,
                    "k_incumbent": hs["k"],
                    "N_incumbent": hs["total_n"],
                    "mean_r_incumbent_corrected": hs["mean_r"],
                    "se_incumbent_corrected": hs["se_mean"],
                    "ci_lo_incumbent": hs["ci_lo"],
                    "ci_hi_incumbent": hs["ci_hi"],
                    "contrast": diff,
                    "se_contrast": se,
                    "ci_lo_contrast": diff - zcrit * se,
                    "ci_hi_contrast": diff + zcrit * se,
                    "z": z,
                    "p": p,
                    "note": (
                        "Case II applied to the whole correlation treats u as "
                        "restriction on g (the Thorndike Case II u is the SD "
                        "ratio of the incidental/selection variable used in "
                        "the formula; here a single u is applied to r(g, trait))."
                    ),
                }
            )
            if trait == "Conscientiousness":
                tmp = d_inc.copy()
                tmp["r_corrected"] = r_c
                tmp["A"] = A
                tmp["u"] = u
                tmp["region"] = region
                tmp["trait"] = trait
                sample_rows.append(
                    tmp[
                        [
                            "Meta-Analysis Sample ID",
                            "trait",
                            "region",
                            "u",
                            "r",
                            "N",
                            "r_corrected",
                            "A",
                            "country",
                            "stakes",
                        ]
                    ]
                )

    for trait in TRAITS:
        d_app = df[(df.trait == trait) & (df.stakes == APP)]
        d_inc = df[(df.trait == trait) & (df.stakes == INC)]
        add_block(trait, "all", d_app, d_inc)

    for region in ["US", "non-US"]:
        d_app = df[
            (df.trait == "Conscientiousness")
            & (df.stakes == APP)
            & (df.region == region)
        ]
        d_inc = df[
            (df.trait == "Conscientiousness")
            & (df.stakes == INC)
            & (df.region == region)
        ]
        add_block("Conscientiousness", region, d_app, d_inc)

    t3 = pd.DataFrame(rows)
    t3.to_csv(OUT / "task3_caseII_meta.csv", index=False)
    samples = pd.concat(sample_rows, ignore_index=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    samples.to_csv(SAMPLE_FILE, index=False)

    # Sanity: u=1 should recover uncorrected incumbent means and N weights.
    return t3, samples


def main() -> None:
    print("=== Task 1: closed form ===")
    t1, tmc = run_task1()
    n_bad = int(tmc["disagree_gt_0.005"].sum())
    print(f"Monte Carlo cells: {len(tmc)}; disagreements > .005: {n_bad}")
    print(
        tmc[
            [
                "scenario",
                "rho",
                "SR",
                "r_closed",
                "r_mc",
                "r_absdiff",
                "u_g_absdiff",
                "u_C_absdiff",
                "disagree_gt_0.005",
            ]
        ].to_string(index=False)
    )

    print("\n=== Task 2: inversion ===")
    t2 = run_task2()
    n_fail = int((~t2.invert_ok).sum())
    print(f"inversions: {len(t2)}; failed: {n_fail}")
    key = t2[t2.SR.isin([0.10, 0.30, 0.50])].copy()
    print(
        key[
            [
                "scenario",
                "SR",
                "region",
                "rho_unrestricted",
                "contrast_uncorrected",
                "contrast_corrected",
                "magnitude_change",
                "magnitude_delta",
                "invert_ok",
            ]
        ].to_string(index=False)
    )
    zeros = t2[
        (t2.region == "overall")
        & (t2["contrast_rounds_to_zero"] | t2["contrast_abs_lt_0.005"])
    ]
    print("\nOverall cells with |corrected contrast| < .005 or rounding to 0:")
    if len(zeros) == 0:
        print("none")
    else:
        print(
            zeros[
                ["scenario", "SR", "rho_unrestricted", "contrast_corrected"]
            ].to_string(index=False)
        )

    print("\n=== Task 3: Case II meta-analysis ===")
    t3, _ = run_task3()
    c = t3[(t3.trait == "Conscientiousness")]
    print(
        c[
            [
                "region",
                "u",
                "mean_r_incumbent_corrected",
                "ci_lo_incumbent",
                "ci_hi_incumbent",
                "contrast",
                "ci_lo_contrast",
                "ci_hi_contrast",
                "z",
                "p",
            ]
        ].to_string(index=False)
    )
    print("\nOther traits at u=.70:")
    o = t3[(t3.trait != "Conscientiousness") & (t3.u == 0.70) & (t3.region == "all")]
    print(
        o[
            [
                "trait",
                "mean_r_applicant",
                "mean_r_incumbent_corrected",
                "contrast",
                "ci_lo_contrast",
                "ci_hi_contrast",
                "z",
                "p",
            ]
        ].to_string(index=False)
    )

    # u=1 recovery check
    rec = t3[(t3.u == 1.0) & (t3.region == "all")]
    print("\nu=1 incumbent means (should match uncorrected):")
    print(rec[["trait", "mean_r_incumbent_corrected"]].to_string(index=False))

    t1.to_csv(OUT / "task1_closed_form.csv", index=False)
    print("\nWrote CSVs to", OUT)


if __name__ == "__main__":
    main()
