"""Parameterized copy of calibrate/simulate from repo/code/09_selection_simulation.py.

This module is a reimplementation for sensitivity analysis. It does not import
or execute the numbered repo scripts.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import fsolve

V_G_DEFAULT = 0.31
V_C_DEFAULT = 0.19
D_G = 0.79
D_C = -0.07
P_MIN = 1.0 / 6.0
P_FAKE_DEFAULT = 0.40
D_SHIFT = 0.45
W = 0.5
SIGMA_DEFAULT = 0.50
N_POOL_DEFAULT = 200_000

CONTEXTS_MC = {
    "US": (0.013, 0.007),
    "Pooled": (0.032, -0.074),
    "Non-US": (0.054, -0.272),
}

# Published Part B primary rows (table7_selection_consequences.csv)
PUBLISHED_PRIMARY = [
    {"context": "US", "selection_ratio": 0.10, "pct_hires_changed": 35.8,
     "perf_loss_pct": 10.3, "AI_ratio_honest": 0.396, "AI_ratio_faked": 0.390,
     "perf_honest": 0.606, "perf_faked": 0.544, "mu_f": 1.252, "g_slope_b": 0.011,
     "achieved_r_gC": -0.000, "achieved_d_shift": 0.450},
    {"context": "US", "selection_ratio": 0.30, "pct_hires_changed": 22.5,
     "perf_loss_pct": 8.4, "AI_ratio_honest": 0.529, "AI_ratio_faked": 0.515,
     "perf_honest": 0.380, "perf_faked": 0.348, "mu_f": 1.252, "g_slope_b": 0.011,
     "achieved_r_gC": 0.002, "achieved_d_shift": 0.450},
    {"context": "Pooled", "selection_ratio": 0.10, "pct_hires_changed": 32.3,
     "perf_loss_pct": 8.9, "AI_ratio_honest": 0.394, "AI_ratio_faked": 0.443,
     "perf_honest": 0.599, "perf_faked": 0.545, "mu_f": 1.261, "g_slope_b": 0.307,
     "achieved_r_gC": -0.083, "achieved_d_shift": 0.461},
    {"context": "Pooled", "selection_ratio": 0.30, "pct_hires_changed": 22.5,
     "perf_loss_pct": 10.8, "AI_ratio_honest": 0.530, "AI_ratio_faked": 0.556,
     "perf_honest": 0.385, "perf_faked": 0.344, "mu_f": 1.261, "g_slope_b": 0.307,
     "achieved_r_gC": -0.085, "achieved_d_shift": 0.462},
    {"context": "Non-US", "selection_ratio": 0.10, "pct_hires_changed": 30.8,
     "perf_loss_pct": 15.0, "AI_ratio_honest": 0.371, "AI_ratio_faked": 0.515,
     "perf_honest": 0.579, "perf_faked": 0.492, "mu_f": 1.374, "g_slope_b": 1.093,
     "achieved_r_gC": -0.283, "achieved_d_shift": 0.485},
    {"context": "Non-US", "selection_ratio": 0.30, "pct_hires_changed": 26.0,
     "perf_loss_pct": 18.7, "AI_ratio_honest": 0.538, "AI_ratio_faked": 0.663,
     "perf_honest": 0.369, "perf_faked": 0.300, "mu_f": 1.374, "g_slope_b": 1.093,
     "achieved_r_gC": -0.280, "achieved_d_shift": 0.484},
]


def calibrate(rho0: float, target_r: float, sigma: float,
              p_fake: float = P_FAKE_DEFAULT, d_shift: float = D_SHIFT
              ) -> tuple[float, float]:
    """Solve (mu_f, b) so the faked pool reproduces the mean-shift target and
    the observed applicant C-GMA correlation (closed-form moments)."""

    def moments(params):
        mu_f, b = params
        var_infl = p_fake * (mu_f**2 + b**2 + sigma**2) - (p_fake * mu_f) ** 2
        var_cobs = 1 - 2 * p_fake * b * rho0 + var_infl
        r_gc = (rho0 - p_fake * b) / np.sqrt(var_cobs)
        d = (p_fake * mu_f) / np.sqrt((1 + var_cobs) / 2)
        return [r_gc - target_r, d - d_shift]

    mu_f, b = fsolve(moments, x0=[d_shift / p_fake, max(0.0, (rho0 - target_r))])
    return float(mu_f), float(b)


def generate_honest_pool(rng: np.random.Generator, rho0: float,
                         n_pool: int = N_POOL_DEFAULT):
    minority = rng.random(n_pool) < P_MIN
    mu_g = np.where(minority, -D_G, 0.0)
    mu_c = np.where(minority, -D_C, 0.0)
    z = rng.multivariate_normal([0.0, 0.0], [[1.0, rho0], [rho0, 1.0]], size=n_pool)
    g = z[:, 0] + mu_g
    c_true = z[:, 1] + mu_c
    return minority, g, c_true


def generate_performance(rng: np.random.Generator, g: np.ndarray, c_true: np.ndarray,
                         rho0: float, v_g: float, v_c: float) -> np.ndarray:
    """True performance y from honest g and C_true with operational validities."""
    rmat = np.array([[1.0, rho0], [rho0, 1.0]])
    bcoef = np.linalg.solve(rmat, np.array([v_g, v_c]))
    r2 = float(np.array([v_g, v_c]) @ bcoef)
    if r2 >= 1.0:
        raise ValueError(f"Invalid validity pair V_G={v_g}, V_C={v_c}: R^2={r2}")
    resid_sd = np.sqrt(1.0 - r2)
    return bcoef[0] * g + bcoef[1] * c_true + rng.normal(0.0, resid_sd, size=g.shape[0])


def apply_faking(rng: np.random.Generator, g: np.ndarray, c_true: np.ndarray,
                 mu_f: float, b: float, sigma: float, p_fake: float):
    n_pool = g.shape[0]
    fakes = rng.random(n_pool) < p_fake
    inflation = np.where(fakes, mu_f - b * g + rng.normal(0.0, sigma, n_pool), 0.0)
    c_obs = c_true + inflation
    return fakes, c_obs


def pool_shift_d(c_obs: np.ndarray, c_true: np.ndarray) -> float:
    """Cohen's d of C_obs vs honest C_true using the paper's pooled-SD formula."""
    return float((c_obs.mean() - c_true.mean()) / np.sqrt((c_obs.var() + 1.0) / 2.0))


def selection_outcomes(g, c_true, c_obs, y, minority, sr: float) -> dict:
    n_pool = g.shape[0]
    comp_honest = W * g + (1.0 - W) * c_true
    c_obs_std = (c_obs - c_obs.mean()) / c_obs.std()
    comp_faked = W * g + (1.0 - W) * c_obs_std

    n_sel = int(sr * n_pool)
    sel_honest = np.argsort(-comp_honest)[:n_sel]
    sel_faked = np.argsort(-comp_faked)[:n_sel]
    overlap = len(np.intersect1d(sel_honest, sel_faked, assume_unique=True)) / n_sel

    def pack(sel):
        min_rate = float(minority[sel].mean())
        return {
            "mean_true_performance": float(y[sel].mean()),
            "mean_C_true": float(c_true[sel].mean()),
            "AI_ratio": (min_rate / P_MIN) / ((1.0 - min_rate) / (1.0 - P_MIN)),
            "hire_rate_min": min_rate,
        }

    honest, faked = pack(sel_honest), pack(sel_faked)
    perf_h = honest["mean_true_performance"]
    perf_f = faked["mean_true_performance"]
    return {
        "pct_hires_changed": 100.0 * (1.0 - overlap),
        "perf_honest": perf_h,
        "perf_faked": perf_f,
        "perf_loss_abs": perf_h - perf_f,
        "perf_loss_pct": 100.0 * (perf_h - perf_f) / perf_h,
        "mean_C_true_of_hires_honest": honest["mean_C_true"],
        "mean_C_true_of_hires_faked": faked["mean_C_true"],
        "AI_ratio_honest": honest["AI_ratio"],
        "AI_ratio_faked": faked["AI_ratio"],
        "n_sel": n_sel,
    }


def simulate_pool(
    rng: np.random.Generator,
    rho0: float,
    sr: float,
    mu_f: float,
    b: float,
    sigma: float = SIGMA_DEFAULT,
    n_pool: int = N_POOL_DEFAULT,
    p_fake: float = P_FAKE_DEFAULT,
    v_g: float = V_G_DEFAULT,
    v_c: float = V_C_DEFAULT,
) -> dict:
    """One Monte Carlo pool. Selection uses g and C_obs; y uses honest scores."""
    minority, g, c_true = generate_honest_pool(rng, rho0, n_pool)
    y = generate_performance(rng, g, c_true, rho0, v_g, v_c)
    fakes, c_obs = apply_faking(rng, g, c_true, mu_f, b, sigma, p_fake)
    out = selection_outcomes(g, c_true, c_obs, y, minority, sr)
    out.update({
        "achieved_r_gC": float(np.corrcoef(g, c_obs)[0, 1]),
        "achieved_d_shift": pool_shift_d(c_obs, c_true),
        "sd_ratio_C": float(c_obs.std() / c_true.std()),
        "corr_y_C_true": float(np.corrcoef(y, c_true)[0, 1]),
        "corr_y_C_obs": float(np.corrcoef(y, c_obs)[0, 1]),
        "corr_y_g": float(np.corrcoef(y, g)[0, 1]),
        "p_fake_realized": float(fakes.mean()),
        "mu_f": float(mu_f),
        "g_slope_b": float(b),
        "sigma_noise": float(sigma),
        "p_fake": float(p_fake),
        "selection_ratio": float(sr),
        "v_g": float(v_g),
        "v_c": float(v_c),
        "rho0": float(rho0),
        "n_pool": int(n_pool),
    })
    return out


def simulate_calibrated(
    rng: np.random.Generator,
    context: str,
    sr: float,
    sigma: float = SIGMA_DEFAULT,
    n_pool: int = N_POOL_DEFAULT,
    p_fake: float = P_FAKE_DEFAULT,
    v_g: float = V_G_DEFAULT,
    v_c: float = V_C_DEFAULT,
) -> dict:
    rho0, target_r = CONTEXTS_MC[context]
    mu_f, b = calibrate(rho0, target_r, sigma, p_fake)
    out = simulate_pool(rng, rho0, sr, mu_f, b, sigma, n_pool, p_fake, v_g, v_c)
    out["context"] = context
    out["target_r"] = float(target_r)
    return out


def generate_faked_pool_arrays(
    rng: np.random.Generator,
    rho0: float,
    mu_f: float,
    b: float,
    sigma: float,
    p_fake: float,
    n_pool: int = N_POOL_DEFAULT,
):
    """Honest scores + faking, without generating y. Used when y is redrawn
    for multiple validity pairs on the same applicant scores."""
    minority, g, c_true = generate_honest_pool(rng, rho0, n_pool)
    fakes, c_obs = apply_faking(rng, g, c_true, mu_f, b, sigma, p_fake)
    return {
        "minority": minority,
        "g": g,
        "c_true": c_true,
        "c_obs": c_obs,
        "fakes": fakes,
        "achieved_r_gC": float(np.corrcoef(g, c_obs)[0, 1]),
        "achieved_d_shift": pool_shift_d(c_obs, c_true),
        "sd_ratio_C": float(c_obs.std() / c_true.std()),
        "p_fake_realized": float(fakes.mean()),
    }


def outcomes_from_arrays(arrays: dict, y: np.ndarray, sr: float) -> dict:
    out = selection_outcomes(
        arrays["g"], arrays["c_true"], arrays["c_obs"], y, arrays["minority"], sr
    )
    out["corr_y_C_true"] = float(np.corrcoef(y, arrays["c_true"])[0, 1])
    out["corr_y_C_obs"] = float(np.corrcoef(y, arrays["c_obs"])[0, 1])
    out["corr_y_g"] = float(np.corrcoef(y, arrays["g"])[0, 1])
    return out


def mc_mean_se(values) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    n = arr.size
    mean = float(arr.mean())
    if n < 2:
        return mean, float("nan")
    se = float(arr.std(ddof=1) / np.sqrt(n))
    return mean, se
