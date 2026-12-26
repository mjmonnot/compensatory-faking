"""Copy of the six-target Study 2 machinery from 16_study2_sixtarget_refit.py.

Pools take an explicit Generator. Extra common random numbers are drawn after
the model-16 sequence so a seed-2026 sequential rebuild can still match the
published pools if the same module rng order is used. Validity inputs affect
only the performance regression, not the faking fit.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import fsolve, least_squares
from scipy.special import expit

import study2_params as P

MOMENT_KEYS = ("d_shift", "d_shift_ES", "d_shift_A",
               "r_gC", "delta_r_SE", "sd_ratio")
MOMENT_WEIGHTS = {**P.MOMENT_WEIGHTS, **P.MOMENT_WEIGHTS_12}
CONTEXTS = ("US", "Pooled", "Non-US")
PRIMARY = P.PRIMARY_PARAM_SET_12


def trait_corr(context: str, rho_cse: float = P.RHO_CSE,
               rho_hse: float = P.RHO_HSE) -> np.ndarray:
    r = P.RHO_GC_BASE[context]
    R = np.array([
        [1.0,       r,         P.RHO_GES,  P.RHO_GA,  P.RHO_GH,  P.RHO_GSE],
        [r,         1.0,       P.RHO_CES,  P.RHO_CA,  P.RHO_CH,  rho_cse],
        [P.RHO_GES, P.RHO_CES, 1.0,        P.RHO_ESA, P.RHO_ESH, P.RHO_ESSE],
        [P.RHO_GA,  P.RHO_CA,  P.RHO_ESA,  1.0,       P.RHO_AH,  P.RHO_ASE],
        [P.RHO_GH,  P.RHO_CH,  P.RHO_ESH,  P.RHO_AH,  1.0,       rho_hse],
        [P.RHO_GSE, rho_cse,   P.RHO_ESSE, P.RHO_ASE, rho_hse,   1.0],
    ])
    if np.linalg.eigvalsh(R).min() <= 0:
        raise ValueError(
            f"correlation matrix not PD ({context}; "
            f"min eig {np.linalg.eigvalsh(R).min():.4f})")
    return R


def perf_coefs(R: np.ndarray, include_h: bool,
               v_g: float = P.V_G, v_c: float = P.V_C,
               v_h: float = P.V_H) -> tuple[np.ndarray, float]:
    idx = [0, 1, 4] if include_h else [0, 1]
    v = np.array([v_g, v_c, v_h])[: len(idx)]
    b = np.linalg.solve(R[np.ix_(idx, idx)], v)
    r2 = float(v @ b)
    if r2 >= 1.0:
        raise ValueError(f"invalid validities V_G={v_g}, V_C={v_c}, V_H={v_h}")
    return b, float(np.sqrt(1.0 - r2))


def build_pool(context: str, gen: np.random.Generator,
               n_pool: int = P.N_POOL) -> dict:
    """Model-16 draw order, then extra CRNs for the random-faker benchmark."""
    R = trait_corr(context)
    minority = gen.random(n_pool) < P.P_MIN
    z = gen.multivariate_normal(np.zeros(6), R, size=n_pool)
    z[minority] -= np.array([P.D_G, P.D_C, P.D_ES, P.D_A, P.D_H, P.D_SE])
    g, c, es, a, h, se = z.T

    eps_y = gen.normal(0, 1, n_pool)
    b_h, sd_h = perf_coefs(R, include_h=True)
    b_n, sd_n = perf_coefs(R, include_h=False)
    y_h = b_h[0] * g + b_h[1] * c + b_h[2] * h + sd_h * eps_y
    y_n = b_n[0] * g + b_n[1] * c + sd_n * eps_y

    pool = {
        "context": context, "minority": minority, "R": R,
        "g": g, "c": c, "es": es, "a": a, "h": h, "se": se,
        "need": -(P.W_G_NEED * g + P.W_C_NEED * c),
        "eps_y": eps_y, "y_hpath": y_h, "y_nohpath": y_n,
        "u_fake": gen.random(n_pool),
        "eps_c": gen.normal(0, 1, n_pool),
        "eps_es": gen.normal(0, 1, n_pool),
        "eps_a": gen.normal(0, 1, n_pool),
        "eps_se": gen.normal(0, 1, n_pool),
    }
    # Drawn after the model-16 sequence so they do not alter the published pool.
    pool["u_rand"] = gen.random(n_pool)
    pool["eps_rand"] = gen.normal(0, 1, n_pool)
    return pool


def performance_on_pool(pool: dict, v_g: float, v_c: float,
                        v_h: float = P.V_H) -> tuple[np.ndarray, np.ndarray]:
    R = pool["R"]
    b_h, sd_h = perf_coefs(R, include_h=True, v_g=v_g, v_c=v_c, v_h=v_h)
    b_n, sd_n = perf_coefs(R, include_h=False, v_g=v_g, v_c=v_c, v_h=v_h)
    y_h = (b_h[0] * pool["g"] + b_h[1] * pool["c"] + b_h[2] * pool["h"]
           + sd_h * pool["eps_y"])
    y_n = b_n[0] * pool["g"] + b_n[1] * pool["c"] + sd_n * pool["eps_y"]
    return y_h, y_n


def solve_propensity(pool: dict, targets: dict,
                     p_fake: float) -> tuple[np.ndarray, np.ndarray, dict]:
    X = np.column_stack([pool["g"], pool["c"], pool["h"]])
    tvec = np.array([targets["r_gF"], targets["r_CF"], targets["r_HF"]])

    def moments(par):
        p = expit(par[0] + X @ par[1:])
        pbar = p.mean()
        sd_f = np.sqrt(pbar * (1 - pbar))
        r = np.array([np.cov(X[:, j], p)[0, 1] / (X[:, j].std() * sd_f)
                      for j in range(3)])
        return np.concatenate([[pbar - p_fake], r - tvec])

    x0 = np.concatenate([[np.log(p_fake / (1 - p_fake))], 2.5 * tvec])
    sol = least_squares(moments, x0=x0, xtol=1e-13)
    p = expit(sol.x[0] + X @ sol.x[1:])
    F = pool["u_fake"] < p
    resid = moments(sol.x)
    achieved = {"prevalence": p_fake + resid[0],
                "r_gF": tvec[0] + resid[1], "r_CF": tvec[1] + resid[2],
                "r_HF": tvec[2] + resid[3]}
    return F, sol.x, achieved


def apply_faking(pool: dict, F: np.ndarray, theta: np.ndarray, sigma: float,
                 censor: bool = False) -> dict:
    need, g = pool["need"], pool["g"]
    if len(theta) == 5:
        m0_c, m0_es, m_need, ms_ces, ms_se = theta
    else:
        m0_c, m0_es, m_need, ms_ces = theta
        ms_se = ms_ces
    infl_c = m0_c + m_need * need + ms_ces * g + sigma * pool["eps_c"]
    infl_es = m0_es + m_need * need + ms_ces * g + sigma * pool["eps_es"]
    infl_se = P.S0_SE + ms_se * g + sigma * pool["eps_se"]
    if censor:
        infl_c = np.maximum(infl_c, 0.0)
        infl_es = np.maximum(infl_es, 0.0)
        infl_se = np.maximum(infl_se, 0.0)
    return {
        "c_obs": pool["c"] + F * infl_c,
        "es_obs": pool["es"] + F * infl_es,
        "a_obs": pool["a"],
        "se_obs": pool["se"] + F * infl_se,
    }


def d_shift(obs: np.ndarray, lat: np.ndarray) -> float:
    return float((obs.mean() - lat.mean()) / np.sqrt((obs.var() + lat.var()) / 2))


def es_gap(pool: dict, scales: dict) -> float:
    """Model-implied applicant shift in the ES-GMA correlation.
    Same definition as es_gap in 16_study2_sixtarget_refit.py."""
    return float(np.corrcoef(pool["g"], scales["es_obs"])[0, 1]
                 - np.corrcoef(pool["g"], pool["es"])[0, 1])


def pool_moments(pool: dict, scales: dict) -> dict:
    g = pool["g"]
    return {
        "d_shift": d_shift(scales["c_obs"], pool["c"]),
        "d_shift_ES": d_shift(scales["es_obs"], pool["es"]),
        "d_shift_A": d_shift(scales["a_obs"], pool["a"]),
        "r_gC": float(np.corrcoef(g, scales["c_obs"])[0, 1]),
        "delta_r_SE": float(np.corrcoef(g, scales["se_obs"])[0, 1]
                            - np.corrcoef(g, pool["se"])[0, 1]),
        "sd_ratio": float(scales["c_obs"].std() / pool["c"].std()),
    }


def calibrate(pool: dict, F: np.ndarray, sigma: float, target_r: float,
              censor: bool = False, free_skill: bool = False,
              ) -> tuple[np.ndarray, dict, dict, float]:
    targets = {"d_shift": P.D_SHIFT, "d_shift_ES": P.D_SHIFT_ES,
               "d_shift_A": P.D_SHIFT_A, "r_gC": target_r,
               "delta_r_SE": P.DELTA_R_SE_G, "sd_ratio": P.SD_RATIO_TARGET}
    sqw = np.sqrt(np.array([MOMENT_WEIGHTS[k] for k in MOMENT_KEYS]))

    def resid(theta):
        m = pool_moments(pool, apply_faking(pool, F, theta, sigma, censor))
        return sqw * np.array([m[k] - targets[k] for k in MOMENT_KEYS])

    base = [P.D_SHIFT / F.mean(), P.D_SHIFT_ES / F.mean(), 1.0, 0.3]
    starts = [base]
    if censor:
        starts += [[1.0, 1.0, 0.0, 0.0], [0.8, 0.8, 3.0, 0.8],
                   [1.5, 1.5, 1.5, 0.5]]
    if free_skill:
        starts = [s + [s[-1]] for s in starts] + [base[:3] + [0.5, 0.0]]

    best = None
    for x0 in starts:
        fit = least_squares(resid, x0=x0, xtol=1e-12)
        if best is None or fit.cost < best.cost:
            best = fit
    achieved = pool_moments(pool, apply_faking(pool, F, best.x, sigma, censor))
    return best.x, targets, achieved, float(2 * best.cost)


def hire_stats(pool: dict, F: np.ndarray, c_obs: np.ndarray, sr: float,
               y: np.ndarray | None = None) -> dict:
    g, c, h, minority = pool["g"], pool["c"], pool["h"], pool["minority"]
    if y is None:
        y = pool["y_hpath"]
    comp_honest = P.W_COMPOSITE * g + (1 - P.W_COMPOSITE) * c
    comp_faked = (P.W_COMPOSITE * g
                  + (1 - P.W_COMPOSITE) * (c_obs - c_obs.mean()) / c_obs.std())

    n_sel = int(sr * len(g))
    sel_h = np.argsort(-comp_honest)[:n_sel]
    sel_f = np.argsort(-comp_faked)[:n_sel]
    faked_in = np.setdiff1d(sel_f, sel_h, assume_unique=True)
    displaced = np.setdiff1d(sel_h, sel_f, assume_unique=True)

    def air(sel):
        pm = minority[sel].mean()
        return (pm / P.P_MIN) / ((1 - pm) / (1 - P.P_MIN))

    perf_h = float(y[sel_h].mean())
    perf_f = float(y[sel_f].mean())
    return {
        "pct_hires_changed": 100 * len(faked_in) / n_sel,
        "perf_honest": perf_h,
        "perf_faked": perf_f,
        "perf_loss_pct": 100 * (perf_h - perf_f) / perf_h,
        "perf_loss_abs": perf_h - perf_f,
        "AIR_honest": float(air(sel_h)),
        "AIR_faked": float(air(sel_f)),
        "mean_H_faked_in": float(h[faked_in].mean()),
        "mean_H_displaced": float(h[displaced].mean()),
        "H_gap": float(h[faked_in].mean() - h[displaced].mean()),
        "corr_y_C_obs": float(np.corrcoef(y, c_obs)[0, 1]),
        "corr_y_C_true": float(np.corrcoef(y, c)[0, 1]),
    }


def calibrate_random(rho0: float, target_r: float, sigma: float,
                     p_fake: float) -> tuple[float, float]:
    def moments(params):
        mu_f, b = params
        var_infl = p_fake * (mu_f**2 + b**2 + sigma**2) - (p_fake * mu_f) ** 2
        var_cobs = 1 - 2 * p_fake * b * rho0 + var_infl
        r_gc = (rho0 - p_fake * b) / np.sqrt(var_cobs)
        d = (p_fake * mu_f) / np.sqrt((1 + var_cobs) / 2)
        return [r_gc - target_r, d - P.D_SHIFT]

    mu_f, b = fsolve(moments, x0=[P.D_SHIFT / p_fake, max(0.0, rho0 - target_r)])
    return float(mu_f), float(b)


def apply_random_faking(pool: dict, mu_f: float, b: float, sigma: float,
                        p_fake: float) -> tuple[np.ndarray, np.ndarray]:
    F_r = pool["u_rand"] < p_fake
    c_obs_r = pool["c"] + F_r * (mu_f - b * pool["g"] + sigma * pool["eps_rand"])
    return F_r, c_obs_r
