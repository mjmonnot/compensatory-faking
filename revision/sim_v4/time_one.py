"""Time one replication of each Study 2 analysis."""
from __future__ import annotations

import os
import time

os.environ["STUDY2_HH_SOURCE"] = "howard"

import numpy as np
from scipy.optimize import least_squares

import study2_params as P
import trait_model as T


def linear_one(seed: int = 2026) -> float:
    t0 = time.time()
    gen = np.random.default_rng(seed)
    for ctx in T.CONTEXTS:
        pool = T.build_pool(ctx, gen)
        F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[T.PRIMARY], P.P_FAKE)
        theta, _, achieved, dist = T.calibrate(
            pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
        scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL)
        mu_f, b = T.calibrate_random(
            P.RHO_GC_BASE[ctx], P.TARGET_R_APPLICANT[ctx],
            P.SIGMA_INFL, P.P_FAKE)
        F_r, c_obs_r = T.apply_random_faking(
            pool, mu_f, b, P.SIGMA_INFL, P.P_FAKE)
        for sr in P.SRS:
            T.hire_stats(pool, F, scales["c_obs"], sr)
            T.hire_stats(pool, F_r, c_obs_r, sr)
    return time.time() - t0


def form_one(form: str, seed: int = 2026) -> float:
    kw = {"censor": True} if form == "censored" else (
        {"free_skill": True} if form == "free_skill" else {})
    t0 = time.time()
    gen = np.random.default_rng(seed)
    for ctx in T.CONTEXTS:
        pool = T.build_pool(ctx, gen)
        F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[T.PRIMARY], P.P_FAKE)
        theta, _, achieved, dist = T.calibrate(
            pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx], **kw)
        scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL,
                                censor=kw.get("censor", False))
        for sr in P.SRS:
            T.hire_stats(pool, F, scales["c_obs"], sr)
    return time.time() - t0


def who_one(seed: int = 2026) -> float:
    t0 = time.time()
    gen = np.random.default_rng(seed)
    for ctx in T.CONTEXTS:
        pool = T.build_pool(ctx, gen)
        for pset in ("field", "lab"):
            F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[pset], P.P_FAKE)
            theta, _, achieved, dist = T.calibrate(
                pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
            scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL)
            for sr in P.SRS:
                T.hire_stats(pool, F, scales["c_obs"], sr)
    return time.time() - t0


def prevalence_one(seed: int = 2026) -> float:
    t0 = time.time()
    gen = np.random.default_rng(seed)
    for ctx in T.CONTEXTS:
        pool = T.build_pool(ctx, gen)
        for pf in P.P_FAKE_SENS:
            F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[T.PRIMARY], pf)
            theta, _, achieved, dist = T.calibrate(
                pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
            scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL)
            for sr in P.SRS:
                T.hire_stats(pool, F, scales["c_obs"], sr)
    return time.time() - t0


LAM = {k: v / P.LAMBDA_SD["C"] for k, v in P.LAMBDA_SD.items()}
MOMENT_KEYS = T.MOMENT_KEYS
MOMENT_WEIGHTS = T.MOMENT_WEIGHTS


def apply_d(pool, F, theta, sigma):
    kappa, m_need, m_skill = theta
    need, g = pool["need"], pool["g"]
    base = kappa + m_need * need + m_skill * g
    return {
        "c_obs": pool["c"] + F * (base + sigma * pool["eps_c"]),
        "es_obs": pool["es"] + F * LAM["ES"] * (base + sigma * pool["eps_es"]),
        "a_obs": pool["a"] + F * LAM["A"] * (base + sigma * pool["eps_a"]),
        "se_obs": pool["se"] + F * LAM["SE"] * (base + sigma * pool["eps_se"]),
    }


def calibrate_d(pool, F, sigma, target_r):
    targets = {"d_shift": P.D_SHIFT, "d_shift_ES": P.D_SHIFT_ES,
               "d_shift_A": P.D_SHIFT_A, "r_gC": target_r,
               "delta_r_SE": P.DELTA_R_SE_G, "sd_ratio": P.SD_RATIO_TARGET}
    sqw = np.sqrt(np.array([MOMENT_WEIGHTS[k] for k in MOMENT_KEYS]))

    def resid(theta):
        m = T.pool_moments(pool, apply_d(pool, F, theta, sigma))
        return sqw * np.array([m[k] - targets[k] for k in MOMENT_KEYS])

    x0 = [P.D_SHIFT / F.mean(), 1.0, 0.3]
    fit = least_squares(resid, x0=x0, xtol=1e-12)
    return float(2 * fit.cost)


def desirability_one(seed: int = 2026) -> float:
    t0 = time.time()
    gen = np.random.default_rng(seed)
    for ctx in T.CONTEXTS:
        pool = T.build_pool(ctx, gen)
        for pset in ("field", "field_ns0", "lab"):
            F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[pset], P.P_FAKE)
            T.calibrate(pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
            calibrate_d(pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
    return time.time() - t0


def main() -> None:
    for name, fn in (
        ("linear primary", linear_one),
        ("censored", lambda: form_one("censored")),
        ("free_skill", lambda: form_one("free_skill")),
        ("who fakes field+lab", who_one),
        ("prevalence sweep", prevalence_one),
        ("desirability T+D", desirability_one),
    ):
        dt = fn()
        print(f"{name}: {dt:.2f}s  25 pools ~ {dt * 25 / 60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
