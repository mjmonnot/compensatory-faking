"""Rerun every Study 2 quantity that uses the published simulation inputs.

Seeds 2026-2050, 200,000 applicants per pool. HH source is taken from
STUDY2_HH_SOURCE. Stages can be run separately:

    python run_study2.py primary
    python run_study2.py forms
    python run_study2.py who
    python run_study2.py prevalence
    python run_study2.py desirability
    python run_study2.py validity
    python run_study2.py sensitivity
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import study2_params as P
import trait_model as T

OUT = Path(__file__).resolve().parent
HH = os.environ.get("STUDY2_HH_SOURCE", "howard").lower()
SEEDS = list(range(2026, 2051))
SEEDS5 = SEEDS[:5]
LAM = {k: v / P.LAMBDA_SD["C"] for k, v in P.LAMBDA_SD.items()}


def suffix() -> str:
    return "" if HH == "howard" else f"_hh_{HH}"


def dist_excl_a(dist: float, achieved: dict, targets: dict) -> float:
    return float(
        dist - T.MOMENT_WEIGHTS["d_shift_A"]
        * (achieved["d_shift_A"] - targets["d_shift_A"]) ** 2
    )


def apply_d(pool: dict, F: np.ndarray, theta: np.ndarray, sigma: float) -> dict:
    kappa, m_need, m_skill = theta
    need, g = pool["need"], pool["g"]
    base = kappa + m_need * need + m_skill * g
    return {
        "c_obs": pool["c"] + F * (base + sigma * pool["eps_c"]),
        "es_obs": pool["es"] + F * LAM["ES"] * (base + sigma * pool["eps_es"]),
        "a_obs": pool["a"] + F * LAM["A"] * (base + sigma * pool["eps_a"]),
        "se_obs": pool["se"] + F * LAM["SE"] * (base + sigma * pool["eps_se"]),
    }


def calibrate_d(pool: dict, F: np.ndarray, sigma: float, target_r: float):
    targets = {
        "d_shift": P.D_SHIFT, "d_shift_ES": P.D_SHIFT_ES,
        "d_shift_A": P.D_SHIFT_A, "r_gC": target_r,
        "delta_r_SE": P.DELTA_R_SE_G, "sd_ratio": P.SD_RATIO_TARGET,
    }
    sqw = np.sqrt(np.array([T.MOMENT_WEIGHTS[k] for k in T.MOMENT_KEYS]))

    def resid(theta):
        m = T.pool_moments(pool, apply_d(pool, F, theta, sigma))
        return sqw * np.array([m[k] - targets[k] for k in T.MOMENT_KEYS])

    x0 = [P.D_SHIFT / float(F.mean()), 1.0, 0.3]
    fit = least_squares(resid, x0=x0, xtol=1e-12)
    achieved = T.pool_moments(pool, apply_d(pool, F, fit.x, sigma))
    return fit.x, targets, achieved, float(2 * fit.cost)


def outcome_row(pool, F, c_obs, sr, extra: dict) -> dict:
    s = T.hire_stats(pool, F, c_obs, sr)
    row = dict(extra)
    row.update({
        "selection_ratio": sr,
        "pct_hires_changed": s["pct_hires_changed"],
        "perf_loss_pct": s["perf_loss_pct"],
        "AIR_honest": s["AIR_honest"],
        "AIR_faked": s["AIR_faked"],
        "mean_H_faked_in": s["mean_H_faked_in"],
        "mean_H_displaced": s["mean_H_displaced"],
        "H_gap": s["H_gap"],
        "corr_y_C_obs": s["corr_y_C_obs"],
    })
    return row


def primary_one(seed: int) -> list[dict]:
    gen = np.random.default_rng(seed)
    rows = []
    for ctx in T.CONTEXTS:
        pool = T.build_pool(ctx, gen)
        F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[T.PRIMARY], P.P_FAKE)
        theta, targets, achieved, dist = T.calibrate(
            pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
        scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL)
        esg = float(T.es_gap(pool, scales))
        mu_f, b = T.calibrate_random(
            P.RHO_GC_BASE[ctx], P.TARGET_R_APPLICANT[ctx],
            P.SIGMA_INFL, P.P_FAKE)
        F_r, c_obs_r = T.apply_random_faking(
            pool, mu_f, b, P.SIGMA_INFL, P.P_FAKE)
        rand_sd = float(c_obs_r.std() / pool["c"].std())
        y_def, _ = T.performance_on_pool(pool, P.V_G, P.V_C, P.V_H)
        corr_obs = float(np.corrcoef(y_def, scales["c_obs"])[0, 1])
        for sr in P.SRS:
            t = T.hire_stats(pool, F, scales["c_obs"], sr)
            r = T.hire_stats(pool, F_r, c_obs_r, sr)
            rows.append({
                "hh_source": HH,
                "seed": seed,
                "context": ctx,
                "selection_ratio": sr,
                "weighted_distance": dist,
                "distance_excl_A_target": dist_excl_a(dist, achieved, targets),
                "m0_C": float(theta[0]),
                "m0_ES": float(theta[1]),
                "m_need": float(theta[2]),
                "m_skill": float(theta[3]),
                "achieved_d_shift": achieved["d_shift"],
                "achieved_d_shift_ES": achieved["d_shift_ES"],
                "achieved_d_shift_A": achieved["d_shift_A"],
                "achieved_r_gC": achieved["r_gC"],
                "achieved_delta_r_SE": achieved["delta_r_SE"],
                "achieved_sd_ratio": achieved["sd_ratio"],
                "model_implied_delta_r_gES": esg,
                "corr_y_C_obs": corr_obs,
                "rand_sd_ratio": rand_sd,
                "rand_mu_f": mu_f,
                "rand_b": b,
                "pct_hires_changed": t["pct_hires_changed"],
                "perf_loss_pct": t["perf_loss_pct"],
                "AIR_honest": t["AIR_honest"],
                "AIR_faked": t["AIR_faked"],
                "mean_H_faked_in": t["mean_H_faked_in"],
                "mean_H_displaced": t["mean_H_displaced"],
                "H_gap": t["H_gap"],
                "rand_pct_hires_changed": r["pct_hires_changed"],
                "rand_perf_loss_pct": r["perf_loss_pct"],
                "rand_AIR_honest": r["AIR_honest"],
                "rand_AIR_faked": r["AIR_faked"],
                "rand_mean_H_faked_in": r["mean_H_faked_in"],
                "rand_mean_H_displaced": r["mean_H_displaced"],
                "rand_H_gap": r["H_gap"],
            })
    return rows


def summarize_primary(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "pct_hires_changed", "perf_loss_pct", "AIR_honest", "AIR_faked",
        "mean_H_faked_in", "mean_H_displaced", "H_gap",
        "rand_pct_hires_changed", "rand_perf_loss_pct",
        "rand_AIR_honest", "rand_AIR_faked",
        "rand_mean_H_faked_in", "rand_mean_H_displaced", "rand_H_gap",
        "weighted_distance", "achieved_d_shift", "achieved_d_shift_ES",
        "achieved_d_shift_A", "achieved_r_gC", "achieved_delta_r_SE",
        "achieved_sd_ratio", "model_implied_delta_r_gES", "corr_y_C_obs",
        "rand_sd_ratio", "m0_C", "m0_ES", "m_need", "m_skill",
    ]
    rows = []
    for ctx in T.CONTEXTS:
        for sr in P.SRS:
            sub = df[(df.context == ctx) & (df.selection_ratio == sr)]
            row = {
                "hh_source": HH,
                "context": ctx,
                "selection_ratio": sr,
                "n_reps": int(len(sub)),
                "seeds": f"{int(sub.seed.min())}-{int(sub.seed.max())}",
            }
            for m in metrics:
                row[f"{m}_mean"] = float(sub[m].mean())
                row[f"{m}_mcse"] = float(sub[m].std(ddof=1) / np.sqrt(len(sub)))
            rows.append(row)
    return pd.DataFrame(rows)


def run_primary() -> None:
    t0 = time.time()
    rows = []
    for i, seed in enumerate(SEEDS, 1):
        rows.extend(primary_one(seed))
        print(f"primary {HH} seed {seed} ({i}/{len(SEEDS)})", flush=True)
    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / f"primary_detail{suffix()}.csv", index=False)
    summary = summarize_primary(detail)
    summary.to_csv(OUT / f"primary_summary{suffix()}.csv", index=False)
    print(f"primary {HH} done in {(time.time() - t0) / 60:.2f} min", flush=True)


def form_one(seed: int, form: str) -> list[dict]:
    kw = {}
    censor = False
    if form == "censored":
        kw = {"censor": True}
        censor = True
    elif form == "free_skill":
        kw = {"free_skill": True}
    gen = np.random.default_rng(seed)
    rows = []
    for ctx in T.CONTEXTS:
        pool = T.build_pool(ctx, gen)
        F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[T.PRIMARY], P.P_FAKE)
        theta, targets, achieved, dist = T.calibrate(
            pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx], **kw)
        scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL, censor=censor)
        esg = float(T.es_gap(pool, scales))
        extra = {
            "hh_source": HH, "seed": seed, "context": ctx, "form": form,
            "weighted_distance": dist,
            "distance_excl_A_target": dist_excl_a(dist, achieved, targets),
            "achieved_d_shift": achieved["d_shift"],
            "achieved_d_shift_ES": achieved["d_shift_ES"],
            "achieved_d_shift_A": achieved["d_shift_A"],
            "achieved_r_gC": achieved["r_gC"],
            "achieved_delta_r_SE": achieved["delta_r_SE"],
            "achieved_sd_ratio": achieved["sd_ratio"],
            "model_implied_delta_r_gES": esg,
            "n_params": int(len(theta)),
        }
        for i, name in enumerate(
            ("m0_C", "m0_ES", "m_need", "m_skill_CES", "m_skill_SE")[: len(theta)]
        ):
            extra[name] = float(theta[i])
        for sr in P.SRS:
            rows.append(outcome_row(pool, F, scales["c_obs"], sr, extra))
    return rows


def run_forms() -> None:
    t0 = time.time()
    rows = []
    for form in ("censored", "free_skill"):
        for i, seed in enumerate(SEEDS, 1):
            rows.extend(form_one(seed, form))
            print(f"forms {HH} {form} seed {seed} ({i}/{len(SEEDS)})", flush=True)
    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / f"forms_detail{suffix()}.csv", index=False)
    print(f"forms {HH} done in {(time.time() - t0) / 60:.2f} min", flush=True)


def who_one(seed: int) -> list[dict]:
    gen = np.random.default_rng(seed)
    rows = []
    for ctx in T.CONTEXTS:
        pool = T.build_pool(ctx, gen)
        for pset in ("field_ns0", "field", "lab"):
            F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[pset], P.P_FAKE)
            theta, targets, achieved, dist = T.calibrate(
                pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
            scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL)
            extra = {
                "hh_source": HH, "seed": seed, "context": ctx,
                "param_set": pset, "weighted_distance": dist,
            }
            for sr in P.SRS:
                rows.append(outcome_row(pool, F, scales["c_obs"], sr, extra))
    return rows


def run_who() -> None:
    t0 = time.time()
    rows = []
    for i, seed in enumerate(SEEDS, 1):
        rows.extend(who_one(seed))
        print(f"who seed {seed} ({i}/{len(SEEDS)})", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "who_detail.csv", index=False)
    print(f"who done in {(time.time() - t0) / 60:.2f} min", flush=True)


def prevalence_one(seed: int) -> list[dict]:
    gen = np.random.default_rng(seed)
    rows = []
    for ctx in T.CONTEXTS:
        pool = T.build_pool(ctx, gen)
        for pf in (0.20, 0.30, 0.40, 0.50):
            F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[T.PRIMARY], pf)
            theta, _, achieved, dist = T.calibrate(
                pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
            scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL)
            extra = {
                "hh_source": HH, "seed": seed, "context": ctx,
                "p_fake": pf, "weighted_distance": dist,
            }
            for sr in P.SRS:
                rows.append(outcome_row(pool, F, scales["c_obs"], sr, extra))
    return rows


def run_prevalence() -> None:
    t0 = time.time()
    rows = []
    for i, seed in enumerate(SEEDS, 1):
        rows.extend(prevalence_one(seed))
        print(f"prevalence seed {seed} ({i}/{len(SEEDS)})", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "prevalence_detail.csv", index=False)
    print(f"prevalence done in {(time.time() - t0) / 60:.2f} min", flush=True)


def desirability_one(seed: int) -> list[dict]:
    gen = np.random.default_rng(seed)
    rows = []
    for ctx in T.CONTEXTS:
        pool = T.build_pool(ctx, gen)
        for pset in ("field", "field_ns0", "lab"):
            F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[pset], P.P_FAKE)
            _, _, _, dist_t = T.calibrate(
                pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
            _, _, _, dist_d = calibrate_d(
                pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
            rows.append({
                "hh_source": HH, "seed": seed, "context": ctx,
                "param_set": pset,
                "weighted_distance_T": dist_t,
                "weighted_distance_D": dist_d,
            })
    return rows


def run_desirability() -> None:
    t0 = time.time()
    rows = []
    for i, seed in enumerate(SEEDS, 1):
        rows.extend(desirability_one(seed))
        print(f"desirability seed {seed} ({i}/{len(SEEDS)})", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "desirability_detail.csv", index=False)
    print(f"desirability done in {(time.time() - t0) / 60:.2f} min", flush=True)


def run_validity() -> None:
    # Reuse the copied task D script; it writes into this folder.
    import taskD_validity
    taskD_validity.main()


def sensitivity_one(seed: int, sigma: float, w_g: float, w_c: float) -> list[dict]:
    gen = np.random.default_rng(seed)
    rows = []
    for ctx in T.CONTEXTS:
        pool = T.build_pool(ctx, gen)
        pool["need"] = -(w_g * pool["g"] + w_c * pool["c"])
        F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[T.PRIMARY], P.P_FAKE)
        theta, _, achieved, dist = T.calibrate(
            pool, F, sigma, P.TARGET_R_APPLICANT[ctx])
        scales = T.apply_faking(pool, F, theta, sigma)
        extra = {
            "hh_source": HH, "seed": seed, "context": ctx,
            "sigma": sigma, "w_g_need": w_g, "w_c_need": w_c,
            "weighted_distance": dist,
            "achieved_sd_ratio": achieved["sd_ratio"],
            "achieved_d_shift_ES": achieved["d_shift_ES"],
            "achieved_delta_r_SE": achieved["delta_r_SE"],
            "model_implied_delta_r_gES": float(T.es_gap(pool, scales)),
        }
        for sr in P.SRS:
            rows.append(outcome_row(pool, F, scales["c_obs"], sr, extra))
    return rows


def run_sensitivity() -> None:
    t0 = time.time()
    settings = [
        (0.25, 0.50, 0.50, "noise_sd_0.25"),
        (1.00, 0.50, 0.50, "noise_sd_1.00"),
        (0.50, 0.75, 0.25, "need_0.75_0.25"),
        (0.50, 0.25, 0.75, "need_0.25_0.75"),
    ]
    rows = []
    for sigma, w_g, w_c, label in settings:
        for i, seed in enumerate(SEEDS5, 1):
            part = sensitivity_one(seed, sigma, w_g, w_c)
            for r in part:
                r["setting"] = label
            rows.extend(part)
            print(f"sensitivity {label} seed {seed} ({i}/{len(SEEDS5)})",
                  flush=True)
    pd.DataFrame(rows).to_csv(OUT / "sensitivity_detail.csv", index=False)
    print(f"sensitivity done in {(time.time() - t0) / 60:.2f} min", flush=True)


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    stages = {
        "primary": run_primary,
        "forms": run_forms,
        "who": run_who,
        "prevalence": run_prevalence,
        "desirability": run_desirability,
        "validity": run_validity,
        "sensitivity": run_sensitivity,
    }
    if stage == "all":
        for name in ("primary", "forms", "who", "prevalence",
                     "desirability", "validity", "sensitivity"):
            stages[name]()
    elif stage in stages:
        stages[stage]()
    else:
        raise SystemExit(f"unknown stage {stage}")


if __name__ == "__main__":
    main()
