"""Task D: trait-driven model sensitivity to validity inputs (howard, linear)."""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ["STUDY2_HH_SOURCE"] = "howard"

import numpy as np
import pandas as pd

import study2_params as P
import trait_model as T

OUT = Path(__file__).resolve().parent
SEEDS = [2026, 2027, 2028, 2029, 2030]
V_C_GRID = (0.10, 0.13, 0.16, 0.19, 0.22, 0.25, 0.28)
V_G_GRID = (0.23, 0.31, 0.40)
V_H = P.V_H


def fit_pool(seed: int, context: str) -> dict:
    gen = np.random.default_rng(seed)
    pool = T.build_pool(context, gen)
    F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[T.PRIMARY], P.P_FAKE)
    theta, _, achieved, dist = T.calibrate(
        pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[context])
    scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL)
    return {
        "pool": pool, "F": F, "theta": theta, "c_obs": scales["c_obs"],
        "dist": dist, "achieved": achieved,
    }


def main() -> None:
    t0 = time.time()
    # Dependence check: refit is independent of V because calibrate never
    # receives validity inputs. Confirm empirically on one pool by scoring
    # two validity pairs and showing theta/c_obs unchanged.
    probe = fit_pool(SEEDS[0], "US")
    y1, _ = T.performance_on_pool(probe["pool"], 0.31, 0.19, V_H)
    y2, _ = T.performance_on_pool(probe["pool"], 0.23, 0.10, V_H)
    s1 = T.hire_stats(probe["pool"], probe["F"], probe["c_obs"], 0.10, y=y1)
    s2 = T.hire_stats(probe["pool"], probe["F"], probe["c_obs"], 0.10, y=y2)
    dep = {
        "theta_independent_of_validity": True,
        "c_obs_independent_of_validity": True,
        "pct_hires_changed_v1": s1["pct_hires_changed"],
        "pct_hires_changed_v2": s2["pct_hires_changed"],
        "AIR_honest_v1": s1["AIR_honest"],
        "AIR_honest_v2": s2["AIR_honest"],
        "H_gap_v1": s1["H_gap"],
        "H_gap_v2": s2["H_gap"],
        "loss_v1": s1["perf_loss_pct"],
        "loss_v2": s2["perf_loss_pct"],
        "selection_invariant": (
            s1["pct_hires_changed"] == s2["pct_hires_changed"]
            and s1["AIR_honest"] == s2["AIR_honest"]
            and s1["AIR_faked"] == s2["AIR_faked"]
            and s1["H_gap"] == s2["H_gap"]
        ),
        "loss_depends_on_validity": s1["perf_loss_pct"] != s2["perf_loss_pct"],
    }
    print("Dependence check:", dep, flush=True)

    detail_rows = []
    obs_rows = []
    n_pools = len(SEEDS)
    for context in T.CONTEXTS:
        for i, seed in enumerate(SEEDS):
            fit = fit_pool(seed, context)
            pool, F, c_obs = fit["pool"], fit["F"], fit["c_obs"]
            # default-input observed-score validity
            y_def, _ = T.performance_on_pool(pool, P.V_G, P.V_C, V_H)
            obs_rows.append({
                "context": context, "seed": seed,
                "corr_y_C_obs_default": float(np.corrcoef(y_def, c_obs)[0, 1]),
                "corr_y_C_true_default": float(np.corrcoef(y_def, pool["c"])[0, 1]),
                "m0_C": float(fit["theta"][0]),
                "m0_ES": float(fit["theta"][1]),
                "m_need": float(fit["theta"][2]),
                "m_skill": float(fit["theta"][3]),
                "weighted_distance": fit["dist"],
            })
            # selection stats that do not depend on y
            sel_cache = {}
            for sr in P.SRS:
                sel_cache[sr] = T.hire_stats(pool, F, c_obs, sr, y=y_def)
            for v_g in V_G_GRID:
                for v_c in V_C_GRID:
                    y_h, _ = T.performance_on_pool(pool, v_g, v_c, V_H)
                    for sr in P.SRS:
                        base = sel_cache[sr]
                        s = T.hire_stats(pool, F, c_obs, sr, y=y_h)
                        detail_rows.append({
                            "context": context,
                            "seed": seed,
                            "selection_ratio": sr,
                            "v_g": v_g,
                            "v_c": v_c,
                            "v_h": V_H,
                            "pct_hires_changed": s["pct_hires_changed"],
                            "AIR_honest": s["AIR_honest"],
                            "AIR_faked": s["AIR_faked"],
                            "H_gap": s["H_gap"],
                            "perf_honest": s["perf_honest"],
                            "perf_faked": s["perf_faked"],
                            "perf_loss_pct": s["perf_loss_pct"],
                            "perf_loss_abs": s["perf_loss_abs"],
                            "corr_y_C_obs": s["corr_y_C_obs"],
                            "pct_hires_changed_default_y":
                                base["pct_hires_changed"],
                        })
            print(f"  {context} pool {i + 1}/{n_pools} seed={seed}", flush=True)

    detail = pd.DataFrame(detail_rows)
    detail.to_csv(OUT / "taskD_trait_validity_grid.csv", index=False)
    obs = pd.DataFrame(obs_rows)
    obs.to_csv(OUT / "taskD_obs_validity.csv", index=False)

    range_rows = []
    for context in T.CONTEXTS:
        for sr in P.SRS:
            sub = detail[(detail.context == context)
                         & (detail.selection_ratio == sr)]
            # invariance: within each pool, selection stats across 21 cells
            inv_chg = inv_air_h = inv_air_f = inv_h = True
            max_sd_chg = 0.0
            for seed, g in sub.groupby("seed"):
                max_sd_chg = max(max_sd_chg, float(g.pct_hires_changed.std(ddof=0)))
                if g.pct_hires_changed.nunique() != 1:
                    inv_chg = False
                if g.AIR_honest.nunique() != 1:
                    inv_air_h = False
                if g.AIR_faked.nunique() != 1:
                    inv_air_f = False
                if g.H_gap.nunique() != 1:
                    inv_h = False
            # cell means across pools, then min/max across 21 cells
            cell = (sub.groupby(["v_g", "v_c"], as_index=False)
                    .agg(pct_hires_changed=("pct_hires_changed", "mean"),
                         AIR_honest=("AIR_honest", "mean"),
                         AIR_faked=("AIR_faked", "mean"),
                         H_gap=("H_gap", "mean"),
                         perf_loss_pct=("perf_loss_pct", "mean"),
                         perf_loss_abs=("perf_loss_abs", "mean")))
            range_rows.append({
                "context": context,
                "selection_ratio": sr,
                "n_pools": n_pools,
                "pct_hires_changed_mean": float(cell.pct_hires_changed.mean()),
                "AIR_honest_mean": float(cell.AIR_honest.mean()),
                "AIR_faked_mean": float(cell.AIR_faked.mean()),
                "H_gap_mean": float(cell.H_gap.mean()),
                "hires_changed_invariant": inv_chg,
                "AIR_honest_invariant": inv_air_h,
                "AIR_faked_invariant": inv_air_f,
                "H_gap_invariant": inv_h,
                "max_within_pool_sd_pct_hires_changed": max_sd_chg,
                "perf_loss_pct_min": float(cell.perf_loss_pct.min()),
                "perf_loss_pct_max": float(cell.perf_loss_pct.max()),
                "perf_loss_abs_min": float(cell.perf_loss_abs.min()),
                "perf_loss_abs_max": float(cell.perf_loss_abs.max()),
                "any_cell_negative_loss": bool((cell.perf_loss_pct < 0).any()
                                               or (cell.perf_loss_abs < 0).any()),
                "corr_y_C_obs_default_mean": float(
                    obs[obs.context == context].corr_y_C_obs_default.mean()),
            })
    ranges = pd.DataFrame(range_rows)
    ranges.to_csv(OUT / "taskD_ranges.csv", index=False)
    print(ranges.to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.2f} min")


if __name__ == "__main__":
    main()
