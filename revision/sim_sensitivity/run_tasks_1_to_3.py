"""Tasks 1-3: validity sensitivity, self-consistent validity, prevalence x magnitude grid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import brentq

from model import (
    CONTEXTS_MC,
    D_SHIFT,
    N_POOL_DEFAULT,
    P_FAKE_DEFAULT,
    SIGMA_DEFAULT,
    V_C_DEFAULT,
    V_G_DEFAULT,
    calibrate,
    generate_faked_pool_arrays,
    generate_performance,
    mc_mean_se,
    outcomes_from_arrays,
    simulate_pool,
)

OUT = Path(__file__).resolve().parent

# Sensitivity bounds chosen for this analysis; not literature values.
V_C_GRID = [0.10, 0.13, 0.16, 0.19, 0.22, 0.25, 0.28]
V_G_GRID = [0.23, 0.31, 0.40]
N_POOLS_T1 = 5
N_POOLS_T2_CORR = 8
N_POOLS_T2_OUT = 5
N_POOLS_T3 = 3

TASK1_POOL_SEEDS = {
    "US": [21001, 21002, 21003, 21004, 21005],
    "Pooled": [22001, 22002, 22003, 22004, 22005],
    "Non-US": [23001, 23002, 23003, 23004, 23005],
}
TASK2_CORR_SEEDS = {
    "US": [31001, 31002, 31003, 31004, 31005, 31006, 31007, 31008],
    "Pooled": [32001, 32002, 32003, 32004, 32005, 32006, 32007, 32008],
    "Non-US": [33001, 33002, 33003, 33004, 33005, 33006, 33007, 33008],
}
TASK2_OUT_SEEDS = {
    "US": [34001, 34002, 34003, 34004, 34005],
    "Pooled": [35001, 35002, 35003, 35004, 35005],
    "Non-US": [36001, 36002, 36003, 36004, 36005],
}

P_FAKE_GRID = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
MU_F_GRID = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
B_GRID = [0.0, 0.10, 0.20, 0.40]
SR_GRID = [0.10, 0.30]
D_BAND = (0.35, 0.55)  # illustrative tolerance around published d=.45; not a CI
TASK3_SEED_BASE = 40000


def summarize_metric(values):
    mean, se = mc_mean_se(values)
    return mean, se


def run_task1():
    print("=== Task 1: validity-input sensitivity ===")
    detail_rows = []
    for context, seeds in TASK1_POOL_SEEDS.items():
        rho0, target_r = CONTEXTS_MC[context]
        mu_f, b = calibrate(rho0, target_r, SIGMA_DEFAULT, P_FAKE_DEFAULT)
        for pool_i, seed in enumerate(seeds, start=1):
            rng = np.random.default_rng(seed)
            arrays = generate_faked_pool_arrays(
                rng, rho0, mu_f, b, SIGMA_DEFAULT, P_FAKE_DEFAULT, N_POOL_DEFAULT
            )
            for v_g in V_G_GRID:
                for v_c in V_C_GRID:
                    y = generate_performance(rng, arrays["g"], arrays["c_true"], rho0, v_g, v_c)
                    for sr in SR_GRID:
                        out = outcomes_from_arrays(arrays, y, sr)
                        detail_rows.append({
                            "context": context,
                            "selection_ratio": sr,
                            "pool_index": pool_i,
                            "seed": seed,
                            "V_G": v_g,
                            "V_C": v_c,
                            "mu_f": mu_f,
                            "g_slope_b": b,
                            "achieved_r_gC": arrays["achieved_r_gC"],
                            "achieved_d_shift": arrays["achieved_d_shift"],
                            "pct_hires_changed": out["pct_hires_changed"],
                            "perf_loss_pct": out["perf_loss_pct"],
                            "perf_loss_abs": out["perf_loss_abs"],
                            "perf_honest": out["perf_honest"],
                            "perf_faked": out["perf_faked"],
                            "AI_ratio_honest": out["AI_ratio_honest"],
                            "AI_ratio_faked": out["AI_ratio_faked"],
                            "corr_y_C_true": out["corr_y_C_true"],
                            "corr_y_C_obs": out["corr_y_C_obs"],
                            "corr_y_g": out["corr_y_g"],
                        })
            print(f"  Task 1 pool done: {context} pool {pool_i} seed {seed}")

    detail = pd.DataFrame(detail_rows)
    detail.to_csv(OUT / "task1_validity_grid_detail.csv", index=False)

    metrics = [
        "pct_hires_changed",
        "perf_loss_pct",
        "perf_loss_abs",
        "AI_ratio_honest",
        "AI_ratio_faked",
        "corr_y_C_true",
        "corr_y_C_obs",
        "corr_y_g",
    ]
    summary_rows = []
    grouped = detail.groupby(["context", "selection_ratio", "V_G", "V_C"], sort=False)
    for keys, g in grouped:
        row = {
            "context": keys[0],
            "selection_ratio": keys[1],
            "V_G": keys[2],
            "V_C": keys[3],
            "n_pools": int(len(g)),
        }
        for m in metrics:
            mean, se = summarize_metric(g[m].to_numpy())
            row[f"{m}_mean"] = mean
            row[f"{m}_mcse"] = se
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "task1_validity_grid_summary.csv", index=False)

    # Confirm which outcomes depend on validity inputs.
    dep_rows = []
    for (context, sr, pool_index), g in detail.groupby(
        ["context", "selection_ratio", "pool_index"], sort=False
    ):
        dep_rows.append({
            "context": context,
            "selection_ratio": sr,
            "pool_index": int(pool_index),
            "pct_hires_changed_sd_across_validity": float(g["pct_hires_changed"].std(ddof=0)),
            "AI_ratio_honest_sd_across_validity": float(g["AI_ratio_honest"].std(ddof=0)),
            "AI_ratio_faked_sd_across_validity": float(g["AI_ratio_faked"].std(ddof=0)),
            "perf_loss_pct_sd_across_validity": float(g["perf_loss_pct"].std(ddof=0)),
            "perf_loss_abs_sd_across_validity": float(g["perf_loss_abs"].std(ddof=0)),
            "n_validity_cells": int(len(g)),
        })
    dep = pd.DataFrame(dep_rows)
    dep.to_csv(OUT / "task1_validity_dependence_check.csv", index=False)

    range_rows = []
    for (context, sr), g in summary.groupby(["context", "selection_ratio"], sort=False):
        range_rows.append({
            "context": context,
            "selection_ratio": sr,
            "perf_loss_pct_min": float(g["perf_loss_pct_mean"].min()),
            "perf_loss_pct_max": float(g["perf_loss_pct_mean"].max()),
            "perf_loss_abs_min": float(g["perf_loss_abs_mean"].min()),
            "perf_loss_abs_max": float(g["perf_loss_abs_mean"].max()),
            "pct_hires_changed_min": float(g["pct_hires_changed_mean"].min()),
            "pct_hires_changed_max": float(g["pct_hires_changed_mean"].max()),
            "AI_ratio_honest_min": float(g["AI_ratio_honest_mean"].min()),
            "AI_ratio_honest_max": float(g["AI_ratio_honest_mean"].max()),
            "AI_ratio_faked_min": float(g["AI_ratio_faked_mean"].min()),
            "AI_ratio_faked_max": float(g["AI_ratio_faked_mean"].max()),
        })
    ranges = pd.DataFrame(range_rows)
    ranges.to_csv(OUT / "task1_validity_grid_ranges.csv", index=False)
    print(ranges.to_string(index=False))
    print(
        "Max within-pool SD of pct_hires_changed across validity cells:",
        float(dep["pct_hires_changed_sd_across_validity"].max()),
    )
    return summary, ranges, dep


def _corr_curve_for_context(context: str):
    rho0, target_r = CONTEXTS_MC[context]
    mu_f, b = calibrate(rho0, target_r, SIGMA_DEFAULT, P_FAKE_DEFAULT)
    v_grid = np.round(np.arange(0.00, 0.91, 0.01), 2)
    pool_store = []
    for seed in TASK2_CORR_SEEDS[context]:
        rng = np.random.default_rng(seed)
        arrays = generate_faked_pool_arrays(
            rng, rho0, mu_f, b, SIGMA_DEFAULT, P_FAKE_DEFAULT, N_POOL_DEFAULT
        )
        pool_store.append((seed, rng, arrays))

    curve_rows = []
    mean_obs = []
    mean_true = []
    for v in v_grid:
        obs_vals = []
        true_vals = []
        g_vals = []
        for seed, rng, arrays in pool_store:
            y = generate_performance(rng, arrays["g"], arrays["c_true"], rho0, V_G_DEFAULT, float(v))
            obs_vals.append(float(np.corrcoef(y, arrays["c_obs"])[0, 1]))
            true_vals.append(float(np.corrcoef(y, arrays["c_true"])[0, 1]))
            g_vals.append(float(np.corrcoef(y, arrays["g"])[0, 1]))
        m_obs, se_obs = mc_mean_se(obs_vals)
        m_true, se_true = mc_mean_se(true_vals)
        m_g, se_g = mc_mean_se(g_vals)
        mean_obs.append(m_obs)
        mean_true.append(m_true)
        curve_rows.append({
            "context": context,
            "honest_V_C": float(v),
            "corr_y_C_obs_mean": m_obs,
            "corr_y_C_obs_mcse": se_obs,
            "corr_y_C_true_mean": m_true,
            "corr_y_C_true_mcse": se_true,
            "corr_y_g_mean": m_g,
            "corr_y_g_mcse": se_g,
            "n_pools": N_POOLS_T2_CORR,
        })
    curve = pd.DataFrame(curve_rows)
    return curve, np.asarray(v_grid, dtype=float), np.asarray(mean_obs, dtype=float), mu_f, b


def _solve_v_star(v_grid, obs_curve, mode: str):
    """mode='full': corr_obs(v)=.19; mode='half': 0.5*corr_obs(v)+0.5*v=.19."""
    if mode == "full":
        target_fn = obs_curve - 0.19
    elif mode == "half":
        target_fn = 0.5 * obs_curve + 0.5 * v_grid - 0.19
    else:
        raise ValueError(mode)

    # Search for a sign change on the evaluated grid.
    signs = np.sign(target_fn)
    crossings = np.where(np.diff(signs) != 0)[0]
    if len(crossings) == 0:
        # Check exact zeros
        zeros = np.where(np.isclose(target_fn, 0.0, atol=1e-4))[0]
        if len(zeros):
            return float(v_grid[zeros[0]]), True, "exact_grid_hit"
        return float("nan"), False, (
            f"no_root_on_grid; target_fn range [{target_fn.min():.4f}, {target_fn.max():.4f}]"
        )

    i = int(crossings[0])
    interp = interp1d(v_grid, target_fn, kind="linear")
    try:
        root = float(brentq(lambda v: float(interp(v)), float(v_grid[i]), float(v_grid[i + 1])))
        return root, True, "brentq_linear_interp"
    except ValueError as exc:
        return float("nan"), False, f"brentq_failed: {exc}"


def _outcomes_at_vc(context: str, v_c: float, seeds: list[int]):
    rho0, target_r = CONTEXTS_MC[context]
    mu_f, b = calibrate(rho0, target_r, SIGMA_DEFAULT, P_FAKE_DEFAULT)
    rows = []
    for pool_i, seed in enumerate(seeds, start=1):
        rng = np.random.default_rng(seed)
        sim_base = None
        arrays = generate_faked_pool_arrays(
            rng, rho0, mu_f, b, SIGMA_DEFAULT, P_FAKE_DEFAULT, N_POOL_DEFAULT
        )
        y = generate_performance(rng, arrays["g"], arrays["c_true"], rho0, V_G_DEFAULT, v_c)
        for sr in SR_GRID:
            out = outcomes_from_arrays(arrays, y, sr)
            rows.append({
                "context": context,
                "selection_ratio": sr,
                "pool_index": pool_i,
                "seed": seed,
                "V_G": V_G_DEFAULT,
                "V_C": v_c,
                "pct_hires_changed": out["pct_hires_changed"],
                "perf_loss_pct": out["perf_loss_pct"],
                "perf_loss_abs": out["perf_loss_abs"],
                "perf_honest": out["perf_honest"],
                "perf_faked": out["perf_faked"],
                "AI_ratio_honest": out["AI_ratio_honest"],
                "AI_ratio_faked": out["AI_ratio_faked"],
                "corr_y_C_true": out["corr_y_C_true"],
                "corr_y_C_obs": out["corr_y_C_obs"],
                "corr_y_g": out["corr_y_g"],
                "achieved_r_gC": arrays["achieved_r_gC"],
                "achieved_d_shift": arrays["achieved_d_shift"],
            })
        del sim_base
    return pd.DataFrame(rows)


def run_task2():
    print("=== Task 2: self-consistent validity ===")
    curve_frames = []
    solve_rows = []
    outcome_frames = []
    baseline_obs = {}

    for context in CONTEXTS_MC:
        curve, v_grid, obs_curve, mu_f, b = _corr_curve_for_context(context)
        curve_frames.append(curve)
        # Baseline observed validity at honest V_C=.19, from the curve.
        idx19 = int(np.where(np.isclose(v_grid, 0.19))[0][0])
        obs_at_19 = float(obs_curve[idx19])
        true_at_19 = float(curve.loc[idx19, "corr_y_C_true_mean"])
        baseline_obs[context] = obs_at_19

        for mode in ("full", "half"):
            v_star, found, note = _solve_v_star(v_grid, obs_curve, mode)
            # Observed validity at v* via interpolation if found.
            if found:
                obs_at_star = float(interp1d(v_grid, obs_curve, kind="linear")(v_star))
            else:
                obs_at_star = float("nan")
            solve_rows.append({
                "context": context,
                "contamination": mode,
                "v_star": v_star,
                "root_found": found,
                "solve_note": note,
                "corr_y_C_obs_at_VC_0.19": obs_at_19,
                "corr_y_C_true_at_VC_0.19": true_at_19,
                "corr_y_C_obs_at_v_star": obs_at_star,
                "max_corr_y_C_obs_on_grid": float(np.max(obs_curve)),
                "min_corr_y_C_obs_on_grid": float(np.min(obs_curve)),
                "mu_f": mu_f,
                "g_slope_b": b,
            })
            print(
                f"  {context} {mode}: v*={v_star} found={found} "
                f"obs@0.19={obs_at_19:.4f} note={note}"
            )
            if found:
                out = _outcomes_at_vc(context, v_star, TASK2_OUT_SEEDS[context])
                out["contamination"] = mode
                out["v_star"] = v_star
                outcome_frames.append(out)

        # Also store baseline V_C=.19 outcomes on the same outcome seeds for comparison.
        base = _outcomes_at_vc(context, V_C_DEFAULT, TASK2_OUT_SEEDS[context])
        base["contamination"] = "baseline_VC_0.19"
        base["v_star"] = V_C_DEFAULT
        outcome_frames.append(base)

    curves = pd.concat(curve_frames, ignore_index=True)
    curves.to_csv(OUT / "task2_validity_curves.csv", index=False)
    solves = pd.DataFrame(solve_rows)
    solves.to_csv(OUT / "task2_vstar_solutions.csv", index=False)

    detail = pd.concat(outcome_frames, ignore_index=True)
    detail.to_csv(OUT / "task2_outcomes_detail.csv", index=False)

    summary_rows = []
    metrics = [
        "pct_hires_changed", "perf_loss_pct", "perf_loss_abs",
        "AI_ratio_honest", "AI_ratio_faked", "corr_y_C_obs", "corr_y_C_true",
        "perf_honest", "perf_faked",
    ]
    for keys, g in detail.groupby(["contamination", "context", "selection_ratio"], sort=False):
        row = {
            "contamination": keys[0],
            "context": keys[1],
            "selection_ratio": keys[2],
            "V_C": float(g["V_C"].iloc[0]),
            "n_pools": int(len(g)),
        }
        for m in metrics:
            mean, se = summarize_metric(g[m].to_numpy())
            row[f"{m}_mean"] = mean
            row[f"{m}_mcse"] = se
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "task2_outcomes_summary.csv", index=False)
    print(solves.to_string(index=False))
    print(summary.to_string(index=False))
    return curves, solves, summary


def run_task3():
    print("=== Task 3: prevalence x magnitude grid, no calibration ===")
    rho0 = 0.032
    detail_rows = []
    cell_id = 0
    n_cells = len(P_FAKE_GRID) * len(MU_F_GRID) * len(B_GRID)
    for p_fake in P_FAKE_GRID:
        for mu_f in MU_F_GRID:
            for b in B_GRID:
                cell_id += 1
                for pool_i in range(1, N_POOLS_T3 + 1):
                    seed = TASK3_SEED_BASE + cell_id * 10 + pool_i
                    rng = np.random.default_rng(seed)
                    sim_sr = {}
                    # Generate once; evaluate both SRs. simulate_pool redraws everything
                    # including y, so call a shared-array path.
                    arrays = generate_faked_pool_arrays(
                        rng, rho0, mu_f, b, SIGMA_DEFAULT, p_fake, N_POOL_DEFAULT
                    )
                    y = generate_performance(
                        rng, arrays["g"], arrays["c_true"], rho0, V_G_DEFAULT, V_C_DEFAULT
                    )
                    implied_d = arrays["achieved_d_shift"]
                    implied_r = arrays["achieved_r_gC"]
                    sd_ratio = arrays["sd_ratio_C"]
                    for sr in SR_GRID:
                        out = outcomes_from_arrays(arrays, y, sr)
                        detail_rows.append({
                            "cell_id": cell_id,
                            "p_fake": p_fake,
                            "mu_f": mu_f,
                            "g_slope_b": b,
                            "sigma": SIGMA_DEFAULT,
                            "rho0": rho0,
                            "V_G": V_G_DEFAULT,
                            "V_C": V_C_DEFAULT,
                            "selection_ratio": sr,
                            "pool_index": pool_i,
                            "seed": seed,
                            "implied_d": implied_d,
                            "implied_r_gC": implied_r,
                            "sd_ratio_C": sd_ratio,
                            "pct_hires_changed": out["pct_hires_changed"],
                            "perf_loss_pct": out["perf_loss_pct"],
                            "perf_loss_abs": out["perf_loss_abs"],
                            "AI_ratio_honest": out["AI_ratio_honest"],
                            "AI_ratio_faked": out["AI_ratio_faked"],
                            "corr_y_C_obs": out["corr_y_C_obs"],
                            "p_fake_realized": arrays["p_fake_realized"],
                        })
                if cell_id % 24 == 0 or cell_id == n_cells:
                    print(f"  Task 3 cells completed: {cell_id}/{n_cells}")

    detail = pd.DataFrame(detail_rows)
    detail.to_csv(OUT / "task3_grid_detail.csv", index=False)

    metrics = [
        "implied_d", "implied_r_gC", "sd_ratio_C",
        "pct_hires_changed", "perf_loss_pct", "perf_loss_abs",
        "AI_ratio_honest", "AI_ratio_faked", "corr_y_C_obs",
    ]
    summary_rows = []
    grouped = detail.groupby(
        ["p_fake", "mu_f", "g_slope_b", "selection_ratio"], sort=False
    )
    for keys, g in grouped:
        row = {
            "p_fake": keys[0],
            "mu_f": keys[1],
            "g_slope_b": keys[2],
            "selection_ratio": keys[3],
            "n_pools": int(len(g)),
        }
        for m in metrics:
            mean, se = summarize_metric(g[m].to_numpy())
            row[f"{m}_mean"] = mean
            row[f"{m}_mcse"] = se
        d_mean = row["implied_d_mean"]
        row["d_in_illustrative_band_0.35_to_0.55"] = bool(D_BAND[0] <= d_mean <= D_BAND[1])
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "task3_grid_summary.csv", index=False)

    flagged = summary[summary["d_in_illustrative_band_0.35_to_0.55"]].copy()
    flagged.to_csv(OUT / "task3_flagged_cells.csv", index=False)

    def range_block(df, label):
        rows = []
        for sr, g in df.groupby("selection_ratio"):
            # smallest / largest performance loss among these cells
            i_min = g["perf_loss_pct_mean"].idxmin()
            i_max = g["perf_loss_pct_mean"].idxmax()
            rows.append({
                "subset": label,
                "selection_ratio": sr,
                "n_cells": int(len(g)),
                "implied_d_min": float(g["implied_d_mean"].min()),
                "implied_d_max": float(g["implied_d_mean"].max()),
                "implied_r_min": float(g["implied_r_gC_mean"].min()),
                "implied_r_max": float(g["implied_r_gC_mean"].max()),
                "sd_ratio_min": float(g["sd_ratio_C_mean"].min()),
                "sd_ratio_max": float(g["sd_ratio_C_mean"].max()),
                "pct_hires_changed_min": float(g["pct_hires_changed_mean"].min()),
                "pct_hires_changed_max": float(g["pct_hires_changed_mean"].max()),
                "perf_loss_pct_min": float(g["perf_loss_pct_mean"].min()),
                "perf_loss_pct_max": float(g["perf_loss_pct_mean"].max()),
                "perf_loss_abs_min": float(g["perf_loss_abs_mean"].min()),
                "perf_loss_abs_max": float(g["perf_loss_abs_mean"].max()),
                "AI_ratio_honest_min": float(g["AI_ratio_honest_mean"].min()),
                "AI_ratio_honest_max": float(g["AI_ratio_honest_mean"].max()),
                "AI_ratio_faked_min": float(g["AI_ratio_faked_mean"].min()),
                "AI_ratio_faked_max": float(g["AI_ratio_faked_mean"].max()),
                "min_loss_p_fake": float(g.loc[i_min, "p_fake"]),
                "min_loss_mu_f": float(g.loc[i_min, "mu_f"]),
                "min_loss_b": float(g.loc[i_min, "g_slope_b"]),
                "min_loss_d": float(g.loc[i_min, "implied_d_mean"]),
                "max_loss_p_fake": float(g.loc[i_max, "p_fake"]),
                "max_loss_mu_f": float(g.loc[i_max, "mu_f"]),
                "max_loss_b": float(g.loc[i_max, "g_slope_b"]),
                "max_loss_d": float(g.loc[i_max, "implied_d_mean"]),
            })
        return rows

    range_rows = range_block(summary, "whole_grid")
    if len(flagged):
        range_rows.extend(range_block(flagged, "flagged_d_0.35_to_0.55"))
    ranges = pd.DataFrame(range_rows)
    ranges.to_csv(OUT / "task3_grid_ranges.csv", index=False)
    print(ranges.to_string(index=False))
    print(f"Flagged cells (SR-specific rows): {len(flagged)} of {len(summary)}")
    return summary, flagged, ranges


def write_seeds():
    seeds = {
        "task0_primary_independent": {
            "US_SR0.10": 10001, "US_SR0.30": 10002,
            "Pooled_SR0.10": 10003, "Pooled_SR0.30": 10004,
            "NonUS_SR0.10": 10005, "NonUS_SR0.30": 10006,
        },
        "task0_rng_replay": 2026,
        "task0_spread_seed_rule": "11000 + condition_index*100 + pool_index, condition_index 0..5, pool_index 0..19",
        "task1_pool_seeds": TASK1_POOL_SEEDS,
        "task1_note": (
            "For each context, 5 pools are drawn. The same pool is scored under every "
            "V_G x V_C x SR cell so that invariance of selection outcomes to validity "
            "can be confirmed. y is redrawn for each validity pair from the pool rng "
            "after the faking draws."
        ),
        "task2_corr_seeds": TASK2_CORR_SEEDS,
        "task2_outcome_seeds": TASK2_OUT_SEEDS,
        "task3_seed_rule": "40000 + cell_id*10 + pool_index; cell_id iterates p_fake, then mu_f, then b",
        "task3_cell_id_order": {
            "p_fake": P_FAKE_GRID,
            "mu_f": MU_F_GRID,
            "b": B_GRID,
        },
        "n_pool": N_POOL_DEFAULT,
        "python_rng": "numpy.random.default_rng(seed)",
    }
    (OUT / "seeds.json").write_text(json.dumps(seeds, indent=2), encoding="utf-8")


def main():
    write_seeds()
    run_task1()
    run_task2()
    run_task3()
    print("DONE tasks 1-3")


if __name__ == "__main__":
    main()
