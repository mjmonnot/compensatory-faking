"""Task A: 25 independent pools of the random-faker model (primary conditions).

Uses the verified copy of 09_selection_simulation.py in model.py.
Faking parameters are re-solved (closed-form calibrate) in each pool.
Each (pool, context) uses its own seed so pools are independent.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import model as M

OUT = Path(__file__).resolve().parent
SEEDS = list(range(2026, 2051))
CONTEXTS = ("US", "Pooled", "Non-US")
SRS = (0.10, 0.30)
SIGMA = 0.50
P_FAKE = 0.40


def run_one(seed: int, context: str, sr: float) -> dict:
    rho0, target_r = M.CONTEXTS_MC[context]
    mu_f, b = M.calibrate(rho0, target_r, SIGMA, P_FAKE)
    rng = np.random.default_rng(seed)
    out = M.simulate_pool(rng, rho0, sr, mu_f, b, SIGMA, M.N_POOL_DEFAULT,
                          P_FAKE, M.V_G_DEFAULT, M.V_C_DEFAULT)
    out.update({
        "seed": seed,
        "context": context,
        "target_r": float(target_r),
        "rho0": float(rho0),
    })
    return out


def mc_mean_se(values) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    n = arr.size
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return mean, se


def main() -> None:
    rows = []
    for i, seed in enumerate(SEEDS):
        for context in CONTEXTS:
            # Distinct seed per (replication, context) so the six conditions
            # do not share a pool; both selection ratios reuse that pool.
            ctx_seed = seed * 10 + {"US": 1, "Pooled": 2, "Non-US": 3}[context]
            rho0, target_r = M.CONTEXTS_MC[context]
            mu_f, b = M.calibrate(rho0, target_r, SIGMA, P_FAKE)
            rng = np.random.default_rng(ctx_seed)
            minority, g, c_true = M.generate_honest_pool(rng, rho0)
            y = M.generate_performance(rng, g, c_true, rho0,
                                       M.V_G_DEFAULT, M.V_C_DEFAULT)
            fakes, c_obs = M.apply_faking(rng, g, c_true, mu_f, b, SIGMA, P_FAKE)
            pool_stats = {
                "achieved_r_gC": float(np.corrcoef(g, c_obs)[0, 1]),
                "achieved_d_shift": M.pool_shift_d(c_obs, c_true),
                "sd_ratio_C": float(c_obs.std() / c_true.std()),
                "corr_y_C_obs": float(np.corrcoef(y, c_obs)[0, 1]),
                "corr_y_C_true": float(np.corrcoef(y, c_true)[0, 1]),
                "p_fake_realized": float(fakes.mean()),
                "mu_f": float(mu_f),
                "g_slope_b": float(b),
            }
            for sr in SRS:
                sel = M.selection_outcomes(g, c_true, c_obs, y, minority, sr)
                rows.append({
                    "replication": i + 1,
                    "seed_base": seed,
                    "seed": ctx_seed,
                    "context": context,
                    "selection_ratio": sr,
                    "rho0": rho0,
                    "target_r": target_r,
                    "sigma": SIGMA,
                    "p_fake": P_FAKE,
                    "v_g": M.V_G_DEFAULT,
                    "v_c": M.V_C_DEFAULT,
                    "n_pool": M.N_POOL_DEFAULT,
                    **pool_stats,
                    **sel,
                })
        print(f"  replication {i + 1}/25 seed_base={seed}", flush=True)

    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "taskA_random_faker_25pools.csv", index=False)

    metrics = [
        "pct_hires_changed", "perf_honest", "perf_faked", "perf_loss_pct",
        "perf_loss_abs", "AI_ratio_honest", "AI_ratio_faked",
        "achieved_d_shift", "achieved_r_gC", "sd_ratio_C", "corr_y_C_obs",
        "mu_f", "g_slope_b",
    ]
    summ_rows = []
    for context in CONTEXTS:
        for sr in SRS:
            sub = detail[(detail.context == context)
                         & (detail.selection_ratio == sr)]
            row = {
                "context": context,
                "selection_ratio": sr,
                "n_pools": int(len(sub)),
                "seeds": ",".join(str(s) for s in sub.seed.tolist()),
            }
            for m in metrics:
                mean, se = mc_mean_se(sub[m])
                row[f"{m}_mean"] = mean
                row[f"{m}_mcse"] = se
            summ_rows.append(row)
    summary = pd.DataFrame(summ_rows)
    summary.to_csv(OUT / "taskA_summary.csv", index=False)
    (OUT / "taskA_seeds.json").write_text(
        json.dumps({
            "seed_bases": SEEDS,
            "context_seed_rule": "seed_base * 10 + {US:1, Pooled:2, Non-US:3}",
            "note": "Closed-form calibrate is re-called in every pool; "
                    "mu_f and b do not depend on the realized pool.",
        }, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print("Saved taskA_random_faker_25pools.csv and taskA_summary.csv")


if __name__ == "__main__":
    main()
