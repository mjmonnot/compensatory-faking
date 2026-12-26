"""Diagnose Task 0: exact RNG replay vs published rows, plus multi-pool MC spread."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from model import (
    CONTEXTS_MC,
    D_C,
    D_G,
    P_FAKE_DEFAULT,
    P_MIN,
    PUBLISHED_PRIMARY,
    V_C_DEFAULT,
    V_G_DEFAULT,
    W,
    calibrate,
    simulate_calibrated,
)

OUT = Path(__file__).resolve().parent
N_POOL = 200_000
SIGMA = 0.50


def original_simulate(rng, context, sr, sigma=SIGMA, n_pool=N_POOL, p_fake=P_FAKE_DEFAULT):
    """Call-order clone of 09_selection_simulation.simulate using a passed rng."""
    rho0, target_r = CONTEXTS_MC[context]
    mu_f, b = calibrate(rho0, target_r, sigma, p_fake)

    minority = rng.random(n_pool) < P_MIN
    mu_g = np.where(minority, -D_G, 0.0)
    mu_c = np.where(minority, -D_C, 0.0)
    z = rng.multivariate_normal([0, 0], [[1, rho0], [rho0, 1]], size=n_pool)
    g, c_true = z[:, 0] + mu_g, z[:, 1] + mu_c

    bcoef = np.linalg.solve(np.array([[1, rho0], [rho0, 1]]), np.array([V_G_DEFAULT, V_C_DEFAULT]))
    resid_sd = np.sqrt(1 - np.array([V_G_DEFAULT, V_C_DEFAULT]) @ bcoef)
    y = bcoef[0] * g + bcoef[1] * c_true + rng.normal(0, resid_sd, n_pool)

    fakes = rng.random(n_pool) < p_fake
    inflation = np.where(fakes, mu_f - b * g + rng.normal(0, sigma, n_pool), 0.0)
    c_obs = c_true + inflation

    comp_honest = W * g + (1 - W) * c_true
    comp_faked = W * g + (1 - W) * (c_obs - c_obs.mean()) / c_obs.std()

    n_sel = int(sr * n_pool)
    sel_honest = np.argsort(-comp_honest)[:n_sel]
    sel_faked = np.argsort(-comp_faked)[:n_sel]
    overlap = len(np.intersect1d(sel_honest, sel_faked)) / n_sel

    def out(sel):
        return {
            "mean_true_performance": y[sel].mean(),
            "AI_ratio": (minority[sel].mean() / P_MIN) / ((1 - minority[sel].mean()) / (1 - P_MIN)),
        }

    honest, faked = out(sel_honest), out(sel_faked)
    return {
        "context": context,
        "selection_ratio": sr,
        "pct_hires_changed": round(100 * (1 - overlap), 1),
        "perf_honest": round(honest["mean_true_performance"], 3),
        "perf_faked": round(faked["mean_true_performance"], 3),
        "perf_loss_pct": round(
            100 * (honest["mean_true_performance"] - faked["mean_true_performance"])
            / honest["mean_true_performance"],
            1,
        ),
        "AI_ratio_honest": round(honest["AI_ratio"], 3),
        "AI_ratio_faked": round(faked["AI_ratio"], 3),
        "mu_f": round(mu_f, 3),
        "g_slope_b": round(b, 3),
        "achieved_r_gC": round(float(np.corrcoef(g, c_obs)[0, 1]), 3),
        "achieved_d_shift": round(
            float(c_obs.mean() - c_true.mean()) / float(np.sqrt((c_obs.var() + 1) / 2)), 3
        ),
    }


def main():
    rng = np.random.default_rng(2026)
    replay_rows = []
    print("=== Sequential RNG replay, seed 2026, original call order ===")
    for pub in PUBLISHED_PRIMARY:
        sim = original_simulate(rng, pub["context"], pub["selection_ratio"])
        match = (
            sim["pct_hires_changed"] == pub["pct_hires_changed"]
            and sim["perf_loss_pct"] == pub["perf_loss_pct"]
            and sim["AI_ratio_honest"] == pub["AI_ratio_honest"]
            and sim["AI_ratio_faked"] == pub["AI_ratio_faked"]
            and sim["perf_honest"] == pub["perf_honest"]
            and sim["perf_faked"] == pub["perf_faked"]
        )
        print(
            f"{pub['context']} SR={pub['selection_ratio']}: "
            f"replay hires={sim['pct_hires_changed']} loss={sim['perf_loss_pct']} "
            f"AI_h={sim['AI_ratio_honest']} AI_f={sim['AI_ratio_faked']} "
            f"exact_match={match}"
        )
        replay_rows.append({**sim, "exact_match_published": match,
                            "pub_pct_hires_changed": pub["pct_hires_changed"],
                            "pub_perf_loss_pct": pub["perf_loss_pct"],
                            "pub_AI_ratio_honest": pub["AI_ratio_honest"],
                            "pub_AI_ratio_faked": pub["AI_ratio_faked"]})
    pd.DataFrame(replay_rows).to_csv(OUT / "task0_rng_replay.csv", index=False)

    print("\n=== 20 independent pools per primary condition ===")
    spread_rows = []
    n_rep = 20
    for i, pub in enumerate(PUBLISHED_PRIMARY):
        vals = {k: [] for k in [
            "pct_hires_changed", "perf_loss_pct", "AI_ratio_honest", "AI_ratio_faked",
            "perf_honest", "perf_faked",
        ]}
        for r in range(n_rep):
            seed = 11000 + i * 100 + r
            sim = simulate_calibrated(np.random.default_rng(seed), pub["context"], pub["selection_ratio"])
            for k in vals:
                vals[k].append(sim[k])
        row = {
            "context": pub["context"],
            "selection_ratio": pub["selection_ratio"],
            "n_pools": n_rep,
            "seed_start": 11000 + i * 100,
        }
        print(f"\n{pub['context']} SR={pub['selection_ratio']}")
        for k, xs in vals.items():
            arr = np.asarray(xs, dtype=float)
            row[f"{k}_mean"] = float(arr.mean())
            row[f"{k}_sd"] = float(arr.std(ddof=1))
            row[f"{k}_min"] = float(arr.min())
            row[f"{k}_max"] = float(arr.max())
            pub_key = {
                "pct_hires_changed": "pct_hires_changed",
                "perf_loss_pct": "perf_loss_pct",
                "AI_ratio_honest": "AI_ratio_honest",
                "AI_ratio_faked": "AI_ratio_faked",
                "perf_honest": "perf_honest",
                "perf_faked": "perf_faked",
            }[k]
            row[f"{k}_published"] = pub[pub_key]
            row[f"{k}_mean_minus_pub"] = float(arr.mean() - pub[pub_key])
            print(
                f"  {k}: mean={arr.mean():.3f} sd={arr.std(ddof=1):.3f} "
                f"range=[{arr.min():.3f}, {arr.max():.3f}] pub={pub[pub_key]} "
                f"mean-pub={arr.mean() - pub[pub_key]:+.3f}"
            )
        spread_rows.append(row)
    pd.DataFrame(spread_rows).to_csv(OUT / "task0_mc_spread.csv", index=False)


if __name__ == "__main__":
    main()
