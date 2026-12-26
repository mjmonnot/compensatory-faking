"""25 replications of the six-target linear primary specification.

HH source is taken from STUDY2_HH_SOURCE (howard | overt).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import study2_params as P
import trait_model as T

OUT = Path(__file__).resolve().parent
HH = os.environ.get("STUDY2_HH_SOURCE", "howard").lower()
SEEDS = list(range(2026, 2051))
FALLBACK = 10
MAX_MIN = 40.0


def one_replication(seed: int) -> list[dict]:
    gen = np.random.default_rng(seed)
    rows = []
    for ctx in T.CONTEXTS:
        pool = T.build_pool(ctx, gen)
        F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[T.PRIMARY], P.P_FAKE)
        theta, _, achieved, dist = T.calibrate(
            pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
        scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL)
        fit_sd_ratio = float(achieved["sd_ratio"])
        fit_d_es = float(achieved["d_shift_ES"])
        fit_delta_r_se = float(achieved["delta_r_SE"])
        fit_es_gap = float(T.es_gap(pool, scales))
        mu_f, b = T.calibrate_random(
            P.RHO_GC_BASE[ctx], P.TARGET_R_APPLICANT[ctx],
            P.SIGMA_INFL, P.P_FAKE)
        F_r, c_obs_r = T.apply_random_faking(
            pool, mu_f, b, P.SIGMA_INFL, P.P_FAKE)
        for sr in P.SRS:
            t = T.hire_stats(pool, F, scales["c_obs"], sr)
            r = T.hire_stats(pool, F_r, c_obs_r, sr)
            rows.append({
                "hh_source": HH,
                "seed": seed,
                "context": ctx,
                "selection_ratio": sr,
                "weighted_distance": dist,
                "m0_C": float(theta[0]),
                "m0_ES": float(theta[1]),
                "m_need": float(theta[2]),
                "m_skill": float(theta[3]),
                "achieved_d_shift": achieved["d_shift"],
                "achieved_r_gC": achieved["r_gC"],
                "achieved_sd_ratio": fit_sd_ratio,
                "achieved_d_shift_ES": fit_d_es,
                "achieved_delta_r_SE": fit_delta_r_se,
                "model_implied_delta_r_gES": fit_es_gap,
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


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "pct_hires_changed", "perf_loss_pct", "AIR_honest", "AIR_faked",
        "mean_H_faked_in", "mean_H_displaced", "H_gap",
        "rand_pct_hires_changed", "rand_perf_loss_pct",
        "rand_AIR_honest", "rand_AIR_faked",
        "rand_mean_H_faked_in", "rand_mean_H_displaced", "rand_H_gap",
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


def main() -> None:
    t0 = time.time()
    first = one_replication(SEEDS[0])
    per = time.time() - t0
    seeds = SEEDS
    projected = per * len(SEEDS) / 60
    print(f"HH={HH}: rep 1 took {per:.1f}s; projected {projected:.1f} min "
          f"for {len(SEEDS)}", flush=True)
    if projected > MAX_MIN:
        seeds = SEEDS[:FALLBACK]
        print(f"  projected > {MAX_MIN:.0f} min; dropping to {FALLBACK}",
              flush=True)
    rows = list(first)
    for s in seeds[1:]:
        rows.extend(one_replication(s))
        print(f"  seed {s} done", flush=True)
    detail = pd.DataFrame(rows)
    suffix = "" if HH == "howard" else f"_hh_{HH}"
    # Keep the published detail file unchanged; write the added fit columns separately.
    fit_cols = [
        "hh_source", "seed", "context", "selection_ratio",
        "achieved_sd_ratio", "achieved_d_shift_ES",
        "achieved_delta_r_SE", "model_implied_delta_r_gES",
    ]
    detail[fit_cols].to_csv(OUT / f"taskC_fit_quantities{suffix}.csv", index=False)
    detail.drop(columns=fit_cols[4:]).to_csv(
        OUT / f"taskC_replications_detail_rerun{suffix}.csv", index=False)
    summary = summarize(detail)
    summary.to_csv(OUT / f"taskC_replications_summary_rerun{suffix}.csv", index=False)
    print(f"done in {(time.time() - t0) / 60:.2f} min; n={len(seeds)}")
    print(summary[["context", "selection_ratio", "pct_hires_changed_mean",
                   "perf_loss_pct_mean", "H_gap_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
