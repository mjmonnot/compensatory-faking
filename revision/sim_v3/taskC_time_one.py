"""Time one six-target linear replication (3 contexts, both SRs, random benchmark)."""

import os
import time

os.environ.setdefault("STUDY2_HH_SOURCE", "howard")

import numpy as np

import study2_params as P
import trait_model as T


def one_context(seed: int, context: str) -> None:
    gen = np.random.default_rng(seed)
    pool = T.build_pool(context, gen)
    F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[T.PRIMARY], P.P_FAKE)
    theta, _, _, dist = T.calibrate(
        pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[context])
    scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL)
    mu_f, b = T.calibrate_random(
        P.RHO_GC_BASE[context], P.TARGET_R_APPLICANT[context],
        P.SIGMA_INFL, P.P_FAKE)
    F_r, c_obs_r = T.apply_random_faking(
        pool, mu_f, b, P.SIGMA_INFL, P.P_FAKE)
    for sr in P.SRS:
        T.hire_stats(pool, F, scales["c_obs"], sr)
        T.hire_stats(pool, F_r, c_obs_r, sr)
    print(f"  {context} dist={dist:.2f} theta={np.round(theta, 3)}")


def main() -> None:
    t0 = time.time()
    for i, ctx in enumerate(T.CONTEXTS):
        one_context(2026 + i, ctx)
    elapsed = time.time() - t0
    print(f"One replication (3 contexts) took {elapsed:.1f}s")
    print(f"Projected 25 x 2 HH sources: {elapsed * 25 * 2 / 60:.1f} min")
    print(f"Projected 10 x 2 HH sources: {elapsed * 10 * 2 / 60:.1f} min")


if __name__ == "__main__":
    main()
