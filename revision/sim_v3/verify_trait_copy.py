"""Confirm the copied six-target model reproduces published seed-2026 fits."""
import os
os.environ["STUDY2_HH_SOURCE"] = "howard"

import numpy as np
import study2_params as P
import trait_model as T

def build_pool_16(context, gen, n_pool=P.N_POOL):
    """Exact model-16 draw order, no extra CRNs."""
    R = T.trait_corr(context)
    minority = gen.random(n_pool) < P.P_MIN
    z = gen.multivariate_normal(np.zeros(6), R, size=n_pool)
    z[minority] -= np.array([P.D_G, P.D_C, P.D_ES, P.D_A, P.D_H, P.D_SE])
    g, c, es, a, h, se = z.T
    eps_y = gen.normal(0, 1, n_pool)
    b_h, sd_h = T.perf_coefs(R, include_h=True)
    b_n, sd_n = T.perf_coefs(R, include_h=False)
    y_h = b_h[0] * g + b_h[1] * c + b_h[2] * h + sd_h * eps_y
    y_n = b_n[0] * g + b_n[1] * c + sd_n * eps_y
    return {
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

PUB = {
    "US": (6.20, 34.87, 10.373),
    "Pooled": (4.95, 28.825, 7.931),
    "Non-US": (4.90, 20.01, 9.779),
}

def main():
    gen = np.random.default_rng(P.SEED)
    ok = True
    for ctx in T.CONTEXTS:
        pool = build_pool_16(ctx, gen)
        F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[T.PRIMARY], P.P_FAKE)
        theta, _, _, dist = T.calibrate(pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
        scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL)
        s = T.hire_stats(pool, F, scales["c_obs"], 0.10)
        pub_d, pub_c, pub_l = PUB[ctx]
        print(f"{ctx}: dist {dist:.2f} (pub {pub_d:.2f}); "
              f"chg {s['pct_hires_changed']:.3f} (pub {pub_c}); "
              f"loss {s['perf_loss_pct']:.3f} (pub {pub_l})")
        if abs(round(dist, 2) - pub_d) > 1e-9:
            ok = False
        if abs(round(s["pct_hires_changed"], 3) - pub_c) > 1e-9:
            ok = False
        if abs(round(s["perf_loss_pct"], 3) - pub_l) > 1e-9:
            ok = False
    print("MATCH" if ok else "MISMATCH")

if __name__ == "__main__":
    main()
