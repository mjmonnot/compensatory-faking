"""Task 0: reproduce the six primary Monte Carlo rows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from model import CONTEXTS_MC, PUBLISHED_PRIMARY, simulate_calibrated

OUT = Path(__file__).resolve().parent
# Independent seeds, one per primary condition. Recorded in seeds.json.
TASK0_SEEDS = {
    ("US", 0.10): 10001,
    ("US", 0.30): 10002,
    ("Pooled", 0.10): 10003,
    ("Pooled", 0.30): 10004,
    ("Non-US", 0.10): 10005,
    ("Non-US", 0.30): 10006,
}

TOL_HIRES = 0.5
TOL_PERF = 1.5
TOL_AI = 0.03


def main():
    rows = []
    agree = True
    for pub in PUBLISHED_PRIMARY:
        ctx = pub["context"]
        sr = pub["selection_ratio"]
        seed = TASK0_SEEDS[(ctx, sr)]
        rng = np.random.default_rng(seed)
        sim = simulate_calibrated(rng, ctx, sr)
        d_hires = sim["pct_hires_changed"] - pub["pct_hires_changed"]
        d_perf = sim["perf_loss_pct"] - pub["perf_loss_pct"]
        d_ai_h = sim["AI_ratio_honest"] - pub["AI_ratio_honest"]
        d_ai_f = sim["AI_ratio_faked"] - pub["AI_ratio_faked"]
        ok = (
            abs(d_hires) <= TOL_HIRES
            and abs(d_perf) <= TOL_PERF
            and abs(d_ai_h) <= TOL_AI
            and abs(d_ai_f) <= TOL_AI
        )
        agree = agree and ok
        rows.append({
            "context": ctx,
            "selection_ratio": sr,
            "seed": seed,
            "pub_pct_hires_changed": pub["pct_hires_changed"],
            "rep_pct_hires_changed": round(sim["pct_hires_changed"], 1),
            "diff_pct_hires_changed": round(d_hires, 3),
            "pub_perf_loss_pct": pub["perf_loss_pct"],
            "rep_perf_loss_pct": round(sim["perf_loss_pct"], 1),
            "diff_perf_loss_pct": round(d_perf, 3),
            "pub_AI_ratio_honest": pub["AI_ratio_honest"],
            "rep_AI_ratio_honest": round(sim["AI_ratio_honest"], 3),
            "diff_AI_ratio_honest": round(d_ai_h, 4),
            "pub_AI_ratio_faked": pub["AI_ratio_faked"],
            "rep_AI_ratio_faked": round(sim["AI_ratio_faked"], 3),
            "diff_AI_ratio_faked": round(d_ai_f, 4),
            "pub_perf_honest": pub["perf_honest"],
            "rep_perf_honest": round(sim["perf_honest"], 3),
            "pub_perf_faked": pub["perf_faked"],
            "rep_perf_faked": round(sim["perf_faked"], 3),
            "pub_mu_f": pub["mu_f"],
            "rep_mu_f": round(sim["mu_f"], 3),
            "pub_g_slope_b": pub["g_slope_b"],
            "rep_g_slope_b": round(sim["g_slope_b"], 3),
            "pub_achieved_r_gC": pub["achieved_r_gC"],
            "rep_achieved_r_gC": round(sim["achieved_r_gC"], 3),
            "pub_achieved_d_shift": pub["achieved_d_shift"],
            "rep_achieved_d_shift": round(sim["achieved_d_shift"], 3),
            "within_tolerance": ok,
            "corr_y_C_true": round(sim["corr_y_C_true"], 4),
            "corr_y_C_obs": round(sim["corr_y_C_obs"], 4),
            "corr_y_g": round(sim["corr_y_g"], 4),
        })
        print(
            f"{ctx} SR={sr:.2f} seed={seed}: "
            f"hires {sim['pct_hires_changed']:.2f} vs {pub['pct_hires_changed']}; "
            f"loss {sim['perf_loss_pct']:.2f} vs {pub['perf_loss_pct']}; "
            f"AI_h {sim['AI_ratio_honest']:.3f} vs {pub['AI_ratio_honest']}; "
            f"AI_f {sim['AI_ratio_faked']:.3f} vs {pub['AI_ratio_faked']}; "
            f"ok={ok}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "task0_reproduction.csv", index=False)
    summary = {
        "all_within_tolerance": bool(agree),
        "tolerances": {
            "pct_hires_changed_pp": TOL_HIRES,
            "perf_loss_pct_points": TOL_PERF,
            "AI_ratio": TOL_AI,
        },
        "seeds": {f"{k[0]}_SR{k[1]}": v for k, v in TASK0_SEEDS.items()},
        "contexts": {k: {"rho0": v[0], "target_r": v[1]} for k, v in CONTEXTS_MC.items()},
        "n_pool": 200000,
        "p_fake": 0.40,
        "sigma": 0.50,
        "V_G": 0.31,
        "V_C": 0.19,
    }
    (OUT / "task0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ALL_WITHIN_TOLERANCE" if agree else "REPRODUCTION_FAILED")
    return 0 if agree else 1


if __name__ == "__main__":
    raise SystemExit(main())
