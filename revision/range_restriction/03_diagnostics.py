"""Follow-up checks: Monte Carlo discrepancy cell, Task 2 extrema, Case II bounds."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent
P = Path(__file__).resolve().parents[2]  # repository root
SAMPLE_FILE = P / "data" / "range_restriction" / "task3_conscientiousness_incumbent_corrected_samples.csv"
sys.path.insert(0, str(OUT))
from importlib.machinery import SourceFileLoader

mod = SourceFileLoader(
    "rr_analysis", str(OUT / "02_range_restriction_analysis.py")
).load_module()


def mc_with_theoretical_cutoff(n: int, seed: int, rho: float, sr: float) -> dict:
    rng = np.random.default_rng(seed)
    g, c = mod.draw_bivariate(rng, n, rho)
    s = g - c
    sd_s = np.sqrt(2.0 - 2.0 * rho)
    cutoff = sd_s * stats.norm.ppf(1.0 - sr)
    mask = s >= cutoff
    g_s, c_s = g[mask], c[mask]
    r_mc = float(np.corrcoef(g_s, c_s)[0, 1])
    ug = float(np.std(g_s, ddof=0) / np.std(g, ddof=0))
    uc = float(np.std(c_s, ddof=0) / np.std(c, ddof=0))
    closed = mod.scenario_selected(
        {"scenario": "e_difference_g_minus_C", "kind": "bivariate", "wg": 1.0, "wc": -1.0},
        rho,
        sr,
    )
    return {
        "n": n,
        "seed": seed,
        "n_selected": int(mask.sum()),
        "sr_emp": float(mask.mean()),
        "r_closed": closed["r_selected"],
        "r_mc": r_mc,
        "r_absdiff": abs(r_mc - closed["r_selected"]),
        "u_g_closed": closed["u_g"],
        "u_g_mc": ug,
        "u_C_closed": closed["u_C"],
        "u_C_mc": uc,
    }


def main() -> None:
    print("=== Recheck discrepant MC cell with theoretical cutoff ===")
    rows = []
    for n, seed in [(2_000_000, 20261224), (2_000_000, 1), (8_000_000, 20261224)]:
        row = mc_with_theoretical_cutoff(n, seed, -0.10, 0.05)
        rows.append(row)
        print(row)

    # Original method (sample quantile) with a second seed and larger n.
    print("\n=== Original quantile rule, extra seeds / n ===")
    sc = {"scenario": "e_difference_g_minus_C", "kind": "bivariate", "wg": 1.0, "wc": -1.0}
    for n, seed in [(2_000_000, 1), (8_000_000, 20261224)]:
        rng = np.random.default_rng(seed)
        # temporarily override N_MC
        old = mod.N_MC
        mod.N_MC = n
        row = mod.monte_carlo_cell(sc, -0.10, 0.05, rng)
        mod.N_MC = old
        print(
            {
                "n": n,
                "seed": seed,
                "n_selected": row["n_selected"],
                "r_closed": row["r_closed"],
                "r_mc": row["r_mc"],
                "r_absdiff": row["r_absdiff"],
                "u_g_absdiff": row["u_g_absdiff"],
                "u_C_absdiff": row["u_C_absdiff"],
            }
        )

    t2 = pd.read_csv(OUT / "task2_inversion_contrasts.csv")
    overall = t2[t2.region == "overall"].copy()
    overall["abs_corr"] = overall.contrast_corrected.abs()
    print("\n=== Task 2 overall: closest corrected contrast to zero ===")
    print(
        overall.nsmallest(8, "abs_corr")[
            [
                "scenario",
                "SR",
                "rho_unrestricted",
                "contrast_uncorrected",
                "contrast_corrected",
                "magnitude_change",
            ]
        ].to_string(index=False)
    )
    print("\nOverall magnitude_change counts:")
    print(overall.magnitude_change.value_counts().to_string())
    print("invert_ok all:", bool(t2.invert_ok.all()))
    print("notes other than ok:")
    print(t2.loc[t2.invert_note != "ok", "invert_note"].value_counts().to_string())
    print("monotonic all:", bool(t2.monotonic.all()))

    print("\n=== Task 2: any overall contrast smaller in magnitude? ===")
    small = overall[overall.magnitude_change != "larger"]
    print("none" if len(small) == 0 else small.to_string(index=False))

    print("\n=== non-US / US magnitude_change not larger ===")
    other = t2[(t2.region != "overall") & (t2.magnitude_change != "larger")]
    print(
        other[
            [
                "scenario",
                "SR",
                "region",
                "contrast_uncorrected",
                "contrast_corrected",
                "magnitude_change",
                "magnitude_delta",
            ]
        ].to_string(index=False)
        if len(other)
        else "none"
    )

    samples = pd.read_csv(SAMPLE_FILE)
    print("\n=== Case II |r_c| max by u (C incumbents) ===")
    print(samples.groupby("u").r_corrected.apply(lambda s: s.abs().max()).to_string())
    print("any |r_c|>=1:", bool((samples.r_corrected.abs() >= 1).any()))
    print("min A", samples.A.min(), "max A", samples.A.max())

    t1 = pd.read_csv(OUT / "task1_closed_form.csv")
    print("\n=== Task 1: selected r range by scenario ===")
    g = t1.groupby("scenario").r_selected.agg(["min", "max"])
    print(g.to_string())
    print("\nDirect g vs direct C max abs diff in r_selected:")
    a = t1[t1.scenario == "a_direct_g"][["rho", "SR", "r_selected"]].rename(
        columns={"r_selected": "rg"}
    )
    b = t1[t1.scenario == "b_direct_C"][["rho", "SR", "r_selected"]].rename(
        columns={"r_selected": "rc"}
    )
    m = a.merge(b, on=["rho", "SR"])
    print(float((m.rg - m.rc).abs().max()))

    pd.DataFrame(rows).to_csv(OUT / "task1_mc_recheck_difference_sr05.csv", index=False)


if __name__ == "__main__":
    main()
