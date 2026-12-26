"""Task B: closed-form composite values at four intercorrelations.

Formulas copied from 05_composite_simulation.py and 09_selection_simulation.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent

V_G, V_C = 0.31, 0.19
D_G, D_C = 0.79, -0.07
P_MIN = 1 / 6
W = 0.5

# Task B requested intercorrelations
R12S = (0.03, 0.01, -0.074, -0.27)
# Code values used in 09 CONTEXTS_A (Non-US stored as -.272)
R12_CODE = {
    0.03: 0.03,
    0.01: 0.01,
    -0.074: -0.074,
    -0.27: -0.272,
}

# v24 printed sentence (SR = .10)
V24_PERF = (0.61, 0.62, 0.65, 0.73)
V24_AIR = (0.38, 0.38, 0.36, 0.31)


def composite_params(r12: float, w: float = W) -> tuple[float, float]:
    """09_selection_simulation.composite_params (same as 05.composite)."""
    sd = np.sqrt(w**2 + (1 - w) ** 2 + 2 * w * (1 - w) * r12)
    validity = (w * V_G + (1 - w) * V_C) / sd
    d_comp = (w * D_G + (1 - w) * D_C) / sd
    return float(validity), float(d_comp)


def regression_R(r12: float) -> float:
    """05_composite_simulation.py: sqrt of r2_opt."""
    r2_opt = (V_G**2 + V_C**2 - 2 * V_G * V_C * r12) / (1 - r12**2)
    return float(np.sqrt(r2_opt))


def expected_performance(validity: float, sr: float) -> float:
    """09 Part A: validity * norm.pdf(cut) / sr, cut = norm.isf(sr)."""
    cut = stats.norm.isf(sr)
    return float(validity * stats.norm.pdf(cut) / sr)


def ai_ratio(d_comp: float, sr_total: float) -> float:
    """09_selection_simulation.ai_ratio."""
    f = lambda c: ((1 - P_MIN) * stats.norm.sf(c)
                   + P_MIN * stats.norm.sf(c + d_comp) - sr_total)
    c = brentq(f, -5, 5)
    return float(stats.norm.sf(c + d_comp) / stats.norm.sf(c))


def main() -> None:
    rows = []
    for r12 in R12S:
        validity, d_comp = composite_params(r12)
        R = regression_R(r12)
        r12_code = R12_CODE[r12]
        validity_code, d_comp_code = composite_params(r12_code)
        R_code = regression_R(r12_code)
        for sr in (0.10, 0.30):
            rows.append({
                "r12": r12,
                "r12_code_09": r12_code,
                "selection_ratio": sr,
                "equal_weight_composite_validity": validity,
                "regression_weighted_R": R,
                "composite_d": d_comp,
                "expected_hire_performance": expected_performance(validity, sr),
                "AI_ratio": ai_ratio(d_comp, sr),
                "equal_weight_composite_validity_code_r": validity_code,
                "regression_weighted_R_code_r": R_code,
                "composite_d_code_r": d_comp_code,
                "expected_hire_performance_code_r": expected_performance(
                    validity_code, sr),
                "AI_ratio_code_r": ai_ratio(d_comp_code, sr),
                "source_equal_weight_validity":
                    "09.composite_params / 05.composite",
                "source_regression_R": "05 r2_opt formula",
                "source_composite_d": "09.composite_params / 05.composite",
                "source_expected_performance":
                    "09 Part A: validity * norm.pdf(isf(sr)) / sr",
                "source_AI_ratio": "09.ai_ratio",
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "taskB_closed_form.csv", index=False)

    sr10 = df[df.selection_ratio == 0.10].reset_index(drop=True)
    print("SR=.10 requested r12 values:")
    print(sr10[["r12", "equal_weight_composite_validity",
                "regression_weighted_R", "composite_d",
                "expected_hire_performance", "AI_ratio"]].to_string(index=False))
    print("\nComparison with v24 printed SR=.10 values:")
    for i, r in sr10.iterrows():
        perf = r.expected_hire_performance
        air = r.AI_ratio
        perf_code = r.expected_hire_performance_code_r
        air_code = r.AI_ratio_code_r
        print(
            f"  r12={r.r12:+.3f}: perf={perf:.4f} (round2={perf:.2f}, "
            f"v24={V24_PERF[i]:.2f}); "
            f"AIR={air:.4f} (round2={air:.2f}, v24={V24_AIR[i]:.2f}); "
            f"code r={r.r12_code_09}: perf={perf_code:.4f} AIR={air_code:.4f}"
        )
    print("Saved taskB_closed_form.csv")


if __name__ == "__main__":
    main()
