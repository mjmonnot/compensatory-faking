"""Print key tables used in RESULTS.md."""

from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent

t1 = pd.read_csv(OUT / "task1_closed_form.csv")
t2 = pd.read_csv(OUT / "task2_inversion_contrasts.csv")
t3 = pd.read_csv(OUT / "task3_caseII_meta.csv")
tmc = pd.read_csv(OUT / "task1_monte_carlo_checks.csv")

print("=== Task 1 selected r at rho in {-0.05, 0.03}, SR in {0.10, 0.30, 0.50} ===")
sub = t1[t1.rho.isin([-0.05, 0.03]) & t1.SR.isin([0.10, 0.30, 0.50])]
print(
    sub.pivot_table(
        index=["scenario", "rho"], columns="SR", values="r_selected"
    ).to_string(float_format=lambda x: f"{x:.4f}")
)

print("\n=== Task 1 u_g, u_C at rho=0.03 SR=0.10 ===")
print(
    t1[(t1.rho == 0.03) & (t1.SR == 0.10)][
        ["scenario", "r_selected", "u_g", "u_C"]
    ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
)

print("\n=== Task 2 key contrasts SR .10 .30 .50 ===")
key = t2[t2.SR.isin([0.10, 0.30, 0.50])]
for region in ["overall", "US", "non-US"]:
    print(f"\n-- {region} --")
    d = key[key.region == region]
    wide = d.pivot(index="scenario", columns="SR", values="contrast_corrected")
    print(wide.to_string(float_format=lambda x: f"{x:.4f}"))
    print("unrestricted rho:")
    wide_r = d.pivot(index="scenario", columns="SR", values="rho_unrestricted")
    print(wide_r.to_string(float_format=lambda x: f"{x:.4f}"))

print("\n=== Task 2 US difference-score all SR ===")
print(
    t2[(t2.scenario == "e_difference_g_minus_C")][
        [
            "SR",
            "region",
            "rho_unrestricted",
            "contrast_corrected",
            "magnitude_change",
            "magnitude_delta",
        ]
    ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
)

print("\n=== Task 3 all traits all u ===")
print(
    t3[t3.region == "all"][
        [
            "trait",
            "u",
            "mean_r_incumbent_corrected",
            "ci_lo_incumbent",
            "ci_hi_incumbent",
            "contrast",
            "ci_lo_contrast",
            "ci_hi_contrast",
            "z",
            "p",
        ]
    ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
)

print("\n=== MC max abs diffs ===")
print("max r", tmc.r_absdiff.max(), "max ug", tmc.u_g_absdiff.max(), "max uc", tmc.u_C_absdiff.max())
