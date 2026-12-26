"""Reproduce published bare-bones applicant and incumbent means.

Stop condition: Conscientiousness must give applicant mean r = -.074 (k=20,
N=20,757) and incumbent mean r = +.032 (k=71, N=18,242) at three decimals.
US vs non-US coding copies 08_moderator_scrub.py: US iff country ==
"United States of America".
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
P = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(HERE))
from meta_functions import bare_bones, subgroup_contrast  # noqa: E402
from prepare_from_original import prepare_from_original  # noqa: E402

OUT = HERE

TRAITS = [
    "Neuroticism",
    "Extraversion",
    "Openness",
    "Agreeableness",
    "Conscientiousness",
]
APP = "High stakes (applicants)"
INC = "Low stakes (incumbents)"


def us_flag(country: pd.Series) -> pd.Series:
    return country.eq("United States of America")


def main() -> None:
    df = prepare_from_original()
    df["region"] = us_flag(df["country"]).map({True: "US", False: "non-US"})

    rows = []
    for trait in TRAITS:
        for group, stakes in [("applicant", APP), ("incumbent", INC)]:
            d = df[(df.trait == trait) & (df.stakes == stakes)]
            bb = bare_bones(d.r.values, d.N.values)
            rows.append(
                {
                    "trait": trait,
                    "group": group,
                    "region": "all",
                    "k": bb.k,
                    "N": bb.total_n,
                    "mean_r": bb.mean_r,
                    "se_mean": bb.se_mean,
                    "ci_lo": bb.ci_lo,
                    "ci_hi": bb.ci_hi,
                }
            )
        for region in ["US", "non-US"]:
            for group, stakes in [("applicant", APP), ("incumbent", INC)]:
                d = df[
                    (df.trait == trait)
                    & (df.stakes == stakes)
                    & (df.region == region)
                ]
                if len(d) < 3:
                    continue
                bb = bare_bones(d.r.values, d.N.values)
                rows.append(
                    {
                        "trait": trait,
                        "group": group,
                        "region": region,
                        "k": bb.k,
                        "N": bb.total_n,
                        "mean_r": bb.mean_r,
                        "se_mean": bb.se_mean,
                        "ci_lo": bb.ci_lo,
                        "ci_hi": bb.ci_hi,
                    }
                )

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "reproduction_bare_bones.csv", index=False)

    c_app = out[
        (out.trait == "Conscientiousness")
        & (out.group == "applicant")
        & (out.region == "all")
    ].iloc[0]
    c_inc = out[
        (out.trait == "Conscientiousness")
        & (out.group == "incumbent")
        & (out.region == "all")
    ].iloc[0]

    app_ok = (
        round(c_app.mean_r, 3) == -0.074
        and int(c_app.k) == 20
        and int(round(c_app.N)) == 20757
    )
    inc_ok = (
        round(c_inc.mean_r, 3) == 0.032
        and int(c_inc.k) == 71
        and int(round(c_inc.N)) == 18242
    )

    d_app = df[(df.trait == "Conscientiousness") & (df.stakes == APP)]
    d_inc = df[(df.trait == "Conscientiousness") & (df.stakes == INC)]
    bb_a = bare_bones(d_app.r.values, d_app.N.values)
    bb_i = bare_bones(d_inc.r.values, d_inc.N.values)
    diff, z, p = subgroup_contrast(bb_a, bb_i)

    print("=== Reproduction check: Conscientiousness ===")
    print(
        f"applicants: k={int(c_app.k)} N={c_app.N:.0f} mean_r={c_app.mean_r:.6f} "
        f"rounded={c_app.mean_r:.3f} CI=[{c_app.ci_lo:.3f}, {c_app.ci_hi:.3f}]"
    )
    print(
        f"incumbents: k={int(c_inc.k)} N={c_inc.N:.0f} mean_r={c_inc.mean_r:.6f} "
        f"rounded={c_inc.mean_r:.3f} CI=[{c_inc.ci_lo:.3f}, {c_inc.ci_hi:.3f}]"
    )
    print(f"contrast={diff:.6f} z={z:.4f} p={p:.6f}")
    print(f"PASS applicants: {app_ok}")
    print(f"PASS incumbents: {inc_ok}")

    print("\n=== Region Conscientiousness ===")
    for region in ["US", "non-US"]:
        a = out[
            (out.trait == "Conscientiousness")
            & (out.group == "applicant")
            & (out.region == region)
        ].iloc[0]
        i = out[
            (out.trait == "Conscientiousness")
            & (out.group == "incumbent")
            & (out.region == region)
        ].iloc[0]
        print(
            f"{region}: app {a.mean_r:.6f} (k={int(a.k)}, N={a.N:.0f}) "
            f"inc {i.mean_r:.6f} (k={int(i.k)}, N={i.N:.0f})"
        )

    print("\n=== All traits applicant vs incumbent ===")
    print(out[out.region == "all"].to_string(index=False))

    if not (app_ok and inc_ok):
        raise SystemExit("REPRODUCTION FAILED: Conscientiousness means do not match published values.")
    print("\nREPRODUCTION PASSED")


if __name__ == "__main__":
    main()
