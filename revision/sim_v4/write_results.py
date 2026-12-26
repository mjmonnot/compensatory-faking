"""Write sim_v4 RESULTS.md and the old-versus-new comparison CSV."""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
SIM3 = OUT.parent / "sim_v3"
MINUS = "\u2212"


def q(x, nd):
    return Decimal(repr(float(x))).quantize(Decimal(10) ** -nd, rounding=ROUND_HALF_UP)


def pct1(x):
    d = q(x, 1)
    return (MINUS if d < 0 else "") + f"{abs(d):.1f}"


def d2(x, nd=2):
    d = q(x, nd)
    return (MINUS if d < 0 else "") + f"{abs(d):.{nd}f}"


def r2(x, nd=2):
    d = q(x, nd)
    s = f"{abs(d):.{nd}f}"
    s = s[1:] if s.startswith("0") else s
    return (MINUS if d < 0 else "") + s


def md(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def scen(ctx):
    return {"US": "US", "Pooled": "All applicants", "Non-US": "Non-US"}[ctx]


def main() -> None:
    h = pd.read_csv(OUT / "primary_summary.csv")
    o = pd.read_csv(OUT / "primary_summary_hh_overt.csv")
    old = pd.read_csv(SIM3 / "taskC_table6_replication_means.csv")
    new = pd.read_csv(OUT / "taskC_table6_replication_means.csv")

    cmp_rows = []
    metrics = [
        ("pct_hires_changed", "Hires changed (%)"),
        ("perf_loss_pct", "Performance loss (%)"),
        ("AIR_honest", "AIR honest"),
        ("AIR_faked", "AIR faked"),
        ("H_gap", "H gap"),
    ]
    prefixes = [
        ("howard", "Trait-driven, HEXACO"),
        ("overt", "Trait-driven, overt"),
        ("rand_howard", "Random-faker, HEXACO"),
        ("rand_overt", "Random-faker, overt"),
    ]
    for _, nr in new.iterrows():
        orow = old[(old.context == nr.context) & ((old.selection_ratio - nr.selection_ratio).abs() < 1e-9)].iloc[0]
        for prefix, label in prefixes:
            for col, mlab in metrics:
                ov = float(orow[f"{prefix}_{col}_mean"])
                nv = float(nr[f"{prefix}_{col}_mean"])
                cmp_rows.append({
                    "model": label,
                    "context": nr.context,
                    "selection_ratio": nr.selection_ratio,
                    "outcome": mlab,
                    "old_mean": ov,
                    "new_mean": nv,
                    "difference": nv - ov,
                })
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(OUT / "old_vs_new_primary.csv", index=False)

    lines = []
    lines.append("# Study 2 rerun with published inputs (sim_v4)")
    lines.append("")
    lines.append("Seeds 2026–2050. Each pool had 200,000 applicants. The honest-score correlation matrices were positive definite in all three scenarios for both honesty-humility sources before any pool was drawn.")
    lines.append("")
    lines.append("## Smallest eigenvalues")
    lines.append("")
    lines.append((OUT / "pd_check.txt").read_text(encoding="utf-8").strip())
    lines.append("")
    lines.append("## Pool counts")
    lines.append("")
    lines.append(md(
        ["Analysis", "Pools", "Seeds"],
        [
            ["Primary conditions, both honesty-humility sources, both models", "25", "2026–2050"],
            ["Observed Conscientiousness validity, trait-driven model", "25", "2026–2050"],
            ["Validity grid, trait-driven model", "5", "2026–2030"],
            ["Censored form, both honesty-humility sources", "25", "2026–2050"],
            ["Freed-skill form, both honesty-humility sources", "25", "2026–2050"],
            ["Who fakes: field, field with nonsignificant correlations set to zero, laboratory", "25", "2026–2050"],
            ["Prevalence sweep of the trait-driven model", "25", "2026–2050"],
            ["Social-desirability model", "25", "2026–2050"],
            ["Noise SD and need-weight sensitivity", "5", "2026–2030"],
        ],
    ))
    lines.append("")
    lines.append("One primary replication took 8.2 s. One censored replication took 29.3 s, and 25 pools took 12.2 min before parallel load, so 25 pools were used. The same rule was applied to the other forms and sensitivity sets.")
    lines.append("")
    lines.append("## Analyses left unchanged")
    lines.append("")
    lines.append("`sim_sensitivity/model.py` draws only GMA and Conscientiousness. It uses validities .31 and .19, Black–White differences 0.79 and −0.07, minority proportion 1/6, and the scenario Conscientiousness–GMA correlations. It does not import the self-esteem, Emotional Stability, Agreeableness, honesty-humility, or social-desirability inputs that changed. `sim_sensitivity/run_tasks_1_to_3.py` imports only those two-trait constants. `sim_v3/taskA_run.py` uses `sim_v3/model.py`, which has the same two-trait constants. `sim_v3/taskB_closed_form.py` uses V_G, V_C, D_G, D_C, and P_MIN only. Those files were left as they are.")
    lines.append("")
    rand = cmp[cmp.model.str.startswith("Random-faker")]
    def mx(outcome):
        return float(rand.loc[rand.outcome == outcome, "difference"].abs().max())
    lines.append(
        "The six-trait random-faker benchmark uses the same pools as the trait-driven model. "
        "Its calibration uses only the Conscientiousness–GMA targets, but the realized GMA, "
        "Conscientiousness, and honesty-humility draws change when the correlation matrix changes. "
        f"Across both honesty-humility sources, random-faker means moved by at most "
        f"{mx('Hires changed (%)'):.3f} percentage points for hires changed, "
        f"{mx('Performance loss (%)'):.3f} percentage points for performance loss, "
        f"{max(mx('AIR honest'), mx('AIR faked')):.4f} for the adverse impact ratio, and "
        f"{mx('H gap'):.4f} for the honesty-humility difference."
    )
    lines.append("")

    def outcome_table(df, rand=False):
        rows = []
        p = "rand_" if rand else ""
        for _, rec in df.iterrows():
            rows.append([
                scen(rec.context), r2(rec.selection_ratio),
                pct1(rec[f"{p}pct_hires_changed_mean"]),
                pct1(rec[f"{p}perf_loss_pct_mean"]),
                r2(rec[f"{p}AIR_honest_mean"]),
                r2(rec[f"{p}AIR_faked_mean"]),
                d2(rec[f"{p}H_gap_mean"]),
            ])
        return md(
            ["Scenario", "Selection ratio", "Hires changed (%)", "Performance loss (%)",
             "AIR honest", "AIR faked", "H gap"],
            rows,
        )

    lines.append("## Primary outcomes, HEXACO")
    lines.append("")
    lines.append("Trait-driven model:")
    lines.append("")
    lines.append(outcome_table(h, False))
    lines.append("")
    lines.append("Random-faker model on the same pools:")
    lines.append("")
    lines.append(outcome_table(h, True))
    lines.append("")
    lines.append("## Primary outcomes, overt integrity-test correlations")
    lines.append("")
    lines.append("Trait-driven model:")
    lines.append("")
    lines.append(outcome_table(o, False))
    lines.append("")
    lines.append("Random-faker model on the same pools:")
    lines.append("")
    lines.append(outcome_table(o, True))
    lines.append("")
    lines.append("## Fitted values, HEXACO linear form, 25-pool means")
    lines.append("")
    rows = []
    for ctx in ("US", "Pooled", "Non-US"):
        rec = h[(h.context == ctx) & ((h.selection_ratio - 0.10).abs() < 1e-9)].iloc[0]
        rows.append([
            scen(ctx), d2(rec.achieved_d_shift_mean), d2(rec.achieved_d_shift_ES_mean),
            r2(rec.achieved_r_gC_mean), r2(rec.achieved_delta_r_SE_mean),
            d2(rec.achieved_sd_ratio_mean), r2(rec.model_implied_delta_r_gES_mean),
            r2(rec.corr_y_C_obs_mean), d2(rec.rand_sd_ratio_mean),
        ])
    lines.append(md(
        ["Scenario", "C d", "ES d", "Applicant C–GMA r", "SE–GMA difference",
         "SD ratio", "ES–GMA difference", "r(y, C obs)", "Random-faker SD ratio"],
        rows,
    ))
    lines.append("")
    lines.append("## Old versus new primary outcomes")
    lines.append("")
    lines.append("Differences are new mean minus old mean. Full precision is in `old_vs_new_primary.csv`.")
    lines.append("")
    rows = []
    for _, rec in cmp.iterrows():
        rows.append([
            rec.model, scen(rec.context), r2(rec.selection_ratio), rec.outcome,
            f"{rec.old_mean:.4f}", f"{rec.new_mean:.4f}", f"{rec.difference:.4f}",
        ])
    lines.append(md(
        ["Model", "Scenario", "Selection ratio", "Outcome", "Old mean", "New mean", "Difference"],
        rows,
    ))
    lines.append("")

    fh = pd.read_csv(OUT / "forms_detail.csv")
    fo = pd.read_csv(OUT / "forms_detail_hh_overt.csv")
    lines.append("## Functional forms, 25-pool means")
    lines.append("")
    rows = []
    for src, df, lab in (("HEXACO", fh, "HEXACO"), ("overt", fo, "Overt")):
        for form in ("censored", "free_skill"):
            for ctx in ("US", "Pooled", "Non-US"):
                for sr in (0.10, 0.30):
                    sub = df[(df.form == form) & (df.context == ctx) & ((df.selection_ratio - sr).abs() < 1e-9)]
                    rows.append([
                        lab, scen(ctx), form, r2(sr),
                        pct1(sub.pct_hires_changed.mean()), pct1(sub.perf_loss_pct.mean()),
                        r2(sub.AIR_honest.mean()), r2(sub.AIR_faked.mean()), d2(sub.H_gap.mean()),
                        d2(sub.achieved_sd_ratio.mean()),
                    ])
    lines.append(md(
        ["Source", "Scenario", "Form", "Selection ratio", "Hires changed (%)",
         "Performance loss (%)", "AIR honest", "AIR faked", "H gap", "SD ratio"],
        rows,
    ))
    lines.append("")

    who = pd.read_csv(OUT / "who_detail.csv")
    lines.append("## Who fakes, 25-pool means")
    lines.append("")
    rows = []
    for ctx in ("US", "Pooled", "Non-US"):
        for pset in ("field_ns0", "field", "lab"):
            a = who[(who.context == ctx) & (who.param_set == pset) & ((who.selection_ratio - 0.10).abs() < 1e-9)]
            b = who[(who.context == ctx) & (who.param_set == pset) & ((who.selection_ratio - 0.30).abs() < 1e-9)]
            rows.append([
                scen(ctx), pset, d2(a.weighted_distance.mean()),
                pct1(a.pct_hires_changed.mean()), pct1(b.pct_hires_changed.mean()),
                pct1(a.perf_loss_pct.mean()), pct1(b.perf_loss_pct.mean()),
            ])
    lines.append(md(
        ["Scenario", "Estimates", "Weighted distance", "Hires changed, SR .10 (%)",
         "Hires changed, SR .30 (%)", "Loss, SR .10 (%)", "Loss, SR .30 (%)"],
        rows,
    ))
    lines.append("")

    prev = pd.read_csv(OUT / "prevalence_detail.csv")
    lines.append("## Prevalence sweep, trait-driven model, 25-pool means")
    lines.append("")
    rows = []
    for ctx in ("US", "Pooled", "Non-US"):
        for sr in (0.10, 0.30):
            cells = [scen(ctx), r2(sr)]
            for p in (0.20, 0.30, 0.40, 0.50):
                sub = prev[(prev.context == ctx) & ((prev.p_fake - p).abs() < 1e-9)
                           & ((prev.selection_ratio - sr).abs() < 1e-9)]
                cells.append(pct1(sub.pct_hires_changed.mean()))
            for p in (0.20, 0.30, 0.40, 0.50):
                sub = prev[(prev.context == ctx) & ((prev.p_fake - p).abs() < 1e-9)
                           & ((prev.selection_ratio - sr).abs() < 1e-9)]
                cells.append(pct1(sub.perf_loss_pct.mean()))
            rows.append(cells)
    lines.append(md(
        ["Scenario", "Selection ratio", "Hires .20", "Hires .30", "Hires .40", "Hires .50",
         "Loss .20", "Loss .30", "Loss .40", "Loss .50"],
        rows,
    ))
    lines.append("")

    des = pd.read_csv(OUT / "desirability_detail.csv")
    lines.append("## Social-desirability model, 25-pool mean weighted distances")
    lines.append("")
    rows = []
    for pset in ("field", "field_ns0", "lab"):
        cells = [pset]
        for col in ("weighted_distance_T", "weighted_distance_D"):
            for ctx in ("US", "Pooled", "Non-US"):
                sub = des[(des.param_set == pset) & (des.context == ctx)]
                cells.append(d2(sub[col].mean()))
        rows.append(cells)
    lines.append(md(
        ["Estimates", "Trait US", "Trait all", "Trait non-US",
         "Desirability US", "Desirability all", "Desirability non-US"],
        rows,
    ))
    lines.append("")

    td = pd.read_csv(OUT / "taskD_ranges.csv")
    lines.append("## Validity grid, trait-driven model, 5 pools")
    lines.append("")
    rows = []
    for _, rec in td.iterrows():
        rows.append([
            scen(rec.context), r2(rec.selection_ratio),
            pct1(rec.perf_loss_pct_min), pct1(rec.perf_loss_pct_max),
            pct1(rec.pct_hires_changed_mean),
            "yes" if rec.hires_changed_invariant and rec.AIR_honest_invariant
            and rec.AIR_faked_invariant and rec.H_gap_invariant else "no",
            "yes" if rec.any_cell_negative_loss else "no",
        ])
    lines.append(md(
        ["Scenario", "Selection ratio", "Loss min (%)", "Loss max (%)",
         "Hires changed (%)", "Selection outcomes invariant", "Any negative loss"],
        rows,
    ))
    lines.append("")

    sens = pd.read_csv(OUT / "sensitivity_detail.csv")
    lines.append("## Sensitivity to the noise SD and the need weights, 5 pools")
    lines.append("")
    rows = []
    for setting in ("noise_sd_0.25", "noise_sd_1.00", "need_0.75_0.25", "need_0.25_0.75"):
        for ctx in ("US", "Pooled", "Non-US"):
            for sr in (0.10, 0.30):
                sub = sens[(sens.setting == setting) & (sens.context == ctx)
                           & ((sens.selection_ratio - sr).abs() < 1e-9)]
                rows.append([
                    setting, scen(ctx), r2(sr),
                    pct1(sub.pct_hires_changed.mean()), pct1(sub.perf_loss_pct.mean()),
                    r2(sub.AIR_honest.mean()), r2(sub.AIR_faked.mean()), d2(sub.H_gap.mean()),
                ])
    lines.append(md(
        ["Setting", "Scenario", "Selection ratio", "Hires changed (%)",
         "Performance loss (%)", "AIR honest", "AIR faked", "H gap"],
        rows,
    ))
    lines.append("")
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote RESULTS.md", len(cmp), "comparison rows")


if __name__ == "__main__":
    main()
