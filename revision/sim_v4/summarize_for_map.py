"""Print rounded Study 2 quantities needed for the A_v4 number map."""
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


def d2(x):
    d = q(x, 2)
    return (MINUS if d < 0 else "") + f"{abs(d):.2f}"


def r2(x, nd=2):
    d = q(x, nd)
    s = f"{abs(d):.{nd}f}"
    s = s[1:] if s.startswith("0") else s
    return (MINUS if d < 0 else "") + s


def main() -> None:
    h = pd.read_csv(OUT / "primary_summary.csv")
    o = pd.read_csv(OUT / "primary_summary_hh_overt.csv")
    old = pd.read_csv(SIM3 / "taskC_table6_replication_means.csv")
    det = pd.read_csv(OUT / "primary_detail.csv")
    print("=== TABLE 3 / primary HEXACO ===")
    for _, rec in h.iterrows():
        print(
            rec.context, rec.selection_ratio,
            "T", pct1(rec.pct_hires_changed_mean), pct1(rec.perf_loss_pct_mean),
            r2(rec.AIR_honest_mean), r2(rec.AIR_faked_mean), d2(rec.H_gap_mean),
            "R", pct1(rec.rand_pct_hires_changed_mean), pct1(rec.rand_perf_loss_pct_mean),
            r2(rec.rand_AIR_honest_mean), r2(rec.rand_AIR_faked_mean), d2(rec.rand_H_gap_mean),
        )
    print("=== fit ===")
    for ctx in ("US", "Pooled", "Non-US"):
        rec = h[(h.context == ctx) & ((h.selection_ratio - 0.10).abs() < 1e-9)].iloc[0]
        print(
            ctx,
            "dC", d2(rec.achieved_d_shift_mean),
            "dES", d2(rec.achieved_d_shift_ES_mean),
            "r", r2(rec.achieved_r_gC_mean),
            "sd", d2(rec.achieved_sd_ratio_mean),
            "corr", r2(rec.corr_y_C_obs_mean),
            "esgap", r2(rec.model_implied_delta_r_gES_mean),
            "rand_sd", d2(rec.rand_sd_ratio_mean),
        )
    print("=== MCSE maxima HEXACO both models ===")
    for col in (
        "pct_hires_changed_mcse", "perf_loss_pct_mcse", "AIR_honest_mcse",
        "AIR_faked_mcse", "H_gap_mcse", "rand_pct_hires_changed_mcse",
        "rand_perf_loss_pct_mcse", "rand_H_gap_mcse",
    ):
        print(col, float(h[col].max()), float(o[col].max()))
    print("=== AIR change trait ===")
    h = h.copy()
    h["air_chg"] = (h.AIR_faked_mean - h.AIR_honest_mean).abs()
    print(h[["context", "selection_ratio", "air_chg"]].to_string(index=False))
    print("max", float(h.air_chg.max()))
    print("=== old vs new primary means ===")
    new = pd.read_csv(OUT / "taskC_table6_replication_means.csv")
    metrics = [
        "pct_hires_changed", "perf_loss_pct", "AIR_honest", "AIR_faked", "H_gap",
    ]
    prefixes = ["howard", "overt", "rand_howard", "rand_overt"]
    for _, nr in new.iterrows():
        orow = old[(old.context == nr.context) & ((old.selection_ratio - nr.selection_ratio).abs() < 1e-9)].iloc[0]
        bits = [nr.context, f"{nr.selection_ratio:.2f}"]
        for p in prefixes:
            for m in metrics:
                ov = float(orow[f"{p}_{m}_mean"])
                nv = float(nr[f"{p}_{m}_mean"])
                bits.append(f"{p}.{m}:{ov:.4f}->{nv:.4f} d={nv-ov:.4f}")
        print(" | ".join(bits[:2]))
        for b in bits[2:]:
            print("   ", b)

    print("=== forms ===")
    fh = pd.read_csv(OUT / "forms_detail.csv")
    for form in ("censored", "free_skill"):
        for ctx in ("US", "Pooled", "Non-US"):
            sub = fh[(fh.form == form) & (fh.context == ctx) & ((fh.selection_ratio - 0.10).abs() < 1e-9)]
            sub3 = fh[(fh.form == form) & (fh.context == ctx) & ((fh.selection_ratio - 0.30).abs() < 1e-9)]
            print(form, ctx, "sd", d2(sub.achieved_sd_ratio.mean()),
                  "loss10", pct1(sub.perf_loss_pct.mean()),
                  "loss30", pct1(sub3.perf_loss_pct.mean()))
    print("linear losses")
    for ctx in ("US", "Pooled", "Non-US"):
        for sr in (0.10, 0.30):
            rec = h[(h.context == ctx) & ((h.selection_ratio - sr).abs() < 1e-9)].iloc[0]
            print(ctx, sr, pct1(rec.perf_loss_pct_mean), "sd", d2(rec.achieved_sd_ratio_mean))

    print("=== who lab non-US ===")
    who = pd.read_csv(OUT / "who_detail.csv")
    for pset in ("field_ns0", "field", "lab"):
        for ctx in ("US", "Pooled", "Non-US"):
            a = who[(who.param_set == pset) & (who.context == ctx) & ((who.selection_ratio - 0.10).abs() < 1e-9)]
            b = who[(who.param_set == pset) & (who.context == ctx) & ((who.selection_ratio - 0.30).abs() < 1e-9)]
            print(pset, ctx, "dist", d2(a.weighted_distance.mean()),
                  "chg", pct1(a.pct_hires_changed.mean()), pct1(b.pct_hires_changed.mean()),
                  "loss", pct1(a.perf_loss_pct.mean()), pct1(b.perf_loss_pct.mean()))

    print("=== validity ===")
    td = pd.read_csv(OUT / "taskD_ranges.csv")
    print("loss min", float(td.perf_loss_pct_min.min()), "max", float(td.perf_loss_pct_max.max()))
    print("neg", bool(td.any_cell_negative_loss.any()))
    print("invariant", bool(td.hires_changed_invariant.all() and td.AIR_honest_invariant.all()
                            and td.AIR_faked_invariant.all() and td.H_gap_invariant.all()))
    grid = pd.read_csv(OUT / "taskD_trait_validity_grid.csv")
    print("grid loss min", float(grid.perf_loss_pct.min()), "max", float(grid.perf_loss_pct.max()))
    print("any negative cell", bool((grid.perf_loss_pct < 0).any()))

    print("=== ranges trait hires/loss ===")
    print("hires", pct1(h.pct_hires_changed_mean.min()), pct1(h.pct_hires_changed_mean.max()))
    print("loss", pct1(h.perf_loss_pct_mean.min()), pct1(h.perf_loss_pct_mean.max()))
    print("rand hires", pct1(h.rand_pct_hires_changed_mean.min()), pct1(h.rand_pct_hires_changed_mean.max()))
    print("rand loss", pct1(h.rand_perf_loss_pct_mean.min()), pct1(h.rand_perf_loss_pct_mean.max()))
    gaps = h.H_gap_mean.abs()
    print("H gap abs", d2(gaps.min()), d2(gaps.max()))
    print("US H trait", d2(h[(h.context=='US')].H_gap_mean.min()), d2(h[(h.context=='US')].H_gap_mean.max()))
    print("US H rand", d2(h[(h.context=='US')].rand_H_gap_mean.min()), d2(h[(h.context=='US')].rand_H_gap_mean.max()))
    nu = h[h.context=="Non-US"]
    print("nonUS H trait", d2(nu.H_gap_mean.min()), d2(nu.H_gap_mean.max()))
    print("nonUS H rand", d2(nu.rand_H_gap_mean.min()), d2(nu.rand_H_gap_mean.max()))
    print("sd trait", d2(h.achieved_sd_ratio_mean.min()), d2(h.achieved_sd_ratio_mean.max()))
    print("dC", d2(h.achieved_d_shift_mean.min()), d2(h.achieved_d_shift_mean.max()))
    print("max loss mcse", float(max(h.perf_loss_pct_mcse.max(), h.rand_perf_loss_pct_mcse.max(),
                                     o.perf_loss_pct_mcse.max(), o.rand_perf_loss_pct_mcse.max())))

    # correlation reproduction
    targets = {"US": 0.007, "Pooled": -0.074, "Non-US": -0.272}
    for ctx, t in targets.items():
        rec = h[(h.context == ctx) & ((h.selection_ratio - 0.10).abs() < 1e-9)].iloc[0]
        print("r diff", ctx, float(rec.achieved_r_gC_mean) - t, "dES", float(rec.achieved_d_shift_ES_mean))

    print("=== US vs other outcome similarity ===")
    for sr in (0.10, 0.30):
        us = h[(h.context=="US") & ((h.selection_ratio-sr).abs()<1e-9)].iloc[0]
        for ctx in ("Pooled", "Non-US"):
            rec = h[(h.context==ctx) & ((h.selection_ratio-sr).abs()<1e-9)].iloc[0]
            print(sr, ctx, "chg diff", float(rec.pct_hires_changed_mean-us.pct_hires_changed_mean),
                  "loss diff", float(rec.perf_loss_pct_mean-us.perf_loss_pct_mean))


if __name__ == "__main__":
    main()
