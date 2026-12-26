import pandas as pd

s = pd.read_csv("task3_grid_summary.csv")
p40 = s[s.p_fake == 0.40]
print("p=0.40 param cells", p40.groupby(["p_fake", "mu_f", "g_slope_b"]).ngroups)
for sr, g in p40.groupby("selection_ratio"):
    print(
        f"SR={sr}: hires {g.pct_hires_changed_mean.min():.2f}-{g.pct_hires_changed_mean.max():.2f}; "
        f"loss {g.perf_loss_pct_mean.min():.2f}-{g.perf_loss_pct_mean.max():.2f}; "
        f"d {g.implied_d_mean.min():.3f}-{g.implied_d_mean.max():.3f}"
    )
flag = s[s["d_in_illustrative_band_0.35_to_0.55"]]
print("flagged unique param cells", flag.groupby(["p_fake", "mu_f", "g_slope_b"]).ngroups)
print("any negative loss", bool((s.perf_loss_pct_mean < 0).any()))
print("grid rows", len(s), "flagged rows", len(flag))

t1 = pd.read_csv("task1_validity_grid_summary.csv")
b = t1[(t1.V_G == 0.31) & (t1.V_C == 0.19)]
cols = [
    "context", "selection_ratio",
    "pct_hires_changed_mean", "pct_hires_changed_mcse",
    "perf_loss_pct_mean", "perf_loss_pct_mcse",
    "perf_loss_abs_mean", "perf_loss_abs_mcse",
    "AI_ratio_honest_mean", "AI_ratio_honest_mcse",
    "AI_ratio_faked_mean", "AI_ratio_faked_mcse",
]
print(b[cols].to_string(index=False))

# identify min/max cells
print("\nTask 1 min/max cells")
for (ctx, sr), g in t1.groupby(["context", "selection_ratio"]):
    i_pmin = g["perf_loss_pct_mean"].idxmin()
    i_pmax = g["perf_loss_pct_mean"].idxmax()
    i_amin = g["perf_loss_abs_mean"].idxmin()
    i_amax = g["perf_loss_abs_mean"].idxmax()
    print(
        ctx, sr,
        "pct",
        f"{g.loc[i_pmin, 'perf_loss_pct_mean']:.3f} @ VG={g.loc[i_pmin, 'V_G']} VC={g.loc[i_pmin, 'V_C']}",
        f"{g.loc[i_pmax, 'perf_loss_pct_mean']:.3f} @ VG={g.loc[i_pmax, 'V_G']} VC={g.loc[i_pmax, 'V_C']}",
        "abs",
        f"{g.loc[i_amin, 'perf_loss_abs_mean']:.4f} @ VG={g.loc[i_amin, 'V_G']} VC={g.loc[i_amin, 'V_C']}",
        f"{g.loc[i_amax, 'perf_loss_abs_mean']:.4f} @ VG={g.loc[i_amax, 'V_G']} VC={g.loc[i_amax, 'V_C']}",
    )
