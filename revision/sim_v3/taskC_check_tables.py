"""Task C(1): identify sources of published tables and check every cell."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(r".")
OUT = Path(__file__).resolve().parent
CSV = REPO / "output"


def r1(x):
    return round(float(x) + 1e-12, 1)


def r2(x):
    return round(float(x) + 1e-12, 2)


def r3(x):
    return round(float(x) + 1e-12, 3)


def check(name, published, computed, mismatches, n_checked):
    n_checked[0] += 1
    if published != computed:
        mismatches.append({
            "table": name,
            "published": published,
            "computed_rounded": computed,
        })


def read_commented(path: Path) -> list[pd.DataFrame]:
    """Split a multi-block CSV that uses # comment lines as separators."""
    text = path.read_text(encoding="utf-8").splitlines()
    blocks, cur, header = [], [], None
    for line in text:
        if not line.strip() or line.startswith("#"):
            if cur and header:
                from io import StringIO
                blocks.append(pd.read_csv(StringIO("\n".join([header] + cur))))
            cur, header = [], None
            continue
        if header is None:
            header = line
        else:
            cur.append(line)
    if cur and header:
        from io import StringIO
        blocks.append(pd.read_csv(StringIO("\n".join([header] + cur))))
    return blocks


def main() -> None:
    mismatches = []
    n_checked = [0]
    notes = []

    expanded = read_commented(CSV / "study2_expanded_results.csv")
    # blocks: prop, calib, outcomes, sens
    calib12 = expanded[1]
    sixt = read_commented(CSV / "study2_sixtarget_refit.csv")
    sixt_overt = read_commented(CSV / "study2_sixtarget_refit_hh_overt.csv")
    t7 = (CSV / "table7_selection_consequences.csv").read_text(encoding="utf-8")

    # ----- Table 5 targeted: 12/16 linear distances (howard) -----
    t5_targeted = {
        ("field", "US"): 8.17, ("field", "Pooled"): 6.56, ("field", "Non-US"): 6.69,
        ("field_ns0", "US"): 6.20, ("field_ns0", "Pooled"): 4.95,
        ("field_ns0", "Non-US"): 4.90,
        ("lab", "US"): 3.79, ("lab", "Pooled"): 3.80, ("lab", "Non-US"): 6.57,
    }
    # 16 stores field_ns0 in 6b-a and field/lab in 6c-a
    refit_calib = sixt[0]
    anchor_calib = sixt[2]
    dist_map = {}
    for _, r in refit_calib.iterrows():
        if r.form == "linear":
            dist_map[(r.param_set, r.context)] = float(r.weighted_distance)
    for _, r in anchor_calib.iterrows():
        dist_map[(r.param_set, r.context)] = float(r.weighted_distance)
    for (ps, ctx), pub in t5_targeted.items():
        check("Table 5 targeted", pub, r2(dist_map[(ps, ctx)]),
              mismatches, n_checked)

    # Table 5 desirability-proportional: script 12 variant D
    t5_d = {("field_ns0", "US"): 14.12, ("field_ns0", "Pooled"): 26.14,
            ("field_ns0", "Non-US"): 68.94}
    drows = calib12[(calib12.variant == "D")]
    for (ps, ctx), pub in t5_d.items():
        val = float(drows[(drows.param_set == ps) & (drows.context == ctx)]
                    .weighted_distance.iloc[0])
        check("Table 5 D field_ns0", pub, r2(val), mismatches, n_checked)

    ranges_pub = {"US": (13.8, 15.0), "Pooled": (25.5, 27.4),
                  "Non-US": (67.7, 73.2)}
    for ctx, (lo, hi) in ranges_pub.items():
        vals = drows[drows.context == ctx].weighted_distance.astype(float)
        check("Table 5 D range lo", lo, r1(vals.min()), mismatches, n_checked)
        check("Table 5 D range hi", hi, r1(vals.max()), mismatches, n_checked)

    notes.append(
        "Table 5 targeted distances: 12_study2_expanded_model.py / "
        "16_study2_sixtarget_refit.py linear targeted fit, howard HH source, "
        "seed 2026. Table 5 desirability-proportional: "
        "12_study2_expanded_model.py variant D, same seed and HH source."
    )

    # ----- Table 6 -----
    t6 = [
        # ctx, sr, chg, loss, air_h, air_f, h_in, h_disp, gap_hex, gap_overt
        ("US", 0.10, 34.9, 10.4, 0.40, 0.38, 0.08, 0.27, -0.19, -0.32),
        ("US", 0.30, 21.1, 8.9, 0.54, 0.53, -0.06, 0.14, -0.19, -0.29),
        ("Pooled", 0.10, 28.8, 7.9, 0.37, 0.35, 0.04, 0.26, -0.22, -0.33),
        ("Pooled", 0.30, 21.5, 9.2, 0.52, 0.52, -0.04, 0.12, -0.16, -0.30),
        ("Non-US", 0.10, 20.0, 9.8, 0.40, 0.37, -0.08, 0.36, -0.45, -0.70),
        ("Non-US", 0.30, 25.4, 17.9, 0.52, 0.52, -0.13, 0.19, -0.32, -0.48),
    ]
    out16 = sixt[1]
    out16o = sixt_overt[1]
    for ctx, sr, chg, loss, ah, af, hin, hdisp, ghex, govt in t6:
        row = out16[(out16.context == ctx) & (out16.form == "linear")
                    & (out16.selection_ratio == sr)].iloc[0]
        ro = out16o[(out16o.context == ctx) & (out16o.form == "linear")
                    & (out16o.selection_ratio == sr)].iloc[0]
        check("Table 6 % changed", chg, r1(row.pct_hires_changed),
              mismatches, n_checked)
        check("Table 6 loss", loss, r1(row.perf_loss_pct_Hpath),
              mismatches, n_checked)
        check("Table 6 AIR honest", ah, r2(row.AIR_honest),
              mismatches, n_checked)
        check("Table 6 AIR faked", af, r2(row.AIR_faked),
              mismatches, n_checked)
        check("Table 6 mean H faked-in", hin, r2(row.mean_H_faked_in),
              mismatches, n_checked)
        check("Table 6 mean H displaced", hdisp, r2(row.mean_H_displaced),
              mismatches, n_checked)
        check("Table 6 H gap HEXACO", ghex, r2(row.H_gap_faked_in_vs_displaced),
              mismatches, n_checked)
        check("Table 6 H gap overt", govt, r2(ro.H_gap_faked_in_vs_displaced),
              mismatches, n_checked)

    notes.append(
        "Table 6: 16_study2_sixtarget_refit.py linear form, field_ns0, "
        "seed 2026; HEXACO columns from study2_sixtarget_refit.csv; "
        "overt H gap from study2_sixtarget_refit_hh_overt.csv."
    )

    # ----- Table S9 -----
    # Study 1 from table7 Part B primary + prevalence blocks
    s9_s1 = [
        ("US", 0.10, 55.7, 43.3, 35.8, 30.5, 27.3, 14.6, 10.3, 8.1),
        ("US", 0.30, 29.8, 25.9, 22.5, 19.7, 18.9, 11.6, 8.4, 6.8),
        ("Pooled", 0.10, 52.1, 38.6, 32.3, 28.7, 23.3, 12.7, 8.9, 8.7),
        ("Pooled", 0.30, 33.8, 26.9, 22.5, 19.5, 26.1, 15.2, 10.8, 9.0),
        ("Non-US", 0.10, 66.4, 39.7, 30.8, 27.9, 78.6, 27.0, 15.0, 12.5),
        ("Non-US", 0.30, 43.9, 33.0, 26.0, 22.4, 53.2, 33.2, 18.7, 14.5),
    ]
    # parse table7 loosely via pandas after stripping comments
    t7_rows = []
    header = None
    for line in t7.splitlines():
        if not line.strip() or line.startswith("#"):
            header = None
            continue
        if header is None:
            header = line.split(",")
            continue
        parts = line.split(",")
        rec = dict(zip(header, parts))
        if "p_fake" in rec:
            t7_rows.append(rec)
    t7df = pd.DataFrame(t7_rows)
    t7df["p_fake"] = t7df.p_fake.astype(float)
    t7df["selection_ratio"] = t7df.selection_ratio.astype(float)
    t7df["sigma_noise"] = t7df.sigma_noise.astype(float)
    t7p = t7df[t7df.sigma_noise == 0.5]

    for ctx, sr, c20, c30, c40, c50, l20, l30, l40, l50 in s9_s1:
        for p, pc, pl in ((0.20, c20, l20), (0.30, c30, l30),
                          (0.40, c40, l40), (0.50, c50, l50)):
            row = t7p[(t7p.context == ctx) & (t7p.selection_ratio == sr)
                      & (t7p.p_fake == p)].iloc[0]
            check("S9 Study 1 % changed", pc, r1(row.pct_hires_changed),
                  mismatches, n_checked)
            check("S9 Study 1 loss", pl, r1(row.perf_loss_pct),
                  mismatches, n_checked)

    s9_s2 = [
        ("US", 0.10, 38.7, 37.4, 34.9, 31.6, 16.6, 13.3, 10.4, 8.2),
        ("US", 0.30, 19.8, 21.5, 21.1, 20.0, 9.9, 9.6, 8.9, 7.4),
        ("Pooled", 0.10, 34.4, 31.8, 28.8, 27.1, 15.2, 10.3, 7.9, 6.3),
        ("Pooled", 0.30, 22.1, 22.7, 21.5, 20.3, 13.4, 11.2, 9.2, 7.3),
        ("Non-US", 0.10, 26.5, 21.9, 20.0, 21.5, 25.0, 13.4, 9.8, 10.1),
        ("Non-US", 0.30, 29.4, 28.1, 25.4, 23.5, 36.7, 26.8, 17.9, 14.2),
    ]
    prev_out = sixt[7]  # 5b-b
    lin40 = sixt[1]
    for ctx, sr, c20, c30, c40, c50, l20, l30, l40, l50 in s9_s2:
        row40 = lin40[(lin40.context == ctx) & (lin40.form == "linear")
                      & (lin40.selection_ratio == sr)].iloc[0]
        check("S9 Study 2 % changed 40", c40, r1(row40.pct_hires_changed),
              mismatches, n_checked)
        check("S9 Study 2 loss 40", l40, r1(row40.perf_loss_pct_Hpath),
              mismatches, n_checked)
        for p, pc, pl in ((0.20, c20, l20), (0.30, c30, l30), (0.50, c50, l50)):
            row = prev_out[(prev_out.context == ctx)
                           & (prev_out.selection_ratio == sr)
                           & (prev_out.p_fake == p)].iloc[0]
            check("S9 Study 2 % changed", pc, r1(row.pct_hires_changed),
                  mismatches, n_checked)
            check("S9 Study 2 loss", pl, r1(row.perf_loss_pct_Hpath),
                  mismatches, n_checked)

    notes.append(
        "Table S9 Study 1: 09_selection_simulation.py / "
        "table7_selection_consequences.csv (sigma=.50). "
        "Table S9 Study 2: 16_study2_sixtarget_refit.py prevalence sweep "
        "plus the 40% linear primary rows."
    )

    # ----- Table S10 -----
    s10 = [
        ("US", "linear", 6.20, 2.67, 10.4, 8.9, -0.19, -0.32),
        ("US", "censored", 4.36, 0.83, 18.3, 15.6, -0.41, -0.67),
        ("US", "free_skill", 4.30, 0.77, 18.2, 17.5, -0.38, -0.63),
        ("Pooled", "linear", 4.95, 1.42, 7.9, 9.2, -0.22, -0.33),
        ("Pooled", "censored", 4.25, 0.72, 17.1, 17.2, -0.49, -0.75),
        ("Pooled", "free_skill", 4.12, 0.59, 13.4, 16.6, -0.39, -0.63),
        ("Non-US", "linear", 4.90, 1.38, 9.8, 17.9, -0.45, -0.70),
        ("Non-US", "censored", 7.11, 3.58, 21.2, 30.5, -0.84, -1.26),
        ("Non-US", "free_skill", 4.89, 1.37, 11.1, 19.8, -0.47, -0.74),
    ]
    form_map = {"Linear": "linear", "Censored": "censored",
                "Freed skill": "free_skill"}
    calib16 = sixt[0]
    out16 = sixt[1]
    out16o = sixt_overt[1]
    for ctx, form, dist, distA, l10, l30, ghex, govt in s10:
        crow = calib16[(calib16.context == ctx) & (calib16.form == form)].iloc[0]
        r10 = out16[(out16.context == ctx) & (out16.form == form)
                    & (out16.selection_ratio == 0.10)].iloc[0]
        r30 = out16[(out16.context == ctx) & (out16.form == form)
                    & (out16.selection_ratio == 0.30)].iloc[0]
        ro = out16o[(out16o.context == ctx) & (out16o.form == form)
                    & (out16o.selection_ratio == 0.10)].iloc[0]
        check("S10 distance", dist, r2(crow.weighted_distance),
              mismatches, n_checked)
        check("S10 dist excl A", distA, r2(crow.distance_excl_A_target),
              mismatches, n_checked)
        check("S10 loss SR10", l10, r1(r10.perf_loss_pct_Hpath),
              mismatches, n_checked)
        check("S10 loss SR30", l30, r1(r30.perf_loss_pct_Hpath),
              mismatches, n_checked)
        check("S10 H gap HEXACO", ghex, r2(r10.H_gap_faked_in_vs_displaced),
              mismatches, n_checked)
        check("S10 H gap overt", govt, r2(ro.H_gap_faked_in_vs_displaced),
              mismatches, n_checked)

    notes.append(
        "Table S10: 16_study2_sixtarget_refit.py six-target refit of linear / "
        "censored / free_skill, field_ns0, seed 2026; overt H gaps from the "
        "hh_overt run."
    )

    # ----- Table S11 -----
    s11 = [
        ("US", "field_ns0", 6.20, "Yes", 34.9, 21.1, 10.4, 8.9),
        ("US", "field", 8.17, "No", 33.1, 19.5, 11.3, 9.4),
        ("US", "lab", 3.79, "Yes", 30.9, 24.4, 6.8, 7.1),
        ("Pooled", "field_ns0", 4.95, "Yes", 28.8, 21.5, 7.9, 9.2),
        ("Pooled", "field", 6.56, "Yes", 29.2, 20.7, 8.4, 9.6),
        ("Pooled", "lab", 3.80, "Yes", 28.5, 27.0, 9.3, 11.6),
        ("Non-US", "field_ns0", 4.90, "Yes", 20.0, 25.4, 9.8, 17.9),
        ("Non-US", "field", 6.69, "Yes", 25.8, 26.0, 11.5, 19.1),
        ("Non-US", "lab", 6.57, "Yes", 37.7, 41.3, 39.1, 48.2),
    ]
    set_out = sixt[3]
    for ctx, ps, dist, fit, c10, c30, l10, l30 in s11:
        r10 = set_out[(set_out.context == ctx) & (set_out.param_set == ps)
                      & (set_out.selection_ratio == 0.10)].iloc[0]
        r30 = set_out[(set_out.context == ctx) & (set_out.param_set == ps)
                      & (set_out.selection_ratio == 0.30)].iloc[0]
        check("S11 distance", dist, r2(r10.weighted_distance),
              mismatches, n_checked)
        fit_csv = "Yes" if bool(r10.fit_supported_2x_min) else "No"
        check("S11 fit supported", fit, fit_csv, mismatches, n_checked)
        check("S11 % changed SR10", c10, r1(r10.pct_hires_changed),
              mismatches, n_checked)
        check("S11 % changed SR30", c30, r1(r30.pct_hires_changed),
              mismatches, n_checked)
        check("S11 loss SR10", l10, r1(r10.perf_loss_pct_Hpath),
              mismatches, n_checked)
        check("S11 loss SR30", l30, r1(r30.perf_loss_pct_Hpath),
              mismatches, n_checked)

    notes.append(
        "Table S11: 16_study2_sixtarget_refit.py section 6c, six-target "
        "linear fit, all three anchor sets, howard HH source, seed 2026."
    )

    mm = pd.DataFrame(mismatches)
    mm.to_csv(OUT / "taskC_table_mismatches.csv", index=False)
    report = {
        "n_cells_checked": n_checked[0],
        "n_mismatches": len(mismatches),
        "notes": notes,
        "mismatches": mismatches,
    }
    import json
    (OUT / "taskC_table_check.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(f"Checked {n_checked[0]} cells; mismatches = {len(mismatches)}")
    if mismatches:
        print(mm.to_string(index=False))
    for n in notes:
        print("-", n)


if __name__ == "__main__":
    main()
