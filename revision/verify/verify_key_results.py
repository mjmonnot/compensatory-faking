"""Independent re-computation of the headline numbers reported by the four analysis agents.

Written separately from the agents' scripts. Uses only db.pkl, analysis_effects.csv,
and closed-form expressions. Prints a PASS/FAIL line per check.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

W = Path(sys.argv[1])
db = pd.read_pickle(W / "repo" / "database" / "db.pkl")
eff = pd.read_csv(W / "repo" / "data" / "analysis_effects.csv")

PERS = "Meta-Analyzed Personality Construct"
COG = "Meta-Analyzed Cognitive Ability Construct"
SID = "Meta-Analysis Sample ID"


def bb(r, n):
    r, n = np.asarray(r, float), np.asarray(n, float)
    m = (n * r).sum() / n.sum()
    v = (n * (r - m) ** 2).sum() / n.sum()
    return m, np.sqrt(v / len(r)), len(r), n.sum()


def contrast(a, b):
    d = a[0] - b[0]
    se = np.hypot(a[1], b[1])
    return d, d - 1.96 * se, d + 1.96 * se, 2 * stats.norm.sf(abs(d / se))


def check(label, got, want, tol=0.0006):
    ok = abs(got - want) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {label}: recomputed {got:+.4f} vs reported {want:+.4f}")
    return ok


results = []

# ---------------------------------------------------------------- prep (all abilities)
d = db[db[PERS].isin(["Conscientiousness", "Openness", "Neuroticism", "Extraversion", "Agreeableness"])].copy()
fp = d["Personality Construct Require Reversal?"].astype(str).str.strip().str.lower().eq("reverse")
fc = d["Cognitive Ability Construct Require Reversal?"].astype(str).str.strip().str.lower().eq("reverse")
d["ra"] = d["r"] * np.where(fp, -1, 1) * np.where(fc, -1, 1)
d = d.dropna(subset=["ra", "N"])
d = d[d["N"] >= 10]
mode = lambda x: x.mode().iat[0]
cells = (d.groupby([SID, PERS, COG])
           .agg(r=("ra", "mean"), N=("N", "median"), st=("Sample Type", mode),
                author=("Author", "first"), country=("Country", mode))
           .reset_index())

print("=== A. Conscientiousness x ability construct, applicants vs incumbents ===")
want = {
    "g": (-0.0742, 0.0324, -0.1066),
    "Fluid": (-0.1231, -0.1237, 0.0006),
    "Fluid--General Sequential Reasoning": (-0.1106, 0.0825, -0.1931),
    "Fluid--Induction": (-0.0549, -0.0881, 0.0332),
    "Fluid--Quantitative Reasoning": (-0.0581, 0.0217, -0.0799),
}
cc = cells[cells[PERS] == "Conscientiousness"]
for ab, (wa, wi, wd) in want.items():
    x = cc[cc[COG] == ab]
    a, i = x[x.st == "Applicant"], x[x.st == "Employee"]
    ba, bi = bb(a.r, a.N), bb(i.r, i.N)
    dd = contrast(ba, bi)
    results += [check(f"{ab[:38]:38s} applicant", ba[0], wa), check(f"{ab[:38]:38s} incumbent", bi[0], wi),
                check(f"{ab[:38]:38s} contrast ", dd[0], wd)]
    top = a.sort_values("N", ascending=False)
    share = top.N.iloc[0] / a.N.sum()
    print(f"      k_app={ba[2]} N_app={ba[3]:.0f} | k_inc={bi[2]} N_inc={bi[3]:.0f} | "
          f"largest applicant sample = {share:.0%} of applicant N (r = {top.r.iloc[0]:+.3f}, N = {top.N.iloc[0]:.0f})")

print("\n=== B. Pooled non-g abilities (average r across ability constructs within sample) ===")
ng = cells[cells[COG] != "g"]
pool = ng.groupby([SID, PERS]).agg(r=("r", "mean"), N=("N", "median"), st=("st", mode)).reset_index()
for tr, wd in [("Conscientiousness", 0.0632), ("Openness", 0.0801), ("Neuroticism", -0.0266)]:
    x = pool[pool[PERS] == tr]
    ba = bb(x[x.st == "Applicant"].r, x[x.st == "Applicant"].N)
    bi = bb(x[x.st == "Employee"].r, x[x.st == "Employee"].N)
    dd = contrast(ba, bi)
    results.append(check(f"pooled non-g {tr:18s} contrast", dd[0], wd))
    print(f"      applicants {ba[0]:+.4f} (k={ba[2]}, N={ba[3]:.0f}) vs incumbents {bi[0]:+.4f} (k={bi[2]}, N={bi[3]:.0f}); "
          f"95% CI [{dd[1]:+.4f}, {dd[2]:+.4f}]")

print("\n=== B2. Is the pooled non-g reversal driven by a few very large applicant samples? ===")
x = pool[(pool[PERS] == "Conscientiousness")]
a = x[x.st == "Applicant"].sort_values("N", ascending=False)
i = x[x.st == "Employee"]
print(f"      applicant N total {a.N.sum():.0f}; five largest samples hold {a.N.head(5).sum() / a.N.sum():.0%} "
      f"(Ns: {', '.join(f'{v:.0f}' for v in a.N.head(5))})")
for drop in (0, 1, 3, 5):
    aa = a.iloc[drop:]
    dd = contrast(bb(aa.r, aa.N), bb(i.r, i.N))
    print(f"      dropping the {drop} largest applicant samples: applicant mean {bb(aa.r, aa.N)[0]:+.4f}, "
          f"contrast {dd[0]:+.4f} [{dd[1]:+.4f}, {dd[2]:+.4f}], p = {dd[3]:.4f}")
# unit-weighted (each sample counts once), as a check that does not depend on N weighting
ua, ui = a.r.values, i.r.values
t = stats.ttest_ind(ua, ui, equal_var=False)
print(f"      unit-weighted means: applicants {ua.mean():+.4f} (k={len(ua)}), incumbents {ui.mean():+.4f} (k={len(ui)}), "
      f"difference {ua.mean() - ui.mean():+.4f}, Welch p = {t.pvalue:.4f}")

print("\n=== B3. Same-sample comparison: applicant samples that report BOTH g and a non-g ability with C ===")
gC = cells[(cells[PERS] == "Conscientiousness") & (cells[COG] == "g")][[SID, "r", "N", "st"]]
nC = pool[pool[PERS] == "Conscientiousness"][[SID, "r"]].rename(columns={"r": "r_nong"})
both = gC.merge(nC, on=SID)
for st in ("Applicant", "Employee"):
    b = both[both.st == st]
    if len(b):
        print(f"      {st:9s}: k = {len(b)}, N-weighted r(C,g) = {np.average(b.r, weights=b.N):+.4f}, "
              f"r(C, non-g) = {np.average(b.r_nong, weights=b.N):+.4f}")
print(f"      g x C applicant samples: {int((gC.st == 'Applicant').sum())}; of these also reporting a non-g ability: "
      f"{int((both.st == 'Applicant').sum())}")

print("\n=== C. Range restriction (closed form) ===")
def u_top(sr):
    z = stats.norm.isf(sr)
    lam = stats.norm.pdf(z) / sr
    return np.sqrt(1 - lam * (lam - z))
u10 = u_top(0.10)
results.append(check("u for top-10% direct selection", u10, 0.411, 0.001))
r_sel = 0.03 * u10 / np.sqrt(1 - 0.03 ** 2 + (0.03 * u10) ** 2)
results.append(check("direct selection on g, rho=.03, SR=.10 -> r_sel", r_sel, 0.0123))
rho_unres = (0.032 / u10) / np.sqrt(1 + 0.032 ** 2 * (1 / u10 ** 2 - 1))
results.append(check("implied unrestricted rho for observed .032", rho_unres, 0.0776))
results.append(check("corrected overall contrast, direct, SR=.10", -0.074 - rho_unres, -0.1516))
# composite selection, w=.5, rho=.03, SR=.10
rho = 0.03
k = (1 - u10 ** 2)
cov_gS = 1 + rho; varS = 2 * (1 + rho)
var_g = 1 - cov_gS ** 2 / varS * k
cov_gc = rho - cov_gS ** 2 / varS * k
results.append(check("composite selection w=.5, rho=.03, SR=.10 -> r_sel", cov_gc / var_g, -0.6955))

# Case II per-sample correction at u = .70, Conscientiousness
e = eff[eff.trait == "Conscientiousness"]
a, i = e[e.stakes == "High stakes (applicants)"], e[e.stakes == "Low stakes (incumbents)"]
u = 0.70
rc = (i.r / u) / np.sqrt(1 + i.r ** 2 * (1 / u ** 2 - 1))
A = np.where(i.r.abs() < 1e-12, u, i.r / rc)
w = i.N * A ** 2
m = (w * rc).sum() / w.sum()
se_i = np.sqrt((w * (rc - m) ** 2).sum() / w.sum() / len(rc))
ba = bb(a.r, a.N)
results.append(check("Case II u=.70 corrected incumbent mean (C)", m, 0.0469))
results.append(check("Case II u=.70 contrast (C)", ba[0] - m, -0.1212))

print("\n=== D. Motivation account: closed form and the bound implied by the observed incumbent r ===")
f = lambda rho0, rmc, s: rho0 * (1 - np.sqrt(1 - s)) - rmc * np.sqrt(s)
results.append(check("contrast at rho0=0, r_MC=.30, s=.10", f(0, .30, .10), -0.0949))
results.append(check("contrast at rho0=.03, r_MC=.50, s=.30", f(.03, .50, .30), -0.2690))
print("      Under the account, applicant r = rho0 and low-stakes r = rho0*sqrt(1-s) + r_MC*sqrt(s).")
print("      With rho0 >= 0 and the observed incumbent r fixed at +.032, the largest contrast the account can")
print(f"      generate is rho0 - .032 >= -.032, i.e. at most {0.032 / 0.1066:.0%} of the overall contrast (-.107)")
print(f"      and at most {0.054 / 0.326:.0%} of the non-US contrast (-.326, incumbent r = +.054).")

print(f"\n{sum(results)} of {len(results)} checks passed.")
