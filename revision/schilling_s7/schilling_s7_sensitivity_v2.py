"""Sensitivity analysis: operational samples from Schilling et al. (2021), Table S7.

Revision of code/15_schilling_s7_sensitivity.py (December 26, 2026).

Changes from the earlier script:
  * Each sample carries the participant type printed in Table S2 of the
    supporting information of Schilling et al. (2021). Sample 29
    (MacKenzie et al., 2010) is listed there as "incumbents"; the other six
    samples are listed as "applicants".
  * Estimates are reported with and without sample 29.
  * Schilling et al. do not report a country for any sample. The De Fruyt et
    al. (2006) sample is coded France in the Stanek and Ones (2023c) database
    and is grouped with the non-US samples. The grouping of the other samples
    with the US samples is an assumption and is labeled as such.

All 28 transcribed rows were checked against Table S7 on December 26, 2026
(revision/manuscript/schilling_S7_sources_report.md): 0 mismatches.

Only aggregate estimates are written to disk.
"""
import sys
from pathlib import Path

import pandas as pd

REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO / "code"))
from meta_lib import bare_bones  # noqa: E402

OUT = Path(__file__).resolve().parent

# (source, sample id in Table S7, participants in Table S2, region group, trait, N, r)
S7 = [
    ("Levashina et al. (2014)", 26, "applicants", "US (assumed)", "Conscientiousness", 65651, .089),
    ("Levashina et al. (2014)", 26, "applicants", "US (assumed)", "Extraversion", 69909, .102),
    ("Levashina et al. (2014)", 26, "applicants", "US (assumed)", "Openness", 26197, .169),
    ("MacKenzie et al. (2010)", 29, "incumbents", "US (assumed)", "Agreeableness", 20880, .060),
    ("MacKenzie et al. (2010)", 29, "incumbents", "US (assumed)", "Conscientiousness", 20880, .030),
    ("MacKenzie et al. (2010)", 29, "incumbents", "US (assumed)", "Extraversion", 20880, .055),
    ("Delgado et al. (2011)", 74, "applicants", "US (assumed)", "Agreeableness", 28280, .150),
    ("Delgado et al. (2011)", 74, "applicants", "US (assumed)", "Conscientiousness", 28280, .178),
    ("Huang et al. (2015)", 77, "applicants", "US (assumed)", "Agreeableness", 62020, .002),
    ("Huang et al. (2015)", 77, "applicants", "US (assumed)", "Conscientiousness", 62020, .020),
    ("Huang et al. (2015)", 77, "applicants", "US (assumed)", "Neuroticism", 62020, .035),   # ES -.035 reversed
    ("Huang et al. (2015)", 77, "applicants", "US (assumed)", "Extraversion", 62020, .066),
    ("Huang et al. (2015)", 77, "applicants", "US (assumed)", "Openness", 62020, .234),
    ("Arthur et al. (2014)", 88, "applicants", "US (assumed)", "Agreeableness", 2006239, .060),
    ("Arthur et al. (2014)", 88, "applicants", "US (assumed)", "Conscientiousness", 2006239, .050),
    ("Arthur et al. (2014)", 88, "applicants", "US (assumed)", "Neuroticism", 2006239, -.070),  # ES .070 reversed
    ("Arthur et al. (2014)", 88, "applicants", "US (assumed)", "Extraversion", 2006239, .040),
    ("Arthur et al. (2014)", 88, "applicants", "US (assumed)", "Openness", 2006239, .250),
    ("Arthur et al. (2014)", 89, "applicants", "US (assumed)", "Agreeableness", 36550, .100),
    ("Arthur et al. (2014)", 89, "applicants", "US (assumed)", "Conscientiousness", 36550, .070),
    ("Arthur et al. (2014)", 89, "applicants", "US (assumed)", "Neuroticism", 36550, -.120),  # ES .120 reversed
    ("Arthur et al. (2014)", 89, "applicants", "US (assumed)", "Extraversion", 36550, .080),
    ("Arthur et al. (2014)", 89, "applicants", "US (assumed)", "Openness", 36550, .190),
    ("De Fruyt et al. (2006)", 94, "applicants", "non-US", "Agreeableness", 19365, .113),
    ("De Fruyt et al. (2006)", 94, "applicants", "non-US", "Conscientiousness", 19365, .104),
    ("De Fruyt et al. (2006)", 94, "applicants", "non-US", "Neuroticism", 19365, -.167),  # ES .167 reversed
    ("De Fruyt et al. (2006)", 94, "applicants", "non-US", "Extraversion", 19365, .114),
    ("De Fruyt et al. (2006)", 94, "applicants", "non-US", "Openness", 19365, .111),
]
mega = pd.DataFrame(S7, columns=["source", "sample", "participants", "region", "trait", "N", "r"])

df = pd.read_csv(REPO / "data" / "analysis_effects.csv")
app = df[df.stakes == "High stakes (applicants)"].copy()
app["region"] = (app.country == "United States of America").map({True: "US", False: "non-US"})


def row(trait, scope, variant, r, n):
    b = bare_bones(r.to_numpy(), n.to_numpy())
    return {"trait": trait, "scope": scope, "variant": variant, "k": b.k, "N": int(b.total_n),
            "mean_r": round(b.mean_r, 4), "ci_lo": round(b.ci_lo, 4), "ci_hi": round(b.ci_hi, 4)}


rows = []
for trait in ["Conscientiousness", "Neuroticism", "Openness", "Extraversion", "Agreeableness"]:
    a = app[app.trait == trait]
    m = mega[mega.trait == trait]
    sets = {
        "database only": m.iloc[0:0],
        "plus operational samples (largest excluded)": m[m.N < 1_000_000],
        "plus operational samples (largest and sample 29 excluded)": m[(m.N < 1_000_000) & (m["sample"] != 29)],
        "plus operational samples (all seven)": m,
        "plus operational samples (all but sample 29)": m[m["sample"] != 29],
    }
    for variant, mm in sets.items():
        rows.append(row(trait, "all applicants", variant, pd.concat([a.r, mm.r]), pd.concat([a.N, mm.N])))
    if trait == "Conscientiousness":
        for reg, mreg in [("US", "US (assumed)"), ("non-US", "non-US")]:
            ar = a[a.region == reg]
            for variant, mm in sets.items():
                if "all" in variant:
                    continue
                mr = mm[mm.region == mreg]
                rows.append(row(trait, reg, variant, pd.concat([ar.r, mr.r]), pd.concat([ar.N, mr.N])))

res = pd.DataFrame(rows)
res.to_csv(OUT / "schilling_s7_sensitivity_v2.csv", index=False)
pd.set_option("display.width", 220)
print(res.to_string(index=False))
