# Independent cross-check of the Study 1 applicant-incumbent contrasts in metafor.
# The Python pipeline uses hand-coded Hunter-Schmidt bare-bones estimates and
# z contrasts; this script re-estimates the same contrasts with standard
# random-effects machinery (REML, Knapp-Hartung) and cluster-robust (CR2)
# inference with first author as the cluster.
#
# Input : data/analysis_effects.csv (sample-level, not redistributed)
# Output: metafor_crosscheck.csv (aggregate estimates only)

.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressPackageStartupMessages({
  library(metafor)
  library(clubSandwich)
})

args <- commandArgs(trailingOnly = TRUE)
in_csv  <- args[1]
out_csv <- args[2]

d <- read.csv(in_csv, check.names = FALSE, stringsAsFactors = FALSE)
names(d)[names(d) == "Meta-Analysis Sample ID"] <- "sample_id"
d <- d[d$stakes %in% c("High stakes (applicants)", "Low stakes (incumbents)"), ]
d$applicant <- as.integer(d$stakes == "High stakes (applicants)")
d$region <- ifelse(d$country == "United States of America", "US", "non-US")
d <- escalc(measure = "ZCOR", ri = r, ni = N, data = d)

traits <- c("Conscientiousness", "Neuroticism", "Extraversion", "Openness", "Agreeableness")
rows <- list()

fit_one <- function(dd, label_trait, label_subset) {
  k_app <- sum(dd$applicant == 1); k_inc <- sum(dd$applicant == 0)
  if (k_app < 4 || k_inc < 4) return(NULL)

  # (1) separate REML models per group (separate tau^2), Wald contrast on r scale
  fa <- rma(yi, vi, data = dd[dd$applicant == 1, ], method = "REML")
  fi <- rma(yi, vi, data = dd[dd$applicant == 0, ], method = "REML")
  diff_z <- coef(fa) - coef(fi)
  se_z   <- sqrt(fa$se^2 + fi$se^2)

  # (2) mixed-effects meta-regression, common tau^2, Knapp-Hartung
  fm <- rma(yi, vi, mods = ~ applicant, data = dd, method = "REML", test = "knha")

  # (3) cluster-robust (CR2, Satterthwaite df), cluster = first author
  fr <- robust(fm, cluster = dd$first_author, clubSandwich = TRUE)

  data.frame(
    trait = label_trait, subset = label_subset,
    k_app = k_app, k_inc = k_inc,
    clusters_app = length(unique(dd$first_author[dd$applicant == 1])),
    clusters_inc = length(unique(dd$first_author[dd$applicant == 0])),
    r_app_reml = tanh(coef(fa)), r_app_lo = tanh(fa$ci.lb), r_app_hi = tanh(fa$ci.ub),
    tau_app = sqrt(fa$tau2),
    r_inc_reml = tanh(coef(fi)), r_inc_lo = tanh(fi$ci.lb), r_inc_hi = tanh(fi$ci.ub),
    tau_inc = sqrt(fi$tau2),
    diff_sep = diff_z, diff_sep_lo = diff_z - 1.96 * se_z, diff_sep_hi = diff_z + 1.96 * se_z,
    p_sep = 2 * pnorm(-abs(diff_z / se_z)),
    b_knha = coef(fm)[2], b_knha_lo = fm$ci.lb[2], b_knha_hi = fm$ci.ub[2], p_knha = fm$pval[2],
    b_cr2 = coef(fr)[2], b_cr2_lo = fr$ci.lb[2], b_cr2_hi = fr$ci.ub[2], p_cr2 = fr$pval[2],
    df_cr2 = fr$dfs[2],
    row.names = NULL
  )
}

for (tr in traits) {
  dd <- d[d$trait == tr, ]
  rows[[length(rows) + 1]] <- fit_one(dd, tr, "all")
  for (rg in c("US", "non-US")) {
    rows[[length(rows) + 1]] <- fit_one(dd[dd$region == rg, ], tr, rg)
  }
}

out <- do.call(rbind, rows)
num <- sapply(out, is.numeric)
out[num] <- lapply(out[num], function(x) round(x, 4))
write.csv(out, out_csv, row.names = FALSE)

cat("Contrasts are on the Fisher-z scale (differences of z are close to differences of r at these magnitudes).\n\n")
print(out[, c("trait", "subset", "k_app", "k_inc", "clusters_app", "r_app_reml", "r_inc_reml",
              "diff_sep", "diff_sep_lo", "diff_sep_hi", "p_sep")], row.names = FALSE)
cat("\n")
print(out[, c("trait", "subset", "b_knha", "b_knha_lo", "b_knha_hi", "p_knha",
              "b_cr2", "b_cr2_lo", "b_cr2_hi", "p_cr2", "df_cr2")], row.names = FALSE)
