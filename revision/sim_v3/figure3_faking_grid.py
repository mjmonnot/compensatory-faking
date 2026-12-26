"""Figure 3: prevalence x magnitude grid (APA 7 / journal figure)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
GRID = (ROOT.parent / "sim_sensitivity" / "task3_grid_summary.csv")
FIG = Path(
    r"revision\manuscript\figures_apa\figure3_faking_grid.png"
)

# Six prevalence levels -> marker shapes; white fill, black edge.
MARKERS = {
    0.10: "o",
    0.20: "s",
    0.30: "^",
    0.40: "D",
    0.50: "v",
    0.60: "P",
}

# Figure drawn at 6.5 in wide so point sizes equal printed sizes.
FIG_W, FIG_H = 6.5, 3.55
FONT = 8.5
TICK = 8.0
TITLE = 9.0
LABEL = 9.0


def main() -> None:
    df = pd.read_csv(GRID)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.size": FONT,
        "axes.labelsize": LABEL,
        "axes.titlesize": TITLE,
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "legend.fontsize": TICK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_H), sharey=True)
    panel_srs = ((0.10, "Selection ratio = .10"),
                 (0.30, "Selection ratio = .30"))

    for ax, (sr, title) in zip(axes, panel_srs):
        sub = df[np.isclose(df.selection_ratio, sr)]
        for p, marker in MARKERS.items():
            cell = sub[np.isclose(sub.p_fake, p)]
            ax.scatter(
                cell.implied_d_mean, cell.perf_loss_pct_mean,
                marker=marker, s=22, facecolors="white", edgecolors="black",
                linewidths=0.7, zorder=3,
            )
        ax.axvline(0.35, color="black", ls="--", lw=0.8, zorder=1)
        ax.axvline(0.55, color="black", ls="--", lw=0.8, zorder=1)
        ax.axvline(0.45, color="black", ls="-", lw=0.7, zorder=1)
        ax.set_title(title, pad=6)
        ax.set_xlabel("Applicant-Pool Mean Shift in Conscientiousness ($d$)")
        ax.set_xlim(0.00, 1.05)
        ax.set_xticks([0.00, 0.25, 0.50, 0.75, 1.00])
        ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=3, width=0.6)

    axes[0].set_ylabel("Loss in Mean Performance of Hires (%)")
    axes[0].set_ylim(0.0, 20.0)
    axes[0].set_yticks([0, 5, 10, 15, 20])

    handles = [
        Line2D([0], [0], marker=MARKERS[p], color="none",
               markerfacecolor="white", markeredgecolor="black",
               markeredgewidth=0.7, markersize=5.5,
               label="Prevalence = " + (f"{p:.2f}"[1:] if f"{p:.2f}".startswith("0") else f"{p:.2f}"))
        for p in MARKERS
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, -0.02), handletextpad=0.4, columnspacing=1.1,
        title="Faking prevalence", title_fontsize=TICK,
    )
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {FIG}")
    print(f"Smallest lettering in the 6.5-in figure: {TICK:.1f} pt "
          "(tick and legend); axis labels "
          f"{LABEL:.1f} pt; panel titles {TITLE:.1f} pt.")


if __name__ == "__main__":
    main()
