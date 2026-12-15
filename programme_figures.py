"""Render the two conference figures from pooled CSV files."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

outputs = Path("outputs")
navy, green, ink, grid = "#193757", "#007565", "#222932", "#DDE3E6"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#727980",
        "axes.linewidth": 0.55,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.major.size": 2,
        "ytick.major.size": 0,
        "axes.labelpad": 4,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.axisbelow": True,
    }
)


def render_calendar():
    t = pd.read_csv(outputs / "spells.csv").query("ev=='day' and fee==160")
    f, ax = plt.subplots(figsize=(3.33, 2.23))
    js = sorted(t.spells.unique())
    for i, j in enumerate(js):
        a = t.loc[t.spells == j, "mean"]
        co = green if j == 5 else navy
        ax.vlines(i, a.min(), a.max(), color=co, lw=1)
        ax.vlines(i, a.quantile(0.25), a.quantile(0.75), color=co, lw=6.5)
        ax.scatter(i, a.mean(), s=15, color="white", edgecolor=co, lw=0.9, zorder=4)
    full = (
        pd.read_csv(outputs / "refit.csv").query("comparison=='Full'").estimate.item()
    )
    ax.axhline(full, color="#984b25", dashes=(4, 2.5), lw=0.9, zorder=1)
    ax.set_ylim(6, 12.5)
    ax.set_yticks(np.arange(6, 13))
    ax.grid(axis="y", color=grid, lw=0.45)
    ax.set_xlim(-0.52, len(js) - 0.5)
    ax.set_xticks(range(len(js)), js)
    ax.set_xlabel("Number of blocks covering 30 days")
    ax.set_ylabel("Loss (CU per home per year)")
    ax.annotate(
        "Five 6-day blocks",
        xy=(3, 8.77),
        xytext=(3.02, 11.26),
        arrowprops={"arrowstyle": "->", "lw": 0.75, "color": green},
        color=green,
        fontsize=7.8,
    )
    f.tight_layout(pad=0.28)
    f.savefig("calendar.png", dpi=600)
    plt.close(f)


def render_portfolio():
    t = pd.read_csv(outputs / "municipal_contrasts.csv")
    f, ax = plt.subplots(figsize=(3.33, 2.06))
    limits = ["2", "3", "4", "8"]
    y = np.arange(len(limits))[::-1]
    for series, co, symbol, label, off in [
        ("1", navy, "o", "Sample only", 0.14),
        ("Bill+1", green, "s", "With annual total", -0.14),
    ]:
        r = "30" if series == "1" else "Bill+30"
        z = t[(t.policy == series) & (t.reference == r)].set_index("cap").loc[limits]
        mid = z["difference"].values
        ax.errorbar(
            mid,
            y + off,
            xerr=[mid - z.lo.values, z.hi.values - mid],
            lw=1,
            fmt=symbol,
            markersize=4,
            label=label,
            color=co,
            capsize=1.7,
            capthick=0.75,
        )
    ax.set_yticks(y, ["2 kW", "3 kW", "4 kW", "No cap"])
    ax.set_ylim(-0.5, 3.58)
    ax.set_xlim(-0.05, 3.5)
    ax.set_xticks(range(4))
    ax.grid(axis="x", color=grid, lw=0.55)
    ax.axvline(0, lw=0.65, color="#8A9499")
    ax.set_xlabel("Loss reduction (CU per home per year)")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.22, 1.025),
        frameon=False,
        ncol=2,
        handletextpad=0.35,
        columnspacing=1.15,
        handlelength=1.3,
        borderaxespad=0,
    )
    f.tight_layout(pad=0.26)
    f.savefig("portfolios.png", dpi=600)
    plt.close(f)


if __name__ == "__main__":
    render_calendar()
    render_portfolio()
