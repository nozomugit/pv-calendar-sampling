"""Render the incremental decisions chart from the public aggregate tables."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("results")
pairs = pd.read_csv(root / "pairs.csv").set_index(["before", "after"])
cal = pd.read_csv(root / "calendar_contrasts.csv").set_index("comparison")
rows = [
    pairs.loc[("A", "AD")],
    pairs.loc[("AD", "ADS")],
    cal.loc["AD_to_ADads30"],
    pairs.loc[("AD", "replay")],
]
labels = ["Add daytime use", "Add daily SD", "Add 30-day statistics", "Use full replay"]
matplotlib.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8294A0",
        "text.color": "#142D3B",
        "axes.labelcolor": "#142D3B",
        "xtick.color": "#142D3B",
        "ytick.color": "#142D3B",
    }
)
fig, ax = plt.subplots(figsize=(4.45, 2.58))
fig.subplots_adjust(left=0.38, right=0.88, bottom=0.22, top=0.99)
ax.set_xlim(-1, 5.8)
ax.set_ylim(-0.50, 5.38)
ax.axvline(0, color="#21384B", lw=0.8)
ax.grid(axis="x", color="#d7dfe3", lw=0.6)
ax.set_axisbelow(True)
ax.set_xlabel("Gain (CU per home per year)", labelpad=3)
ax.set_xticks(np.arange(-1, 6))
y = [4.2, 1.9, 0.97, 0.04]
ax.set_yticks(y, labels)
ax.tick_params(axis="y", length=0, pad=4)
for a, label in [(5.0, "From annual use only"), (2.68, "From both annual totals")]:
    ax.text(
        -0.69,
        a,
        label,
        transform=ax.get_yaxis_transform(),
        fontsize=8.8,
        weight="bold",
        va="center",
        bbox={"facecolor": "white", "alpha": 1, "edgecolor": "none", "pad": 0.6},
    )
share = 100 * rows[0].gain / pairs.loc[("A", "replay"), "gain"]
ax.text(
    -0.69,
    3.49,
    f"{share:.0f}% of the gap to replay",
    transform=ax.get_yaxis_transform(),
    fontsize=8.4,
    weight="bold",
    color="#006C6C",
    va="center",
    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
)
for i, r in enumerate(rows):
    col = "#006C6C" if r.lo > 0 else "#345071"
    ax.plot([r.lo, r.hi], [y[i]] * 2, color=col, lw=1.5)
    ax.scatter([r.gain], [y[i]], s=24, color=col, edgecolor="white", lw=0.6, zorder=4)
    ax.text(
        1.225,
        y[i],
        f"{r.gain:.2f}".replace("-", "−"),
        va="center",
        ha="right",
        transform=ax.get_yaxis_transform(),
        weight="bold",
        fontsize=9,
    )
plt.savefig("incremental.png", dpi=450, bbox_inches="tight", pad_inches=0.04)
