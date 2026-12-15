from pathlib import Path
import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path("outputs")


def read(s):
    return pd.read_csv(D / (s + ".csv"))


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#303030",
        "axes.linewidth": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.labelpad": 3,
    }
)
t = read("spells").query('ev=="day" and fee==160')
f, a = plt.subplots(figsize=(3.32, 2.13))
js = sorted(t.spells.unique())
for i, j in enumerate(js):
    z = t.loc[t.spells == j, "mean"]
    c = "#00665D" if j == 5 else "#183047"
    a.vlines(i, z.min(), z.max(), color=c, lw=0.85)
    a.vlines(i, z.quantile(0.25), z.quantile(0.75), color=c, lw=6)
    a.scatter(i, z.mean(), s=12, color="white", edgecolor=c, lw=0.7, zorder=3)
full = read("design").query("ev=='day' and fee==160 and method=='Full'")["mean"].item()
a.axhline(full, color="#95391C", ls="--", lw=0.9)
a.set_ylim(6, 12.55)
a.set_yticks(np.arange(6, 13))
a.grid(axis="y", color="#E1E5EA", lw=0.45)
a.set_axisbelow(True)
a.set_xlim(-0.55, 7.55)
a.set_xticks(range(8), js)
a.set_xlabel("Number of blocks sharing 30 days")
a.set_ylabel("Mean loss (CU/home/year)")
a.annotate(
    "5 blocks of 6 days",
    xy=(3, 8.7),
    xytext=(3.1, 11.3),
    arrowprops={"arrowstyle": "->", "lw": 0.7, "color": "#00665D"},
    color="#00665D",
    fontsize=7.4,
)
f.tight_layout(pad=0.23)
f.savefig("ICP_figure.png", dpi=550)
