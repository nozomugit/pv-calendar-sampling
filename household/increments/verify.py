"""Audit aggregate outputs. Does not need access to individual meter readings."""

from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent / "results"


def read(name):
    return pd.read_csv(root / f"{name}.csv")


def same(left, right):
    np.testing.assert_allclose(left, right, atol=1e-7, rtol=0)


def stats(v):
    return [v.iloc[0], *np.quantile(v.iloc[1:], [0.025, 0.975, 0.5])]


rules = read("rules").set_index("rule")
pairs = read("pairs")
draws = read("paired_draws") if (root / "paired_draws.csv").exists() else None
if draws is not None:
    assert draws.shape == (2001, 12) and draws.notna().all().all()
same(rules.loss + rules.benefit, 152.9169050447)
for p in pairs.itertuples():
    x, y = p.before, p.after
    same(rules.loc[x, "loss"] - rules.loc[y, "loss"], p.gain)
    if draws is not None:
        same(stats(draws[x + y]), [p.gain, p.lo, p.hi, p.median])
    same(p.total, [p.per_change * p.changed, p.gain * 299])
    same(p.pct, 100 * p.changed / 299)
    assert p.better + p.worse == p.changed
    print(f"{x:>4} -> {y:<6} {p.gain:7.4f} [{p.lo:7.4f}, {p.hi:7.4f}]")
for p in read("differences").itertuples():
    if draws is not None:
        same(
            stats(draws[p.contrast_minus_AAD] - draws.AAD),
            [p.gain, p.lo, p.hi, p.median],
        )
if draws is not None:
    same(draws.AAD, draws.AM + draws.MAD)
if draws is not None:
    same(draws.MMD, draws.MAD + draws.ADMD)
if draws is not None:
    same(draws.RAF, draws.RARAD + draws.RADF)
for p in read("screened").itertuples():
    assert p.n == 53
    same(p.loss1 - p.loss2, p.gain)
t = read("target").iloc[0]
same(
    t.gain + t.universal_minus_selective,
    rules.loc["A", "loss"] - rules.loc["AD", "loss"],
)
assert (t.asked, t.changed, t.better, t.worse) == (126, 24, 19, 5)

assert len(pairs) == 12 and len(read("differences")) == 5
pen = read("ridge_sensitivity").set_index(["baseline", "lambda"])
assert len(pen) == 6
for base in ["A", "M"]:
    for alpha in [1, 10, 100]:
        row = pen.loc[(base, alpha)]
        same(row.loss_base - row.loss_plus_D, row.gain)
        assert row.changed == row.better + row.worse
        assert row.lo <= row["median"] <= row.hi
        if alpha == 10:
            ref = pairs[(pairs.before == base) & (pairs.after == base + "D")].iloc[0]
            same([row.gain, row.lo, row.hi], [ref.gain, ref.lo, ref.hi])
print("Aggregate checks passed.")
if draws is not None:
    print("Also verified paired percentiles from all 2,000 resamples.")
