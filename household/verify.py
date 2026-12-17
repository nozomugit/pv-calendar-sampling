"""Offline checks using only the published aggregate tables."""

from pathlib import Path

import numpy as np
import pandas as pd


def get(name):
    return pd.read_csv(Path("results") / (name + ".csv"))


def eq(a, b, tol=2e-7):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


b = get("benchmarks").set_index("model")
p = get("pairs").set_index(["before", "after"])
m = get("scenarios")
q = get("charging")
f = get("energy").set_index("group")
u = get("influence").iloc[0]
t = get("calendar").set_index(["design", "blocks"])
v = get("calendar_contrasts").set_index("comparison")
profiles = get("profile_controls").set_index("input")
for _, r in b.iterrows():
    freq = r[[f"k{i}" for i in range(9)]].to_numpy(float)
    eq([sum(freq), freq @ np.arange(9), freq[-1]], [299, r.kw, r.cap8])
    eq(r.loss + r.benefit, b.loc["oracle", "benefit"])
eq(
    b.loc[["U", "A", "AD", "ADS", "replay", "oracle"], "loss"],
    [24.50182489, 8.85778624, 6.03770842, 6.07322633, 4.20601821, 0],
)
eq(b.loc["U", "k1"], 299)
eq(b.loc[["A", "AD", "replay"], "kw"], [411, 405, 443])
eq(b.loc[["A", "AD", "replay"], "exact"], [209, 217, 234])
for (i, j), r in p.iterrows():
    eq(r.gain, b.loc[i, "loss"] - b.loc[j, "loss"])
    eq(r.gain * 299, r.gains + r.losses)
    eq(r.changed, r.up + r.down)
    eq(r.changed, r.better + r.worse)
    eq(b.loc[i, "exact"] + r.newly_exact - r.no_longer_exact, b.loc[j, "exact"])
    assert r.lo <= r["median"] <= r.hi
r = p.loc[("A", "AD")]
eq([r.gain, r.lo, r.hi], [2.82007783, 0.87718328, 5.49162411])
eq([r.better, r.worse, r.up, r.down], [19, 6, 9, 16])
eq(p.loc[("AD", "replay"), ["gain", "lo", "hi"]], [1.83169021, 0.70998584, 4.65360865])
eq(
    f.loc[
        ["up", "down", "same"],
        ["homes", "kw", "self_kwh", "exports_kwh", "cost", "gain"],
    ].sum(),
    f.loc["all", ["homes", "kw", "self_kwh", "exports_kwh", "cost", "gain"]],
)
eq(0.30 * f.self_kwh + 0.05 * f.exports_kwh - f.cost, f.gain)
eq(f.loc["all", "gain"], 299 * r.gain)
eq(
    [u.pct_of_loss, u.pct_of_best],
    [100 * r.gain / b.loc["A", "loss"], 100 * r.gain / b.loc["oracle", "benefit"]],
)
eq([u.positive, u.smallest, u.largest], [100, 1.892556, 3.022759], 1e-6)
eq(profiles.loc["full", "loss"], b.loc["replay", "loss"])
eq(profiles.loc[["scaled_A", "scaled_AD"], "loss"], [8.497416, 5.531089], 1e-6)
eq(m.A - m.AD, m.gain)
eq(m.better + m.worse, m.changed)
eq(m.iloc[0][["A", "AD", "ADS"]].astype(float), b.loc[["A", "AD", "ADS"], "loss"])
assert (m.capA == 0).all() and (m.capAD == 0).all()


def base(meter):
    return m[
        (m.meter == meter)
        & (m.alpha == 10)
        & (m["import"] == 0.3)
        & (m["export"] == 0.05)
        & (m.cost == 160)
    ].set_index("charging")


for row in q.itertuples():
    s = base(row.meter)
    eq(s.loc[row.comparison.split("_")[0], "gain"] - s.loc["noon", "gain"], row.gain)
eq(base("GC_CL").loc["noon", "gain"], 2.56473469)
eq(base("GC_CL").loc["measured", "gain"], 5.3059438, 1e-6)
eq(
    base("screened").loc["measured", ["n", "gain"]].astype(float),
    [53, 1.085819],
    1.0e-6,
)
for (label, j), row in t.iterrows():
    assert len(label) == row.fields and row.rotations == (365 if j == 1 else 73)
for name in ("ad", "Ad", "ads", "Ads", "ADs", "ADads"):
    eq(
        t.loc[(name, 1), "loss"] - t.loc[(name, 30), "loss"],
        v.loc[name + "_spread", "gain"],
    )
for a, c in [("ad", "Ad"), ("ads", "Ads")]:
    eq(
        v.loc[a + "_spread", "gain"] - v.loc[c + "_spread", "gain"],
        v.loc[a + "_minus_" + c, "gain"],
    )


def value(x):
    return t.loc[(x[:-2], 30), "loss"] if x.endswith("30") else b.loc[x, "loss"]


for name, row in v.iterrows():
    if "_to_" in name:
        a, c = name.split("_to_")
        eq(value(a) - value(c), row.gain)
eq(v.loc["ad_minus_Ad", ["gain", "lo", "hi"]], [1.652187, 0.882239, 2.438718], 1e-6)
eq(v.loc["AD_to_ADads30", ["gain", "lo", "hi"]], [0.117976, -0.406569, 1.491285], 1e-6)
g = get("capacity_steps").set_index("step_kw")
h = get("step_contrasts").set_index("contrast")
eq(g.loss_A - g.loss_AD, g.gain)
eq(g.loss_A - g.loss_replay, g.gap)
eq(100 * g.gain / g.gap, g.pct_gap)
eq(g.better + g.worse, g.changed)
eq(100 * g.changed / g.homes, g.pct_changed)
eq(g.net_total, g.gain * g.homes)
eq(g.net_total, g.net_per_change * g.changed)
eq(g.net_per_change, g.both_benefit_changed - g.annual_benefit_changed)
eq([g.loc[1, "changed"], g.loc[1, "net_total"]], [r.changed, f.loc["all", "gain"]])
eq(g.loc[1, ["gain", "gain_lo", "gain_hi"]], r[["gain", "lo", "hi"]])
eq(g.loc[1, ["gap", "gap_lo", "gap_hi"]], p.loc[("A", "replay"), ["gain", "lo", "hi"]])
eq(
    g.loc[0.5, ["changed", "better", "worse", "gain", "gain_lo", "gain_hi"]],
    [64, 46, 18, 2.75033443, 1.17141185, 5.33175167],
)
for field, contrast in [("gain", "gain"), ("pct_changed", "changed_percentage_points")]:
    eq(g.loc[0.5, field] - g.loc[1, field], h.loc[contrast, "difference"])
assert h.loc["gain", "lo"] < 0 < h.loc["gain", "hi"]
assert h.loc["changed_percentage_points", "lo"] > 0
print(
    "PASS: capacity increments, household decisions, paired gains, alternative profiles, meter boundaries, prices, calendar comparisons, influence and energy accounts."
)
