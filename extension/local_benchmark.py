"""Direct local selection from historical sample days with a common prior PV profile.
Outcome-year generation never enters a decision. Prices fixed as in the manuscript.
"""

from conditional import *

m = np.load(ROOT / "cams" / "meter.npz")
x = m["kwh"]
grid = pd.read_csv(ROOT / "grid" / "tokyo_hourly.csv")
d = pd.to_datetime(grid.start_jst)
p = grid.pv_mw[(d >= "2017-06-01") & (d < "2018-06-01")].to_numpy()
assert p.shape == (8760,)
shape = np.repeat(p / (2 * p.sum()), 2).reshape(365, 48)
b = np.random.default_rng(2801).multinomial(
    len(x), np.full(len(x), 1 / len(x)), size=5000
).astype(float) / len(x)
rows = []
for scale in [800, 1000, 1200]:
    hpv = scale * shape
    obs = x[:, :365].copy()
    obs[:, :, 22:26] += 1
    netday = np.stack(
        [
            (0.25 * np.minimum(obs, k * hpv) + 0.05 * k * hpv).sum(2) - k * COST / 365
            for k in A
        ],
        axis=-1,
    )
    future = net(x[:, 365:], aligned()[None] * scale, True)
    regrets = {}
    for j in [1, 5, 30, 365]:
        windows = calendars(j) if j != 365 else [np.arange(365)]
        acts = np.stack([netday[:, w].mean(1).argmax(1) for w in windows])
        regret = (future.max(1) - future[np.arange(len(x)), acts]).mean(0)
        regrets[j] = regret
        delta = regrets[1] - regret
        rows.append(
            [
                scale,
                j,
                acts.mean(),
                regret.mean(),
                delta.mean(),
                *np.quantile(b @ delta, [0.025, 0.975]),
            ]
        )
t = pd.DataFrame(
    rows,
    columns=[
        "yield_annual",
        "blocks_or_full",
        "mean_kw",
        "loss_213d",
        "gain_vs1",
        "lo_fixed",
        "hi_fixed",
    ],
)
print(t)
t.to_csv(OUT / "japan_local.csv", index=False)
