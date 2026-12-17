"""Compare two nested capacity grids with the same held-out postcodes.

Pair the full prior demand trace with the training roofs once on the fine
grid. Subsetting the net returns before maximisation recovers integer-kW
decisions. No household estimates or bootstrap records are written.
"""

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from model import OUT, B, Experiment, Sample, ci, np, pd, save, score_ridge

steps = np.arange(17) / 2
d = Sample()
e = Experiment(d)
grids = (1.0, 0.5)
selectors = {s: np.arange(0, len(steps), int(2 * s)) for s in grids}
models = ("A", "AD", "D", "replay")
# Axis order: grid, predictor set, bootstrap draw, household.
picks = {s: {k: np.empty((B + 1, d.n), np.int8) for k in models} for s in grids}


def returns(load, solar):
    generation = solar.sum(axis=(-2, -1))
    return np.stack(
        [
            0.25 * np.minimum(load, solar * k).sum(axis=(-2, -1))
            + k * (0.05 * generation - 160)
            for k in steps
        ],
        axis=-1,
    )


training, testing = returns(d.z[1:], d.pv[1:])
np.testing.assert_allclose(training[:, ::2], e.train)
np.testing.assert_allclose(testing[:, ::2], e.test)
for a, b, w, n, _, _, _ in e.chunks:
    y = training[a]
    for key, cols in (("A", [0]), ("AD", [0, 1]), ("D", [1])):
        x = d.s[0, a][:, cols]
        z = d.s[1, b][:, cols]
        pred = score_ridge(x, z, w, n, y, w @ y / n, 10.0)
        for t in (0, 12, B):
            m = np.repeat(np.arange(len(a)), w[t].astype(int))
            scaler = StandardScaler()
            ref = (
                Ridge(alpha=10)
                .fit(scaler.fit_transform(x[m]), y[m])
                .predict(scaler.transform(z))
            )
            np.testing.assert_allclose(ref, pred[t], atol=1e-7, rtol=1e-9)
        for s, idx in selectors.items():
            picks[s][key][:, b] = pred[:, :, idx].argmax(2)
    solar = d.pv[1, a].reshape(len(a), -1)
    mask = (solar > 0).any(0)
    solar = np.ascontiguousarray(solar[:, mask])
    load = np.ascontiguousarray(d.z[1, b].reshape(len(b), -1)[:, mask])
    pairs = np.zeros((len(a), len(b), len(steps)))
    for slot, k in enumerate(steps[1:], 1):
        g = k * solar
        base = 0.05 * g.sum(1) - k * 160
        for j, z in enumerate(load):
            pairs[:, j, slot] = 0.25 * np.minimum(g, z).sum(1) + base
    pred = (w @ pairs.reshape(len(a), -1) / n).reshape(B + 1, len(b), -1)
    for t in (0, 33):
        direct = np.average(returns(d.z[1, b[0]], d.pv[1, a]), axis=0, weights=w[t])
        np.testing.assert_allclose(pred[t, 0], direct, atol=1e-8)
    for s, idx in selectors.items():
        picks[s]["replay"][:, b] = pred[:, :, idx].argmax(2)
    print("Evaluated held-out homes:", len(b), flush=True)

rows = []
gains = {}
rates = {}
for s, idx in selectors.items():
    v = testing[:, idx]
    opt = v.max(1)
    cap = picks[s]
    loss = {name: opt - v[d.i, k] for name, k in cap.items()}
    avg = {name: (arr * d.w).sum(1) / d.nw for name, arr in loss.items()}
    diff = loss["A"] - loss["AD"]
    changed = cap["A"] != cap["AD"]
    count = (changed * d.w).sum(1)
    rates[s] = 100 * count / d.nw
    gains[s] = avg["A"] - avg["AD"]
    gap = avg["A"] - avg["replay"]
    assert gap[0] > 0 and count[0] > 0
    z = diff[0, changed[0]]
    share = 100 * gains[s][0] / gap[0]
    assert np.isclose(z.sum(), d.n * gains[s][0])
    rows.append(
        [
            s,
            d.n,
            len(idx),
            opt.mean(),
            *(avg[k][0] for k in models),
            *ci(gains[s]),
            *ci(gap),
            share,
            int(count[0]),
            *ci(rates[s]),
            sum(z > 1e-8),
            sum(z < -1e-8),
            z.sum(),
            z.mean(),
            np.median(z),
            opt[changed[0]].mean(),
            (opt - loss["A"][0])[changed[0]].mean(),
            (opt - loss["AD"][0])[changed[0]].mean(),
            (steps[idx][cap["A"][0]]).sum(),
            (steps[idx][cap["AD"][0]]).sum(),
        ]
    )
df = save(
    rows,
    "step_kw homes candidates mean_best loss_A loss_AD loss_D loss_replay gain gain_lo gain_hi gain_median gap gap_lo gap_hi gap_median pct_gap changed pct_changed pct_changed_lo pct_changed_hi pct_changed_median better worse net_total net_per_change median_per_change best_per_change annual_benefit_changed both_benefit_changed kw_A kw_AD",
    "capacity_steps",
)
changes = save(
    [
        ["gain", *ci(gains[0.5] - gains[1.0])],
        ["changed_percentage_points", *ci(rates[0.5] - rates[1.0])],
    ],
    "contrast difference lo hi median",
    "step_contrasts",
)
old = pd.read_csv(OUT / "benchmarks.csv").set_index("model")
for k in models:
    np.testing.assert_allclose(
        df.loc[0, "loss_" + k], old.loc[k, "loss"], rtol=0, atol=1.0e-8
    )
print(df.T.to_string())
print(changes.to_string(index=False))
