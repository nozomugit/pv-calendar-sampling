"""Paired information effects across meter boundaries, EV schedules and prices."""

from model import Sample, Experiment, np, ci, save
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def independent_check(e, x, loss, alpha):
    d = e.d
    for t in (0, 1, 37, 2000):
        k = np.zeros(d.n, int)
        for a, b in d.folds:
            rows = np.repeat(a, d.w[t, a].astype(int))
            scaler = StandardScaler()
            fit = Ridge(alpha=alpha).fit(
                scaler.fit_transform(x[0, rows]), e.train[rows]
            )
            k[b] = fit.predict(scaler.transform(x[1, b])).argmax(1)
        np.testing.assert_allclose(
            np.average(e.loss[d.i, k], weights=d.w[t]), loss[t], atol=1e-8
        )


def scenario(d, meter, p=0.30, q=0.05, c=160, h=None, alpha=10):
    e = Experiment(d, p, q, c, h)
    fits = [e.evaluate(d.s[:, :, :k], alpha) for k in [1, 2, 3]]
    (a, u), (b, v), (s, ks) = fits
    for j, (loss, k) in enumerate(fits):
        if h is None and p == 0.30 and q == 0.05 and c == 160:
            independent_check(e, d.s[:, :, : j + 1], loss, alpha)
    diff = e.loss[d.i, u] - e.loss[d.i, v]
    rows.append(
        [
            meter,
            d.n,
            p,
            q,
            c,
            {None: "measured", 22: "noon", 36: "evening"}[h],
            alpha,
            e.opt.mean(),
            a[0],
            b[0],
            s[0],
            *ci(a - b),
            u.sum(),
            v.sum(),
            (u != v).sum(),
            (diff > 1e-8).sum(),
            (diff < -1e-8).sum(),
            (u == 8).sum(),
            (v == 8).sum(),
            (e.test.argmax(1) == 8).sum(),
        ]
    )
    return a - b


rows = []
evrows = []
for meter in ["GC", "GC_CL", "screened"]:
    d = Sample(cl=meter == "GC_CL", screen=meter == "screened")
    measured = scenario(d, meter)
    if meter != "screened":
        noon = scenario(d, meter, h=22)
        evening = scenario(d, meter, h=36)
        evrows.extend(
            [
                [meter, "measured_minus_noon", *ci(measured - noon)],
                [meter, "evening_minus_noon", *ci(evening - noon)],
            ]
        )
        for p, q in [(0.20, 0.05), (0.40, 0.05), (0.30, 0.10)]:
            scenario(d, meter, p, q)
        for c in (110, 210):
            scenario(d, meter, c=c)
        for alpha in (1, 100):
            scenario(d, meter, alpha=alpha)
    del d
print(
    save(
        rows,
        "meter n import export cost charging alpha optimum A AD ADS gain lo hi median kwA kwAD changed better worse capA capAD capBest",
        "scenarios",
    ).to_string(index=False)
)
print(
    save(evrows, "meter comparison gain lo hi median", "charging").to_string(
        index=False
    )
)
