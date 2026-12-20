"""Run after prepare.py and before combine.py."""

from model import Sample, Experiment, np, ci, save, score_ridge, pd

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from ratnam import clean_mask

d = Sample()
e = Experiment(d)
dates = pd.date_range("2010-07-01", "2011-06-30")
day = d.z[:2].sum(3)
M = np.stack(
    [
        day[:, :, dates.month == m].sum(2)
        for m in [7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]
    ],
    axis=-1,
)
A = M.sum(2, keepdims=True)


def window(f, t):
    return d.z[:2, :, :, 2 * f : 2 * t].sum((2, 3))[..., None]


D = window(9, 16)


def cat(a, b):
    return np.concatenate((a, b), 2)


np.testing.assert_allclose(A[:, :, 0], d.s[:, :, 0] * 17520)
np.testing.assert_allclose(D[:, :, 0], d.s[:, :, 1] * 5110)
X = dict(
    A=A,
    D=D,
    AD=cat(A, D),
    M=M,
    MD=cat(M, D),
    A08=cat(A, window(8, 15)),
    A10=cat(A, window(10, 17)),
    Ashort=cat(A, window(10, 16)),
)
models = {}
pred = {}
for name, x in X.items():
    r, k = e.evaluate(x)
    models[name] = r
    pred[name] = k
    for a, b, w, n, y, my, _ in e.chunks:
        for ii in [0, 97]:
            repeated = np.repeat(a, w[ii].astype(int))
            sc = StandardScaler().fit(x[0, repeated])
            fit = Ridge(alpha=10, solver="cholesky").fit(
                sc.transform(x[0, repeated]), e.train[repeated]
            )
            v = fit.predict(sc.transform(x[1, b]))
            exact = score_ridge(
                x[0, a], x[1, b], w[ii : ii + 1], n[ii : ii + 1], y, my[ii : ii + 1], 10
            )[0]
            np.testing.assert_allclose(v, exact, atol=1e-7, rtol=0)
            if ii == 0:
                np.testing.assert_array_equal(v.argmax(1), k[b])
np.testing.assert_allclose(
    ci(models["A"] - models["AD"])[:3],
    [2.8200778256, 0.8771832800, 5.4916241139],
    atol=1e-8,
    rtol=0,
)
pairs = [
    ("A", "AD"),
    ("M", "MD"),
    ("A", "M"),
    ("M", "AD"),
    ("AD", "MD"),
    ("D", "AD"),
    ("A", "A08"),
    ("A", "A10"),
    ("A", "Ashort"),
]
out = []
for key, k in pred.items():
    out.append(
        [
            key,
            *ci(models[key]),
            e.opt.mean() - models[key][0],
            k.sum(),
            (k == e.test.argmax(1)).sum(),
        ]
    )
print(
    save(out, "rule loss lo hi median benefit kw exact", "rules").to_string(index=False)
)
out = []
diff = {}
for i, j in pairs:
    u, v = pred[i], pred[j]
    gain = e.loss[d.i, u] - e.loss[d.i, v]
    changes = (u != v).sum()
    r = diff[i + j] = models[i] - models[j]
    np.testing.assert_allclose(gain.mean(), r[0])
    out.append(
        [
            i,
            j,
            *ci(r),
            changes,
            (gain > 1e-8).sum(),
            (gain < -1e-8).sum(),
            100 * changes / d.n,
            gain.sum() / changes,
            gain.sum(),
        ]
    )
print(
    save(
        out,
        "before after gain lo hi median changed better worse pct per_change total",
        "pairs",
    ).to_string(index=False)
)
out = []
for nm, r in diff.items():
    if nm not in ["MMD", "RARAD", "AA08", "AA10", "AAshort"]:
        continue
    out.append([nm, *ci(r - diff["AAD"])])
print(
    save(out, "contrast_minus_AAD gain lo hi median", "differences").to_string(
        index=False
    )
)
save(np.column_stack(list(diff.values())), " ".join(diff), "paired_draws")
# Fixed test subset, original 299-household training design. No reselected folds.
pc = np.load("meters.npz")
keep = np.isfinite(pc["GC"]).all((0, 2, 3)) & np.isfinite(pc["PV"]).all((0, 2, 3))
ok = clean_mask(np.arange(1, 301))[keep]
assert ok.sum() == 53
out = []
for a, b in [("A", "AD"), ("M", "MD")]:
    l, m = [e.loss[d.i, pred[v]][ok] for v in [a, b]]
    out.append([a, b, ok.sum(), l.mean(), m.mean(), (l - m).mean(), (l != m).sum()])
print(
    save(out, "before after n loss1 loss2 gain changed", "screened").to_string(
        index=False
    )
)
