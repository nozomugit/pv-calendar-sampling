"""Merge private replay predictions and paired ridge summary vectors without releasing meter data."""

from model import Sample, Experiment, np, ci, save, pd, OUT

d = Sample()
e = Experiment(d)
caps = np.load("private_caps.npy")
full = np.load("private_full.npz")
pr = {a: caps[0, j] for j, a in enumerate(["RA", "RAD"])}
loss = {
    a: (e.loss[d.i, caps[:, j]] * d.w).sum(1) / d.nw
    for j, a in enumerate(["RA", "RAD"])
}
pr["F"] = full["choices"]
loss["F"] = full["loss"]


def read(f):
    return pd.read_csv(OUT / (f + ".csv"))


def write(t, f):
    t.to_csv(OUT / (f + ".csv"), float_format="%.10f", index=False)


m = read("rules")
p = read("pairs")
q = read("differences")
t = read("paired_draws")
for nm, k in pr.items():
    assert nm not in m.rule.values
    m.loc[len(m)] = [
        nm,
        *ci(loss[nm]),
        e.opt.mean() - loss[nm][0],
        k.sum(),
        (k == e.test.argmax(1)).sum(),
    ]
for i, j in [("RA", "RAD"), ("RAD", "F"), ("RA", "F")]:
    u, v = pr[i], pr[j]
    gain = e.loss[d.i, u] - e.loss[d.i, v]
    changes = (u != v).sum()
    r = loss[i] - loss[j]
    np.testing.assert_allclose(gain.mean(), r[0])
    t[i + j] = r
    p.loc[len(p)] = [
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
q.loc[len(q)] = ["RARAD", *ci(t.RARAD.to_numpy() - t.AAD.to_numpy())]
write(t, "paired_draws")
write(m, "rules")
write(p, "pairs")
write(q, "differences")
print(
    m.tail(3).to_string(index=False),
    p.tail(3).to_string(index=False),
    q.tail(1).to_string(index=False),
    sep="\n",
)
