"""Evaluate no household data, summaries and replay of all half-hour loads."""

from model import Sample, Experiment, income, K, B, np, save, ci
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def replay(e):
    """Revalue a test home's previous load under every training PV history.
    Refit each empirical PV distribution by weighting the training profiles.
    All outcomes are scored in the subsequent fiscal year.
    """
    d = e.d
    p, q, c, ev = e.params
    assert ev is None
    cap = np.empty((B + 1, d.n), dtype=np.int16)
    for a, b, w, n, _, _, _ in e.chunks:
        z = d.z[1, b].reshape(len(b), -1)
        sun = d.pv[1, a].reshape(len(a), -1)
        use = (sun > 0).any(0)
        assert (z >= 0).all() and (sun >= 0).all()
        z = np.ascontiguousarray(z[:, use])
        sun = np.ascontiguousarray(sun[:, use])
        gen = sun.sum(1)
        pairs = np.zeros((len(a), len(b), len(K)))
        for k in K[1:]:
            g = k * sun
            for j, v in enumerate(z):
                pairs[:, j, k] = (p - q) * np.minimum(g, v).sum(1) + k * (q * gen - c)
        net = (w @ pairs.reshape(len(a), -1) / n).reshape(B + 1, len(b), -1)
        for ix in [0, 33]:
            check = np.average(
                income(
                    np.broadcast_to(d.z[1, b[0]], d.pv[1, a].shape), d.pv[1, a], p, q, c
                ),
                axis=0,
                weights=w[ix],
            )
            np.testing.assert_allclose(check, net[ix, 0], atol=1e-8)
        cap[:, b] = net.argmax(-1)
    return (e.loss[d.i, cap] * d.w).sum(1) / d.nw, cap[0]


def other_full(e):
    """Two descriptive algorithms using all half hours, without refit intervals."""
    d = e.d
    mean = np.zeros(d.n, int)
    ridge = mean.copy()
    for a, b in d.folds:
        mean[b] = income(d.z[1, b], d.pv[1, a].mean(0), *e.params).argmax(1)
        scaler = StandardScaler()
        x = scaler.fit_transform(d.z[0, a].reshape(len(a), -1))
        u = scaler.transform(d.z[1, b].reshape(len(b), -1))
        ridge[b] = (
            Ridge(alpha=10, solver="cholesky").fit(x, e.train[a]).predict(u).argmax(1)
        )
    return {"mean_profile": mean, "raw_ridge": ridge}


def main():
    d = Sample()
    e = Experiment(d)
    r = {}
    ks = {}
    for name, x in zip(
        ["U", "A", "D", "AD", "ADS"],
        [None, d.s[:, :, :1], d.s[:, :, 1:2], d.s[:, :, :2], d.s],
    ):
        r[name], ks[name] = e.evaluate(x)
    for a, b in d.folds:
        assert (ks["U"][b] == e.train[a].mean(0).argmax()).all()
    r["previous_own"], ks["previous_own"] = e.benchmark(e.train.argmax(1))
    r["oracle"], ks["oracle"] = e.benchmark(e.test.argmax(1))
    r["replay"], ks["replay"] = replay(e)
    for name, k in other_full(e).items():
        ks[name] = k
        r[name] = np.array([e.loss[d.i, k].mean(), np.nan])
    rows = []
    for name, k in ks.items():
        loss = e.loss[d.i, k]
        np.testing.assert_allclose(loss.mean(), r[name][0], atol=1e-10)
        rows.append(
            [
                name,
                *ci(r[name]),
                e.opt.mean() - loss.mean(),
                k.sum(),
                (k == ks["oracle"]).sum(),
                np.quantile(loss, 0.90),
                (k == 8).sum(),
                *np.bincount(k, minlength=9),
            ]
        )
    print(
        save(
            rows,
            "model loss lo hi median benefit kw exact p90 cap8 k0 k1 k2 k3 k4 k5 k6 k7 k8",
            "benchmarks",
        ).to_string(index=False)
    )
    comparisons = []
    flows = []
    for a, b in [
        ("U", "A"),
        ("A", "AD"),
        ("D", "AD"),
        ("A", "D"),
        ("AD", "ADS"),
        ("AD", "replay"),
        ("ADS", "replay"),
        ("A", "replay"),
        ("replay", "previous_own"),
        ("AD", "previous_own"),
    ]:
        u, v = ks[a], ks[b]
        changes = v - u
        gain = e.loss[d.i, u] - e.loss[d.i, v]
        better = gain > 1.0e-8
        worse = gain < -1.0e-8
        best = ks["oracle"]
        comparisons.append(
            [
                a,
                b,
                *ci(r[a] - r[b]),
                (changes != 0).sum(),
                (changes > 0).sum(),
                (changes < 0).sum(),
                better.sum(),
                worse.sum(),
                gain[better].sum(),
                gain[worse].sum(),
                ((u != best) & (v == best)).sum(),
                ((u == best) & (v != best)).sum(),
            ]
        )
        if (a, b) == ("A", "AD"):
            z = d.z[2]
            sun = d.pv[2]
            own = lambda k: np.minimum(z, sun * k[:, None, None]).sum((1, 2))
            direct = own(v) - own(u)
            export = sun.sum((1, 2)) * changes - direct
            np.testing.assert_allclose(
                0.30 * direct + 0.05 * export - 160 * changes, gain, atol=1.0e-8
            )
            day = d.s[1, :, 1] * 14 / (d.s[1, :, 0] * 48)
            for group, g in [
                ("up", changes > 0),
                ("down", changes < 0),
                ("same", changes == 0),
                ("all", d.i >= 0),
            ]:
                flows.append(
                    [
                        group,
                        g.sum(),
                        np.median(day[g]),
                        changes[g].sum(),
                        direct[g].sum(),
                        export[g].sum(),
                        160 * changes[g].sum(),
                        gain[g].sum(),
                    ]
                )
    print(
        save(
            comparisons,
            "before after gain lo hi median changed up down better worse gains losses newly_exact no_longer_exact",
            "pairs",
        ).to_string(index=False)
    )
    print(
        save(
            flows, "group homes day_share kw self_kwh exports_kwh cost gain", "energy"
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
