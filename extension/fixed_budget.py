"""Equal total capacity: optional diagnostic for behind-the-meter Scope 2 accounting."""

from australia import *
from common import predict


def allocate(v, budget, force):
    m, n, _ = v.shape
    d = np.full((m, budget + 1), -np.inf)
    d[:, 0] = 0
    path = []
    for row in range(n):
        best = d + v[:, row, 0, None]
        sel = np.zeros_like(d, dtype=int)
        for k in range(1, 9):
            cand = d[:, :-k] + v[:, row, k, None]
            ok = cand > best[:, k:]
            best[:, k:][ok] = cand[ok]
            sel[:, k:][ok] = k
        d = best
        path.append(sel)
    ix = np.arange(m)
    used = np.full(m, budget) if force else d.argmax(1)
    k0 = used.copy()
    choices = np.zeros((m, n), int)
    for i in reversed(range(n)):
        v0 = path[i][ix, used]
        choices[:, i] = v0
        used -= v0
    check = v[ix[:, None], np.arange(n), choices].sum(1)
    np.testing.assert_allclose(check, d[ix, k0], atol=1e-8)
    assert (used == 0).all()
    return choices


def main():
    extra = np.zeros((1, 1, 48))
    extra[:, :, 22:26] = 1
    target, sc = benefit(2, extra)
    real = target - A * COST
    groups = [np.flatnonzero(pc == q) for q in np.unique(pc) if (pc == q).sum() >= 5]
    n = np.array([len(q) for q in groups])
    assert len(groups) == 19 and n.sum() == 156
    stats = []
    diff = []
    b = np.random.default_rng(71).multinomial(19, np.ones(19) / 19, 10000)
    pred = {}
    for name, x in schedule():
        pred.setdefault(name, []).append(predict(x, Y["day"]) - A * COST)
    for force in [False, True]:
        results = {}
        for name, vs in pred.items():
            a = np.array(vs)
            values = []
            for g in groups:
                budget = len(g) * 3
                k = allocate(a[:, g], budget, force)
                perfect = allocate(real[None, g], budget, force)[0]
                if force:
                    assert np.all(k.sum(1) == budget)
                loss = real[g, perfect].sum() - real[g, k].sum(1)
                assert (loss >= -1e-6).all()
                values.append(
                    [loss.mean(), k.sum(1).mean(), sc[g, k].sum(1).mean() * 0.86]
                )
            u = np.asarray(values)
            results[name] = u
            stats.append([force, name, *u.sum(0) / n.sum(), u[:, 1].sum()])
        for s, e in [("1", "30"), ("A+1", "A+30"), ("1", "Totals"), ("30", "Totals")]:
            v = (results[s] - results[e]) * [1, -1, -1]
            for index, met in enumerate(["gain_cu", "dkw", "dco2e_kg"]):
                par = v[:, index]
                diff.append(
                    [
                        force,
                        s,
                        e,
                        met,
                        par.sum() / n.sum(),
                        *np.quantile((b @ par) / (b @ n), [0.025, 0.975]),
                    ]
                )
    out = pd.DataFrame(
        stats, columns=["exact", "design", "loss_cu", "kw", "self_kgco2e", "total_kw"]
    )
    base_values = pd.read_csv(base / "outputs" / "municipal.csv")
    lookup = base_values[base_values.cap == "3"].set_index("policy").loss
    for r in out[~out.exact].itertuples():
        key = r.design.replace("A+", "Bill+").replace("Totals", "Two sums")
        assert abs(lookup[key] - r.loss_cu) < 1e-7
    out.to_csv(OUT / "equal_capacity.csv", index=False)
    pd.DataFrame(
        diff,
        columns=["exact", "from", "to", "measure", "estimate", "lo_fixed", "hi_fixed"],
    ).to_csv(OUT / "equal_contrasts.csv", index=False)
    print(out)


if __name__ == "__main__":
    main()
