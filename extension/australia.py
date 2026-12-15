"""Incremental analysis. Pass the prepared reference checkout as the only argument.
The corresponding baseline commit is d8adac32029ecb6ed426df767cc0ec3eca96adb1.
No microdata leave this process. All dollar-like amounts are scenario CU.
"""

import os, sys
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
base = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(base))
os.chdir(base)
from common import L, P, pc, features, annual, calendars, S, Y, B

A = np.arange(9)
sel = np.arange(len(pc))
COST = 160.0


def schedule():
    for j in (1, 5, 30):
        w = list(calendars(j))
        assert np.ptp(np.bincount(np.concatenate(w))) == 0
        for dates in w:
            x = features(dates)
            yield str(j), x
            if j != 5:
                yield "A+" + str(j), np.concatenate((x, annual[:, :, None]), axis=-1)
    yield "Totals", features(np.arange(365))[:, :, :2]
    yield "Full", features(np.arange(365))


def fit(x, y, xq):
    m = x.mean(0)
    s = x.std(0)
    s = np.where(s > 0, s, 1.0)
    u = (x - m) / s
    return y.mean(0) + (xq - m) / s @ np.linalg.solve(
        u.T @ u + 10 * np.eye(u.shape[1]), u.T @ (y - y.mean(0))
    )


def select(x, xq, y):
    h = np.zeros(len(pc), int)
    for tr, te in S:
        assert set(pc[tr]).isdisjoint(pc[te])
        pred = fit(x[tr], y[tr], xq[te])
        h[te] = np.argmax(pred - A * COST, axis=-1)
    return h


def evaluate(fea, training, prediction, target, test, sc, model, year, ef):
    real = target - A * COST
    best = real.max(1)
    losses = {}
    for name, x in fea:
        h = select(x[training], x[prediction], test)
        vals = np.array([best - real[sel, h], h, sc[sel, h], sc[sel, h] * ef])
        losses.setdefault(name, []).append(vals)
    rows = []
    for name, vals in losses.items():
        cost, kw, own, kg = np.mean(vals, axis=0)
        rows.append(
            [
                model,
                year,
                name,
                len(vals),
                cost.mean(),
                kw.mean(),
                own.mean(),
                kg.mean(),
            ]
        )
    delta = []
    for a, b in [
        ("1", "30"),
        ("A+1", "A+30"),
        ("1", "5"),
        ("1", "Totals"),
        ("30", "Full"),
    ]:
        v = np.mean(losses[a], axis=0) - np.mean(losses[b], axis=0)
        v[1:] *= -1
        for label, r in zip(("gain_cu", "dkW", "dself_kwh", "dco2e_kg"), v):
            ci = np.quantile(B @ r, [0.025, 0.975])
            delta.append([model, year, a, b, label, r.mean(), *ci])
    return rows, delta


def benefit(year, extra):
    z = L[year] + extra
    # sum_t min(D, kG), kWh consumed in the home; gross generation separate
    own = np.array([np.minimum(z, k * P[year]).sum((1, 2)) for k in A]).T
    gen = P[year].sum((1, 2))[:, None] * A
    assert (own >= -1e-7).all() and (own <= gen + 1e-7).all()
    return 0.25 * own + 0.05 * gen, own


def weekday(z):
    d = pd.date_range(f"{2010+z}-07-01", f"{2011+z}-06-30")
    d = d[~((d.month == 2) & (d.day == 29))]
    return d.weekday.to_numpy()


def simulate(draws=20):
    z = np.load(ROOT / "evdata" / "ev_days.npz")
    ev = z["energy"]
    dow = pd.to_datetime(z["date"]).weekday.to_numpy()
    ids = np.unique(z["id"])
    matrix = {
        (int(i), j): np.flatnonzero((z["id"] == i) & (dow == j))
        for i in ids
        for j in range(7)
    }
    assert min(map(len, matrix.values())) > 0

    def extras(rng, assigned, year):
        w = weekday(year)
        sample = np.empty((len(pc), 365), int)
        for row, device in enumerate(assigned):
            for j in range(7):
                q = np.flatnonzero(w == j)
                sample[row, q] = rng.choice(matrix[int(device), j], len(q))
        return ev[sample]

    for draw in range(draws):
        rng = np.random.default_rng(81200 + draw)
        assigned = rng.choice(ids, len(pc))
        # Same donor per home across years. Independent complete days conditional on weekday.
        tr, _ = benefit(1, extras(rng, assigned, 1))
        test = extras(rng, assigned, 2)
        out, sc = benefit(2, test)
        yield draw, tr, out, sc, test.sum() / len(pc) / 365


def main():
    fea = list(schedule())
    tables = []
    effects = []
    for case, tx, ty, px, oy in [
        ("original", 0, 1, 1, 2),
        ("same_year_fit", 0, 0, 0, 1),
        ("same_year_fit", 1, 1, 1, 2),
    ]:
        ef = {1: 0.87, 2: 0.86}[oy]
        for ev in ["day", "none", "eve"]:
            extra = np.zeros((1, 1, 48))
            if ev != "none":
                k = 22 if ev == "day" else 36
                extra[:, :, k : k + 4] = 1
            target, sc = benefit(oy, extra)
            np.testing.assert_allclose(target, Y[ev][oy], atol=1e-8)
            r, d = evaluate(
                fea, tx, px, Y[ev][oy], Y[ev][ty], sc, case + "_" + ev, 2010 + oy, ef
            )
            tables.extend(r)
            effects.extend(d)
    cols = [
        "case",
        "fy_start",
        "design",
        "rotations",
        "loss_cu",
        "capacity_kw",
        "self_use_kwh",
        "scope2_reduction_kgco2e",
    ]
    contrast = [
        "case",
        "fy_start",
        "from",
        "to",
        "measure",
        "estimate",
        "lo_fixed",
        "hi_fixed",
    ]
    q = pd.DataFrame(tables, columns=cols)
    ref = pd.read_csv(base / "outputs" / "refit.csv").set_index("comparison").estimate
    for _, v in q[q["case"] == "original_day"].iterrows():
        if v.design != "Totals":
            assert abs(v.loss_cu - ref[v.design.replace("A+", "Bill+")]) < 1e-9
    q.to_csv(OUT / "australia.csv", index=False)
    c = pd.DataFrame(effects, columns=contrast)
    c.to_csv(OUT / "contrasts.csv", index=False)
    print(
        c.query(
            'measure in ["gain_cu","dco2e_kg"] and `from`=="1" and to=="30"'
        ).to_string(index=False),
        flush=True,
    )
    evmeans = []
    evdiff = []
    for draw, tr, out, sc, kwh in simulate():
        r, d = evaluate(fea, 0, 1, out, tr, sc, "UK_donor", 2012, 0.86)
        evmeans.extend([[draw, kwh] + v for v in r])
        evdiff.extend([[draw] + v for v in d])
        print("draw", draw, "kWh per home day", kwh, flush=True)
    t = pd.DataFrame(evmeans, columns=["draw", "ev_kwh_day"] + cols)
    t.to_csv(OUT / "charge_transfer.csv", index=False)
    diff = pd.DataFrame(evdiff, columns=["draw"] + contrast)
    diff.to_csv(OUT / "charge_contrasts.csv", index=False)
    g = diff.groupby(["from", "to", "measure"]).estimate.agg(
        ["mean", "min", "max", "std"]
    )
    g.to_csv(OUT / "charge_range.csv")
    print(g)
    print(t.groupby("design").mean(numeric_only=True))


if __name__ == "__main__":
    main()
