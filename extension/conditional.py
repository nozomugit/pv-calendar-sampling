"""213-day, profile-conditional decision exercise. No Tokyo home has matched PV."""

from japan_transfer import *


def aligned(year=2018):
    grid = pd.read_csv(ROOT / "grid/tokyo_hourly.csv", usecols=["start_jst", "pv_mw"])
    ids = pd.to_datetime(grid.start_jst)
    year_data = grid.pv_mw[ids.dt.year == year].to_numpy()
    assert len(year_data) == 8760 and (year_data >= 0).all()
    # Split each hour without inventing within-hour variation.
    q = np.repeat(year_data / (2 * year_data.sum()), 2).reshape(365, 48)
    assert np.isclose(q.sum(), 1.0)
    q = q[151:364]
    assert len(q) == 213
    return q


def net(load, pv, charge):
    x = load.copy()
    if charge:
        x[:, :, 22:26] += 1
    return (
        np.array(
            [(0.25 * np.minimum(x, k * pv) + 0.05 * k * pv).sum((1, 2)) for k in A]
        ).T
        - COST * A * 213 / 365
    )


def run():
    dat = np.load(ROOT / "cams" / "meter.npz")
    jp = dat["kwh"]
    g = dat["tou"]
    h = jp[:, :365]
    subset = {"all": np.ones(len(h), bool), "control": g == 0, "TOU": g == 1}
    profile = aligned()
    q = profile.sum()
    b = np.random.default_rng(2801).multinomial(
        len(h), np.full(len(h), 1 / len(h)), size=5000
    ).astype(float) / len(h)
    aa = L[0].sum(2), L[0, :, :, 18:32].sum(2)
    bb = h.sum(2), h[:, :, 18:32].sum(2)
    rows = []
    out = []
    for charge in (True, False):
        y = net(L[1, :, :213], P[1, :, :213], charge)
        choice = {}
        for j in [1, 5, 30]:
            for dates in calendars(j):
                x = block_vectors(dates, *aa)
                z = block_vectors(dates, *bb)
                choice.setdefault(str(j), []).append(fit(x, y, z).argmax(1))
                xa = np.column_stack([x, aa[0].sum(1)])
                za = np.column_stack([z, bb[0].sum(1)])
                choice.setdefault("A+" + str(j), []).append(fit(xa, y, za).argmax(1))
        x = block_vectors(np.arange(365), *aa)
        z = block_vectors(np.arange(365), *bb)
        choice["Totals"] = [fit(x[:, :2], y, z[:, :2]).argmax(1)]
        choice["Full"] = [fit(x, y, z).argmax(1)]
        choice["Common"] = [np.full(len(jp), y.mean(0).argmax())]
        for annual_yield in (800, 1000, 1200):
            real = net(jp[:, 365:], profile[None] * annual_yield, charge)
            best = real.max(1)
            oracle = real.argmax(1)
            reg = {}
            for key, acts in choice.items():
                pred = np.array(acts)
                d = best - real[np.arange(len(jp)), pred]
                assert (d >= -1e-7).all()
                reg[key] = d.mean(0)
                for label, ix in subset.items():
                    rows.append(
                        [
                            label,
                            "day" if charge else "none",
                            annual_yield,
                            q * annual_yield,
                            key,
                            best[ix].mean(),
                            reg[key][ix].mean(),
                            pred[:, ix].mean(),
                            oracle[ix].mean(),
                        ]
                    )
            for i, j in [
                ("1", "30"),
                ("A+1", "A+30"),
                ("1", "5"),
                ("1", "Totals"),
                ("30", "Totals"),
                ("Common", "30"),
            ]:
                d = reg[i] - reg[j]
                out.append(
                    [
                        "day" if charge else "none",
                        annual_yield,
                        i,
                        j,
                        d.mean(),
                        *np.quantile(b @ d, [0.025, 0.975]),
                    ]
                )
    a = pd.DataFrame(
        rows,
        columns=[
            "group",
            "ev",
            "annual_yield",
            "yield_213d",
            "design",
            "oracle_benefit",
            "loss_213d",
            "mean_kw",
            "oracle_kw",
        ],
    )
    a.to_csv(OUT / "tokyo_scenario.csv", index=False)
    e = pd.DataFrame(
        out, columns=["ev", "annual_yield", "from", "to", "gain_cu", "lo", "hi"]
    )
    e.to_csv(OUT / "tokyo_scenario_contrasts.csv", index=False)
    print(a.query('group=="all" and ev=="day" and annual_yield==1000'))
    print(e[e.to == "30"].to_string(index=False))


if __name__ == "__main__":
    run()
