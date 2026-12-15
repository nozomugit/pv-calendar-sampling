"""External, demand-only test. Tokyo outcomes do not enter estimation."""

from australia import *


def block_vectors(w, all_day, daytime):
    a = all_day[:, w]
    return np.column_stack((a.mean(1) / 48, daytime[:, w].mean(1) / 14, a.std(1)))


def totals(x):
    return np.column_stack([x.sum((1, 2)), x[:, :, 18:32].sum((1, 2))])


def transfer():
    m = np.load(ROOT / "cams" / "meter.npz")
    data = m["kwh"]
    g = m["tou"]
    assert data.shape == (738, 578, 48)
    train = L[0]
    # Delta from July 1 to December 1 is 153 days on this non-leap calendar.
    # Compare the main index pairing with a 6-month seasonal counterpart to Tokyo June 1.
    stream = np.concatenate([L[0], L[1], L[2]], axis=1)
    alt = stream[:, 153:518]
    alt_truth = totals(stream[:, 518:731])
    assert alt.shape == train.shape and alt_truth.shape == (len(train), 2)
    truth = totals(L[1, :, :213])
    test = data[:, :365]
    target = totals(data[:, 365:])
    qp = {
        "all": np.ones(len(target), bool),
        "control": g == 0,
        "TOU": g == 1,
        "history_nonzero": (test.sum(2) > 0).all(1),
    }

    def xy(x):
        return (x.sum(2), x[:, :, 18:32].sum(2))

    au = xy(train)
    jp = xy(test)
    al = xy(alt)

    # Two separately reported outcomes: cumulative demand, 09–16 cumulative demand.
    # Keep raw meter zeros. The estimator is unconstrained as in the original.
    def errors(w, bill=False, twosums=False):
        a, b = block_vectors(w, *au), block_vectors(w, *jp)
        c = block_vectors(w, *al)
        if bill:
            c = np.column_stack([c, al[0].sum(1)])
            a = np.column_stack([a, au[0].sum(1)])
            b = np.column_stack([b, jp[0].sum(1)])
        if twosums:
            a, b, c = a[:, :2], b[:, :2], c[:, :2]
        y = fit(a, truth, b)
        shifted = fit(c, alt_truth, b)
        naive = b[:, :2] * np.array([48, 14]) * 213
        local_abs = np.abs(b[:, :2] * np.array([48, 14]) * 365 - totals(test))
        return np.stack(
            [
                np.abs(y - target),
                np.abs(naive - target),
                local_abs,
                np.abs(shifted - target),
            ]
        )

    allrows = []
    ee = {}
    for j in [1, 5, 30]:
        for ann in [False, True]:
            ee[("A+" if ann else "") + str(j)] = np.mean(
                [errors(w, ann) for w in calendars(j)], 0
            )
    ee["Full"] = errors(np.arange(365))
    ee["Totals"] = errors(np.arange(365), twosums=True)
    stats = []
    for group, ix in qp.items():
        n = ix.sum()
        b = (
            np.random.default_rng(2801)
            .multinomial(n, np.full(n, 1 / n), size=5000)
            .astype(float)
        )
        for k, method in enumerate(
            [
                "ridge_future",
                "sample_mean_future",
                "sample_mean_same_year",
                "season_ridge_future",
            ]
        ):
            ty = target[ix] if k != 2 else totals(test)[ix]
            for name, ar in ee.items():
                if k in [1, 2] and (name.startswith("A+") or name == "Totals"):
                    continue
                score = 100 * ar[k, ix].sum(0) / ty.sum(0)
                allrows.append([group, n, method, name, *score])
            contrasts = [("1", "30"), ("A+1", "A+30"), ("1", "5"), ("1", "Totals")]
            if method == "sample_mean_future":
                # This full-history mean is determined by a single prior total
                # per outcome. Use the same paired resamples for this exploratory check.
                contrasts.append(("30", "Full"))
            for a, c in contrasts:
                if k in [1, 2] and (a.startswith("A+") or c == "Totals"):
                    continue
                delta = ee[a][k, ix] - ee[c][k, ix]
                boot = 100 * (b @ delta) / (b @ ty)
                point = 100 * delta.sum(0) / ty.sum(0)
                for yi, t in enumerate(["all_hours", "daytime"]):
                    stats.append(
                        [
                            group,
                            method,
                            a,
                            c,
                            t,
                            point[yi],
                            *np.quantile(boot[:, yi], [0.025, 0.975]),
                        ]
                    )
    summary = pd.DataFrame(
        allrows,
        columns=["group", "n", "method", "design", "wape_all_pct", "wape_daytime_pct"],
    )
    summary.to_csv(OUT / "tokyo_demand.csv", index=False)
    effects = pd.DataFrame(
        stats,
        columns=[
            "group",
            "method",
            "from",
            "to",
            "hours",
            "wape_drop_pp",
            "lo_pp",
            "hi_pp",
        ],
    )
    effects.to_csv(OUT / "tokyo_gains.csv", index=False)
    print(summary[summary.group == "all"].to_string(index=False))
    print(
        effects[
            (effects.method == "ridge_future") & (effects.to.isin(["30", "A+30"]))
        ].to_string(index=False)
    )


def area():
    x = np.load(ROOT / "grid" / "tokyo_fy.npy")
    a = np.stack(
        [x[:, :, :, 0].sum(2), x[:, :, 9:16, 0].sum(2), x[:, :, :, 1].sum(2)], axis=-1
    )
    vals = []
    for j in (1, 5, 30):
        e = np.mean(
            [np.abs(a[:, w, :].mean(1) / a.mean(1) - 1) for w in calendars(j)], 0
        )
        for yr, row in enumerate(e):
            vals.append([2016 + yr, j, *list(100 * row)])
    q = pd.DataFrame(
        vals,
        columns=[
            "fy_start",
            "blocks",
            "demand_mape_pct",
            "daytime_mape_pct",
            "pv_mape_pct",
        ],
    )
    q.to_csv(OUT / "tokyo_grid.csv", index=False)
    print(q.groupby("blocks").mean())
    for cname in q.columns[2:]:
        print(
            cname,
            (
                q[q.blocks == 1][cname].to_numpy() > q[q.blocks == 30][cname].to_numpy()
            ).sum(),
        )


if __name__ == "__main__":
    area()
    transfer()
