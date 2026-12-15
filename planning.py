"""Fixed calendars, model checks, portfolios and the full rotation experiment."""

from common import *

# Published subgroup from Ratnam et al. (2017), doi:10.1080/14786451.2015.1100196.
# Table 4 contains 54 records. The paper retains one with 81 missing days.
# Start from the published cohort and apply common.py's completeness filter.
# Bit zero selects position one in the public source file's customer index.
ratnam_mask = (
    0x1000009000090280000022E6B0118808101118091020840329000C207100080006500083002
)
ratnam_subset = np.array([bool((ratnam_mask >> (int(i) - 1)) & 1) for i in ids])
assert ratnam_mask.bit_count() == 54
assert ratnam_subset.sum() == 53
assert len(np.unique(pc[ratnam_subset])) == 28
holder = {}
summary = []
pair = []
sensitivity = []
comparison = []
for e, truth in Y.items():
    for fee in [110, 160, 210]:
        opt = (truth[2] - np.arange(9) * fee).max(1).mean()
        for k, x in F.items():
            r, h, b = score(x, truth, fee)
            holder[e, fee, k] = r, h
            summary.append([e, fee, k, opt, *desc(r, h, b)])
        r, h = holder[e, fee, "Spread"]
        for k in F:
            rr, hh = holder[e, fee, k]
            d = r - rr
            pair.append(
                [e, fee, k, *diff(d), (h != hh).sum(), (d > 10).sum(), (d < -10).sum()]
            )
for k, x in F.items():
    pred = predict(x, annual)
    comparison.append(
        [k, abs(pred - annual[2]).sum() / annual[2].sum(), abs(pred - annual[2]).mean()]
    )
pd.DataFrame(comparison, columns=["method", "wape", "mae"]).to_csv(
    O / "energy.csv", index=False
)
pd.DataFrame(summary, columns=["ev", "fee", "method", "oracleValue", *cols]).to_csv(
    O / "design.csv", index=False
)
pd.DataFrame(
    pair,
    columns=[
        "ev",
        "fee",
        "ref",
        "SpMinusRef",
        "lo",
        "hi",
        "different",
        "worse10",
        "better10",
    ],
).to_csv(O / "pairs.csv", index=False)
for label, ix in [
    ("all", I),
    ("household", I),
    ("unflagged", I[actual]),
    ("quality", I[dense & low & actual]),
    ("Ratnam", I[ratnam_subset]),
    ("yield", I[dense & low]),
    ("alpha1", I),
    ("alpha100", I),
    ("trees", I),
]:
    s = split(ix, label != "household")
    for k in [
        "June",
        "Spread",
        "Full",
        "Total",
        "Two sums",
        "Total+June",
        "Full richer",
    ]:
        r, h, b = score(
            F[k],
            s=s,
            ix=ix,
            alpha={"alpha1": 1, "alpha100": 100}.get(label, 10),
            tree=label == "trees",
        )
        sensitivity.append([label, len(ix), len(set(pc[ix])), k, *desc(r, h, b)])
pd.DataFrame(sensitivity, columns=["set", "n", "postcodes", "method", *cols]).to_csv(
    O / "sensitivity.csv", index=False
)
print("main done", flush=True)
# Calendar comparisons. All use fiscal day numbers, applying each selection in both years.
rng = np.random.default_rng(57)
cal = []
vectors = {}
for name, ws in [
    ("block", [np.arange(i, i + 30) for i in range(336)]),
    ("phase", [((np.arange(30) * 365 // 30) + i) % 365 for i in range(73)]),
    ("random", [rng.choice(365, 30, replace=False) for i in range(336)]),
]:
    vec = []
    for j, w in enumerate(ws):
        x = features(w)
        r, k, b = score(x)
        vec.append(r)
        cal.append(
            [
                name,
                j,
                abs(predict(x, annual) - annual[2]).sum() / annual[2].sum(),
                *desc(r, k, b),
            ]
        )
    vectors[name] = np.mean(vec, 0)
pd.DataFrame(cal, columns=["scheme", "start", "wape", *cols]).to_csv(
    O / "calendar.csv", index=False
)
print("calendar", [(m, diff(vectors[m] - vectors["block"])) for m in vectors])
cv = []
for n in [1, 3, 7, 14, 30, 60, 90, 120, 180, 240, 300, 365]:
    for kind in ["consecutive", "spaced"]:
        for j in range(60):
            start = (
                int(np.floor(j * (365 - n) / 59))
                if kind == "consecutive"
                else j * 365 // 60
            )
            w = (
                np.arange(start, start + n)
                if kind == "consecutive"
                else (np.arange(n) * 365 // n + start) % 365
            )
            r, k, b = score(features(w))
            cv.append([n, kind, j, r.mean()])
pd.DataFrame(cv, columns=["days", "scheme", "j", "mean"]).to_csv(
    O / "duration.csv", index=False
)
print("curves done", flush=True)


# Portfolio allocation for sampled homes in each postcode. Exact bounded knapsack.
def assign(u, cap):
    n = len(u)
    d = np.full(cap + 1, -np.inf)
    d[0] = 0.0
    back = []
    for row in u:
        vals = np.full((9, cap + 1), -np.inf)
        for k in range(min(cap, 8) + 1):
            vals[k, k:] = d[: cap + 1 - k] + row[k]
        back.append(vals.argmax(0))
        d = vals.max(0)
    j = d.argmax()
    x = []
    for v in reversed(back):
        x.append(v[j])
        j -= v[j]
    x = np.array(x[::-1])
    assert x.sum() <= cap and np.isclose(u[np.arange(n), x].sum(), d.max())
    return x


small = [np.where(pc == p)[0] for p in np.unique(pc) if (pc == p).sum() >= 5]


def welfare(u, k):
    return u[np.arange(len(k)), k].sum()


# Hold out whole postcodes simultaneously; prediction comes from the household-level model
port = []
for e, y in Y.items():
    U = y[2] - 160 * np.arange(9)
    V = {
        k: predict(F[k], y) - 160 * np.arange(9)
        for k in ["June", "Spread", "Full", "Total", "Total+June", "Two sums"]
    }
    for cap in [2, 3, 4, 8]:
        for j, ix in enumerate(small):
            loc = U[ix]
            b = assign(loc, cap * len(ix))
            oracle = welfare(loc, b)
            for m, v in V.items():
                k = assign(v[ix], cap * len(ix))
                port.append(
                    [
                        e,
                        cap,
                        j,
                        len(ix),
                        m,
                        oracle - welfare(loc, k),
                        oracle,
                        k.sum(),
                        b.sum(),
                        int((k != b).sum()),
                    ]
                )
            if cap < 8:
                k = np.full(len(ix), cap)
                port.append(
                    [
                        e,
                        cap,
                        j,
                        len(ix),
                        "Fixed",
                        oracle - welfare(loc, k),
                        oracle,
                        k.sum(),
                        b.sum(),
                        int((k != b).sum()),
                    ]
                )
port = pd.DataFrame(
    port,
    columns=[
        "ev",
        "cap",
        "group",
        "n",
        "policy",
        "loss",
        "opt",
        "kw",
        "optimal_kw",
        "n_diff",
    ],
)
# Publish pooled results, without a geographical index or small portfolios.
port["binding"] = (port.kw == port.cap * port.n).astype(int)
port["best_binding"] = (port.optimal_kw == port.cap * port.n).astype(int)
pooled = (
    port.drop(columns="group").groupby(["ev", "cap", "policy"], as_index=False).sum()
)
pooled.to_csv(O / "portfolio.csv", index=False)
focus = port.query("ev=='day' and cap==3")
by_policy = focus.pivot(index="group", columns="policy", values="loss")
ns = focus.query("policy=='June'").set_index("group").n
delta = by_policy.June - by_policy.Spread
loo = (delta.sum() - delta) / (ns.sum() - ns)
print(
    "June to fixed spread",
    len(ns),
    "portfolios",
    ns.sum(),
    "homes",
    "improved/tied/worse",
    (delta > 1.0e-7).sum(),
    (abs(delta) <= 1.0e-7).sum(),
    (delta < -1.0e-7).sum(),
    "total change",
    delta.sum(),
    "leave-one-out range",
    loo.min(),
    loo.max(),
)
print(
    "portfolio",
    port.groupby(["ev", "cap", "policy"]).sum().eval("loss/n").unstack().round(3),
)
# Additional comparison with different rates, charging profiles and previous PV production
stress = []


def yalt(buy, sell, ev):
    z = L.copy()
    if ev == "vary":
        # Each additional car draws 4 kWh, with simulated timing unknown to the model.
        t = np.random.default_rng(109).choice(
            [16, 20, 24, 28, 32, 36, 40, 44], size=z.shape[:3]
        )
        for i in range(4):
            np.put_along_axis(
                z,
                (t + i)[..., None],
                np.take_along_axis(z, (t + i)[..., None], axis=3) + 1,
                axis=3,
            )
    elif ev == "weekend":
        for j in range(3):
            date = pd.date_range(f"{2010+j}-07-01", f"{2011+j}-06-30")
            date = date[~((date.month == 2) & (date.day == 29))]
            z[j, :, date.weekday >= 5, 22:26] += 1
            z[j, :, date.weekday < 5, 36:40] += 1
    else:
        z[:, :, :, 22:26] += 1
    return np.stack(
        [
            ((buy - sell) * np.minimum(z, P * k) + sell * P * k).sum((2, 3))
            for k in range(9)
        ],
        2,
    )


for buy, sell, ev in [
    (0.3, 0, "day"),
    (0.3, 0.10, "day"),
    (0.25, 0.05, "day"),
    (0.4, 0.05, "day"),
    (0.3, 0.05, "vary"),
    (0.3, 0.05, "weekend"),
    (0.3, 0.05, "day"),
]:
    y = yalt(buy, sell, ev)
    for k in ["June", "Spread", "Full", "Two sums", "Total+June", "Prior PV"]:
        if k == "Prior PV":
            r, h, b = regret(y[1], y[2])
        else:
            r, h, b = score(F[k], truth=y)
        stress.append([buy, sell, ev, k, *desc(r, h, b)])
pd.DataFrame(stress, columns=["buy", "sell", "ev", "method", *cols]).to_csv(
    O / "stress.csv", index=False
)
print("done")
# Vary number of monitoring spells, hold total days=30. Average over distinct circular translations.
import math

Ystack = np.concatenate(list(Y.values()), 2)
cal2 = []
vv = {}
spell = []
for J in [1, 2, 3, 5, 6, 10, 15, 30]:
    span = 30 // J
    offsets = np.arange(J) * 365 // J
    variants = 365 // math.gcd(J, 365)
    err = []
    for st in range(variants):
        w = ((offsets[:, None] + np.arange(span) + st) % 365).flatten()
        assert len(np.unique(w)) == 30
        x = features(w)
        vv1 = predict(x, Ystack)
        for i, (ev, y) in enumerate(Y.items()):
            for fee in [110, 160, 210]:
                r, k, b = regret(vv1[:, i * 9 : i * 9 + 9], y[2], fee)
                spell.append([J, st, ev, fee, r.mean()])
                if ev == "day" and fee == 160:
                    err.append(r)
    vv[J] = np.mean(err, axis=0)
sp = pd.DataFrame(spell, columns=["spells", "offset", "ev", "fee", "mean"])
sp.to_csv(O / "spells.csv", index=False)
print("spells", sp.groupby(["ev", "fee", "spells"])["mean"].mean().unstack().round(3))
for J in vv:
    cal2.append([J, vv[J].mean(), *diff(vv[J] - vv[1]), *diff(vv[J] - vv[30])])
pd.DataFrame(
    cal2, columns=["J", "mean", "minus1", "lo1", "hi1", "minus30", "lo30", "hi30"]
).to_csv(O / "spell_contrasts.csv", index=False)
# Billing and shape benchmarks
month = pd.date_range("2010-07-01", "2011-06-30").month
F["Monthly"] = np.stack([days[:, :, month == j].sum(2) for j in range(1, 13)], 2)
F["Monthly+June"] = np.concatenate([F["Monthly"], F["June"]], 2)
for name in ["June", "Spread", "Full"]:
    z = L[:, :, W[name], :].mean(2)
    F[name + " shape"] = np.concatenate(
        [F["Total"], z / z.sum(-1, keepdims=True)], axis=2
    )
rows = []
for k in F:
    for e, y in Y.items():
        r, h, b = score(F[k], truth=y)
        rows.append([k, e, *desc(r, h, b)])
pd.DataFrame(rows, columns=["method", "ev", *cols]).to_csv(
    O / "billing.csv", index=False
)
print("extended done")
# Check exact integer allocator against enumeration for small, non-concave examples.
rng = np.random.default_rng(24)
for trial in range(20):
    x = rng.normal(size=(3, 9))
    lim = trial % 12
    alt = max(
        welfare(x, np.array(k))
        for k in itertools.product(range(9), repeat=3)
        if sum(k) <= lim
    )
    assert np.isclose(welfare(x, assign(x, lim)), alt)
print("Allocation tests passed")
