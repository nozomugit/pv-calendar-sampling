from common import *
import math

month = pd.date_range("2010-07-01", "2011-06-30").month


def bill(q):
    return (
        29.85 * np.minimum(q, 120)
        + 36.45 * np.minimum(np.maximum(q - 120, 0), 180)
        + 40.54 * np.maximum(q - 300, 0)
    )


A = lambda n: (1 - 1.03 ** (-n)) / 0.03
export = (24 * A(4) + 8.3 * (A(10) - A(4)) + 10 * (A(20) - A(10))) / A(20)
cost = 255000 / A(20) + 3000


def jp():
    z = L.copy()
    z[:, :, :, 22:26] += 1
    base = 0
    for m in range(1, 13):
        base += bill(z[:, :, month == m].sum((2, 3)))
    out = []
    for k in range(9):
        v = z - k * P
        ret = base + export * np.maximum(-v, 0).sum((2, 3))
        v = np.maximum(v, 0).sum(3)
        for m in range(1, 13):
            ret -= bill(v[:, :, month == m].sum(2))
        out.append(ret)
    out = np.stack(out, 2)
    assert np.abs(out[:, :, 0]).max() < 1e-5
    return out


def grid():
    z = L.copy()
    z[:, :, :, 22:26] += 1
    return np.stack(
        [
            (0.25 * np.minimum(z, P * k) + 0.05 * P * k).sum((2, 3))
            for k in np.arange(33) * 0.25
        ],
        2,
    )


def mixed(seed):
    rng = np.random.default_rng(seed)
    shape = (2, N, 365)
    dates = pd.date_range("2011-07-01", "2013-06-30")
    weekend = (
        dates[~((dates.month == 2) & (dates.day == 29))].weekday.to_numpy() >= 5
    ).reshape(2, 1, 365)
    propensity = rng.uniform(0.1, 0.4, (1, N, 1))
    typical = rng.uniform(2, 6, (1, N, 1))
    isday = rng.random(shape) < propensity + 0.3 * weekend
    starts = 2 * np.where(
        isday, rng.integers(9, 14, shape), rng.integers(17, 22, shape)
    )
    ix = starts[:, :, :, None] + np.arange(4)
    extra = typical * rng.uniform(0.75, 1.25, shape)
    base = np.take_along_axis(L[1:], ix, axis=3)
    gen = np.take_along_axis(P[1:], ix, axis=3)
    y = Y["none"].copy()
    for k in range(1, 9):
        y[1:, :, k] += 0.25 * np.minimum(
            np.maximum(k * gen - base, 0), extra[:, :, :, None] / 4
        ).sum((2, 3))
    return y


print("JP", cost, export)
models = []
for tag, a in [("Ridge1", 1), ("Base", 10), ("Ridge100", 100), ("noSD", 10)]:
    models.append((tag, Y["day"], 160, 1, a))
models += [
    ("cost210", Y["day"], 210, 1, 10),
    ("Japan", jp(), cost, 1, 10),
    ("quarter", grid(), 160, 0.25, 10),
]
for i in range(20):
    models.append(("ev" + str(i), mixed(i + 2027), 160, 1, 10))
print("values done")
# Multi-output linear solve across all simulated outcomes, sharing a design.
arr = np.concatenate([m[1] for m in models], axis=2)
cuts = np.cumsum([0] + [m[1].shape[-1] for m in models])
vec = {}
oracle = {}
detail = []
decomp = []
for tag, y, c, step, al in models:
    u = y[2] - np.arange(y.shape[-1]) * step * c
    oracle[tag] = u.max(1)
for J in [1, 5, 30, "Full", "June", "Spread", "Total", "Two sums", "Total+June"]:
    hist = {m[0]: [] for m in models}
    windows = [F[J]] if type(J) == str else [features(w) for w in calendars(J)]
    for wi, x in enumerate(windows):
        allp = predict(x, arr)
        for j, (tag, y, c, step, al) in enumerate(models):
            if tag == "noSD" and J == "Total+June":
                z = x[:, :, :3]
            else:
                z = x[:, :, :2] if tag == "noSD" else x
            v = (
                predict(z, y, alpha=al)
                if al != 10 or tag == "noSD"
                else allp[:, cuts[j] : cuts[j + 1]]
            )
            ks = np.arange(v.shape[-1]) * step
            u = y[2] - ks * c
            k = (v - ks * c).argmax(1)
            b = u.argmax(1)
            r = oracle[tag] - u[I, k]
            assert r.min() > -1e-7
            hist[tag].append(r)
            if tag in ("Base", "cost210") and J in (1, 5, 30, "Full"):
                for inc in range(1, 9):
                    grab = (k >= inc) & (b < inc)
                    skip = (k < inc) & (b >= inc)
                    margin = u[:, inc] - u[:, inc - 1]
                    decomp.append(
                        [
                            tag,
                            J,
                            wi,
                            inc,
                            grab.mean(),
                            skip.mean(),
                            -(grab * margin).mean(),
                            (skip * margin).mean(),
                            (k >= inc).mean(),
                            (b >= inc).mean(),
                        ]
                    )
    for tag, rs in hist.items():
        vec[tag, J] = np.mean(rs, axis=0)
    print("done", J, flush=True)
for J in [1, 5, 30, "Full", "June", "Spread", "Total", "Two sums", "Total+June"]:
    vec["Heterogeneous", J] = np.mean([vec["ev" + str(i), J] for i in range(20)], 0)
oracle["Heterogeneous"] = np.mean([oracle["ev" + str(i)] for i in range(20)], 0)
for (tag, J), r in vec.items():
    d = r - vec[tag, 30]
    opt = oracle[tag].mean()
    detail.append(
        [
            tag,
            J,
            opt,
            r.mean(),
            100 * r.mean() / opt,
            *diff(d),
            *diff(r - vec[tag, "Full"]),
            *diff(r - vec[tag, "Spread"]),
            np.mean(oracle[tag] < 1e-7),
        ]
    )
df = pd.DataFrame(
    detail,
    columns=[
        "tag",
        "window",
        "oracle",
        "loss",
        "percent",
        "vs30",
        "lo",
        "hi",
        "vsFull",
        "loF",
        "hiF",
        "vsFixed",
        "loS",
        "hiS",
        "zero_fraction",
    ],
)
df.to_csv(O / "revision.csv", index=False)
u = (
    pd.DataFrame(
        decomp,
        columns=[
            "tag",
            "window",
            "off",
            "increment",
            "over_prob",
            "under_prob",
            "over_loss",
            "under_loss",
            "chosen",
            "optimal",
        ],
    )
    .drop(columns="off")
    .groupby(["tag", "window", "increment"])
    .mean()
    .reset_index()
)
for (tag, J), z in u.groupby(["tag", "window"]):
    assert np.isclose(z.over_loss.sum() + z.under_loss.sum(), vec[tag, J].mean())
# Release the two increments used in the paper, pooled over all homes and starts.
u.loc[(u.window == 1) & u.increment.isin([2, 3])].to_csv(O / "margins.csv", index=False)
print(
    df[~df.tag.str.startswith("ev")]
    .pivot(index="tag", columns="window", values="loss")
    .round(3)
    .to_string()
)
print(u.loc[(u.window == 1) & u.increment.isin([2, 3])].round(3).to_string())
print(
    "fractional ev",
    df[df.tag.str.startswith("ev") & (df.window == 1)].vs30.agg(["min", "max"]),
)
