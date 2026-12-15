"""Run from this directory after prepare.py. Outputs are aggregates only."""

import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from sklearn.ensemble import ExtraTreesRegressor
from pathlib import Path
import itertools

O = Path("outputs")
O.mkdir(exist_ok=True)
a = np.load("data.npy")
valid = np.isfinite(a).all((0, 1, 3, 4))
ids = np.flatnonzero(valid) + 1
L, P = a[:, 0, valid], a[:, 1, valid]
N = len(ids)
del a
flag = []
metadata = []
for yr in range(2010, 2013):
    d = pd.read_csv(
        f"a{yr}-{yr+1}.zip",
        skiprows=1,
        usecols=[0, 1, 2, 3, 4] + ([53] if yr > 2010 else []),
        encoding="latin1",
        keep_default_na=False,
    )
    metadata.append(d.groupby("Customer").first().iloc[:, :2])
    if yr > 2010:
        bad = d[
            (d.iloc[:, -1] == "NA")
            & d.Customer.isin(ids)
            & (pd.to_datetime(d.date, dayfirst=True) != pd.Timestamp(2012, 2, 29))
        ]
        flag.extend(bad.Customer.unique())
        print("flags", yr, len(bad), bad.Customer.nunique())
M = metadata[0].loc[ids]
pc = M.Postcode.values
print("metadata", [(m.loc[ids] != M).sum().tolist() for m in metadata])
print(
    "pc",
    N,
    len(set(pc)),
    M.iloc[:, 0].describe().to_dict(),
    pd.Series(pc).value_counts().describe().to_dict(),
)
dense = (P.sum(-1) == 0).sum(-1).max(0) <= 10
low = P.max((0, 2, 3)) <= 0.60
actual = ~np.isin(ids, flag)
print("filters", dense.sum(), low.sum(), actual.sum(), (dense & low & actual).sum())
days = L.sum(3)
daytime = L[:, :, :, 18:32].sum(3)
annual = days.sum(2)
print(
    "median annual load",
    np.median(annual, axis=1),
    "PV",
    np.median(P.sum((2, 3)), axis=1),
)


def features(w):
    z = days[:, :, w]
    return np.stack([z.mean(2) / 48, daytime[:, :, w].mean(2) / 14, z.std(2)], axis=2)


W = {
    "June": np.arange(335, 365),
    "Spread": np.linspace(0, 364, 30, dtype=int),
    "Full": np.arange(365),
}
F = {k: features(w) for k, w in W.items()}
F["Total"] = annual[:, :, None]
F["Total+June"] = np.concatenate([F["Total"], F["June"]], axis=2)
F["Two sums"] = F["Full"][:, :, :2]
F["June+day share"] = np.concatenate(
    [F["Total"], (daytime[:, :, -30:].sum(2) / days[:, :, -30:].sum(2))[:, :, None]], 2
)
F["Full richer"] = np.concatenate(
    [F["Full"], L.mean(2)] + [features(w) for w in np.array_split(W["Full"], 4)], 2
)
F["Common"] = np.ones_like(F["Total"])


def values(h):
    z = L.copy()
    if h is not None:
        z[:, :, :, h : h + 4] += 1
    return np.stack(
        [
            (0.25 * np.minimum(z, P * k) + 0.05 * P * k).sum(3).mean(2) * 365
            for k in range(9)
        ],
        2,
    )


Y = {e: values(h) for e, h in [("day", 22), ("none", None), ("eve", 36)]}


def split(ix, group=True):
    s = (
        GroupKFold(5).split(ix, groups=pc[ix])
        if group
        else KFold(5, shuffle=True, random_state=42).split(ix)
    )
    return [(ix[i], ix[j]) for i, j in s]


I = np.arange(N)
S = split(I)


def predict(x, y, s=S, alpha=10.0, tree=False):
    res = np.zeros_like(y[2])
    for i, j in s:
        A = x[0, i]
        B = x[1, j]
        t = y[1, i]
        if tree:
            res[j] = (
                ExtraTreesRegressor(
                    n_estimators=100, min_samples_leaf=5, random_state=22
                )
                .fit(A, t)
                .predict(B)
            )
        else:
            mu = A.mean(0)
            scale = A.std(0)
            scale[scale < 1e-12] = 1
            A = (A - mu) / scale
            B = (B - mu) / scale
            res[j] = t.mean(0) + B @ np.linalg.solve(
                A.T @ A + np.eye(A.shape[1]) * alpha, A.T @ (t - t.mean(0))
            )
    return res


def regret(v, truth, fee=160):
    u = truth - fee * np.arange(9)
    k = (v - fee * np.arange(9)).argmax(1)
    best = u.argmax(1)
    return u.max(1) - u[np.arange(len(k)), k], k, best


def score(x, truth=Y["day"], fee=160, s=S, ix=I, alpha=10, tree=False):
    v = predict(x, truth, s, alpha, tree)
    r, k, b = regret(v[ix], truth[2, ix], fee)
    return r, k, b


def desc(r, k, b):
    return [
        r.mean(),
        np.quantile(r, 0.9),
        (r > 10).mean(),
        (k == b).mean(),
        k.mean(),
        b.mean(),
        (k > b).mean(),
        (k < b).mean(),
    ]


cols = ["mean", "p90", "over10", "hit", "k", "oracle", "over", "under"]


def cluster(ix):
    _, inv = np.unique(pc[ix], return_inverse=True)
    n = inv.max() + 1
    W = (
        np.random.default_rng(71)
        .multinomial(n, np.ones(n) / n, size=10000)[:, inv]
        .astype(float)
    )
    return W / W.sum(1, keepdims=True)


B = cluster(I)


def diff(d, b=B):
    return [d.mean(), *np.quantile(b @ d, [0.025, 0.975])]


from math import gcd


def calendars(J):
    for off in range(365 // gcd(365, J)):
        yield (
            (np.arange(J) * 365 // J)[:, None] + np.arange(30 // J) + off
        ).flatten() % 365
