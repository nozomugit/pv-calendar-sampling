"""Evaluate donor seasonal corrections and removal of within-sample daily SD.

Run after prepare.py from the same directory, with OPENBLAS_NUM_THREADS=1.
Inputs are data.npy and a2010-2011.zip. No personal records are exported.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

out = Path("outputs")
out.mkdir(exist_ok=True)
d = np.load("data.npy", mmap_mode="r")
ok = np.isfinite(d).all((0, 1, 3, 4))
ids = np.flatnonzero(ok) + 1
pc = (
    pd.read_csv("a2010-2011.zip", skiprows=1, encoding="latin1", usecols=[0, 2])
    .groupby("Customer")
    .Postcode.first()
    .loc[ids]
    .to_numpy()
)
assert len(ids) == 299 and len(np.unique(pc)) == 100
folds = list(GroupKFold(5).split(ids, groups=pc))
for train, test in folds:
    assert not set(pc[train]) & set(pc[test])

# Year 1 supplies training inputs. Year 2 gives training targets, held-out
# inputs and regional profiles available at the common end-of-June origin.
# Year 3 is reserved for scoring. Energy targets exclude synthetic charging.
L = d[:, 0, ok]
P = d[1:, 1, ok]
daily = L.sum(-1)
daytime = L[:, :, :, 18:32].sum(-1)
energy = daily.sum(-1)
Z = L[1:].copy()
Z[:, :, :, 22:26] += 1
S = np.stack(
    [
        (0.25 * np.minimum(Z, P * k) + 0.05 * P * k).sum(-1).mean(-1) * 365
        for k in range(9)
    ],
    axis=-1,
)
target = np.concatenate([S[0], energy[1, :, None]], axis=-1)
fee = 160 * np.arange(9)
truth = S[1] - fee
opt = truth.max(-1)
assert np.isclose(opt.mean(), 290.7088, atol=0.001)
del P, Z, L, S, d


def features(w):
    z = daily[:2, :, w]
    return np.stack([z.mean(-1) / 48, daytime[:2, :, w].mean(-1) / 14, z.std(-1)], -1)


full = features(np.arange(365))
names = ["raw", "same_year", "previous_year", "calibrated"]


def fit(x, y):
    mu = x.mean(0)
    scale = x.std(0)
    assert (scale > 1e-12).all()
    a = (x - mu) / scale
    beta = np.linalg.solve(a.T @ a + 10 * np.eye(a.shape[1]), a.T @ (y - y.mean(0)))
    return lambda v: y.mean(0) + ((v - mu) / scale) @ beta


def score(w):
    x = features(w)
    estimates = np.zeros((2, len(names) + 1, len(pc), 10))
    for tr, te in folds:
        # Ratio of arithmetic means across training households only.
        # Applying it to the SD feature rescales its magnitude. The two-
        # feature alternative removes that assumption altogether.
        ratio = full[:, tr].mean(1) / x[:, tr].mean(1)
        for idx, m in enumerate((2, 3)):
            a = x[0, tr, :m]
            b = x[1, te, :m]
            reg = fit(a, target[tr])
            annual = fit(full[0, tr, :m], target[tr])
            # The last slot keeps the full-year fit and applies no adjustment.
            estimates[idx, -1, te] = annual(b)
            estimates[idx, 0, te] = reg(b)
            estimates[idx, 1, te] = annual(b * ratio[1, :m])
            estimates[idx, 2, te] = annual(b * ratio[0, :m])
            # Same-year calibration on both sides, refitting on annualised
            # short-window inputs. This equals rescaling inputs by C2/C1
            # under fold-specific standardisation.
            estimates[idx, 3, te] = reg(b * (ratio[1, :m] / ratio[0, :m]))
    k = (estimates[..., :9] - fee).argmax(-1)
    loss = opt - truth[np.arange(len(pc)), k]
    abs_err = np.abs(estimates[..., -1] - energy[2])
    return np.stack([loss, abs_err], axis=-1)


# All distinct circular placements of one block, five blocks and single days.
windows = {
    "June": [np.arange(335, 365)],
    "Spread": [np.linspace(0, 364, 30, dtype=int)],
    "Full": [np.arange(365)],
}
for j in [1, 5, 30]:
    offsets = np.arange(j) * 365 // j
    windows["J" + str(j)] = [
        ((offsets[:, None] + np.arange(30 // j) + s) % 365).ravel()
        for s in range(365 if j == 1 else 73)
    ]
stats = {key: np.stack([score(w) for w in ws]) for key, ws in windows.items()}
stats["contiguous"] = stats["J1"][:336]
np.testing.assert_allclose(stats["June"][0], stats["J1"][335])
np.testing.assert_allclose(stats["Full"][:, 0, 0], stats["Full"][:, 0, 1])
means = {k: v.mean(0) for k, v in stats.items()}
assert np.isclose(means["June"][1, 0, :, 0].mean(), 10.731438425317588)
assert np.isclose(means["Spread"][1, 0, :, 0].mean(), 7.329061485534827)
assert np.isclose(means["Full"][1, 0, :, 0].mean(), 7.017232295804163)
assert np.isclose(means["contiguous"][1, 0, :, 0].mean(), 9.100018795745362)
assert np.isclose(means["J30"][1, 0, :, 0].mean(), 7.466307346621738)

# The postcode-clustered percentile intervals condition on fitted models.
_, inv = np.unique(pc, return_inverse=True)
n = int(inv.max() + 1)
weight = (
    np.random.default_rng(71)
    .multinomial(n, np.ones(n) / n, size=10000)[:, inv]
    .astype(float)
)
weight /= weight.sum(1, keepdims=True)


def contrast(d):
    return [d.mean(), *np.quantile(weight @ d, [0.025, 0.975])]


row = []
contrasts = []
for scheme, z in stats.items():
    for idx, m in enumerate((2, 3)):
        for c, model in enumerate(names):
            if scheme == "Full" and c:
                continue
            r = means[scheme][idx, c, :, 0]
            wape = means[scheme][idx, c, :, 1].sum() / energy[2].sum()
            vals = z[:, idx, c, :, 0].mean(-1)
            row.append(
                [
                    scheme,
                    m,
                    model,
                    len(z),
                    r.mean(),
                    100 * r.mean() / opt.mean(),
                    100 * wape,
                    vals.min(),
                    vals.max(),
                    vals.std(),
                ]
            )
            refs = [
                (scheme, idx, 0),
                (scheme, 1, c),
                ("Spread", idx, 0),
                ("Full", idx, 0),
                ("J30", idx, 0),
                ("J30", idx, c),
                ("J5", idx, 0),
            ]
            for scheme2, idx2, c2 in dict.fromkeys(refs):
                if (scheme2, idx2, c2) == (scheme, idx, c):
                    continue
                delta = r - means[scheme2][idx2, c2, :, 0]
                contrasts.append(
                    [scheme, m, model, scheme2, idx2 + 2, names[c2], *contrast(delta)]
                )
summ = pd.DataFrame(
    row,
    columns=[
        "schedule",
        "features",
        "method",
        "n_calendars",
        "loss",
        "pct_optimal",
        "wape_pct",
        "min_loss",
        "max_loss",
        "sd_across_calendars",
    ],
)
comp = pd.DataFrame(
    contrasts,
    columns=[
        "schedule",
        "features",
        "method",
        "reference",
        "ref_features",
        "ref_method",
        "loss_minus_reference",
        "lo",
        "hi",
    ],
)
summ.to_csv(out / "season_summary.csv", index=False)
comp.to_csv(out / "season_contrasts.csv", index=False)
print(
    summ.pivot(index=["schedule", "features"], columns="method", values="loss").round(4)
)
print(
    summ.pivot(
        index=["schedule", "features"], columns="method", values="wape_pct"
    ).round(3)
)


# Separate fitting on a full year from applying seasonal ratios.
# Index -1 is the unadjusted test window scored under the same full-year fit.
audit = []
paired = []
for idx, count in enumerate((2, 3)):
    def observed(j, method):
        return means["J" + str(j)][idx, method]

    for label, method in [("window_fit", 0), ("full_fit", -1), ("adjusted", 1),
                          ("adjusted_minus_window", 0), ("adjusted_minus_full", -1)]:
        vals = [observed(j, method) for j in (1, 30)]
        if label.startswith("adjusted_minus"):
            vals = [observed(j, 1) - v for j, v in zip((1, 30), vals)]
            for j, v in zip((1, 30), vals):
                paired.append([count, j, label, *contrast(v[:, 0])])
        one, thirty = [v[:, 0] for v in vals]
        wapes = [100 * v[:, 1].sum() / energy[2].sum() for v in vals]
        audit.append([count, label, one.mean(), thirty.mean(), *wapes,
                      *contrast(one - thirty)])

review = pd.DataFrame(audit, columns=[
    "features", "comparison", "loss_1", "loss_30", "wape_1_pct", "wape_30_pct",
    "gap", "gap_lo", "gap_hi",
])
review.to_csv(out / "season_fit.csv", index=False)
print(review.to_string(index=False))
checks = pd.DataFrame(paired, columns=[
    "features", "blocks", "comparison", "adjusted_minus_baseline", "lo", "hi"
])
checks.to_csv(out / "season_paired.csv", index=False)
print(checks.to_string(index=False))
