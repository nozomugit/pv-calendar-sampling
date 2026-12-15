"""Compare the same homes under different procurement ceilings.

Run from the repository root after run.sh. Only pooled results are saved.
All rotations of a design are applied to all homes on the same dates.
"""

import numpy as np
import pandas as pd

from common import I, O, F, Y, pc, predict, calendars, features, diff

fee = 160 * np.arange(9)
truth = Y["day"][2] - fee
groups = [np.flatnonzero(pc == p) for p in np.unique(pc) if (pc == p).sum() >= 5]
subset = np.concatenate(groups)
assert (len(groups), len(subset)) == (19, 156)
caps = (2, 3, 4, 8)
rotations = (1, 5, 30)
schemes = {str(j): [features(w) for w in calendars(j)] for j in rotations}
for key in ("June", "Spread", "Total", "Total+June", "Two sums", "Full"):
    schemes[key] = [F[key]]
# When a prior annual bill is accessible, add it to BOTH competing calendars.
for j in rotations:
    schemes[f"Bill+{j}"] = [
        np.concatenate([F["Total"], x], axis=-1) for x in schemes[str(j)]
    ]


def allocation(v, actual, limit):
    """Parallel exact integer allocation. v dimensions are calendar, home, size.
    Returns realised total value on each calendar, with ties resolved as in planning.py.
    """
    m, n, _ = v.shape
    d = np.full((m, limit + 1), -np.inf)
    d[:, 0] = 0
    path = []
    for i in range(n):
        nxt = d + v[:, i, 0, None]
        choice = np.zeros((m, limit + 1), dtype=np.int8)
        for k in range(1, min(8, limit) + 1):
            candidate = d[:, :-k] + v[:, i, k, None]
            better = candidate > nxt[:, k:]
            np.maximum(nxt[:, k:], candidate, out=nxt[:, k:])
            choice[:, k:][better] = k
        path.append(choice)
        d = nxt
    used = np.argmax(d, axis=1)
    left = used.copy()
    val = np.zeros(m)
    check = np.zeros(m)
    for i in reversed(range(n)):
        k = path[i][np.arange(m), left]
        val += actual[i, k]
        check += v[np.arange(m), i, k]
        left -= k
    np.testing.assert_allclose(check, d.max(1), rtol=1e-9, atol=1e-8)
    assert (left == 0).all()
    return val


# Each decision is out of fold. The second-year bill is known at the decision date.
loss = {}
independent = {}
orig = pd.read_csv(O / "portfolio.csv")
vstar = {}
for cap in caps:
    vstar[cap] = np.array(
        [allocation(truth[g][None, :, :], truth[g], cap * len(g))[0] for g in groups]
    )
for name, xs in schemes.items():
    pred = np.stack([predict(x, Y["day"]) - fee for x in xs])
    k = pred.argmax(-1)
    err = truth.max(1) - truth[I, k]
    independent[name] = err.mean(0)
    for cap in caps:
        realised = np.stack(
            [allocation(pred[:, g, :], truth[g], cap * len(g)) for g in groups]
        )
        losses = vstar[cap][:, None] - realised
        assert losses.min() > -1.0e-7
        if cap == 8:
            np.testing.assert_allclose(
                losses, np.stack([err[:, g].sum(1) for g in groups]), atol=1e-7
            )
        loss[cap, name] = losses.mean(1)
        row = orig[(orig.ev == "day") & (orig.cap == cap) & (orig.policy == name)]
        if len(row) == 1:
            np.testing.assert_allclose(
                loss[cap, name].sum(), row.loss.item(), atol=1e-7
            )
# Average portfolios on a per-participant basis. Cluster resampling preserves group size.
n = np.array(list(map(len, groups)))
w = np.random.default_rng(71).multinomial(len(n), np.ones(len(n)) / len(n), size=10000)


def interval(delta):
    return (delta.sum() / n.sum(), *np.quantile((w @ delta) / (w @ n), [0.025, 0.975]))


estimates = []
for name in schemes:
    estimates.append(["all", 299, name, truth.max(1).mean(), independent[name].mean()])
    for cap in caps:
        estimates.append(
            [
                str(cap),
                n.sum(),
                name,
                vstar[cap].sum() / n.sum(),
                loss[cap, name].sum() / n.sum(),
            ]
        )
pd.DataFrame(estimates, columns=["cap", "homes", "policy", "optimum", "loss"]).to_csv(
    O / "municipal.csv", index=False
)

comparisons = [
    ("1", "30"),
    ("1", "5"),
    ("5", "30"),
    ("30", "Full"),
    ("Two sums", "30"),
    ("Two sums", "Full"),
    ("Total+June", "Spread"),
    ("Total+June", "30"),
    ("June", "Spread"),
    ("Total", "Two sums"),
    ("Bill+1", "Bill+30"),
    ("Bill+1", "Bill+5"),
    ("Bill+5", "Bill+30"),
    ("Two sums", "Bill+30"),
]
results = []
for a, b in comparisons:
    results.append(["all", a, b, *diff(independent[a] - independent[b])])
    for cap in caps:
        d = loss[cap, a] - loss[cap, b]
        results.append([str(cap), a, b, *interval(d)])
        if cap != 8:
            results.append(
                [f"{cap} minus 8", a, b, *interval(d - (loss[8, a] - loss[8, b]))]
            )
c = pd.DataFrame(
    results, columns=["cap", "policy", "reference", "difference", "lo", "hi"]
)
c.to_csv(O / "municipal_contrasts.csv", index=False)
print(
    pd.read_csv(O / "municipal.csv")
    .pivot(index="policy", columns="cap", values="loss")
    .round(3)
)
print(c[c.cap.isin(["all", "3", "8", "3 minus 8"])].round(3).to_string(index=False))


# Paired change in the calendar gain when annual demand is already known.
def bill_change(s):
    return (s["1"] - s["30"]) - (s["Bill+1"] - s["Bill+30"])


effects = [["all", *diff(bill_change(independent))]]
for cap in caps:
    effects.append(
        [str(cap), *interval(bill_change({key: loss[cap, key] for key in schemes}))]
    )
effect = pd.DataFrame(effects, columns=["cap", "gain_change", "lo", "hi"])
effect.to_csv(O / "bill_effect.csv", index=False)
print(effect)

# Compare schedules implementable within a single archive. No blocks wrap.
# A per-request fee f gives expected total cost loss + J*f. The intersection
# of all pairwise inequalities gives the range over which each J is cheapest.
frontiers = []
for has_bill in (False, True):
    mean = {}
    count = {}
    for j in (1, 2, 3, 5, 6, 10, 15, 30):
        all_losses = []
        for wdays in calendars(j):
            if np.any(np.diff(wdays.reshape(j, -1), axis=1) < 0):
                continue
            x = features(wdays)
            if has_bill:
                x = np.concatenate([F["Total"], x], axis=-1)
            chosen = (predict(x, Y["day"]) - fee).argmax(axis=1)
            all_losses.append(np.mean(truth.max(1) - truth[I, chosen]))
        count[j] = len(all_losses)
        mean[j] = np.mean(all_losses)
    for j in mean:
        lower = max([0.0] + [(mean[j] - mean[k]) / (k - j) for k in mean if k > j])
        upper = min([np.inf] + [(mean[k] - mean[j]) / (j - k) for k in mean if k < j])
        available = lower <= upper
        if available:
            trial = lower + 1 if np.isinf(upper) else (lower + upper) / 2
            assert (
                mean[j] + j * trial <= min(mean[k] + k * trial for k in mean) + 1.0e-8
            )
        frontiers.append(
            [
                int(has_bill),
                j,
                count[j],
                mean[j],
                int(available),
                lower if available else None,
                upper if available else None,
            ]
        )
frontier = pd.DataFrame(
    frontiers,
    columns=[
        "annual_total",
        "blocks",
        "rotations",
        "mean_loss",
        "on_frontier",
        "fee_from",
        "fee_to",
    ],
)
frontier.to_csv(O / "retrieval.csv", index=False)
print(frontier)

# Isolate calendar changes at prediction time: use one common full-year fit
# in each training fold. Only the held-out input window changes.
locked = {}
for j in rotations:
    r = []
    for sample in schemes[str(j)]:
        x = np.stack([F["Full"][0], sample[1]])
        chosen = (predict(x, Y["day"]) - fee).argmax(axis=1)
        r.append(truth.max(1) - truth[I, chosen])
    locked[j] = np.mean(r, axis=0)
locked_rows = [[j, locked[j].mean(), *diff(locked[j] - locked[30])] for j in rotations]
locked_table = pd.DataFrame(
    locked_rows, columns=["blocks", "mean_loss", "minus30", "lo", "hi"]
)
locked_table.to_csv(O / "fixed_fit.csv", index=False)
print(locked_table)
