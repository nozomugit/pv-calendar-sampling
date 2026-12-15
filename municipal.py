"""Compare the same homes under different procurement ceilings.

Run from the repository root after run.sh. Only pooled results are saved.
All rotations of a design are applied to all homes on the same dates.
"""

import numpy as np
import pandas as pd

from common import B, I, O, F, Y, pc, predict, calendars, features, diff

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


def allocation(v, actual, limit, return_sizes=False):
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
    sizes = np.zeros((m, n), dtype=np.int8)
    for i in reversed(range(n)):
        k = path[i][np.arange(m), left]
        sizes[:, i] = k
        val += actual[i, k]
        check += v[np.arange(m), i, k]
        left -= k
    np.testing.assert_allclose(check, d.max(1), rtol=1e-9, atol=1e-8)
    assert (left == 0).all()
    if return_sizes:
        return val, sizes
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
audit_sizes = {}
audit_predictions = {}
for name, xs in schemes.items():
    pred = np.stack([predict(x, Y["day"]) - fee for x in xs])
    k = pred.argmax(-1)
    err = truth.max(1) - truth[I, k]
    independent[name] = err.mean(0)
    for cap in caps:
        if cap == 3 and (name.split("+")[-1] in ("1", "5", "30")
                         or name in ("Total", "Two sums")):
            # Retain these only in memory, for a paired comparison of assignments.
            q = [allocation(pred[:, g, :], truth[g], cap * len(g), True)
                 for g in groups]
            realised = np.stack([v for v, _ in q])
            audit_sizes[name] = [k for _, k in q]
            audit_predictions[name] = pred[:, subset, :]
        else:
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
# Check that annual consumption reaches both training and evaluation.
# Count a different allocation if any participant's chosen size changes.
# Each distinct rotation receives equal weight. No household data are written.
audit_rows = []
for j in rotations:
    a, b = str(j), f"Bill+{j}"
    for plain, augmented in zip(schemes[a], schemes[b], strict=True):
        assert plain.shape[-1] == 3 and augmented.shape[-1] == 4
        np.testing.assert_array_equal(augmented[..., 1:], plain)
        np.testing.assert_array_equal(augmented[..., :1], F["Total"])
    assert np.max(np.abs(audit_predictions[a] - audit_predictions[b])) > 1e-6
    pairs = list(zip(audit_sizes[a], audit_sizes[b], strict=True))
    changes = np.stack([(u != v).sum(1) for u, v in pairs])
    different = changes > 0
    before = loss[3, a].sum() / len(subset)
    after = loss[3, b].sum() / len(subset)
    both_bind = np.stack([
        (u.sum(1) == 3 * u.shape[1]) & (v.sum(1) == 3 * v.shape[1])
        for u, v in pairs
    ])
    assert different.any()
    assert changes.shape == (19, len(schemes[a]))
    audit_rows.append([
        j, len(schemes[a]), changes.size, different.sum(), both_bind.sum(),
        len(subset) * changes.shape[1], changes.sum(), before, after, after - before,
    ])
allocation_audit = pd.DataFrame(audit_rows, columns=[
    "blocks", "rotations", "portfolio_rotations", "changed_portfolio_rotations",
    "both_bind", "home_rotations", "changed_home_rotations", "loss_sample",
    "loss_with_annual", "change_in_loss",
])
allocation_audit.to_csv(O / "allocation_audit.csv", index=False)
print(allocation_audit.to_string(index=False))

# Count gains and losses from adding daytime demand to annual consumption.
# Both allocations are constrained by the same participating portfolios.
sizes_before, sizes_after = [
    np.concatenate(audit_sizes[key], axis=1)[0] for key in ("Total", "Two sums")
]
delta = truth[subset, sizes_after] - truth[subset, sizes_before]
np.testing.assert_allclose(delta.sum(), (loss[3, "Total"] - loss[3, "Two sums"]).sum())
assert sizes_before.sum() == sizes_after.sum() == 3 * len(subset)
pd.DataFrame([{
    "homes": len(subset), "capacity_kw": sizes_before.sum(),
    "kw_reallocated": np.maximum(sizes_after - sizes_before, 0).sum(),
    "changed_sizes": (sizes_after != sizes_before).sum(),
    "better": (delta > 1e-9).sum(), "worse": (delta < -1e-9).sum(),
    "unchanged": (np.abs(delta) <= 1e-9).sum(),
    "gain_total": delta.sum(), "gain_per_home": delta.mean(),
}]).to_csv(O / "daytime_distribution.csv", index=False)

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
fee_examples = []
fee_contrasts = []
for has_bill in (False, True):
    mean = {}
    count = {}
    by_home = {}
    for j in (1, 2, 3, 5, 6, 10, 15, 30):
        all_losses = []
        losses_by_date = []
        for wdays in calendars(j):
            if np.any(np.diff(wdays.reshape(j, -1), axis=1) < 0):
                continue
            x = features(wdays)
            if has_bill:
                x = np.concatenate([F["Total"], x], axis=-1)
            chosen = (predict(x, Y["day"]) - fee).argmax(axis=1)
            errors = truth.max(1) - truth[I, chosen]
            all_losses.append(np.mean(errors))
            losses_by_date.append(errors)
        by_home[j] = np.mean(losses_by_date, axis=0)
        count[j] = len(all_losses)
        mean[j] = np.mean(all_losses)
    # Average schedules within each home, then use the same postcode
    # resample for all candidate designs. Fitted predictions stay fixed.
    blocks = np.array(sorted(mean))
    panel = np.column_stack([by_home[j] for j in blocks])
    np.testing.assert_allclose(panel.mean(0), [mean[j] for j in blocks], atol=1e-10)
    draws = B @ panel
    for price in (0., 0.02, 0.05, 0.10, 0.20, 0.50, 1.00):
        costs = panel.mean(0) + blocks * price
        best, second = np.argsort(costs, kind="stable")[:2]
        chosen_in_draw = (draws + blocks * price).argmin(1)
        fee_examples.append([
            int(has_bill), price, blocks[best], costs[best],
            blocks[second], costs[second] - costs[best],
            np.mean(chosen_in_draw == best), len(draws),
        ])
    for x, y in [(15, 10), (30, 5), (5, 1)]:
        fee_contrasts.append([int(has_bill), x, y, *diff(by_home[x] - by_home[y])])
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
examples = pd.DataFrame(fee_examples, columns=[
    "annual_total", "fee", "blocks", "cost", "runner_up",
    "margin", "share_minimal", "replicates",
])
examples.to_csv(O / "fee_examples.csv", index=False)
print(examples.to_string(index=False))
pd.DataFrame(fee_contrasts, columns=[
    "annual_total", "first_blocks", "second_blocks", "difference", "lo", "hi",
]).to_csv(O / "within_year_contrasts.csv", index=False)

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
