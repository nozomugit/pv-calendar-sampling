"""Paired postcode bootstrap with model refitting for the central PV case.

Run after prepare.py. No new folds are drawn. Each bootstrap multiplicity is
shared across calendars, training and evaluation. Predictions are recomputed
for each distinct rotation, then losses are averaged within each replicate.
The interaction is the reduction in J=1 minus J=30 regret when both designs
also have the previous year's total consumption available as a predictor.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from common import F, O, S, W, Y, calendars, features, pc, predict, regret

REPLICATES = 2000
SEED = 71
ALPHA = 10.0
FEE = 160.0 * np.arange(9)
TARGET = Y["day"]
NET = TARGET[2] - FEE
LOSS = NET.max(axis=1, keepdims=True) - NET


def draw_weights():
    """Row zero represents the original sample. All other rows are draws."""
    groups, inverse = np.unique(pc, return_inverse=True)
    n = len(groups)
    assert n == 100 and len(pc) == 299
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=REPLICATES)
    assert np.all(counts.sum(axis=1) == n)
    return np.vstack([np.ones(len(pc)), counts[:, inverse]])


def fold_inputs(weights):
    """Precompute quantities independent of calendar and sampled features."""
    folds = []
    for train, test in S:
        assert not set(pc[train]).intersection(pc[test])
        w = np.ascontiguousarray(weights[:, train])
        size = w.sum(axis=1)
        assert np.all(size > 0)
        y = TARGET[1, train]
        mean_y = (w @ y) / size[:, None]
        folds.append((train, test, w, size, y, mean_y, weights[:, test]))
    return folds


def weighted_predictions(a, b, w, size, y, mean_y):
    """Predict nine net benefits using batched weighted sufficient statistics.

    Write H = Xc' W Xc, with Xc centred by each replicate's weighted mean.
    Ridge after standardisation is equivalent in original units to solving
    (H + alpha * diag(weighted population variances)) beta = Xc' W Yc.
    Counts are unnormalised so the penalty matches literal repeated rows.
    """
    p = a.shape[1]
    first = w @ a
    mu = first / size[:, None]
    second = (w @ (a[:, :, None] * a[:, None, :]).reshape(len(a), -1))
    h = second.reshape(len(w), p, p) - first[:, :, None] * mu[:, None, :]
    ix = np.arange(p)
    variance = h[:, ix, ix] / size[:, None]
    assert np.all(variance > 1e-24)
    h[:, ix, ix] += ALPHA * variance
    cross = w @ (a[:, :, None] * y[:, None, :]).reshape(len(a), -1)
    rhs = cross.reshape(len(w), p, -1) - first[:, :, None] * mean_y[:, None, :]
    beta = np.linalg.solve(h, rhs)
    intercept = mean_y - np.einsum("bp,bpk->bk", mu, beta)
    net = b @ beta
    net += (intercept - FEE)[:, None, :]
    return net


def calendar_score(w, folds, weights, with_bill=False, check=False, omit_mean=False):
    """Get the original and all refitted bootstrap mean regrets at one offset."""
    x = features(w)
    if omit_mean:
        x = x[:, :, 1:]  # keep the daytime mean and SD of daily totals
    if with_bill:
        x = np.concatenate([F["Total"], x], axis=-1)
    totals = np.zeros(len(weights))
    for train, test, mult, size, y, mean_y, heldout in folds:
        pred = weighted_predictions(x[0, train], x[1, test], mult, size, y, mean_y)
        chosen = pred.argmax(axis=2)
        r = LOSS[test[None, :], chosen]
        totals += np.einsum("ij,ij->i", r, heldout)
        if check:
            # Check coefficients via all net predictions, including the intercept.
            for j in (0, 1, 37, REPLICATES):
                repeated = np.repeat(train, mult[j].astype(int))
                direct = predict(x, TARGET, s=[(repeated, test)], alpha=ALPHA)
                np.testing.assert_allclose(pred[j], direct[test] - FEE,
                                           atol=1e-7, rtol=1e-10)
    results = totals / weights.sum(axis=1)
    if check:
        for j in (0, 1, 37, REPLICATES):
            expanded = [(np.repeat(i, weights[j, i].astype(int)), t) for i, t in S]
            direct = predict(x, TARGET, s=expanded, alpha=ALPHA)
            loss = regret(direct, TARGET[2])[0]
            literal = np.repeat(loss, weights[j].astype(int)).mean()
            np.testing.assert_allclose(results[j], literal, rtol=0, atol=1e-9)
    return results


def main():
    weights = draw_weights()
    folds = fold_inputs(weights)
    designs = {str(j): list(calendars(j)) for j in (1, 5, 30)}
    designs["Full"] = [W["Full"]]
    for j in ("1", "30"):
        designs["Bill+" + j] = designs[j]
    # Run all four counterfactuals with the same weights and same folds.
    results = {}
    alternative = {}
    with ThreadPoolExecutor(max_workers=3) as workers:
        for omit_mean in (False, True):
            for label, windows in designs.items():
                if omit_mean and label not in ("1", "30", "Bill+1", "Bill+30"):
                    continue

                def run_index(i):
                    return calendar_score(
                        windows[i], folds, weights,
                        with_bill=label.startswith("Bill+"),
                        check=i in (0, len(windows) - 1), omit_mean=omit_mean,
                    )

                # Materialise all jobs before moving to the next label.
                v = np.mean(list(workers.map(run_index, range(len(windows)))), axis=0)
                output = alternative if omit_mean else results
                output[label] = v
                print("omit mean" if omit_mean else "base", label, len(windows),
                      v[0], flush=True)

    np.testing.assert_allclose(
        [results[x][0] for x in ("1", "5", "30", "Full", "Bill+1", "Bill+30")],
        [9.269798594459036, 7.790592012505872, 7.466307346621738,
         7.017232295804163, 8.21272075154233, 7.410246673158155],
        atol=1e-9, rtol=0,
    )
    for a, b in [("1", "30"), ("1", "5"), ("5", "30"), ("30", "Full"),
                 ("Bill+1", "Bill+30")]:
        results[a + "-" + b] = results[a] - results[b]
    results["interaction"] = results["1-30"] - results["Bill+1-Bill+30"]
    # How much does the annual-total interaction change when the
    # sample's all-hour mean is removed from both competing calendars?
    alternative["gain"] = alternative["1"] - alternative["30"]
    alternative["gain_with_total"] = alternative["Bill+1"] - alternative["Bill+30"]
    alternative["interaction"] = alternative["gain"] - alternative["gain_with_total"]
    alternative["base_minus_alternative"] = (
        results["interaction"] - alternative["interaction"]
    )
    feature_rows = []
    for label, v in alternative.items():
        low, med, high = np.quantile(v[1:], [0.025, 0.5, 0.975])
        feature_rows.append([label, v[0], med, low, high, REPLICATES, SEED])
    ablation = pd.DataFrame(feature_rows, columns=[
        "comparison", "estimate", "median", "lo", "hi", "replicates", "seed",
    ])
    ablation.to_csv(O / "omit_sample_mean.csv", index=False)
    print(ablation.to_string(index=False))
    # Relative attenuation is a paired statistic. Divide within each draw
    # before computing quantiles. Do not divide separately computed medians.
    gap = results["1-30"]
    assert (gap > 0).all(), "Report denominator instability before interpreting ratios"
    relative = 100 * results["interaction"] / gap
    lower, median, upper = np.quantile(relative[1:], [0.025, 0.5, 0.975])
    pct = pd.DataFrame([{
        "estimate_pct": relative[0], "median_pct": median,
        "lo_pct": lower, "hi_pct": upper,
        "min_denominator": gap[1:].min(),
        "nonpositive_denominators": int((gap[1:] <= 0).sum()),
        "replicates": REPLICATES, "seed": SEED,
    }])
    pct.to_csv(O / "relative_change.csv", index=False)
    print(pct.to_string(index=False))
    rows = []
    for label, v in results.items():
        lower, upper = np.quantile(v[1:], [0.025, 0.975])
        rows.append((label, v[0], v[1:].mean(), lower, upper, REPLICATES, SEED, np.median(v[1:])))
    summary = pd.DataFrame(rows, columns=[
        "comparison", "estimate", "bootstrap_mean", "lo", "hi", "replicates", "seed", "bootstrap_median"
    ])
    summary.to_csv(O / "refit.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
