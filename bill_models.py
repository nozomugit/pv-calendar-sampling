"""Does the value of the annual register depend on the prediction model?

Paired cluster intervals in this script condition on predictions. The separate
refit.py script refits ridge and preprocessing within each resampled panel.
"""

import multiprocessing as mp
import numpy as np
import pandas as pd

from common import O, F, calendars, features, score, diff

labels = ["Ridge 1", "Ridge 10", "Ridge 100", "Two means", "Extra Trees"]


def evaluate(days):
    x = features(days)
    both = np.concatenate([F["Total"], x], axis=-1)
    results = []
    for v in [x, both]:
        r = [score(v, alpha=a)[0] for a in [1, 10, 100]]
        r += [score(v[:, :, :-1])[0], score(v, tree=True)[0]]
        results.append(r)
    return np.asarray(results)


def main():
    means = {}
    with mp.get_context("fork").Pool(4) as pool:
        for j in [30, 1]:
            means[j] = np.mean(pool.map(evaluate, calendars(j), chunksize=3), axis=0)
            print(j, means[j].mean(-1), flush=True)
    delta = means[1] - means[30]
    records = []
    for i, name in enumerate(labels):
        records.append(
            [
                name,
                means[1][0, i].mean(),
                means[30][0, i].mean(),
                means[1][1, i].mean(),
                means[30][1, i].mean(),
                *diff(delta[0, i]),
                *diff(delta[1, i]),
                *diff(delta[0, i] - delta[1, i]),
            ]
        )
    summary = pd.DataFrame(
        records,
        columns=[
            "model",
            "one",
            "thirty",
            "one_bill",
            "thirty_bill",
            "gain",
            "lo",
            "hi",
            "bill_gain",
            "bill_lo",
            "bill_hi",
            "interaction",
            "interaction_lo",
            "interaction_hi",
        ],
    )
    base = pd.read_csv(O / "municipal.csv").query('cap=="all"').set_index("policy")
    np.testing.assert_allclose(
        summary.loc[1, ["one", "thirty", "one_bill", "thirty_bill"]].to_numpy(float),
        base.loc[["1", "30", "Bill+1", "Bill+30"], "loss"],
        atol=1.0e-9,
    )
    trees = pd.read_csv(O / "trees.csv").set_index("blocks")
    np.testing.assert_allclose(
        summary.loc[4, ["one", "thirty"]].to_numpy(float),
        trees.loc[["1", "30"], "loss"],
        atol=1.0e-9,
    )
    print(summary.round(4).to_string(index=False))
    summary.to_csv(O / "bill_models.csv", index=False)


if __name__ == "__main__":
    main()
