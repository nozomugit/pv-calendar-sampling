from common import *
import multiprocessing as mp


def worker(w):
    return score(features(w), tree=True)[0]


if __name__ == "__main__":
    R = {}
    with mp.get_context("fork").Pool(4) as pool:
        for J in [30, 5, 1]:
            R[J] = np.mean(pool.map(worker, calendars(J), chunksize=4), 0)
            print("ExtraTrees", J, R[J].mean(), flush=True)
    R["full"] = worker(W["Full"])
    pd.DataFrame(
        [[j, r.mean(), *diff(r - R[30])] for j, r in R.items()],
        columns=["blocks", "loss", "minus30", "lo", "hi"],
    ).to_csv(O / "trees.csv", index=False)
