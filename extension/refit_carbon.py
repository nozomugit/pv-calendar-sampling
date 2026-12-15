"""2,000 paired postcode refits for monetary, size and carbon contrasts."""

from australia import *
from refit import draw_weights, weighted_predictions
from concurrent.futures import ThreadPoolExecutor

weights = draw_weights()
extra = np.zeros((1, 1, 48))
extra[:, :, 22:26] = 1
rows = []
for case, tx, ty, px, oy, ef in [
    ("original_day", 0, 1, 1, 2, 0.86),
    ("same_year_fit_day", 0, 0, 0, 1, 0.87),
    ("same_year_fit_day", 1, 1, 1, 2, 0.86),
]:
    y, sc = benefit(oy, extra)
    real = y - COST * A
    values = np.stack([real.max(1, keepdims=True) - real, sc * ef, sc * 0 + A], axis=2)
    folds = []
    for t, q in S:
        w = np.ascontiguousarray(weights[:, t])
        count = w.sum(1)
        yy = Y["day"][ty, t]
        folds.append(
            (
                t,
                q,
                w,
                count,
                yy,
                (w @ yy) / count[:, None],
                np.ascontiguousarray(weights[:, q]),
            )
        )
    scale = weights.sum(1)

    def eval_window(window):
        x = features(window)
        tot = np.zeros((2, len(weights), 3))
        for j in [0, 1]:
            if j:
                x = np.concatenate((annual[:, :, None], x), axis=2)
            for t, q, w, count, yy, ybar, b in folds:
                pr = weighted_predictions(x[tx, t], x[px, q], w, count, yy, ybar)
                k = pr.argmax(2)
                for z in range(3):
                    tot[j, :, z] += np.einsum("ij,ij->i", values[q[None, :], k, z], b)
        return tot / scale[None, :, None]

    with ThreadPoolExecutor(3) as pool:
        d = [
            np.mean(list(pool.map(eval_window, calendars(j))), axis=0) for j in (1, 30)
        ]
    net = (d[1] - d[0]) * np.array([-1, 1, 1])
    for j, info in enumerate(["sample", "annual", "sample_minus_annual"]):
        v = net[j] if j < 2 else net[0] - net[1]
        for col, m in enumerate(["gain_cu", "dco2e_kg", "dkW"]):
            r = v[:, col]
            rows.append(
                [
                    case,
                    2010 + oy,
                    info,
                    m,
                    r[0],
                    *np.quantile(r[1:], [0.025, 0.5, 0.975]),
                ]
            )
    print(case, oy, rows[-9:-3], flush=True)
    pd.DataFrame(
        rows,
        columns=[
            "case",
            "fy_start",
            "info",
            "measure",
            "estimate",
            "lo",
            "median",
            "hi",
        ],
    ).to_csv(OUT / "refit_impacts.csv", index=False)
