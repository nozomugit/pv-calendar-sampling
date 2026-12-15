"""Monte Carlo precision check for the main carbon contrast, continuing to 10,000 draws."""

from australia import *
import refit
from concurrent.futures import ThreadPoolExecutor

refit.REPLICATES = 10000
weights = refit.draw_weights()
folds = refit.fold_inputs(weights)
extra = np.zeros((1, 1, 48))
extra[:, :, 22:26] = 1
target, sc = benefit(2, extra)
real = target - COST * A
loss = real.max(1, keepdims=True) - real
scale = weights.sum(1)


def score(w):
    x = features(w)
    tot = np.zeros((len(weights), 2))
    for t, q, m, count, y, ybar, b in folds:
        for start in range(0, len(weights), 1250):
            z = slice(start, start + 1250)
            p = refit.weighted_predictions(x[0, t], x[1, q], m[z], count[z], y, ybar[z])
            k = p.argmax(2)
            tot[z, 0] += np.einsum("ij,ij->i", sc[q[None, :], k], b[z]) * 0.86
            tot[z, 1] += np.einsum("ij,ij->i", loss[q[None, :], k], b[z])
    return tot / scale[:, None]


with ThreadPoolExecutor(4) as pool:
    a, b = [np.mean(list(pool.map(score, calendars(j))), axis=0) for j in (1, 30)]
d = (b - a) * [1, -1]
out = []
for n in [2000, 5000, 10000]:
    for i, label in enumerate(["dco2e_kg", "gain_cu"]):
        t = d[1 : n + 1, i]
        out.append(
            [n, label, d[0, i], *np.quantile(t, [0.025, 0.50, 0.975]), np.mean(t <= 0)]
        )
df = pd.DataFrame(
    out,
    columns=[
        "draws",
        "measure",
        "estimate",
        "lo",
        "median",
        "hi",
        "fraction_nonpositive",
    ],
)
print(df)
df.to_csv(OUT / "carbon_precision.csv", index=False)
