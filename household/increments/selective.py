"""Additional retrospective check: request D if A-only top-two margin is at most the training median."""

from model import Sample, Experiment, np, score_ridge, save, ci

d = Sample()
e = Experiment(d)
A = d.s[:, :, :1]
AD = d.s[:, :, :2]
loss = np.zeros(len(d.w))
asked = 0
change = 0
won = 0
lost = 0
base = e.evaluate(A)[0]
allinfo = e.evaluate(AD)[0]
for a, b, w, n, y, my, held in e.chunks:

    def margin(pred):
        v = np.sort(pred, axis=2)
        return v[:, :, -1] - v[:, :, -2]

    def fit(x, v):
        return score_ridge(x[0, a], v, w, n, y, my, 10)

    m = margin(fit(A, A[0, a]))
    # lower weighted median in each draw
    order = m.argsort(1)
    width = np.take_along_axis(w, order, axis=1).cumsum(1)
    ix = (width >= n / 2).argmax(1)
    q = m[np.arange(len(w)), order[np.arange(len(w)), ix]]
    pred = fit(A, A[1, b])
    ask = margin(pred) <= q[:, None]
    u = pred.argmax(2)
    v = np.where(ask, fit(AD, AD[1, b]).argmax(2), u)
    loss += (e.loss[b, v] * held).sum(1)
    gain = e.loss[b, u[0]] - e.loss[b, v[0]]
    asked += ask[0].sum()
    change += (u[0] != v[0]).sum()
    won += (gain > 1e-8).sum()
    lost += (gain < -1e-8).sum()
loss /= d.nw
print(
    save(
        [[asked, change, won, lost, *ci(base - loss), *ci(loss - allinfo)]],
        "asked changed better worse gain lo hi med universal_minus_selective delta_lo delta_hi delta_med",
        "target",
    ).to_string(index=False)
)
