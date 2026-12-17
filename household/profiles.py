"""Compare profile representations under one scoring algorithm.
Only point estimates. No case uses the held-out site's generation as an input.
"""

from model import Sample, Experiment, K, np, save

d = Sample()
e = Experiment(d)
shade = np.tile((np.arange(48) >= 18) & (np.arange(48) < 32), 365)
labels = ["scaled_A", "scaled_AD", "full"]
choices = {k: np.zeros(d.n, int) for k in labels}
for a, b in d.folds:
    reference = d.z[1, a].mean(0).reshape(-1)
    z = d.z[1, b].reshape(len(b), -1)
    solar = d.pv[1, a].reshape(len(a), -1)
    # Scale total use or daylight and other hours of a common shape separately.
    annual = z.sum(1)[:, None] * reference / reference.sum()
    two = np.zeros_like(z)
    for ix in (shade, ~shade):
        two[:, ix] = z[:, ix].sum(1)[:, None] * reference[ix] / reference[ix].sum()
    np.testing.assert_allclose(annual.sum(1), z.sum(1))
    np.testing.assert_allclose(two.sum(1), z.sum(1))
    np.testing.assert_allclose(two[:, shade].sum(1), z[:, shade].sum(1))
    for label, x in zip(labels, [annual, two, z]):
        # Average net returns over training roofs after clipping each
        # half hour at demand. Ignore zero-output times for speed.
        active = (solar > 0).any(0)
        sun = np.ascontiguousarray(solar[:, active])
        v = np.ascontiguousarray(x[:, active])
        scores = np.zeros((len(b), len(K)))
        for k in K[1:]:
            g = k * sun
            mean_gen = g.sum() / len(a)
            for i, r in enumerate(v):
                scores[i, k] = (
                    0.25 * np.minimum(g, r).sum() / len(a) + 0.05 * mean_gen - 160 * k
                )
        choices[label][b] = scores.argmax(1)
rows = []
for label, k in choices.items():
    loss = e.loss[d.i, k]
    rows.append(
        [
            label,
            loss.mean(),
            e.opt.mean() - loss.mean(),
            k.sum(),
            (k == e.test.argmax(1)).sum(),
        ]
    )
print(
    save(rows, "input loss benefit kw exact", "profile_controls").to_string(index=False)
)
