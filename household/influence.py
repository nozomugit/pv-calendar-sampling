"""Leave out each postcode in turn in training and scoring, holding folds fixed."""

from model import Sample, Experiment, np, save

d = Sample()
d.w = np.vstack([np.ones(d.n), *(d.pc != g for g in np.unique(d.pc))])
d.nw = d.w.sum(1)
e = Experiment(d)
a, u = e.evaluate(d.s[:, :, :1])
b, v = e.evaluate(d.s[:, :, :2])
x = a - b
individual = e.loss[d.i, u] - e.loss[d.i, v]
contributions = np.array([individual[d.pc == g].sum() for g in np.unique(d.pc)])
ratios = [
    x[0],
    x[1:].min(),
    x[1:].max(),
    sum(x[1:] > 0),
    contributions.max() / individual.sum(),
    100 * x[0] / a[0],
    100 * x[0] / e.opt.mean(),
]
print(
    save(
        [ratios],
        "full smallest largest positive largest_postcode_share pct_of_loss pct_of_best",
        "influence",
    ).to_string(index=False)
)
