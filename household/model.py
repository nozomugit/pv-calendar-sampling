"""Shared load definitions, fold assignments and paired postcode refits."""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from ratnam import clean_mask

OUT = Path("results")
OUT.mkdir(exist_ok=True)
K = np.arange(9)
B = 2000


def summary(z):
    d = z.sum(3)
    return np.stack([d.mean(2) / 48, z[:, :, :, 18:32].mean((2, 3)), d.std(2)], axis=2)


def income(load, pv, p=0.30, q=0.05, c=160.0, ev=None):
    """Annual net benefit of all capacities for any number of homes."""
    z = load.copy() if ev is not None else load
    if ev is not None:
        z[..., ev : ev + 4] += 1.0
    gen = pv.sum((-2, -1))
    return np.stack(
        [(p - q) * np.minimum(z, pv * k).sum((-2, -1)) + k * (q * gen - c) for k in K],
        axis=-1,
    )


class Sample:
    def __init__(self, cl=False, screen=False):
        with np.load("meters.npz") as d:
            gc, ctrl, pv = d["GC"], d["CL"], d["PV"]
            keep = np.isfinite(gc).all((0, 2, 3)) & np.isfinite(pv).all((0, 2, 3))
            if screen:
                keep &= clean_mask(np.arange(1, 301))
            self.pc = d["pc"][keep]
            self.z = gc[:, keep]
            if cl:
                self.z += ctrl[:, keep]
            self.pv = pv[:, keep]
        self.n = len(self.pc)
        self.i = np.arange(self.n)
        self.s = summary(self.z[:2])
        g, idx = np.unique(self.pc, return_inverse=True)
        self.ng = len(g)
        assert (self.n, self.ng) == ((53, 28) if screen else (299, 100))
        self.folds = list(GroupKFold(5).split(self.i, groups=self.pc))
        for a, b in self.folds:
            assert not set(self.pc[a]) & set(self.pc[b])
        counts = np.random.default_rng(71).multinomial(
            self.ng, np.full(self.ng, 1 / self.ng), size=B
        )
        self.w = np.vstack([np.ones(self.n), counts[:, idx]])
        self.nw = self.w.sum(1)


class Experiment:
    def __init__(self, sample, p=0.30, q=0.05, c=160.0, ev=None):
        self.d = d = sample
        self.params = (p, q, c, ev)
        self.train, self.test = income(d.z[1:], d.pv[1:], *self.params)
        self.opt = self.test.max(1)
        self.loss = self.opt[:, None] - self.test
        self.chunks = []
        for a, b in d.folds:
            w = np.ascontiguousarray(d.w[:, a])
            n = w.sum(1)[:, None]
            assert (n > 0).all()
            y = self.train[a]
            self.chunks.append((a, b, w, n, y, w @ y / n, d.w[:, b]))

    def evaluate(self, x=None, alpha=10.0, only_point=False):
        """x=None is the training-fold best constant. Row 0 uses unit counts."""
        stop = 1 if only_point else len(self.d.w)
        sums = np.zeros(stop)
        cap = np.zeros(self.d.n, int)
        for a, b, m, size, y, means, held in self.chunks:
            w, n, my = m[:stop], size[:stop], means[:stop]
            if x is None:
                k = np.broadcast_to(my.argmax(1)[:, None], (stop, len(b)))
            else:
                k = score_ridge(x[0, a], x[1, b], w, n, y, my, alpha).argmax(2)
            sums += np.einsum("ij,ij->i", self.loss[b, k], held[:stop])
            cap[b] = k[0]
        return sums / self.d.nw[:stop], cap

    def benchmark(self, k):
        z = self.loss[self.d.i, k]
        return self.d.w @ z / self.d.nw, k


def score_ridge(a, b, w, n, y, my, alpha):
    """Ridge in original units. Penalise coefficient j by alpha times
    weighted training variance. This equals re-standardising repeated rows."""
    dim = a.shape[1]
    t = w @ a
    mu = t / n
    h = (w @ (a[:, :, None] * a[:, None, :]).reshape(len(a), -1)).reshape(-1, dim, dim)
    h -= t[:, :, None] * mu[:, None, :]
    j = np.arange(dim)
    var = h[:, j, j] / n
    assert (var > 1.0e-14).all()
    h[:, j, j] += alpha * var
    rhs = (w @ (a[:, :, None] * y[:, None, :]).reshape(len(a), -1)).reshape(
        len(w), dim, -1
    )
    rhs -= t[:, :, None] * my[:, None, :]
    beta = np.linalg.solve(h, rhs)
    return b @ beta + (my - np.einsum("bi,bij->bj", mu, beta))[:, None, :]


def ci(z):
    return [z[0], *np.quantile(z[1:], [0.025, 0.975, 0.5])]


def save(rows, labels, name):
    frame = pd.DataFrame(rows, columns=labels.split())
    frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.10f")
    return frame
