from model import Sample, Experiment, np, B, ci, save
import time, ctypes as ct, os

d = Sample()
e = Experiment(d)
kernel = ct.CDLL("./replay.so").run
kernel.argtypes = [ct.c_int] * 5 + [
    np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
] * 5
kernel.restype = None
caps = np.zeros((B + 1, 2, d.n), dtype=int)
mask = np.tile((np.arange(48) >= 18) & (np.arange(48) < 32), 365)
start = time.time()
for f, (a, b) in enumerate(d.folds):
    z = d.z[1, a].reshape(len(a), -1).copy()
    g = d.pv[1, a].reshape(len(a), -1).copy()
    x = d.z[1, b].reshape(len(b), -1)
    y = np.column_stack([x[:, ~mask].sum(1), x[:, mask].sum(1)])
    w = np.ascontiguousarray(d.w[:, a], dtype=float)
    assert np.min(g) >= 0 and np.min(z) >= 0 and np.min(y) > 0
    out = np.zeros((B + 1, 2, len(b), 8))
    kernel(
        len(a),
        x.shape[1],
        len(b),
        B + 1,
        int(os.getenv("REPLAY_THREADS", "7")),
        z,
        g,
        y,
        w,
        out,
    )
    scores = np.concatenate([np.zeros((*out.shape[:-1], 1)), out], axis=-1)
    caps[:, :, b] = scores.argmax(3)
    print("fold", f, "elapsed", round(time.time() - start, 1), flush=True)
    # Independent direct min calculation at selected folds, draws, homes and every capacity.
    for m, h in [(0, 0), (73, 9), (2000, 23)]:
        r = w[m] @ z
        for j in [0, 1]:
            v = r * x[h].sum() / r.sum()
            if j:
                for sm in (mask, ~mask):
                    v[sm] = r[sm] * x[h, sm].sum() / r[sm].sum()
            for k in range(1, 9):
                expected = (
                    w[m]
                    @ (0.25 * np.minimum(v, g * k).sum(1) + 0.05 * k * g.sum(1))
                    / w[m].sum()
                    - 160 * k
                )
                np.testing.assert_allclose(
                    out[m, j, h, k - 1], expected, atol=1e-7, rtol=0
                )
loss = e.loss[d.i, caps]
L = (loss * d.w[:, None, :]).sum(2) / d.nw[:, None]
np.testing.assert_allclose(L[0], [8.4974158914, 5.5310886214], atol=1e-8, rtol=0)
print("losses", ci(L[:, 0]), ci(L[:, 1]), "gain", ci(L[:, 0] - L[:, 1]))
np.save("private_caps.npy", caps)
