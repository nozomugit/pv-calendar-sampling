"""Annual and monthly ridge sensitivity with paired postcode refits."""

from model import Sample, Experiment, np, pd, ci, save, B, OUT
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

d = Sample()
e = Experiment(d)
days = pd.date_range("2010-07-01", periods=365)
months = [7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]
daily = d.z[:2].sum(axis=3)
M = np.stack([daily[:, :, days.month == m].sum(2) for m in months], axis=-1)
A = M.sum(axis=2, keepdims=True)
D = d.z[:2, :, :, 18:32].sum((2, 3))[..., None]
np.testing.assert_allclose(A[..., 0], d.s[..., 0] * 17520)
np.testing.assert_allclose(D[..., 0], d.s[..., 1] * 5110)
rows = []
for penalty in [1, 10, 100]:
    for label, base in [("A", A), ("M", M)]:
        augmented = np.concatenate([base, D], axis=2)
        loss0, k0 = e.evaluate(base, alpha=penalty)
        loss1, k1 = e.evaluate(augmented, alpha=penalty)
        for x, k in [(base, k0), (augmented, k1)]:
            for train, test in d.folds:
                scaler = StandardScaler().fit(x[0, train])
                ridge = Ridge(alpha=penalty, solver="cholesky")
                ridge.fit(scaler.transform(x[0, train]), e.train[train])
                preds = ridge.predict(scaler.transform(x[1, test]))
                np.testing.assert_array_equal(preds.argmax(1), k[test])
        by_household = e.loss[d.i, k0] - e.loss[d.i, k1]
        delta = loss0 - loss1
        np.testing.assert_allclose(by_household.mean(), delta[0])
        assert len(delta) == B + 1
        if penalty == 10:
            ref = pd.read_csv(OUT / "paired_draws.csv")[label + label + "D"]
            np.testing.assert_allclose(delta, ref, rtol=0, atol=1e-8)
        rows.append(
            [
                label,
                penalty,
                loss0[0],
                loss1[0],
                *ci(delta),
                (k0 != k1).sum(),
                (by_household > 1e-8).sum(),
                (by_household < -1e-8).sum(),
            ]
        )
print(
    save(
        rows,
        "baseline lambda loss_base loss_plus_D gain lo hi median changed better worse",
        "ridge_sensitivity",
    ).to_string(index=False)
)
