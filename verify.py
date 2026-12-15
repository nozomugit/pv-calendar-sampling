from pathlib import Path
import numpy as np, pandas as pd, itertools

O = Path("outputs")


def table(k):
    return pd.read_csv(O / (k + ".csv"))


def eq(x, y):
    np.testing.assert_allclose(x, y, atol=1e-7)


t = table("spells")
q = t.query('ev=="day" and fee==160')
u = table("calendar")
eq(q.query("spells==1 and offset<336")["mean"], u.query('scheme=="block"')["mean"])
eq(q.query("spells==30")["mean"], u.query('scheme=="phase"')["mean"])
eq(q.groupby("spells")["mean"].mean(), table("spell_contrasts")["mean"])
for j, v in q.groupby("spells"):
    d = 30 // j
    valid = np.array(
        [np.all(((np.arange(j) * 365 // j + z) % 365) + d <= 365) for z in v.offset]
    )
    print("non-wrapping", j, valid.sum(), v.loc[valid, "mean"].mean())
a = table("spells").groupby(["ev", "fee", "spells"])["mean"].mean().unstack()
print("share", ((a[1] - a[5]) / (a[1] - a[30])).to_dict())
p = table("portfolio")
assert (p.loss >= -1e-6).all() and (p.kw <= p.cap * p.n).all()
assert len(table("calendar")) == 745
assert np.all(table("design")["mean"] >= 0)
assert table("sensitivity").query('set=="Ratnam"').n.min() == 53
for j in (1, 2, 3, 5, 6, 10, 15, 30):
    C = [
        tuple(
            sorted(
                ((np.arange(j) * 365 // j)[:, None] + np.arange(30 // j) + z).flatten()
                % 365
            )
        )
        for z in range(365)
    ]
    assert len(set(C)) == len(q[q.spells == j]) == len(set(C[: len(set(C))]))
print("Aggregate invariants passed")
