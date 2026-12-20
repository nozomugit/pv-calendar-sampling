from model import Sample, Experiment, np, ci
from bench import replay

d = Sample()
e = Experiment(d)
r, c = replay(e)
np.testing.assert_allclose(
    ci(r)[:3], [4.2060182050, 2.7648738859, 5.5690338960], atol=1e-8, rtol=0
)
print("full replay verified", ci(r))
np.savez("private_full.npz", loss=r, choices=c)
