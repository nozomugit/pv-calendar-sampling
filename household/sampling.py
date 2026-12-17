"""Substitute sampled for annual features one-for-one and check added value."""

from model import Sample, Experiment, save, ci, np
from math import gcd
from concurrent.futures import ThreadPoolExecutor

data = Sample()
trial = Experiment(data)
annual = data.s
days = data.z[:2].sum(3)
sun = data.z[:2, :, :, 18:32].mean(3)


def stats(blocks, off):
    j = np.arange(blocks) * 365 // blocks
    ind = (j[:, None] + np.arange(30 // blocks) + off).ravel() % 365
    assert len(np.unique(ind)) == 30
    z = days[:, :, ind]
    return np.stack((z.mean(2) / 48, sun[:, :, ind].mean(2), z.std(2)), axis=-1)


def at_offset(blocks, off, design, only=False):
    snap = stats(blocks, off)
    # Lowercase letters represent sample values. Uppercase denotes 365 days.
    cols = {
        "A": annual[:, :, 0],
        "D": annual[:, :, 1],
        "S": annual[:, :, 2],
        "a": snap[:, :, 0],
        "d": snap[:, :, 1],
        "s": snap[:, :, 2],
    }
    x = np.stack([cols[i] for i in design], axis=-1)
    return trial.evaluate(x, only_point=only)[0]


results = {}
for j, name in enumerate(["A", "AD", "ADS"]):
    results[name] = trial.evaluate(annual[:, :, : j + 1])[0]
rows = []
# Equal-dimensional designs. The last two rows keep annual inputs fixed and
# add sampled summaries. Calendar gains are computed at fixed dimension.
for name in ["ad", "Ad", "ads", "Ads", "ADs", "ADads", "ADSads"]:
    for blocks in [1, 5, 30]:
        offsets = 365 // gcd(365, blocks)
        # The six-feature check only examines the additional dispersed sample.
        if name == "ADSads" and blocks != 30:
            continue
        with ThreadPoolExecutor(max_workers=3) as pool:
            z = np.mean(
                list(pool.map(lambda r: at_offset(blocks, r, name), range(offsets))),
                axis=0,
            )
        results[name + str(blocks)] = z
        rows.append([name, blocks, len(name), offsets, *ci(z)])
        print(name, blocks, ci(z), flush=True)
        save(rows, "design blocks fields rotations loss lo hi median", "calendar")
contrasts = []


def add(name, v):
    contrasts.append([name, *ci(v)])


for name in ["ad", "Ad", "ads", "Ads", "ADs", "ADads"]:
    add(name + "_spread", results[name + "1"] - results[name + "30"])
for a, b in [("ad", "Ad"), ("ads", "Ads")]:
    add(
        a + "_minus_" + b,
        results[a + "1"] - results[a + "30"] - results[b + "1"] + results[b + "30"],
    )
for a, b in [
    ("AD", "ad30"),
    ("AD", "Ad30"),
    ("ADS", "ads30"),
    ("ADS", "Ads30"),
    ("ADS", "ADs30"),
    ("AD", "ADs30"),
    ("AD", "ADads30"),
    ("ADS", "ADSads30"),
    ("AD", "ADS"),
    ("ADs30", "ADads30"),
]:
    add(a + "_to_" + b, results[a] - results[b])
print(
    save(contrasts, "comparison gain lo hi median", "calendar_contrasts").to_string(
        index=False
    )
)
