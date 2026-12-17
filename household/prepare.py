import pandas as pd, numpy as np, hashlib, urllib.request, pathlib

years, regions = [], []
for y, h in enumerate(
    """85046048c5e1457d50dac3c6163f039b56248e8fd8e0f78ab826934062303555 2fcb79b9da88c7ae1a267e856dd3106619dd2ffd8b7d0a2e375b63f86a8fba3b 0118bd09ec91281dda5632d702c4a9698c5ce3ca1dca38ee772b4f1da6447145 """.split(),
    2010,
):
    f = pathlib.Path(f"a{y}-{y + 1}.zip")
    if not f.exists():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/Pradeep-yatipiya/AusGrid-Solar-Home-Dataset/3d6dd4980d799a358b847c293e47c2e0d962ed05/Solar%20home%20"
            + f.name[1:],
            f,
        )
    assert hashlib.sha256(f.read_bytes()).hexdigest() == h
    d = pd.read_csv(f, skiprows=1, usecols=range(53), encoding="latin1")
    d.columns = ["id", "cap", "post", "cat", "date"] + list(range(48))
    d.date = pd.to_datetime(d.date, format="%d-%b-%y" if y == 2010 else "%d/%m/%Y")
    d = d[~((d.date.dt.month == 2) & (d.date.dt.day == 29))]
    print(
        d["cat"].value_counts(),
        d.isna().sum().sum(),
        d.date.min(),
        d.date.max(),
        d.duplicated(["id", "date", "cat"]).sum(),
        flush=True,
    )
    assert not d.duplicated(["id", "date", "cat"]).any()
    idx = pd.MultiIndex.from_product(
        [range(1, 301), sorted(d.date.unique())], names=["id", "date"]
    )

    def get(c):
        t = d[d["cat"] == c].set_index(["id", "date"])
        z = t[list(range(48))]
        if c == "GG":
            z = z.div(t.cap, axis=0)
        return (
            z.reindex(idx, fill_value=0 if c == "CL" else np.nan)
            .to_numpy(float)
            .reshape(300, 365, 48)
        )

    years.append([get("GC"), get("CL"), get("GG")])
    regions.append(d.groupby("id").post.first().to_numpy())
a = np.array(years)
print(a.shape, np.isnan(a).sum(), np.nanmin(a), np.nanmax(a))
assert np.all(np.array(regions) == regions[0])
assert a.shape == (3, 3, 300, 365, 48)
assert np.isfinite(a).all((0, 1, 3, 4)).sum() == 299
np.savez("meters.npz", GC=a[:, 0], CL=a[:, 1], PV=a[:, 2], pc=regions[0])
