"""Kiguchi, Weeks & Arakawa, CAMSL v1, https://doi.org/10.17632/cmpsyncmmk.1
CC BY 4.0. Read consumption_data and customer_info only. Raw day arrays stay local.
"""

from pathlib import Path
import io, hashlib, zipfile, collections, json, urllib.request, os
import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parent)
if not Path("public.zip").exists():
    if not Path("whole.zip").exists():
        urllib.request.urlretrieve(
            "https://data.mendeley.com/public-api/zip/cmpsyncmmk/download/1",
            "whole.zip",
        )
    zipfile.ZipFile("whole.zip").extract("public.zip")
sha = hashlib.sha256(Path("public.zip").read_bytes()).hexdigest()
assert sha == "435a2a5c5b601b0d783b95542c6f3199e2b0f169b367ceea5269813403c5b2a8"
u = zipfile.ZipFile("public.zip")
info = pd.read_csv(u.open("public/customer_info.csv")).set_index("id")
assert info.index.is_unique
z = zipfile.ZipFile(io.BytesIO(u.read("public/consumption_data.zip")))
want = pd.date_range("2017-06-01", "2018-12-30 23:30", freq="30min")
dates = want.strftime("%Y-%m-%d %H:%M:%S").to_numpy(dtype="S19")
months = want.strftime("%Y%m").unique()
n = len(want)
assert n == 578 * 48
names = set(z.namelist())
rows = []
groups = []
audit = collections.Counter()
for idx, r in info.iterrows():
    tag = "tou" if r.tou else "control"
    paths = [f"consumption_data/{idx}/{m}.csv" for m in months]
    audit[tag + "_listed"] += 1
    if not all(f in names for f in paths):
        audit[tag + "_missing_months"] += 1
        continue
    audit[tag + "_all_months"] += 1
    raw = b"\n".join(z.read(f).strip() for f in paths)
    lines = raw.splitlines()
    lines = [s for s in lines if not s.startswith(b"2018-12-31 ")]
    if len(lines) != n:
        audit[tag + "_incomplete_rows"] += 1
        continue
    if not np.array_equal(np.asarray([s[:19] for s in lines], dtype="S19"), dates):
        audit[tag + "_timestamp_problem"] += 1
        continue
    v = np.fromiter((float(s.rsplit(b",", 1)[1] or "nan") for s in lines), float, n)
    if not np.isfinite(v).all() or v.min() < 0:
        audit[tag + "_invalid"] += 1
        continue
    audit[tag + "_valid"] += 1
    rows.append(v.reshape(-1, 48) / 1000.0)
    groups.append(r.tou)
x = np.array(rows)
g = np.asarray(groups, int)
assert x.shape[0] > 0
np.savez("meter.npz", kwh=x, tou=g)
audit["n"] = len(rows)
audit["input_sha256"] = sha
audit["annual_mean_kwh"] = x[:, :365].sum((1, 2)).mean()
audit["zero_year"] = int((x[:, :365].sum((1, 2)) == 0).sum())
audit["future_mean_kwh"] = x[:, 365:].sum((1, 2)).mean()
audit["zero_future"] = int((x[:, 365:].sum((1, 2)) == 0).sum())
Path("cams_qa.json").write_text(json.dumps(audit, indent=2) + "\n")
print(audit)
