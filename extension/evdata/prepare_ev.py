"""Build local QC data. Public outputs should use only aggregate statistics.

Source: UK Power Networks, Low Carbon London Electric Vehicle Load Profiles,
EV Residential trials (2013–2014), archived by Greater London Authority, CC BY 4.0.
https://data.london.gov.uk/dataset/low-carbon-london-electric-vehicle-load-profiles-2y5k8
https://creativecommons.org/licenses/by/4.0/
The derived daily arrays are NOT data for UK households matched to Ausgrid.
Requires pandas >=2 and numpy. Run this script by path in any working directory.
"""

import hashlib, io, json, urllib.request
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
url = "https://data.london.gov.uk/download/2y5k8/c869f8ac-33d3-4cf9-bf28-d89c61bbc7a2/EV%20Load%20Profiles.zip"
path = base / "LCL.zip"
if not path.is_file():
    urllib.request.urlretrieve(url, path)
md5 = hashlib.md5(path.read_bytes()).hexdigest()
assert md5 == "66f6c8c234730c875c7b33c7dc4db2db"
z = ZipFile(io.BytesIO(ZipFile(path).read("EV Residential trials.zip")))
cols = [
    "ReadingDate",
    "Active Power Total (Watts)",
    "Import Wh Total",
    "Current Main Avg",
    "Voltage Main",
]
dfs = []
files = sorted(n for n in z.namelist() if n.endswith(".csv"))
qa = {
    "source": url,
    "md5": md5,
    "csv_count": len(files),
    "raw_rows": 0,
    "meters_with_power_and_energy": 0,
    "nonempty_files": 0,
}
for token, nm in enumerate(files):
    x = pd.read_csv(z.open(nm), usecols=lambda c: c in cols)
    if len(x) == 0:
        continue
    qa["nonempty_files"] += 1
    qa["raw_rows"] += len(x)
    if not set(cols[:3]).issubset(x.columns):
        continue
    x = x.reindex(columns=cols)
    dates = x.pop("ReadingDate").str.strip()
    ts = pd.to_datetime(
        dates.where(dates.str.len().gt(10), dates + " 00:00:00"),
        format="%d/%m/%Y %H:%M:%S",
        errors="raise",
    )
    x.columns = ["p", "e", "amps", "volts"]
    x = x.apply(pd.to_numeric, errors="coerce")
    x["id"] = token
    # Source timestamps have no stated timezone/interval convention. Assume end time on recorded clock.
    x["t"] = ts - pd.Timedelta(minutes=10)
    if x.p.notna().any() and x.e.notna().any():
        qa["meters_with_power_and_energy"] += 1
        dfs.append(x)
x = pd.concat(dfs, ignore_index=True)
# Test measurement scales before filtering on energy consistency or day completeness.
# V times I is apparent power (VA). For P >= 1 in the raw numeric channel,
# compare medians on identical records and check the interval implied by E/P.
active_raw = x.loc[x.p >= 1]
paired = active_raw.dropna(subset=["volts", "amps"])
duration = (60 * active_raw.e / active_raw.p).dropna()
qa.update(
    prefilter_power_min_raw=1,
    prefilter_n_voltage_current_power=int(len(paired)),
    prefilter_median_power_raw=float(paired.p.median()),
    prefilter_median_apparent_power_va=float((paired.volts * paired.amps).median()),
    prefilter_n_energy_power=int(len(duration)),
    prefilter_median_minutes=float(duration.median()),
)
del active_raw, paired, duration
x["d"] = x.t.dt.normalize()
x = x.sort_values(["id", "t"])
x["ok"] = (
    (x.t.dt.minute % 10 == 0)
    & (x.t.dt.second == 0)
    & x.p.between(0, 11)
    & x.e.between(0, 11 / 6)
    & ((x.p / 6 - x.e).abs() <= 0.01)
    & ~x.d.isin(
        pd.to_datetime(["2013-03-31", "2013-10-27", "2014-03-30", "2014-10-26"])
    )
)
stats = x.groupby(["id", "d"]).agg(
    count=("ok", "size"), distinct=("t", "nunique"), keep=("ok", "all")
)
good = stats.query("count==144 and distinct==144 and keep").index
x = x.join(pd.Series(True, index=good, name="use"), on=["id", "d"])
x = x.loc[x.use == True]
tot = x.groupby(["id", "d"]).e.sum()
records = tot.groupby("id").size()
active = tot.ge(0.5).groupby("id").sum()
valid = records[(records >= 90) & (active >= 10)].index
qa.update(
    calendar_meter_days=int(len(stats)),
    complete_qc_days=int(len(tot)),
    meters_any_complete_day=len(records),
)
x = x.loc[x.id.isin(valid)]
tag = x.groupby(["id", "d"], sort=True).size()
assert np.all(tag == 144)
days = x.e.to_numpy().reshape(-1, 48, 3).sum(2)
d = tag.index.get_level_values("d").strftime("%Y-%m-%d").to_numpy(dtype="U10")
ids = tag.index.get_level_values("id").to_numpy(dtype="int32")
np.savez_compressed(base / "ev_days.npz", energy=days, date=d, id=ids)
# Check numeric scales against both energy and V×I. Source fields use W/Wh names
# but numerical channels correspond to kW/kWh. Do not convert by 1000 again.
q = x[x.p >= 1]
ratio = (q.volts * q.amps / (1000 * q.p)).dropna()
s = days.sum(1)
qa.update(
    valid_meter_days=len(days),
    valid_meters=len(valid),
    first_date=str(min(d)),
    last_date=str(max(d)),
    days_per_meter_min_median_max=np.quantile(records[valid], [0, 0.5, 1]).tolist(),
    zero_kwh_days=int((s == 0).sum()),
    below_half_kwh_days=int((s < 0.5).sum()),
    mean_kwh=float(s.mean()),
    mean_kwh_equal_meter=float(tot.loc[valid].groupby("id").mean().mean()),
    daily_kwh_p50_p90_max=np.quantile(s, [0.5, 0.9, 1]).tolist(),
    half_hour_peak_kwh=float(days.max()),
    fraction_0900_1600=float(days[:, 18:32].sum() / days.sum()),
    active_intervals_ge1kw=len(q),
    median_energy_to_power_ratio=float((6 * q.e / q.p).median()),
    current_voltage_pairs=len(ratio),
    median_apparent_to_power=float(ratio.median()),
    median_current_a=float(q.amps.median()),
    median_voltage_v=float(q.volts.median()),
)
print(json.dumps(qa, indent=2))
(base / "ev_qa.json").write_text(json.dumps(qa, indent=2) + "\n")
