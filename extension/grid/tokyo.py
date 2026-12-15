"""TEPCO Power Grid area demand and grid-fed solar output, fiscal 2016–2025.

Run in a clean directory with NumPy and pandas. Re-downloads missing files
from TEPCO. The optional tokyo_sources.csv pins the input bytes.
https://www.tepco.co.jp/forecast/html/area_jukyu_p-j.html
https://www.tepco.co.jp/forecast/html/area_jukyu-j.html
"""

import hashlib
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("raw")
RAW.mkdir(exist_ok=True)
INDEX = Path("tokyo_sources.csv")
OLD = {f"area-{y}.csv": pd.Timestamp(y, 4, 1) for y in range(2016, 2024)}
NEW = {
    f"eria_jukyu_{m:%Y%m}_03.csv": m
    for m in pd.date_range("2024-02-01", "2026-03-01", freq="MS")
}
AREA = "TEPCO Power Grid (Tokyo area)"


def fetch(file):
    mirror = file in {"area-2016.csv", "eria_jukyu_202403_03.csv"}
    base = "https://www4.tepco.co.jp" if mirror else "https://www.tepco.co.jp"
    url = f"{base}/forecast/html/images/{file}"
    p = RAW / file
    if not p.exists():
        with urllib.request.urlopen(url, timeout=90) as resp:
            data = resp.read()
        assert len(data) > 1000 and b"<html" not in data[:250].lower()
        p.write_bytes(data)
    return url, p.read_bytes()


def series(file, start):
    url, data = fetch(file)
    for enc in ("utf-8-sig", "cp932"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    lines = text.splitlines()
    old = file in OLD
    if old:
        assert "万kWh" in lines[0] and lines[1].split(",")[2] == "東京エリア需要"
        end = min(start + pd.DateOffset(years=1), pd.Timestamp(2024, 2, 1))
        # 10,000 kWh in a one-hour interval is 10 MW on average.
        mult, minutes, header = 10.0, 60, 3
    else:
        assert "MW平均" in lines[0] and lines[1].split(",")[2] == "エリア需要"
        end = start + pd.DateOffset(months=1)
        mult, minutes, header = 1.0, 30, 2
    solar = lines[header - 1].split(",").index("太陽光発電実績")
    d = pd.read_csv(
        io.StringIO(text),
        skiprows=header,
        header=None,
        usecols=[0, 1, 2, solar],
        skipinitialspace=True,
        thousands=",",
    )
    stamps = pd.to_datetime(d[0] + " " + d[1], format="%Y/%m/%d %H:%M")
    expected = pd.date_range(start, end, inclusive="left", freq=f"{minutes}min")
    if not expected.equals(pd.DatetimeIndex(stamps)):
        raise ValueError(
            (file, expected.difference(stamps), stamps[stamps.duplicated()])
        )
    a = d[[2, solar]].to_numpy(float) * mult
    assert (
        np.isfinite(a).all() and np.all(a[:, 0] > 0.0) and np.all(a[:, 1] >= 0.0)
    ), file
    frame = pd.DataFrame(a, index=expected, columns=["demand_mw", "pv_mw"])
    meta = dict(
        file=file,
        url=url,
        sha256=hashlib.sha256(data).hexdigest(),
        encoding=enc,
        interval_minutes=minutes,
        rows=len(a),
    )
    return frame, meta


def write(data, label):
    out = data.copy()
    out.index = out.index.tz_localize("Asia/Tokyo")
    out.index.name = "start_jst"
    out.insert(0, "area", AREA)
    out.to_csv(f"tokyo_{label}.csv", float_format="%.1f")


def main():
    by_file = [series(f, start) for f, start in {**OLD, **NEW}.items()]
    meta = pd.DataFrame([m for d, m in by_file])
    if INDEX.exists():
        pd.testing.assert_frame_equal(meta, pd.read_csv(INDEX))
    else:
        meta.to_csv(INDEX, index=False)
    old = pd.concat([d for d, m in by_file if m["interval_minutes"] == 60])
    new = pd.concat([d for d, m in by_file if m["interval_minutes"] == 30])
    assert new.resample("h").size().eq(2).all()
    full = pd.concat([old, new.resample("h").mean()])
    expected = pd.date_range("2016-04-01", "2026-04-01", inclusive="left", freq="h")
    assert full.index.equals(expected)
    np.testing.assert_allclose(full.sum(), old.sum() + new.sum() / 2)
    write(full, "hourly")
    write(new, "half_hourly")
    # Fiscal years on a common 365-day grid. Only the CSVs include leap days.
    keep = ~((full.index.month == 2) & (full.index.day == 29))
    array = full.loc[keep].to_numpy().reshape(10, 365, 24, 2)
    np.save("tokyo_fy.npy", array)
    print(full.describe())
    print("Fiscal annual totals (TWh, including leap days)")
    print(full.groupby(full.index.year - (full.index.month < 4)).sum() / 1e6)
    print("Daily PV minimum (MWh)", full.pv_mw.resample("D").sum().min())


if __name__ == "__main__":
    main()
