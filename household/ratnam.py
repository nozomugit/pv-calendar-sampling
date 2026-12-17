"""Reconstruct load and generation screens in Ratnam et al. (2017), §§3.1–3.4.

Use the complete 1096-day source period including 29 February 2012. Compare
average kW to thresholds after converting interval kWh to kW. Use the prose
'less than 0.325 kWh' in category 2. Replacing < with <= excludes one extra
home at the boundary. Integer Wh avoid floating point tie errors. The result
was checked for exact membership against Table 4, not only for cohort size.
The screen uses final-year information and is only for sensitivity analysis.
Source: https://doi.org/10.1080/14786451.2015.1100196
"""

from pathlib import Path
import numpy as np
import pandas as pd


def clean_mask(ids, directory="."):
    """Boolean mask aligned to one-based Customer numbers in the supplied array."""
    flags = np.zeros((4, 300), dtype=bool)
    for y in (2010, 2011, 2012):
        df = pd.read_csv(
            Path(directory) / f"a{y}-{y + 1}.zip",
            encoding="latin1",
            skiprows=1,
            usecols=range(53),
        )
        for kind in ("GC", "GG"):
            records = df[df["Consumption Category"] == kind]
            ref = records.Customer.to_numpy() - 1
            raw = records.iloc[:, 5:].to_numpy() * 1000
            wh = np.rint(raw).astype(np.int64)
            assert np.allclose(wh, raw, rtol=0, atol=1e-7)
            peak_w = 2 * wh.max(axis=1)
            if kind == "GC":
                flags[0, ref[peak_w < 6]] = True
            else:
                flags[1, ref[peak_w < 60]] = True
                flags[2, ref[(peak_w < 101) & (wh.sum(axis=1) < 325)]] = True
                flags[3, ref[wh[:, :10].sum(axis=1) > 20]] = True
    keep = ~flags.any(axis=0)
    assert keep.sum() == 54
    return keep[np.asarray(ids) - 1]
