"""Check published aggregate quantities without accessing any household series."""

import json
from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
data = {f.stem: pd.read_csv(f) for f in sorted((root / "results").glob("*.csv"))}
assert len(data) == 15
assert all(not f.empty for f in data.values())


def one(table, **key):
    x = data[table]
    for k, v in key.items():
        x = x.loc[x[k].astype(str) == str(v)]
    assert len(x) == 1, (table, key)
    return x.iloc[0]


def match(value, expected, tol=0.005):
    np.testing.assert_allclose(value, expected, atol=tol, rtol=0)


def sample(table, **extra):
    return one(table, **{"from": "1", "to": "30"}, **extra)


cam = json.loads((root / "cams/cams_qa.json").read_text())
ev = json.loads((root / "evdata/ev_qa.json").read_text())
assert cam["n"] == 738 and cam["control_valid"] + cam["tou_valid"] == 738
assert (ev["valid_meters"], ev["valid_meter_days"]) == (48, 15650)
match(ev["mean_kwh"], 3.46)
for year, expect in [(2011, [1.18, 0.48, 2.13]), (2012, [1.65, 0.94, 2.42])]:
    r = one(
        "refit_impacts",
        case="same_year_fit_day",
        fy_start=year,
        info="sample",
        measure="gain_cu",
    )
    match([r.estimate, r.lo, r.hi], expect)
a, b = [one("australia", case="original_day", design=j) for j in (1, 30)]
match(a.loss_cu - b.loss_cu, 1.80)
match(b.self_use_kwh - a.self_use_kwh, 14.46)
co = one("carbon_precision", draws=10000, measure="dco2e_kg")
match([co.estimate, co.lo, co.hi], [12.44, -0.90, 20.09])
match((b.self_use_kwh - a.self_use_kwh) * 0.86, co.estimate, 1e-8)
match(
    sample("contrasts", case="original_day", measure="dco2e_kg").estimate,
    co.estimate,
    1e-8,
)
assert (data["equal_capacity"].query("exact == True").total_kw == 468).all()
eq = sample("equal_contrasts", exact=True, measure="dco2e_kg")
match([eq.estimate, eq.lo_fixed, eq.hi_fixed], [5.97, 3.28, 9.39])
ch = sample("charge_range", measure="gain_cu")
match([ch["mean"], ch["min"], ch["max"]], [2.62, 2.45, 2.87])
assert data["charge_contrasts"].draw.nunique() == 20
ct = data["charge_transfer"].groupby("design").loss_cu.mean()
match(ct["1"] - ct["30"], ch["mean"], 1e-8)
for j, er, au, loc in [(1, 26.66, 19.83, 6.36), (30, 12.14, 14.36, 1.80)]:
    match(
        one(
            "tokyo_demand", group="all", method="sample_mean_future", design=j
        ).wape_all_pct,
        er,
    )
    match(
        one(
            "tokyo_scenario", group="all", ev="day", annual_yield=1000, design=j
        ).loss_213d,
        au,
    )
    match(one("japan_local", yield_annual=1000, blocks_or_full=j).loss_213d, loc)
u = sample("tokyo_gains", group="all", hours="all_hours", method="sample_mean_future")
match([u.wape_drop_pp, u.lo_pp, u.hi_pp], [14.52, 13.73, 15.31])
match(sample("tokyo_scenario_contrasts", ev="day", annual_yield=1000).gain_cu, 5.47)
z = data["tokyo_grid"].groupby("blocks")[["demand_mape_pct", "pv_mape_pct"]].mean()
match(z.loc[[1, 30]].to_numpy(), [[9.41, 15.43], [0.84, 5.47]])
assert ev["prefilter_n_voltage_current_power"] == 25301
assert ev["prefilter_n_energy_power"] == 102557
match(
    [
        ev["prefilter_median_power_raw"],
        ev["prefilter_median_apparent_power_va"] / 1000,
        ev["prefilter_median_minutes"],
    ],
    [3.507, 3.572, 10.017],
    0.0005,
)
for group_table in ("tokyo_demand", "tokyo_gains", "tokyo_scenario"):
    assert set(data[group_table]["group"]) <= {
        "all",
        "control",
        "TOU",
        "history_nonzero",
    }
annual = one(
    "tokyo_demand", group="all", method="sample_mean_future", design="Full"
).wape_all_pct
dispersed = one(
    "tokyo_demand", group="all", method="sample_mean_future", design=30
).wape_all_pct
r = one(
    "tokyo_gains",
    group="all",
    method="sample_mean_future",
    hours="all_hours",
    **{"from": "30", "to": "Full"}
)
match(dispersed - annual, r.wape_drop_pp, 1e-9)
match([annual, r.wape_drop_pp, r.lo_pp, r.hi_pp], [11.65, 0.48, 0.41, 0.57])
for year, values in [(2011, [0.13, -0.55, 0.79]), (2012, [0.55, 0.06, 1.15])]:
    r = one(
        "refit_impacts",
        case="same_year_fit_day",
        fy_start=year,
        info="annual",
        measure="gain_cu",
    )
    match([r.estimate, r.lo, r.hi], values)
baseline = one("equal_capacity", exact=True, design=1).self_kgco2e
match([baseline, 100 * eq.estimate / baseline], [1948.17, 0.31])
match(
    one(
        "tokyo_scenario", group="all", ev="day", annual_yield=1000, design=1
    ).oracle_benefit,
    46.85,
)
print("Passed summary checks on all 15 aggregate tables and both cohort audits.")
