# Which 30 days matter? Extended analyses for ICP 2027

Nozomu Kubota • Code and aggregate results • 15 December 2026

This supplement reproduces the additional numerical analyses in Sections 2.7–2.9 and 3.7–3.9, including Tables 5 and 6. It contains source code, aggregate estimates, data quality summaries and a source manifest. The main Australian analysis is in the parent directory of the repository. There are no raw readings, individual assignments, household predictions or personal identifiers in this bundle.

## Quick checks

Use Python 3.12 with NumPy and pandas. From the unpacked directory run the two commands below. Verify the archive before running the analysis, as the analysis rewrites the tables. The first command tests file integrity. The second recomputes selected contrasts and checks summary estimates in all 15 tables against the manuscript. It runs offline.

```sh
sha256sum -c SHA256SUMS
python verify.py
```

## Rebuild the extension

From the repository root you can run `bash extension/run_extension.sh .` in the baseline environment. For a separate checkout, follow the commands below from the extension directory. Use a working copy with internet access, sufficient RAM for several large arrays and several GB of free disk. Keep the distributed archive as a reference. The tested software was Linux, Python 3.12.16 and the packages pinned in the original repository. No login or private token is needed for the public sources. Source servers may throttle large downloads. Keep Python assertions enabled.

```sh
git clone https://github.com/nozomugit/pv-calendar-sampling.git ../pv-reference
git -C ../pv-reference checkout --detach d8adac32029ecb6ed426df767cc0ec3eca96adb1
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r ../pv-reference/requirements.txt
bash run_extension.sh ../pv-reference
```

This uses the archived outputs/refit.csv and outputs/municipal.csv as checks and runs prepare.py in the baseline directory. For an independent rebuild of the original tables, first follow the baseline README in its own directory. Subsequent steps are independent of the working directory when run via run_extension.sh. The base script uses single-threaded BLAS. Some resampling code uses worker threads. Small floating-point differences are possible. No manuscript production software is necessary.

## Data and transformations

- [Ausgrid records and checksums](https://github.com/nozomugit/pv-calendar-sampling/tree/d8adac32029ecb6ed426df767cc0ec3eca96adb1). The reference scripts fetch three archives. Calendar year labels in the Australian tables refer to July of the first year. The primary model learns next-year gross savings from prior demand. In the secondary comparison each training label uses the same completed year as its predictors. Both tests evaluate subsequent outcomes in unseen postcodes.
- [Kiguchi, Weeks and Arakawa, CAMSL, version 1](https://doi.org/10.17632/cmpsyncmmk.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The landing-page dates differ across descriptions. The script checks actual timestamps from 1 June 2017 to 30 December 2018, retains zeros, converts Wh to kWh and excludes incomplete histories. If automatic retrieval fails, place the original public.zip under cams/ or save the version-1 Download All archive as cams/whole.zip. SHA-256 is checked on public.zip. Dataset membership comes from customer_info.csv. No web activity fields are used.
- [UK Power Networks, Low Carbon London, residential trial](https://data.london.gov.uk/dataset/low-carbon-london-electric-vehicle-load-profiles-2y5k8), London Datastore, Creative Commons Attribution. For offline use place EV Load Profiles.zip at evdata/LCL.zip. See ev_qa.json for the archive MD5, power and energy checks. We interpret the reported energy and power channels as kWh and kW after cross-checks with current, voltage and duration. We assume interval-end timestamps and form 30-minute sums from complete 10-minute days. Donor days are sampled by weekday with a persistent donor for each home in each assignment. Donor time series are from a different country and cohort.
- [TEPCO Power Grid](https://www.tepco.co.jp/forecast/html/area_jukyu_p-j.html). See grid/README.md for all 34 input files, their two time resolutions, units and limitations. The Tokyo capacity scenario assigns a shared area profile to all homes. The local benchmark normalises the historical profile separately. Only scoring uses the future profile. The annual [reference yield](https://www.jpea.gr.jp/faq/563/) is 1,000 kWh per kW, with 800 and 1,200 tested.
- [Australian National Greenhouse Accounts Factors 2021, Table 46](https://www.dcceew.gov.au/sites/default/files/documents/national-greenhouse-accounts-factors-2021.pdf#page=77). Multiply direct PV use in kWh by 0.87 for 2011/12 or 0.86 for 2012/13. The resulting kg CO₂e are accounting estimates of changes in purchased electricity with no emissions credit for exports.

Keep all regenerated household data and caches local. Check the original source terms before further use. An incomplete download may need to be replaced with the complete archive before retrying. No scripts upload observations or computed tables.

## Reading the results

Sample codes 1, 5 and 30 denote one 30-day block, five 6-day blocks and 30 separate dates. A+ adds prior annual demand. Totals uses all-hour and daytime totals. Full uses 365 days. Loss measures forgone net benefit relative to the best feasible choice in hindsight. Annual Australian and 213-day Japanese losses have different time horizons. CU is a hypothetical currency unit. Gains equal earlier loss less later loss. Positive dco2e_kg means lower estimated purchase emissions with the second schedule.

| Script | CSV files in results/ | Interpretation |
|---|---|---|
| australia.py | australia, contrasts | Three time designs and three charging cases. Columns lo_fixed and hi_fixed hold fitted decisions fixed. |
| australia.py | charge_transfer, charge_contrasts, charge_range | Twenty reassignments of observed charging days. The range summarises scenarios. |
| refit_carbon.py | refit_impacts | Table 5. Paired postcode resampling with 2,000 model refits. |
| refine.py | carbon_precision | Nested draws through 10,000. Use the final row for each measure for the precision check. |
| fixed_budget.py | equal_capacity, equal_contrasts | Exact=True fixes each group at 3 kW times membership. Resample 19 portfolios with decisions fixed. |
| japan_transfer.py | tokyo_demand, tokyo_gains | Table 6. Total and daytime errors. The main group is all. The history_nonzero check excludes only homes with at least one zero-demand day in the input year. |
| japan_transfer.py | tokyo_grid | Ten same-year checks of area means. |
| conditional.py | tokyo_scenario, tokyo_scenario_contrasts | Supplement, Australia-trained rule, 213 days, no measured household PV. |
| local_benchmark.py | japan_local | Supplement, historical Tokyo demand and shared PV profile. Code 365 uses the full history. |

Resampled intervals are percentile intervals. Tokyo household intervals condition on the Australian model and any assumed generation profile. They exclude uncertainty about transportability, future weather and rooftop heterogeneity.


## How to read the checks

- **Table 5.** Filter [refit_impacts.csv](results/refit_impacts.csv) on gain_cu. Sample means readings alone. Annual adds prior consumption. Separate models refit the same postcodes, with 2,000 draws. A positive gain means lower sizing loss after spreading the dates.
- **Table 6.** In [tokyo_demand.csv](results/tokyo_demand.csv) use group=all and the all-hour percentage. For sample_mean_future, Full is the daily rate obtained by dividing the previous annual total by 365. The 213-day forecast requires only this total. In [tokyo_gains.csv](results/tokyo_gains.csv) the exploratory 30 to Full contrast compares that rate with an average over 30 dispersed days. Using the annual rate lowers the error by 0.484 percentage points (95% interval 0.408 to 0.567, 5,000 paired household resamples). The daytime comparison uses a separate annual daytime subtotal. These are tests of aggregate energy forecasting.
- **Charging.** Before filtering for power–energy consistency, we used the raw active-power values at or above 1. The median reported power was 3.507 and median voltage times current was 3,571.57 VA on the same 25,301 observations. Apparent power is a scale check. For 102,557 available energy and power pairs, the median of 60 times energy divided by power was 10.017 minutes. We infer kW and kWh despite W and Wh column headers. See [the pre-filter audit](evdata/ev_qa.json). Days with a clock change were excluded.
- **Emissions.** For exact=True, the 19 portfolios each received 3 kW times their membership, 468 kW in total. The one-block design avoided 1,948.17 kg CO₂e per participant-year relative to no PV. Dispersing dates changed that quantity by 5.97 kg (0.31%). These intervals condition on fitted decisions in 156 homes. The 10,000-refit interval for all 299 homes includes zero. Export displacement, vehicle travel and life-cycle emissions are outside this accounting boundary.
- **Area check.** [Tokyo area data](grid/README.md) cover ten fiscal years from April 2016 through March 2026. Equally weighting the annual mean absolute percentage errors in [tokyo_grid.csv](results/tokyo_grid.csv), one to 30 blocks changed demand error from 9.41% to 0.84% and solar error from 15.43% to 5.47%. These are within-year estimates of means at grid scale.

## Supplementary Tokyo scenario

The following diagnostic combines 738 metered demand series with an assumed common PV profile. No participant-level generation was measured. We used the [TEPCO area series](https://www.tepco.co.jp/forecast/html/area_jukyu_p-j.html) and the [JPEA annual reference yield](https://www.jpea.gr.jp/faq/563/). We split hourly solar generation equally between half-hours. The Australian model predicted gross savings from prior demand. The alternative computed benefit directly for each capacity on sampled historical Tokyo days using the regional PV profile for the prior 365 days, scaled to the assumed annual yield. Only scoring used the 2018 profile for 1 June to 30 December. Import and export prices were 0.30 and 0.05 CU/kWh, capacity cost was 160 CU/kW times 213/365, and charging was 2 kW from 11 to 13 daily.

| Annual yield in kWh/kW | Hindsight net benefit V* | AU one block | AU dispersed | Local one block | Local dispersed |
|---:|---:|---:|---:|---:|---:|
| 800 | 20.46 | 41.59 | 32.70 | 4.12 | 1.21 |
| 1,000 | 46.85 | 19.83 | 14.36 | 6.36 | 1.80 |
| 1,200 | 78.40 | 5.64 | 3.40 | 6.05 | 2.04 |

The last four columns are losses. All monetary figures are CU per home over 213 days. At the central yield, 19.83 and 14.36 CU correspond to 42.3% and 30.7% of mean V*. Relative losses can exceed 100% when the chosen installation has a negative net benefit. The local method receives additional information and changes the decision rule, so differences between methods cannot isolate the value of local calibration. Compare calendars within each method only. [Transferred model](results/tokyo_scenario.csv) · [Local rule](results/japan_local.csv).
