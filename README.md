# Calendar coverage and rooftop PV sizing

This package reproduces a comparison of 30-day demand samples for household and portfolio photovoltaic (PV) capacity decisions. The analysis uses public Australian meter data. Electric vehicle (EV) charging and prices are scenarios. The release excludes original meter files, household-level predictions, the intermediate data array and private records. Portfolio results pool eligible postcode groups.

## Reproduction

The tested environment used Linux, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0 and Matplotlib 3.10.8. Use a system supporting the multiprocessing `fork` method for the four workers in `tree.py`. Run these commands in the directory containing `run.sh`.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh
```

The run replaces generated files in `outputs/` and writes `ICP_figure.png`. Keep a copy of reference results before rerunning. The script sets the time locale to C and limits OpenMP and OpenBLAS to one thread per process. Leave Python assertions enabled. Small numerical differences can arise across platforms.

### Input archives

`prepare.py` automatically fetches missing files from a [pinned mirror of the Ausgrid Solar Home Electricity Data](https://github.com/Pradeep-yatipiya/AusGrid-Solar-Home-Dataset/tree/3d6dd4980d799a358b847c293e47c2e0d962ed05). For offline use, download these three archives unchanged, save them beside `run.sh` with the indicated names and install dependencies in advance. The script verifies the SHA-256 digest of each ZIP before reading it.

| Archive at the pinned revision | Local filename |
|---|---|
| [Solar home 2010-2011.zip](https://raw.githubusercontent.com/Pradeep-yatipiya/AusGrid-Solar-Home-Dataset/3d6dd4980d799a358b847c293e47c2e0d962ed05/Solar%20home%202010-2011.zip) | `a2010-2011.zip` |
| [Solar home 2011-2012.zip](https://raw.githubusercontent.com/Pradeep-yatipiya/AusGrid-Solar-Home-Dataset/3d6dd4980d799a358b847c293e47c2e0d962ed05/Solar%20home%202011-2012.zip) | `a2011-2012.zip` |
| [Solar home 2012-2013.zip](https://raw.githubusercontent.com/Pradeep-yatipiya/AusGrid-Solar-Home-Dataset/3d6dd4980d799a358b847c293e47c2e0d962ed05/Solar%20home%202012-2013.zip) | `a2012-2013.zip` |

The [data notes](https://github.com/rockey-abhishek/Ausgrid-Dataset/blob/main/Ausgrid%20solar%20home%20electricity%20data%20notes%20%28Aug%202014%29.pdf) describe gross generation, controlled loads and non-actual readings. Preprocessing sums general and controlled load, fills absent controlled-load rows with zero, scales PV generation by nameplate capacity and removes 29 February 2012. The local intermediate `data.npy` stores all three fiscal years. Excluding one incomplete home leaves 299 homes in 100 postcodes. The primary sample retains flagged readings. Sensitivity analyses repeat fitting after exclusions. The published screening comparison uses the 53 complete records in the cohort of [Ratnam et al. (2017)](https://doi.org/10.1080/14786451.2015.1100196).

## Design and numerical checks

The three fiscal years begin on 1 July 2010, 2011 and 2012. In each of five unshuffled GroupKFold splits, training homes supply year-one features and year-two outcomes. Held-out postcodes supply year-two features for capacity choices evaluated on the complete third year. Predictors are standardised using training households. The main ridge model uses penalty 10, two mean loads (all hours and 09:00–16:00) and the standard deviation of daily totals. The target is gross annual savings at each integer capacity from 0 to 8 kW.

The central scenario adds 2 kW from 11:00 to 13:00 daily. Import and export prices are 0.30 and 0.05 currency units (CU) per kWh. Annual cost is 160 CU/kW. Loss is the net benefit forgone relative to the best capacity in hindsight. The percentage is 100 times the ratio of mean loss to mean optimal benefit, retaining homes with zero optimal benefit. The full-year model is a historical comparator.

| Central calendar | Mean loss (CU/home/year) | Percentage of mean optimal benefit |
|---|---:|---:|
| One circular 30-day block | 9.270 | 3.189 |
| Five circular six-day blocks | 7.791 | 2.680 |
| Thirty circular single days | 7.466 | 2.568 |
| Full year | 7.017 | 2.414 |

Mean optimal benefit is 290.709 CU per home. The paired one-block minus 30-block contrast is 1.803 CU (95% interval 1.155–2.532). The heterogeneous EV scenario averages 20 simulations and yields a contrast of 3.031 CU. The Japanese price sensitivity applies yen-denominated assumptions to the same Australian traces.

- **Circular calendars.** For J blocks, start block j at floor(365j/J), starting from j = 0. Rotate all blocks by the same offset modulo 365. Each block lasts 30/J days. Average the distinct rotations, numbering 365 for J = 1 and 73 each for J = 5 and 30. A boundary crossing selects both ends of the same archived year.
- **Other calendars.** The 336 non-wrapping 30-day windows average 9.100 CU. June is the final observed month. The fixed spread takes floor(364j/29) for j = 0 through 29. It yields 7.329 CU, compared with 10.731 for June. These two fixed schedules are separate from rotation averages.
- **Intervals.** Average over calendars within each household first. Resample whole postcodes with replacement 10,000 times, using the same draw for both policies. The intervals condition on fitted predictions and the single evaluation year.
- **Seeds.** Postcode resampling uses 71, random dates 57, shuffled household splits 42, Extra Trees 22, random daily start times 109 and solver tests 24. Heterogeneous EV scenarios use 2027 through 2046.

## Output guide

| Files in `outputs/` | Contents |
|---|---|
| `spells.csv`, `spell_contrasts.csv` | Rotation-level losses and paired central contrasts. Five blocks retain (R1 − R5)/(R1 − R30) of the decrease in average loss. |
| `calendar.csv`, `duration.csv` | Non-wrapping, circular single-day and random comparisons, plus an auxiliary duration analysis with 60 starts per design. |
| `design.csv`, `pairs.csv`, `energy.csv`, `billing.csv` | Fixed policies, paired differences, annual energy error and alternative billing features. WAPE in `energy.csv` is a fraction. |
| `sensitivity.csv`, `stress.csv`, `trees.csv` | Sample and estimator checks, tariff and charging changes, and circular Extra Trees results. |
| `portfolio.csv` | Pooled results for 156 homes across 19 eligible postcodes, by charging scenario, capacity allowance and policy. The console reports the spread-versus-June comparison after omitting each group in turn. |
| `season_summary.csv`, `season_contrasts.csv` | Seasonal baselines with two or three features. WAPE is expressed as a percentage. |
| `revision.csv`, `margins.csv` | Relative losses, uncertainty, charging and price scenarios and capacity grid. The margin extract reports the second and third kW increments for a single circular block. |

In `season.py`, `raw` fits on the selected dates. The `same_year` and `previous_year` methods apply the full-year fit to window features multiplied by the ratio of full-year to window means over training homes in year two or year one, respectively. The `calibrated` method applies each year's ratios on both sides of a window-specific fit. Two-feature variants omit daily variability.

`verify.py` checks calendar enumeration, overlapping estimands and portfolio constraints. `planning.py` tests the integer solver against exhaustive enumeration. `revision.py` checks that losses by capacity increment sum to total loss. For a short independent replication of the central numbers, run `python listing.py` after retrieving the three archives.

### Interpretation and provenance

The primary comparison uses 365 equally weighted starting dates for one circular block and 73 distinct rotations for each of the five-block and 30-block designs. The two schedules that refer to June and the fixed spread are separate estimands. The full-year model uses the same three features and the same training folds. The hindsight benchmark optimises realised net benefit within the feasible capacity grid. The sensitivity subgroup mask follows the published Ratnam cohort in the source customer order, restricted to complete cases.

In the Japanese price sensitivity, the monthly energy charge follows [TEPCO Energy Partner, Metered Lighting B](https://www.tepco.co.jp/ep/private/plan/chargelist01.html). The installation, maintenance and export assumptions follow the [February 2026 procurement price opinion](https://www.meti.go.jp/shingikai/santeii/20260205_report.html). A 3% annual discount rate and a repeated 20-year profile are modelling assumptions. The exercise uses Australian meter records throughout.
