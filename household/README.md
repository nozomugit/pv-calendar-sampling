# Household demand and rooftop PV sizing

This directory is self-contained. It uses measured general consumption (GC) with no added electric vehicle load as the reference case. The earlier combined-load, midday-charging specification is included in the scenario table. The year held out for scoring has already been explored. All comparisons are exploratory.

## Reproduce

From this directory with Python 3.12 on Linux, use an isolated environment.

```sh
python -m pip install -r requirements.txt
python verify.py
bash run.sh
```

The first Python command after installation checks the released aggregate tables offline. The shell command then regenerates the tables in place, followed by the same tests. It needs several minutes, several GB of RAM and about 0.5 GB of temporary storage. Use standard Python with assertions enabled. Exact last digits can vary by linear algebra library. The bootstrap seed is 71. The original, unweighted point estimate is kept separate from the 2,000 draws.

Source data are the Ausgrid Solar Home Electricity Data for July 2010 to June 2013. For background see [Ratnam et al.](https://doi.org/10.1080/14786451.2015.1100196) and [Ausgrid](https://www.ausgrid.com.au/). The loader uses a [versioned public mirror](https://github.com/Pradeep-yatipiya/AusGrid-Solar-Home-Dataset/tree/3d6dd4980d799a358b847c293e47c2e0d962ed05). It verifies each archive by SHA-256. To rebuild offline, supply the same original archives as a2010-2011.zip, a2011-2012.zip and a2012-2013.zip. Respect the source terms. Keep downloaded files and the intermediate meters.npz private. No meter rows, customer identifiers, local predictions or manuscript files are distributed here.

## Definitions and timing

1. prepare.py aligns the three 365-day fiscal years after deleting leap day. Controlled load (CL) is a separate channel. Missing CL rows are zero only in the combined-load sensitivity. Solar energy is gross generation divided by installed kW. The base case requires finite GC and solar data throughout. It retains low readings, estimates and possible anomalies.
2. model.py holds whole postcodes out in five fixed folds. For a training home, year 1 demand predicts year 2 returns. For a held-out home, year 2 demand determines size and year 3 scores it. U uses the training houses' year 2 average net benefit at each size. Ridge uses weighted population standardisation and an unpenalised intercept. The objective is the sum of squared residuals plus 10 times the sum of squared slopes. A is previous annual general use, D is previous use from 09:00 inclusive to 16:00 exclusive, S is the population standard deviation of daily totals. Scaling totals to half-hour means cancels during standardisation.
3. Capacity ranges from 0 to 8 kW in integer steps. Net benefit equals avoided purchases at 0.30 plus exports at 0.05 per kWh minus annualised capacity cost of 160 per kW. CU is a hypothetical currency unit. Loss is benefit forgone relative to choosing with perfect year 3 knowledge. Gain is earlier loss minus later loss. All results are per home per year except sample totals, counts, shares, prices and capacities as marked. The energy table reports totals.
4. The bootstrap resamples postcodes, keeping each home in its original fold. Multiplicities weight both fitting and scoring. Each comparison uses identical draws. The first row of the internal weight matrix is the original sample. The lo, hi and median columns are quantiles of draws only. Intervals are unadjusted and conditional on the data years, folds and specification. Blank intervals for two diagnostics mean point estimates only.

## Results

- bench.py generates [benchmarks](results/benchmarks.csv), [paired differences](results/pairs.csv) and [energy accounting](results/energy.csv). For replay, combine each applicant's 17,520 demand readings with each training roof's year 2 output per kW, score each capacity, average the returns across training roofs and then maximise. Reweight the roofs with each bootstrap draw. The previous_own diagnostic additionally uses the applicant's prior generation, which requires an existing PV system. The oracle is the year 3 optimum. The mean_profile and raw_ridge rows are point checks using average training output and a 17,520-feature ridge, respectively. Exact counts refer to the smallest optimal size. k0 to k8 are counts. Each row in pairs compares the second rule to the first. The gains and losses columns are signed sums.
- profiles.py reproduces [profile controls](results/profile_controls.csv) using the replay algorithm with three representations. The first two rescale the mean training load profile either once or separately within and outside daytime hours. The third uses each observed load profile. These controls are descriptive. The difference between ridge and replay cannot be attributed to information alone.
- sampling.py gives [calendar losses](results/calendar.csv) and [contrasts](results/calendar_contrasts.csv). Lowercase a, d and s are the 30-day counterparts of A, D and S. Each row uses a fixed number of inputs across all placements. For J blocks, starts are floor(365 j / J) for j from 0 to J−1, modulo 365 after shifting all starts. Blocks last 30/J days. Average results over distinct rotations inside each draw. A spread contrast compares one block with 30 separate days. The suffix 30 in comparison names denotes 30 separate days. The last six-field check concerns only this layout. It is not part of the equal-dimensional contrasts.
- scenarios.py gives [prices, charging, model and sample checks](results/scenarios.csv) and [paired charging contrasts](results/charging.csv). GC_CL pools both channels under a common price as a stress test. Noon and evening add 2 kW for two hours starting at 11:00 and 18:00 respectively. The same scenario enters training and evaluation returns, never historical predictors. The script ratnam.py reconstructs the published anomaly screen using the complete calendar including leap day. The selected 54 homes agree with Table 4. Only 53 have complete histories. This is a retrospective check with a new five-fold split. Several draws are checked against literal repeated rows with scikit-learn.
- influence.py reports the [range over postcode deletions](results/influence.csv) after omitting each postcode from training and scoring, keeping fold membership fixed. It also reports the largest original postcode contribution to net gain as a share of the sum.
- verify.py cross-checks all aggregate files, including the signs of contrasts and consistency of energy and economic accounts.

The last step runs figure.py to create incremental.png locally from pairs.csv and calendar_contrasts.csv.
