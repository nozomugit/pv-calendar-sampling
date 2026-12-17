# Calendar coverage and rooftop PV sizing

This package reproduces a comparison of 30-day demand samples for household and portfolio photovoltaic (PV) capacity decisions. The analysis uses public Australian meter data. Electric vehicle (EV) charging and prices are scenarios. The release excludes original meter files, household-level predictions, the intermediate data array and private records. Portfolio results pool eligible postcode groups.

## Household sizing with measured general consumption

The [household analysis](household/README.md) starts from measured general load and adds no simulated charging in its main case. See [capacity choices](household/results/benchmarks.csv), [paired comparisons](household/results/pairs.csv), [matched sampling designs](household/results/calendar.csv) and [meter, charging and price checks](household/results/scenarios.csv). The earlier combined-load and midday-charging results below use a different scenario. Both sets of results are reproducible.

Run `cd household && python verify.py` to check the new aggregate tables offline or `bash household/run.sh` from the repository root to rebuild them after installing the dependencies.

## Additional checks

The [extension](extension/README.md) reproduces the two-year comparison, measured charging scenarios, Tokyo demand tests and purchase-emissions calculations. See [paired refits](extension/results/refit_impacts.csv), [the London unit audit](extension/evdata/ev_qa.json), [Tokyo forecast errors](extension/results/tokyo_demand.csv) and [the 10,000-draw emissions check](extension/results/carbon_precision.csv). The [conditional Tokyo sizing calculations](extension/README.md#supplementary-tokyo-scenario) use an assumed shared solar profile. They cannot validate residential PV sizes in Japan.

Run `python extension/verify.py` for offline checks and `bash extension/run_extension.sh .` for a separate rebuild of the extension from this repository root after installing the dependencies below. The original run command covers the Australian baseline only.

## Earlier combined-load and midday-charging comparison

For the central ridge model, the reduction in annual loss from spreading one 30-day block over 30 separate dates fell from 1.80 to 0.80 CU per home when both schedules also included a prior 12-month consumption total. The difference in the two gains was 1.00 CU (paired 95% interval 0.33 to 1.34). In an exploratory check dropping the sampled all-hour mean, the difference shrank to 0.18 CU (−0.17 to 0.72). The value of the annual total depends on which predictors already represent household demand. These are scenario estimates for one evaluation year. The comparison with annual totals is exploratory.

| Prior consumption total | One 30-day block | Five six-day blocks | Thirty single days | Gain from one to thirty blocks (95% interval) |
|---|---:|---:|---:|---:|
| Unavailable | 9.27 | 7.79 | 7.47 | 1.80 (1.08 to 2.64) |
| Available | 8.21 | 7.56 | 7.41 | 0.80 (0.42 to 1.67) |

Values are mean annual losses or reductions in loss in CU per home. The main intervals use 2,000 postcode draws with model refitting. See [household estimates](outputs/refit.csv), [pooled results](outputs/municipal.csv), [other models](outputs/bill_models.csv), [portfolio comparisons](outputs/municipal_contrasts.csv) and [retrieval fees](outputs/retrieval.csv). The two annual totals below are divided by the corresponding numbers of half-hours to give means. This constant scaling cancels during standardisation.

### Additional comparisons

- The [fixed-date experiment](outputs/pairs.csv) compares the final month (June, 10.73 CU) with 30 fixed dates spanning the fiscal year (7.33 CU). The 3.40 CU gain is specific to those schedules. In the same central case, [full-year ridge](outputs/design.csv) lost 7.02 CU with three features and 8.40 CU with 63 features. The latter adds 48 means by time of day and the three original statistics for each of four consecutive segments of 92, 91, 91 and 91 days. Both use penalty 10.
- In [relative_change.csv](outputs/relative_change.csv) each paired draw contributes 100 × (1 − gain with annual consumption / gain without it). The unbilled gain was positive in all 2,000 draws. The bootstrap median was 48.6%, with a 95% percentile interval of 22.2% to 70.2%. The original estimate was 55.5%.
- In [omit_sample_mean.csv](outputs/omit_sample_mean.csv) ridge keeps only the daytime mean and the standard deviation of daily demand, with and without annual consumption. All four designs and their original counterparts use identical resampled folds. The row labelled interaction is the fall in the gain from spreading the dates. The last row subtracts this interaction from the three-feature result. A mean from 30 days need not equal the mean from the entire year.
- [Illustrative fees](outputs/fee_examples.csv) give the lowest-cost block count among the eight candidates and its frequency of being cheapest in 10,000 paired postcode resamples. The fee and fitted predictions are held fixed. Table 2 uses these results. [Paired differences](outputs/within_year_contrasts.csv) compare losses before fees. Exact intersections in retrieval.csv are arithmetic results for this sample. They are not estimated fees or precise policy cutoffs.
- Ratnam et al. (2017, Table 4) include 54 customers. Their Section 3.4 documents one incomplete record. The mask in planning.py encodes the published cohort before the common complete-case filter. The 53 usable homes occupy 28 postcodes, as checked by assertions.

## Reproduction

The tested environment used Linux, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0 and Matplotlib 3.10.8. Use a system supporting the multiprocessing `fork` method for the four workers in `tree.py`. Run these commands in the directory containing `run.sh`.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh
```

The run replaces generated files in `outputs/` and writes `ICP_figure.png`, `calendar.png` and `portfolios.png`. Keep a copy of reference results before rerunning. The script sets the time locale to C and limits OpenMP and OpenBLAS to one thread per process. Leave Python assertions enabled. Small numerical differences can arise across platforms.

### Input archives

`prepare.py` automatically fetches missing files from a [pinned mirror of the Ausgrid Solar Home Electricity Data](https://github.com/Pradeep-yatipiya/AusGrid-Solar-Home-Dataset/tree/3d6dd4980d799a358b847c293e47c2e0d962ed05). For offline use, download these three archives unchanged, save them beside `run.sh` with the indicated names and install dependencies in advance. The script verifies the SHA-256 digest of each ZIP before reading it.

| Archive at the pinned revision | Local filename |
|---|---|
| [Solar home 2010-2011.zip](https://raw.githubusercontent.com/Pradeep-yatipiya/AusGrid-Solar-Home-Dataset/3d6dd4980d799a358b847c293e47c2e0d962ed05/Solar%20home%202010-2011.zip) | `a2010-2011.zip` |
| [Solar home 2011-2012.zip](https://raw.githubusercontent.com/Pradeep-yatipiya/AusGrid-Solar-Home-Dataset/3d6dd4980d799a358b847c293e47c2e0d962ed05/Solar%20home%202011-2012.zip) | `a2011-2012.zip` |
| [Solar home 2012-2013.zip](https://raw.githubusercontent.com/Pradeep-yatipiya/AusGrid-Solar-Home-Dataset/3d6dd4980d799a358b847c293e47c2e0d962ed05/Solar%20home%202012-2013.zip) | `a2012-2013.zip` |

The [original Ausgrid publication page, preserved on 2 March 2023](https://web.archive.org/web/20230302214416/https://www.ausgrid.com.au/Industry/Our-Research/Data-to-share/Solar-home-electricity-data) describes selection and the exclusion of extremes in first-year consumption and generation. The historical sample does not represent all households. The [data notes from 22 August 2014](https://raw.githubusercontent.com/rockey-abhishek/Ausgrid-Dataset/05d20c157c6d76925e8bce2c132f0d38d37a3d21/Ausgrid%20solar%20home%20electricity%20data%20notes%20%28Aug%202014%29.pdf) describe gross generation, controlled loads and non-actual readings. Preprocessing sums general and controlled load, fills absent controlled-load rows with zero, scales PV generation by nameplate capacity and removes 29 February 2012. The local intermediate `data.npy` stores all three fiscal years. Excluding one incomplete home leaves 299 homes in 100 postcodes. The primary sample retains flagged readings. Sensitivity analyses repeat fitting after exclusions. The published screening comparison uses the 53 complete records in the cohort of [Ratnam et al. (2017)](https://doi.org/10.1080/14786451.2015.1100196).

## Design and numerical checks

The three fiscal years begin on 1 July 2010, 2011 and 2012. In each of five unshuffled GroupKFold splits, training homes supply year-one features and year-two outcomes. Held-out postcodes supply year-two features for capacity choices evaluated on the complete third year. Predictors are standardised using training households. The main ridge model uses penalty 10, two mean loads (all hours and 09:00–16:00) and the standard deviation of daily totals. The target is gross annual savings at each integer capacity from 0 to 8 kW.

The central scenario adds 2 kW from 11:00 to 13:00 daily. Import and export prices are 0.30 and 0.05 currency units (CU) per kWh. Annual cost is 160 CU/kW. Loss is the net benefit forgone relative to the best capacity in hindsight. The percentage is 100 times the ratio of mean loss to mean optimal benefit, retaining homes with zero optimal benefit. The full-year model is a historical comparator.

| Central calendar | Mean loss (CU/home/year) | Percentage of mean optimal benefit |
|---|---:|---:|
| One circular 30-day block | 9.270 | 3.189 |
| Five circular six-day blocks | 7.791 | 2.680 |
| Thirty circular single days | 7.466 | 2.568 |
| Full year | 7.017 | 2.414 |

Mean optimal benefit is 290.709 CU per home. The paired one-block minus 30-block contrast is 1.803 CU. Its 95% interval is 1.082–2.644 with refitting and 1.155–2.532 conditional on the original predictions. The heterogeneous EV scenario averages 20 simulations and yields a contrast of 3.031 CU. The Japanese price sensitivity applies yen-denominated assumptions to the same Australian traces.

- **Circular calendars.** For J blocks, start block j at floor(365j/J), starting from j = 0. Rotate all blocks by the same offset modulo 365. Each block lasts 30/J days. Average the distinct rotations, numbering 365 for J = 1 and 73 each for J = 5 and 30. A boundary crossing selects both ends of the same archived year.
- **Other calendars.** The 336 non-wrapping 30-day windows average 9.100 CU. June is the final observed month. The fixed spread takes floor(364j/29) for j = 0 through 29. It yields 7.329 CU, compared with 10.731 for June. These two fixed schedules are separate from rotation averages.
- **Conditional intervals.** Average over calendars within each household first. Resample whole postcodes with replacement 10,000 times, using the same draw for both policies. The intervals condition on fitted predictions and the single evaluation year.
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

The primary comparison uses 365 equally weighted starting dates for one circular block and 73 distinct rotations for each of the five-block and 30-block designs. The two schedules that refer to June and the fixed spread are separate estimands. The full-year model uses the same three features and the same training folds. The hindsight benchmark optimises realised net benefit within the feasible capacity grid. The sensitivity analysis filters the published Ratnam cohort to complete cases after selection by source customer index.

In the Japanese price sensitivity, the monthly energy charge follows [TEPCO Energy Partner, Metered Lighting B](https://www.tepco.co.jp/ep/private/plan/chargelist01.html). The installation, maintenance and export assumptions follow the [February 2026 procurement price opinion](https://www.meti.go.jp/shingikai/santeii/20260205_report.html). A 3% annual discount rate and a repeated 20-year profile are modelling assumptions. The exercise uses Australian meter records throughout.

## Extended analyses

The complete workflow ends with four scripts. After a full run the revised figures are `calendar.png` and `portfolios.png`. The original, shorter analysis is retained at commit [6f1a85eb](https://github.com/nozomugit/pv-calendar-sampling/tree/6f1a85eb2f7ba62ab2ce5f66c07756d07df40521).

- `municipal.py` evaluates independent selections and integer allocations over identical rotations, adds the annual consumption predictor to competing designs, applies a common full-year fit to alternative test windows and calculates the fee at which each within-year schedule minimises loss plus data retrieval cost. The vectorised allocation is checked against fixed-calendar results and the unconstrained household optimum.
- `refit.py` resamples 100 postcodes with replacement 2,000 times (seed 71), keeping each postcode in its original fold. Each draw uses common multiplicities across designs and folds for standardisation, fitting and scoring. It checks weighted predictions and loss against literal row duplication. The paired intervals in `outputs/refit.csv` include model refitting. They are the primary household intervals in the revised analysis. In contrast, the 10,000-draw intervals above and the portfolio intervals below condition on fitted predictions. Neither procedure resamples weather years.
- `bill_models.py` compares one and 30 blocks under several learners and feature sets. Annual demand, where supplied, is added to both designs. This step uses four worker processes and can take several minutes.
- `programme_figures.py` plots loss across calendar rotations and the gain from dispersal in the same 156 participants under different shared capacity limits.

### Reading the additional results

| CSV under `outputs/` | Interpretation |
|---|---|
| `municipal.csv` | Mean annual optimal benefit and loss. The label `all` indicates 299 independent homes. The other rows describe the same 156 homes grouped in 19 postcodes. The shared ceiling is the stated allowance in kW times each portfolio's size. An allowance of 8 reproduces separate household decisions because the largest individual system is 8 kW. |
| `municipal_contrasts.csv` | Policy loss minus reference loss, averaged over homes. Each portfolio resample draws 19 entire portfolios and divides by the number of participants in the draw. Rows labelled “minus 8” give differences in the same contrast relative to no shared ceiling. |
| `bill_effect.csv` | One-block loss minus 30-block loss without a total, less the same gap with prior annual consumption. The total is gross consumption reconstructed from meters. It can differ from net imports on a bill. |
| `fixed_fit.csv` | Training uses all year-one dates in every model. Input at evaluation varies by calendar. |
| `retrieval.csv` | The no-crossing subset treats each block as one request. For each of eight block counts, total cost equals its mean loss plus its count times the assumed annualised per-home fee. Thresholds come from pairwise intersections. Empty endpoints denote a design never attaining the minimum. Fees are scenarios. |
| `refit.csv` | Original estimates, mean across bootstrap replicates and 95% percentile intervals. The row `interaction` is the paired difference in calendar gains. |
| `bill_models.csv` | Model-specific calendar gains, interactions and fixed-prediction intervals. “Two means” drops the standard deviation. |

A numeric label 1, 5 or 30 denotes the number of blocks dividing 30 days. `Bill+` adds the prior 12-month total. `Two sums` uses only the annual consumption total and the annual 09:00–16:00 subtotal. These are evaluated separately from the fixed endpoint schedule `Spread`. The comparison of data requests is exploratory, conditional on the study region and years. No prices for accessing actual customer records were observed.


## Checks for the submission version

These diagnostics are produced by the existing run command. The code and aggregate results used before these checks remain available at [e6855257](https://github.com/nozomugit/pv-calendar-sampling/tree/e685525712441c53abf30d96db5c086dc4ee0192).

- [Allocation checks](outputs/allocation_audit.csv). For each rotation the annual variants pass four features to the same prediction function, including annual consumption for both training and held-out homes. Assertions compare the input arrays, check that predictions change and record the number of allocations that differ under the 3 kW allowance. The 5-block losses are 6.978102 and 6.979796 CU, with 216 changed allocations across 19 portfolios and 73 rotations. For 30 blocks the losses are 6.810652 and 6.809889 CU, with 97 changes. The 1,387 portfolio and rotation combinations are descriptive counts, not independent observations.
- [Distribution of benefits](outputs/daytime_distribution.csv). For the same 156 participants, replacing annual use alone with annual use and a daytime subtotal reallocates 16 kW. This comparison uses no sampled calendar. The gain is 2.003877 CU per participant. The CSV reports only pooled counts and benefits.
- [Seasonal adjustment](outputs/season_fit.csv) and [paired changes](outputs/season_paired.csv). The window-specific model uses sampled dates for both training and evaluation. The full-year model uses all training dates and sampled evaluation dates. Only the comparison of adjusted and unadjusted inputs under that same full-year model isolates the effect of scaling. For three features the loss of one block changes by −0.15587 CU, and the one-block minus 30-block gap changes by −0.14482 CU. The +0.33936 CU contrast with the window-specific model changes both training and scaling. Changes in WAPE are in percentage points. Intervals here hold fits and ratios fixed.
- [Refitted intervals](outputs/refit.csv). The bootstrap median is reported separately from the estimate on the original sample. The billed gap and its reduction have medians of 0.916 and 0.869 CU. Intervals use percentiles of the paired refits. The reductions across specifications in [bill_models.csv](outputs/bill_models.csv) are 100 times interaction divided by gain. This range describes sensitivity across models and is not a confidence interval.
- Percentages use the original unrounded losses. For example, 100 × (9.269798594459036 − 7.466307346621738) / 9.269798594459036 is 19.45556%.
