# The value of an annual daytime subtotal

This extension uses the same household cohort, returned benefits, folds and paired postcode draws as the [base analysis](../README.md). The evaluation year had already been explored when the monthly, matched replay interval and selective request analyses were added. The results are exploratory.

## Reproduction

From this directory in a full checkout, use Linux with Python 3.12, g++ and OpenMP. Activate a fresh virtual environment and keep assertions enabled.

```sh
python -m pip install -r ../requirements.txt
python verify.py
bash run.sh
```

The first check uses only the aggregate CSV files. The full run overwrites these tables and additionally verifies paired percentiles. It calls [prepare.py](../prepare.py), which downloads the pinned Ausgrid mirror and checks three SHA-256 hashes. To run offline after installation, place the original archives named a2010-2011.zip, a2011-2012.zip and a2012-2013.zip in this directory. Respect source terms. Keep downloads, household arrays, bootstrap draws and private predictions local. Only summary tables are tracked. The compiled replay step defaults to seven threads (set REPLAY_THREADS to change this). Allow several minutes and several GB of memory.

## Designs

We use 299 households in 100 postcodes. The five postcode folds remain fixed. The first year of general load predicts second-year benefits for training households. The second year of held-out demand determines the size scored on the third year, July 2012 to June 2013. Remove leap day from the predictors. Candidate sizes are 0–8 kW in 1 kW steps. Prices are 0.30 and 0.05 CU/kWh with an annual cost of 160 CU/kW. The base directory reports the separate 0.5 kW check and other scenarios.

- A is annual consumption. M contains twelve July–June calendar totals with sum A. D is a single annual subtotal for [09:00, 16:00) in recorded time. AD and MD append D to A and M respectively. A08, A10 and Ashort append a subtotal for [08:00, 15:00), [10:00, 17:00) and [10:00, 16:00). The regressions standardise inputs within each training fold. The sum of squared errors is penalised by 10 times the sum of squared slopes unless varied in penalties.py.
- RA scales the training mean load series to A. RAD scales the same series separately to D and A minus D inside and outside the daytime window. F uses the actual preceding half-hour series. Each series is replayed against individual training roofs before averaging returns. replay.cpp uses sorted breakpoints for the minimum of demand and generation. replay.py verifies 240 scores by direct summation.
- Each of 2,000 draws resamples 100 postcodes with replacement (seed 71). Training and scoring weights are paired across rules. The load profile, roof distribution, standardisation, regression parameters and selective threshold are recomputed. Intervals are unadjusted 2.5th and 97.5th percentiles conditional on years and folds. The original point estimate is excluded from quantiles.

## Aggregate results

- [Rules](results/rules.csv) reports annual loss and benefit in CU per household, total kW and the number of exact matches to the hindsight optimum.
- [Paired comparisons](results/pairs.csv) reports mean loss before minus mean loss after. Positive values favour the second rule. Counts and the mean signed gain per revision include both better and worse decisions. The overall denominator includes unchanged households.
- [Differences](results/differences.csv) subtracts the A to AD gain from the named paired comparison in each resample. Names concatenate the two rules, so MMD denotes M to MD and RARAD denotes RA to RAD.
- [Ridge sensitivity](results/ridge_sensitivity.csv) repeats both baseline comparisons at penalties 1, 10 and 100. Both rules within each pair use the same penalty. The code checks unweighted choices against scikit-learn and matches all reference-penalty resamples to the main analysis.
- [Screened scoring](results/screened.csv) scores the original rules on the common 53-household subset without refitting. The separately refitted screen is in the base analysis.
- [Selective requests](results/target.csv) uses AD only when the top two A-based values differ by at most the lower median of the training margins. The final contrast subtracts selective from universal net benefit across all 299 households.
