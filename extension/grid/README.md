# Tokyo grid demand and solar generation

TEPCO Power Grid publishes the [older hourly series](https://www.tepco.co.jp/forecast/html/area_jukyu_p-j.html) and the [half-hourly series from February 2024](https://www.tepco.co.jp/forecast/html/area_jukyu-j.html). Both measure the Tokyo service area. The endpoint for the ten complete Japanese fiscal years used here is 31 March 2026.

Run `python tokyo.py` with NumPy and pandas. The script reads or downloads 34 source CSVs into `raw/`. The manifest `tokyo_sources.csv` records the official URL, encoding, row count, interval length and SHA-256 digest of each input. If the distributor revises a file, the digest check will fail. Two files were obtained from the operator's www4 hostname. No interpolation or weather substitution is used.

- `tokyo_hourly.csv` contains 87,648 consecutive hourly records from 1 April 2016 to 31 March 2026, including leap days.
- `tokyo_half_hourly.csv` contains 37,920 half-hour records from 1 February 2024 to 31 March 2026, including 29 February 2024.
- `tokyo_fy.npy` has shape (10, 365, 24, 2). Its axes index fiscal year (starting April 2016 through April 2025), day within fiscal year (1 April first, both leap days removed), local hour of interval start (0–23) and variable (area demand, solar output). Both quantities are interval-average MW.

The timestamps mark interval starts in Japan Standard Time (UTC+09). Annual source files before February 2024 report 10,000 kWh per one-hour interval. Multiplication by 10 gives mean MW. The later files report mean MW per half hour. We average adjacent pairs to obtain hourly MW and check conservation of energy. To calculate MWh, sum hourly values or multiply half-hourly sums by 0.5.

The solar variable uses `太陽光発電実績` without adding the curtailment column. TEPCO reports that generation figures can include estimates and demand is derived from grid injections after on-site use. Published solar output reflects system expansion, curtailment and weather. The series describes a grid area. It cannot identify behind-the-meter demand, observed EV charging or home-specific PV yield. It can support a descriptive check of how well a sampling calendar captures same-year aggregate profiles. Annual totals cannot serve as an independent household validation sample.
