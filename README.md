# Power markets research

Four short studies on European day-ahead and balancing prices, Italy and the Nordics. The code is here to be read: it shows the questions, the methods and how each result was checked. It does not run from this repository alone (see [What is not here](#what-is-not-here)).

| folder | question | short answer |
|---|---|---|
| `italy/forecast_value` | Does the most accurate forecast make the most money for a battery? | No. In all 21 zone and duration combinations tested, the lowest-error forecast is not the top earner. |
| `italy/feasible_schedule` | How much does the standard storage proxy overstate? | 5 to 7%, with perfect foresight kept. |
| `italy/window_placement` | How rare is a "record" volatile week once serial dependence is kept? | About 1 in 37, not the 1 in 17,000 an i.i.d. shuffle reports. |
| `nordic/gap_regimes` | Which history should a backtest use, and does the variance of the exposure exist? | Three price regimes where a full-window backtest sees one; tail index near 2 under current rules. |

## 1. Forecast value through the decision it feeds

`italy/forecast_value/exhibit.py`, `italy/common/dispatch.py`

**Question.** A forecast that feeds a storage schedule is usually graded on its error. The schedule is paid on the ordering of the day's prices, not on their level, so error and value can rank forecasts differently.

**Setup.** Italian day-ahead prices at quarter-hour resolution, Sud zone, 327 scored days (29 Oct 2025 to 20 Sep 2026). A battery that cycles at most once a day, with 2, 4 or 8 hours of storage and 85% round-trip efficiency. The ceiling is the schedule solved with perfect foresight. Three naive forecasts plan the same schedule, which is then paid at realised prices: yesterday's curve (`lag1`), the same weekday last week (`lag7`) and the 28-day mean per quarter-hour (`mean28`). Value is the share of the ceiling captured; the shortfall is the regret of the decision.

**Result** (2-hour battery, Sud):

| forecast | MAE, EUR/MWh | share of the ceiling |
|---|---|---|
| `lag1` | 17.3 | 72% |
| `lag7` | 21.6 | 69% |
| `mean28` | 21.0 | 82% |

- The lowest-error forecast captures 72%; a smoother one with 21% more error captures 82%. Across all 21 zone and battery combinations (7 zones, 3 durations), the lowest-error forecast is never the top earner.
- Day by day, the forecast with the lower error earns more on 51% of days (bootstrap interval 45 to 57%): a coin flip.
- `mean28` earns 8 EUR/MWh of capacity a day more than `lag1` (interval 5 to 10), against a ceiling of 78. The interval is stated with caution: the tail index of the daily values sits at the variance cliff.

**Method.**
- Exact dynamic programme over (stock, charges used) in integer arithmetic: prices on a 1e-10 grid, efficiency as 17/20, so a tie is a tie on any machine and is settled by a stated rule. Both tie rules are reported.
- Checked against an integer programme (HiGHS) on 197 cases, largest difference 7e-14, and against brute force on small days.
- Look-ahead probe: every price from day t onward is scrambled, and the plans for day t must not change. A planted forecaster that reads day t's own prices must be caught by the same probe, and is.
- Stationary bootstrap for the ratio of sums and the daily differences, Wilson intervals for shares of days, a moment check before any interval.
- Every published share is recomputed from the saved daily arrays before anything is written.

**Outside power.** Any signal that feeds a constrained decision (execution, a constrained portfolio, a hedge) is better scored through that decision than through its error alone.

## 2. Feasible schedule against the TB8 proxy

`italy/feasible_schedule/p2_proxy.py`

**Question.** Italian storage value is often quoted with the TB8 proxy: the mean of the day's 8 dearest hours minus the mean of the 8 cheapest, one cycle a day. It ignores that a battery can only discharge what it has already charged.

**Setup.** Italian day-ahead hourly prices, 1 Jan 2024 to 26 Aug 2026, zones Sud, Sicilia, Sardegna and Nord. 8-hour battery, 85% round trip.

**Result.**
- With perfect foresight kept, the exact feasible schedule sits 5.8% below the proxy in Sud, 6.8% in Sicilia and Sardegna, 5.4% in Nord. The proxy is a tight upper bound; the larger gap to a traded schedule is a forecasting gap, which is study 1.
- Letting the stock cross midnight, still at most one cycle a day, gives 3 to 7% above the daily proxy: a night charge can serve a morning peak.
- Forcing charge and discharge into contiguous blocks gives 36 to 40% lower. That measures the cost of contiguity, not of feasibility, and is kept only as a sensitivity.

**Method.**
- Exact dynamic programme over (stock, charges, discharges).
- Checked against a 0/1 programme on 117 zone-days, including every clock-change and floor-binding day (largest gap 2.5e-14), and against brute force.
- The carry-over identity (a day that nets to zero leaves zero stock at midnight, so the window optimum is the sum of the daily optima) is proven, then checked numerically anyway.
- The quarter-hour optimiser of study 1, run at hourly step, reproduces these figures (5.79% against 5.8% in Sud, 6.84% against 6.8% in Sicilia): two independent implementations.

**Outside power.** The distance between value on paper and value under the constraints the asset actually has.

## 3. Placing a "record" week

`italy/window_placement/exhibit.py`

**Question.** A volatile week makes the news. How unusual is it once it is compared with every other week, without breaking the clustering of volatile days?

**Setup.** Sud zone, hourly day-ahead prices, 993 days to 20 Sep 2026. Statistic: the daily swing, maximum minus minimum price. The observed week, 7 to 13 Sep 2026, was picked as the widest July to September week since 2024, and is disclosed as a pick.

**Result.**
- Among all 993 circular seven-day windows it ranks 27th, about 1 in 37. An i.i.d. shuffle of days (99,999 draws) calls it 1 in 17,000.
- Same pattern on the TB8 spread (1 in 21 against 1 in 510); weaker on the day-to-day level change (1 in 7 against 1 in 10).
- The shuffle ratio carries Monte Carlo error: with 6 hits, "1 in 17,000" could be anywhere from about 1 in 7,700 to 1 in 45,000. The seed makes it reproducible.

**Method.** Exact enumeration of circular rotations: days are never reordered, so clustering stays in the reference. The day shuffle is the textbook contrast. The local enumeration has to reproduce the framework's p-value to 1e-12, and the local shuffle its sampled p-value, or nothing is written.

**Caveat.** The week was chosen as an extreme, so its rank describes it; it is not a test.

**Outside power.** A null that shuffles i.i.d. inflates significance in event studies and backtests whenever the series is serially dependent.

## 4. Regimes and tails of the imbalance-minus-day-ahead gap

`nordic/gap_regimes/exhibit.py`, `nordic/common/calendar_nordic.py`

**Question.** Before backtesting a short-term rule exposed to the imbalance price: which part of history still describes today's market, and does the variance of the exposure exist?

**Setup.** Single imbalance price minus day-ahead price, hourly averages, zones SE3, SE4, DK1 and NO2 (FI computed as well), 1 Jan 2024 to 30 Sep 2026. Regimes are dated by market rules, not estimated from the data:
- R1: before the mFRR energy activation market (4 Mar 2025)
- transition: to the 15-minute imbalance price (19 Mar 2025), reported and excluded
- R2: to the end of the TSOs' manual price corrections (7 Dec 2025)
- R3: current rules, from 8 Dec 2025

**Result.** Mean absolute gap, EUR/MWh:

| zone | R1 | R2 | R3 | full window |
|---|---|---|---|---|
| SE3 | 15.0 | 44.4 | 37.7 | 30.5 |
| SE4 | 19.5 | 50.6 | 43.7 | 36.1 |
| DK1 | 25.6 | 70.8 | 46.8 | 44.9 |
| NO2 | 9.4 | 12.8 | 10.4 | 10.7 |

- A backtest over the full window estimates one number that matches no regime.
- Tail index (Student-t) of the gap under current rules, with its interval: SE3 2.2 (2.0 to 2.5), SE4 1.8 (1.6 to 1.9), DK1 2.0 (1.8 to 2.2), NO2 2.3 (2.1 to 2.6). Every interval sits below 4 and SE4's below 2: the sample variance is unstable or the variance does not exist, so a Sharpe interval or a parametric Kelly fraction on this exposure has no reliable basis.
- In R1, 10 to 32% of hours have a gap of exactly zero (no regulation in the hour). A Student-t fit reads that point mass as a tail index near zero, so the R1 index measures the zero mass, not the tails, and is not used.
- Inside the hour, since 1 Oct 2025, the largest 15-minute gap falls in the first quarter-hour about 31% of the time against 25% by chance, in every zone.

**Method.**
- The constructed gap is checked against the source's own difference field on every period: 100% agreement in all four zones. Planted defects (a sign flip, an hourly price repeated after the 15-minute switch) have to make that check fail, and do.
- Regime boundaries are tested at every constant and one second before it.
- Moment check before any interval on a mean; stationary bootstrap for the regime means.
- Every number that is not an interval end is recomputed from the saved arrays (239 checks).

**Limits.** The tail index is a basic global fit: the body of the distribution drives it, and its interval ignores serial dependence. Other estimators address both.

**Outside power.** Rule changes (tick sizes, auction redesigns, exchange rules) date structural breaks, and heavy tails decide which backtest statistics can be trusted, in any market.

## Common practice

- Exact arithmetic wherever a tie or a rounding could change a decision.
- Every optimiser checked against an independent reference (integer programme, brute force).
- Positive controls: a planted leak or defect has to be caught by the check meant to catch it.
- Nulls and intervals that keep serial dependence (circular rotation, block permutation, stationary bootstrap).
- A moment check before any interval on a mean; when it fails, the caution is printed next to the number.
- Statistics fixed before the results are seen, inputs and outputs pinned by sha256, and a failed check writes nothing.

## What is not here

**Market data.** Nothing is redistributed. Sources: GME for Italian day-ahead prices (Source: Gestore dei Mercati Energetici SpA), eSett open data for Nordic imbalance prices, Energinet Energi Data Service for Nordic day-ahead prices (CC BY 4.0).

**The statistics primitives.** They live in a separate research framework and are called by name. Sample from the main quantitative framework: [link]. What each one does:

| function | module | what it does |
|---|---|---|
| `circular_rotation_pvalue` | `s22_inference` | p-value of a window's mean against every circular rotation of the window, by exact enumeration; keeps serial dependence |
| `block_permutation_pvalue` | `s22_inference` | permutation p-value with blocks of a given length; block length 1 is the i.i.d. shuffle |
| `stationary_bootstrap_ci` | `s22_inference` | stationary bootstrap percentile interval |
| `moment_validity` | `s22_inference` | interval on the Student-t tail index, and which moment-based statistics it admits (mean, variance, bootstrap intervals) |
| `wilson_interval` | `s22_inference` | Wilson score interval for a proportion |
| `stationary_bootstrap_se` | `s3_trade_inference` | stationary bootstrap standard error of a statistic over resampled day indices |
| `block_length_floored` | `s3_trade_inference` | data-driven bootstrap block length, with a floor |
| `sha256_file`, canonical hasher | `s3_canonical` | content hashes that pin inputs and outputs |
| `local_placement`, `placements_by_end`, `shuffle_placement`, `upper_count` | shared helpers | the observed window and its rotation null; every circular window mean by end day; the i.i.d. shuffle means; the one-sided count of windows at least as extreme |

**Everything around the computation.** Data download and cleaning, output packaging, rendering of the images, and the spec files the scripts pin by hash.

## Layout

```
italy/
  common/             dispatch.py (exact one-cycle optimiser), calendar_it_mgp.py
  forecast_value/     study 1
  feasible_schedule/  study 2
  window_placement/   study 3
nordic/
  common/             calendar_nordic.py (rule dates and regimes)
  gap_regimes/        study 4
```

## References

- Leitch, G. and Tanner, J. E. (1991). Economic forecast evaluation: profits versus the conventional error measures. *American Economic Review*.
- Granger, C. W. J. and Pesaran, M. H. (2000). Economic and statistical measures of forecast accuracy. *Journal of Forecasting*.
- Pesaran, M. H. and Skouras, S. (2002). Decision-based methods for forecast evaluation. In *A Companion to Economic Forecasting*.
- Elmachtoub, A. N. and Grigas, P. (2022). Smart "predict, then optimize". *Management Science*.
- Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*.
- Phipson, B. and Smyth, G. K. (2010). Permutation p-values should never be zero. *Statistical Applications in Genetics and Molecular Biology*.
