# Cybersecurity Quant Equity Research

This is an educational walk-forward study of whether price momentum, volatility and trading activity can rank a fixed cybersecurity-related equity universe. The maintained pipeline uses the checked-in daily price snapshot and **does not require a market-data API**.

## Reproduce the study

From the repository root, with Python 3.12:

```bash
python -m pip install -r requirements-research.txt
python notebooks/offline_backtest.py --output-dir outputs/validated
python -m unittest discover -s tests -v
```

Input: `data/processed/prices_clean.csv`, a historical Yahoo Finance snapshot ending December 31, 2025. The pipeline uses observed trading sessions, does not fill missing prices, and targets adjusted-close returns between consecutive observed month-ends. If supplying another daily snapshot via `--prices`, absent bars may be omitted or represented by a row with empty price and volume fields; missing volume on an otherwise observed bar is allowed. Dates with no observed adjusted close across the entire universe are excluded from the session grid; a missing ticker on a date when another ticker is observed stays missing. Blank placeholders cannot create a month-end, and a wholly missing month does not create a return spanning nonconsecutive months. No values are forward-filled. An observed bar (with any other price or volume supplied) requires a finite positive adjusted close, and supplied volumes must be finite and nonnegative. Use empty CSV fields for missing observations, not text markers such as `NaN`, `NULL` or `N/A`. Invalid values stop the run before updating the report files. For each signal date, scaling and ElasticNet are fitted over the preceding 24 calendar months using only labels that ended **strictly before** that signal date. Candidate ranking does not use future returns. A signal period is excluded from the reported returns if the next month-end return is missing for any eligible candidate.

The study compares an equally weighted top-five portfolio, a risk-controlled variant with a hard 25% cap and a 20-basis-point charge per dollar of absolute change in target equity weights (a turnover proxy that does not model weight drift), and an equally weighted same-universe reference. Cash in the risk-controlled variant earns zero. The top-five and universe reference are gross of costs. The reference is not an ETF or a market benchmark.

## Checked-in results

The reproducible run covers 65 realized month-end periods, from the July 2020 signal through December 2025 realized returns. See [monthly returns and timing](outputs/validated/monthly_returns.csv) and [performance summary](outputs/validated/performance_summary.csv).

| Portfolio | Annualized compound return | Maximum drawdown |
|---|---:|---:|
| Top five, gross | 4.74% | -67.71% |
| Risk-controlled, net of modeled costs | 1.72% | -44.19% |
| Equal-weight universe, gross | 13.95% | -40.92% |

In this snapshot, neither signal portfolio beat the same-universe reference. This is a close-to-close research illustration, not a trade-ready simulation: features use the signal close, same-close execution is assumed, the universe is a fixed retrospective selection rather than point-in-time membership, and the cost model does not model slippage, lending or delistings. An out-of-sample period here is separate from model fitting, not evidence that the research design was chosen before the sample.

## Historical notebooks and artifacts

The original four notebooks and their historical processed files, plots and tables remain available for reference. Notebooks 02–04 use earlier target and benchmark conventions; results under `outputs/charts/` and `outputs/tables/` are not validated by the maintained run. For new results use the CLI and `outputs/validated/`. The original Yahoo refresh and ETF, long-short and optimized comparisons are outside the scope of this offline evaluation.

Educational research only, not investment advice.
