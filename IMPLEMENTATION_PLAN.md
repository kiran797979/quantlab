# Implementation plan

1. Generate a seeded synthetic return series and features using information available by each decision date.
2. Fit a time-ordered model and choose a trading threshold on validation only.
3. Backtest the untouched test period with transaction costs and buy-and-hold/cash baselines.
4. Report equity, turnover, Sharpe, drawdown, volatility and prediction error with reproducible plots.
5. Test timing/cost invariants; add docs, CI, licensing and a separate local Git repository.
