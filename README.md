# QuantLab

QuantLab is a reproducible **synthetic** financial time-series study. A Ridge model predicts the next daily return from lagged returns, a threshold is chosen on validation data only, and a long/cash strategy is compared with buy-and-hold and cash over a later test period. Every position change pays an explicit transaction cost. There is no live market data or trading connection.

## Architecture

```mermaid
flowchart LR
    R[Seeded synthetic daily returns] --> F[Lag-only features at decision day t]
    F --> S[Chronological train / validation / test]
    S --> M[Ridge next-return model]
    M --> V[Validation-only threshold selection]
    V --> B[Test backtest using return t+1]
    B --> C[Turnover and transaction costs]
    C --> E[Equity and risk report]
```

**Stack:** Python 3.12, NumPy 2.4.2, scikit-learn 1.8.0, Matplotlib 3.10.8. Qlib was inspected as a reference but not installed.

## Run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m quantlab.experiment --seed 53 --cost-bps 10 --output results
.\.venv\Scripts\python -m unittest discover -s tests -v
```

`QUANTLAB_SEED` and `QUANTLAB_COST_BPS` set defaults. Outputs are [metrics.json](results/metrics.json) and [equity.png](results/equity.png). A second run with the same seed reproduces the numeric metrics exactly.

## Observed local result

The 879 labeled decision days split chronologically into 527 training, 176 validation and 176 test days. Validation selected a prediction threshold of 0.001. On the untouched synthetic test period:

| Strategy | Cumulative return | Annualized Sharpe | Max drawdown | Trades |
|---|---:|---:|---:|---:|
| Model long/cash, 10 bps per position change | −4.21% | −0.676 | −7.75% | 75 |
| Same model signals, zero cost | +3.26% | 0.582 | −5.15% | 75 |
| Buy-and-hold, 10 bps entry | −17.98% | −2.062 | −19.81% | 1 |
| Cash | 0% | 0 | 0% | 0 |

The model did **not** make a profit after transaction costs. The zero-cost row isolates the impact of fees on identical signals. The synthetic test window happened to be unfavorable for buy-and-hold; this does not demonstrate a tradable edge.

## Timing and limitations

At the end of decision day `t`, features use returns only through `t`. The strategy holds position for return `t+1`. Threshold selection uses validation returns and never test returns. Training uses earlier dates only. The test backtest starts flat and pays the first entry cost. Costs are a simple fixed 10 bps of notional per entry/exit; spread, slippage, market impact, financing, taxes and liquidity constraints are omitted. One generated price path, one asset, and one seed are not enough for investment conclusions. See [RESEARCH_REPORT.md](RESEARCH_REPORT.md), [CONTRIBUTIONS.md](CONTRIBUTIONS.md) and [UPSTREAM.md](UPSTREAM.md).
