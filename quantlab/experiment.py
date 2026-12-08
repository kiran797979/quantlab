"""Lag-only synthetic return model and cost-aware long/cash backtest."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def generate_returns(seed: int = 53, days: int = 900) -> np.ndarray:
    if days < 100:
        raise ValueError("at least 100 days required")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.009, days)
    returns = np.zeros(days)
    for day in range(1, days):
        returns[day] = 0.0003 + 0.22 * returns[day - 1] + noise[day]
    return returns


def build_dataset(returns: np.ndarray, lookback: int = 20):
    if lookback < 20 or returns.ndim != 1 or len(returns) <= lookback + 2 or not np.isfinite(returns).all():
        raise ValueError("invalid return series")
    features, targets, decision_days = [], [], []
    for day in range(lookback, len(returns) - 1):
        history = returns[:day + 1]
        features.append([history[-1], history[-5:].mean(), history[-20:].mean(),
                         history[-20:].std(), float(np.prod(1 + history[-5:]) - 1)])
        targets.append(returns[day + 1])
        decision_days.append(day)
    return np.asarray(features), np.asarray(targets), np.asarray(decision_days)


def time_split(features, targets, decision_days):
    n = len(targets)
    first, second = int(n * 0.6), int(n * 0.8)
    return ((features[:first], targets[:first], decision_days[:first]),
            (features[first:second], targets[first:second], decision_days[first:second]),
            (features[second:], targets[second:], decision_days[second:]))


def backtest(next_returns: np.ndarray, positions: np.ndarray, cost_bps: float = 10) -> dict:
    if len(next_returns) != len(positions) or not len(next_returns):
        raise ValueError("returns and positions must have equal nonzero length")
    if cost_bps < 0 or not np.isfinite(next_returns).all() or not np.isin(positions, [0, 1]).all():
        raise ValueError("invalid returns, positions or cost")
    prior = np.concatenate([[0], positions[:-1]])
    trades = np.abs(positions - prior)
    cost = trades * (cost_bps / 10000)
    daily = positions * next_returns - cost
    equity = np.cumprod(1 + daily)
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    drawdown = equity / peak - 1
    std = float(np.std(daily, ddof=1)) if len(daily) > 1 else 0.0
    return {"cumulative_return": float(equity[-1] - 1),
            "annualized_sharpe": float(np.mean(daily) / std * math.sqrt(252)) if std else 0.0,
            "annualized_volatility": std * math.sqrt(252),
            "max_drawdown": float(np.min(drawdown)),
            "daily_var_95": float(np.quantile(daily, 0.05)),
            "trades": int(trades.sum()), "cost_paid_fraction": float(cost.sum()),
            "equity": equity.tolist()}


def run(seed: int = 53, cost_bps: float = 10) -> dict:
    if not 0 <= cost_bps <= 1000:
        raise ValueError("cost_bps must be 0-1000")
    returns = generate_returns(seed)
    features, targets, days = build_dataset(returns)
    train, valid, test = time_split(features, targets, days)
    model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    model.fit(train[0], train[1])
    validation_predictions = model.predict(valid[0])
    thresholds = [-0.0005, 0.0, 0.0005, 0.001]
    validation_scores = {str(threshold): backtest(valid[1], (validation_predictions > threshold).astype(int), cost_bps)["cumulative_return"]
                         for threshold in thresholds}
    chosen = max(thresholds, key=lambda t: (validation_scores[str(t)], -t))
    test_predictions = model.predict(test[0])
    positions = (test_predictions > chosen).astype(int)
    model_strategy = backtest(test[1], positions, cost_bps)
    model_gross = backtest(test[1], positions, 0)
    buy_hold = backtest(test[1], np.ones(len(test[1]), dtype=int), cost_bps)
    cash = backtest(test[1], np.zeros(len(test[1]), dtype=int), cost_bps)
    return {"seed": seed, "cost_bps": cost_bps,
            "split": {"train": len(train[1]), "validation": len(valid[1]), "test": len(test[1]),
                      "train_last_decision": int(train[2][-1]), "validation_first_decision": int(valid[2][0]),
                      "validation_last_decision": int(valid[2][-1]), "test_first_decision": int(test[2][0])},
            "selected_threshold": chosen, "validation_returns_by_threshold": validation_scores,
            "test_prediction_mse": float(mean_squared_error(test[1], test_predictions)),
            "test_direction_accuracy": float(np.mean((test_predictions > 0) == (test[1] > 0))),
            "strategies": {"model_long_cash": model_strategy,
                           "model_same_signals_zero_cost": model_gross,
                           "buy_hold": buy_hold, "cash": cash}}


def save(result: dict, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, data in result["strategies"].items():
        ax.plot(data["equity"], label=name.replace("_", " "))
    ax.set(xlabel="Test trading day", ylabel="Equity from 1.0", title="Synthetic cost-aware backtest")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "equity.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=int(os.getenv("QUANTLAB_SEED", "53")))
    parser.add_argument("--cost-bps", type=float, default=float(os.getenv("QUANTLAB_COST_BPS", "10")))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    result = run(args.seed, args.cost_bps)
    save(result, args.output)
    print(json.dumps({"split": result["split"], "selected_threshold": result["selected_threshold"],
                      "test_prediction_mse": result["test_prediction_mse"],
                      "strategies": {name: {key: value for key, value in data.items() if key != "equity"}
                                     for name, data in result["strategies"].items()}}, indent=2))


if __name__ == "__main__":
    main()
