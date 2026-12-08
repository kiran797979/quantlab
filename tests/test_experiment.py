import tempfile
import unittest
from pathlib import Path

import numpy as np

from quantlab.experiment import backtest, build_dataset, generate_returns, run, save, time_split


class QuantLabTests(unittest.TestCase):
    def test_features_never_use_future_returns(self):
        returns = generate_returns(53)
        x, y, days = build_dataset(returns)
        changed = returns.copy()
        changed[101:] += 0.1
        x2, y2, _ = build_dataset(changed)
        # Decision day 100 sees returns through day 100, not day 101 or later.
        index = int(np.where(days == 100)[0][0])
        np.testing.assert_allclose(x[index], x2[index])
        self.assertNotEqual(y[index], y2[index])

    def test_chronological_split(self):
        x, y, days = build_dataset(generate_returns(53))
        train, valid, test = time_split(x, y, days)
        self.assertLess(train[2][-1], valid[2][0])
        self.assertLess(valid[2][-1], test[2][0])
        self.assertEqual(len(train[1]) + len(valid[1]) + len(test[1]), len(y))

    def test_transaction_cost_math(self):
        returns = np.array([0.01, -0.02, 0.03])
        positions = np.array([1, 1, 0])
        gross = backtest(returns, positions, 0)
        net = backtest(returns, positions, 10)
        self.assertEqual(net["trades"], 2)
        self.assertAlmostEqual(net["cost_paid_fraction"], 0.002)
        self.assertLess(net["cumulative_return"], gross["cumulative_return"])
        with self.assertRaises(ValueError):
            backtest(returns, np.array([1, 1, 2]))

    def test_full_run_and_output(self):
        result = run(53, 10)
        self.assertEqual(result["split"]["test"], 176)
        self.assertGreater(result["strategies"]["model_same_signals_zero_cost"]["cumulative_return"],
                           result["strategies"]["model_long_cash"]["cumulative_return"])
        with tempfile.TemporaryDirectory() as tmp:
            save(result, Path(tmp))
            self.assertTrue((Path(tmp) / "metrics.json").exists())
            self.assertTrue((Path(tmp) / "equity.png").exists())


if __name__ == "__main__":
    unittest.main()
