# Validation — 2026-12-08

- Windows, Python 3.12, NumPy 2.4.2, scikit-learn 1.8.0, Matplotlib 3.10.8.
- `py -3.12 -m unittest discover -s tests -v`: **PASS, 4 tests**. Covered chronological splits, no future-return use in features, cost math and output artifacts.
- `py -3.12 -m quantlab.experiment --seed 53 --cost-bps 10 --output results`: **PASS**. Model net return −4.208%, same-signal zero-cost +3.257%, buy-and-hold −17.985%, cash 0%. Chart visually inspected.
- An independent rerun with identical seed and cost reproduced the complete metrics JSON exactly.
- No Qlib runtime, real historical data or live trading used.
