# Architecture inspection

Qlib is a broad quantitative research platform with data, models, strategy and backtest components. QuantLab implements a narrow reproducible study: seeded synthetic daily returns, lag-only features, chronological train/validation/test split, a Ridge next-return model, threshold selection on validation, a cost-aware long/cash backtest and risk comparison with buy-and-hold. No prior QuantLab code existed; baseline test **NOT RUN**. It cannot support live trading.
