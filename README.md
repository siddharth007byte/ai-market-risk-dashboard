# AI-Enhanced Market Risk & Crash-Testing Dashboard

An interactive Python + Streamlit financial risk management platform combining institutional Market Risk analytics with Machine Learning regime detection and automated executive risk commentary.

## Key Features

### 1. Downside & Tail Risk Engine (`src/risk_metrics.py`)
- **4-Method Value at Risk (VaR):** Historical Simulation, Parametric (Variance-Covariance), **Cornish-Fisher Modified VaR** (skewness & fat-tail kurtosis adjusted), and **Correlated Monte Carlo Simulation**.
- **Expected Shortfall (ES / CVaR):** Basel III tail-risk measure capturing average losses beyond the VaR threshold.
- **Risk Attribution:** **Marginal VaR**, **Component VaR**, and % Risk Contribution per asset to expose hidden concentration risk.
- **Performance & Diversification:** **Sharpe**, **Sortino**, **Calmar**, **Maximum Drawdown & Recovery Time**, **Portfolio Beta / Alpha / R²**, **Correlation Matrix**, and **Diversification Ratio**.

### 2. Dynamic Volatility & Model Governance (`src/volatility.py`)
- **GARCH(1,1)** (Maximum Likelihood Estimation) & **EWMA (RiskMetrics λ=0.94)** volatility modeling with 1-day, 5-day, and 21-day ahead forecasts.
- **Rolling VaR Backtesting & Kupiec POF Test** with **Basel Traffic Light** classification (Green / Yellow / Red).

### 3. Crash & Stress Testing (`src/stress_test.py`)
- **Historical Crisis Replay:** 2020 COVID-19 Crash, 2022 Rate-Hike Selloff, 2008 Global Financial Crisis, and 2023 Regional Banking Shock.
- **Custom Hypothetical Shock Simulator:** Interactive what-if sliders across Equities, Tech, Bonds, and Gold.

### 4. AI / ML Layer (`src/ml_regime.py`, `src/ai_brief.py`)
- **ML Market Regime Detection:** 3-state Gaussian Mixture + Markov smoothing classifying markets into *Calm*, *Volatile*, and *Crisis* regimes, highlighting **Correlation Breakdown**.
- **Executive Daily Risk Desk Brief:** Translates quantitative risk outputs into a plain-English morning memo with severity alerts.

## Quick Start

```bash
# 1. Activate the virtual environment
source .venv/bin/activate

# 2. Launch the Meridian Risk web app (http://127.0.0.1:8000)
python server.py

# 3. Run unit tests
pytest -v
```
