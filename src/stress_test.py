"""Historical crisis replay and custom hypothetical stress testing."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from src.risk_metrics import compute_portfolio_returns, normalize_weights


HISTORICAL_CRISES = [
    {
        "name": "2020 COVID-19 Market Crash",
        "start": "2020-02-19",
        "end": "2020-03-23",
        "fallback_shocks": {"equity": -0.33, "tech": -0.30, "bond": 0.06, "gold": -0.04},
        "summary": "Global lockdown panic; sharpest 1-month equity selloff in modern history.",
    },
    {
        "name": "2022 Inflation & Rate-Hike Selloff",
        "start": "2022-01-03",
        "end": "2022-10-14",
        "fallback_shocks": {"equity": -0.25, "tech": -0.36, "bond": -0.28, "gold": -0.08},
        "summary": "Both stocks and long-term bonds fell together as central banks hiked rates.",
    },
    {
        "name": "2008 Global Financial Crisis (GFC)",
        "start": "2008-09-01",
        "end": "2009-03-09",
        "fallback_shocks": {"equity": -0.46, "tech": -0.42, "bond": 0.14, "gold": 0.08},
        "summary": "Lehman collapse, global credit freeze, extreme correlation breakdown.",
    },
    {
        "name": "2023 Regional Banking Shock",
        "start": "2023-03-08",
        "end": "2023-03-20",
        "fallback_shocks": {"equity": -0.07, "tech": -0.03, "bond": 0.04, "gold": 0.06},
        "summary": "SVB collapse sparked acute bank-run fears and a flight to gold/Treasuries.",
    },
]


def _classify_ticker(ticker: str) -> str:
    s = ticker.upper()
    if any(k in s for k in ("TLT", "BND", "IEF", "AGG", "GILT", "LIQUID")):
        return "bond"
    if any(k in s for k in ("GLD", "GOLD", "IAU")):
        return "gold"
    if any(k in s for k in ("NVDA", "AAPL", "MSFT", "TSLA", "META", "AMZN", "GOOG", "TCS", "INFY")):
        return "tech"
    return "equity"


def run_historical_stress_tests(
    asset_returns: pd.DataFrame,
    weights: List[float] | np.ndarray,
    portfolio_value: float,
) -> pd.DataFrame:
    """Replay historical crises on the current portfolio (actual data when available, calibrated proxy otherwise)."""
    w = normalize_weights(weights)
    port_ret = compute_portfolio_returns(asset_returns, w)
    tickers = list(asset_returns.columns)

    rows = []
    for crisis in HISTORICAL_CRISES:
        sub = port_ret.loc[crisis["start"] : crisis["end"]]
        if len(sub) >= 5:
            cum_return = float((1.0 + sub).prod() - 1.0)
            worst_day = float(sub.min())
            peak_to_trough = float(((1.0 + sub).cumprod() / (1.0 + sub).cumprod().cummax() - 1.0).min())
            source = "Actual Historical Replay"
        else:
            shocks = crisis["fallback_shocks"]
            asset_impacts = np.array([shocks[_classify_ticker(t)] for t in tickers])
            cum_return = float(np.dot(w, asset_impacts))
            worst_day = cum_return * 0.22
            peak_to_trough = min(cum_return, 0.0)
            source = "Calibrated Factor Proxy"

        rows.append(
            {
                "Scenario": crisis["name"],
                "Period": f"{crisis['start']} → {crisis['end']}",
                "Portfolio Impact (%)": cum_return * 100.0,
                "P&L Impact": cum_return * portfolio_value,
                "Worst Day (%)": worst_day * 100.0,
                "Max Drawdown (%)": peak_to_trough * 100.0,
                "Mode": source,
                "Notes": crisis["summary"],
            }
        )

    return pd.DataFrame(rows)


def run_custom_shock(
    tickers: List[str],
    weights: List[float] | np.ndarray,
    portfolio_value: float,
    equity_shock_pct: float = -20.0,
    tech_shock_pct: float = -30.0,
    bond_shock_pct: float = 5.0,
    gold_shock_pct: float = 8.0,
) -> Dict[str, object]:
    """Apply user-defined hypothetical shocks by asset bucket."""
    w = normalize_weights(weights)
    shock_map = {
        "equity": equity_shock_pct / 100.0,
        "tech": tech_shock_pct / 100.0,
        "bond": bond_shock_pct / 100.0,
        "gold": gold_shock_pct / 100.0,
    }

    rows = []
    total_pct_impact = 0.0
    for ticker, weight in zip(tickers, w):
        bucket = _classify_ticker(ticker)
        shock = shock_map[bucket]
        contrib = weight * shock
        total_pct_impact += contrib
        rows.append(
            {
                "Ticker": ticker,
                "Bucket": bucket.capitalize(),
                "Weight (%)": weight * 100.0,
                "Applied Shock (%)": shock * 100.0,
                "Portfolio Impact (%)": contrib * 100.0,
                "P&L Impact": contrib * portfolio_value,
            }
        )

    return {
        "total_pct_impact": total_pct_impact * 100.0,
        "total_pnl_impact": total_pct_impact * portfolio_value,
        "post_shock_value": portfolio_value * (1.0 + total_pct_impact),
        "breakdown": pd.DataFrame(rows),
    }
