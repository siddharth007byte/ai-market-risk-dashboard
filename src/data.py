"""Market data loading (Yahoo Finance + realistic offline demo fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PortfolioPreset:
    name: str
    description: str
    currency: str
    tickers: List[str]
    weights: List[float]
    benchmark: str
    benchmark_name: str
    asset_classes: Dict[str, str]


PRESETS: Dict[str, PortfolioPreset] = {
    "US Balanced Growth": PortfolioPreset(
        name="US Balanced Growth",
        description="US Tech, Financials, Treasury Bonds & Gold",
        currency="$",
        tickers=["AAPL", "NVDA", "MSFT", "JPM", "TLT", "GLD"],
        weights=[0.20, 0.20, 0.20, 0.15, 0.15, 0.10],
        benchmark="SPY",
        benchmark_name="S&P 500 (SPY)",
        asset_classes={
            "AAPL": "Equities (Tech)",
            "NVDA": "Equities (Tech)",
            "MSFT": "Equities (Tech)",
            "JPM": "Equities (Financials)",
            "TLT": "Treasury Bonds",
            "GLD": "Gold",
        },
    ),
    "India Core Portfolio": PortfolioPreset(
        name="India Core Portfolio",
        description="Nifty Large Caps, IT, Banking & Gold ETF",
        currency="₹",
        tickers=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "GOLDBEES.NS"],
        weights=[0.25, 0.20, 0.25, 0.15, 0.15],
        benchmark="^NSEI",
        benchmark_name="NIFTY 50",
        asset_classes={
            "RELIANCE.NS": "Equities (Energy/Conglomerate)",
            "TCS.NS": "Equities (IT)",
            "HDFCBANK.NS": "Equities (Banking)",
            "INFY.NS": "Equities (IT)",
            "GOLDBEES.NS": "Gold",
        },
    ),
    "Tech-Heavy Aggressive": PortfolioPreset(
        name="Tech-Heavy Aggressive",
        description="High-beta US Tech concentration (shows high Component VaR)",
        currency="$",
        tickers=["NVDA", "TSLA", "AAPL", "META", "AMZN"],
        weights=[0.30, 0.20, 0.20, 0.15, 0.15],
        benchmark="SPY",
        benchmark_name="S&P 500 (SPY)",
        asset_classes={
            "NVDA": "Equities (Tech)",
            "TSLA": "Equities (Tech/Auto)",
            "AAPL": "Equities (Tech)",
            "META": "Equities (Tech)",
            "AMZN": "Equities (Tech)",
        },
    ),
}


def sanitize_split_glitches(prices: pd.DataFrame, max_single_day_ratio: float = 3.0) -> pd.DataFrame:
    """Detect and repair broken unadjusted stock/ETF split jumps in Yahoo Finance data.

    For example, GOLDBEES.NS had a 1:100 split where Yahoo Finance occasionally leaves
    an unadjusted ~100x single-day price jump. When |P_t / P_{t-1}| exceeds the threshold,
    the pre-split history is rescaled smoothly so daily returns remain clean and realistic.
    """
    cleaned = prices.copy()
    for col in cleaned.columns:
        s = cleaned[col].values.astype(float).copy()
        for i in range(1, len(s)):
            if s[i - 1] > 0 and s[i] > 0:
                ratio = s[i] / s[i - 1]
                if ratio > max_single_day_ratio or ratio < (1.0 / max_single_day_ratio):
                    # Rescale all prior prices by the jump factor to remove the artificial split step
                    s[:i] *= ratio
        cleaned[col] = s
    return cleaned


def fetch_market_data(
    tickers: List[str],
    benchmark: str,
    start_date: str = "2018-01-01",
    end_date: str | None = None,
    use_demo_fallback: bool = True,
) -> Tuple[pd.DataFrame, pd.Series, str]:
    """Fetch adjusted close prices from Yahoo Finance, with clean fallback.

    Returns
    -------
    prices : pd.DataFrame
        Daily closing prices for requested tickers.
    benchmark_prices : pd.Series
        Daily closing prices for the benchmark.
    source : str
        "Yahoo Finance (Live)" or "Synthetic Demo Data (Offline Fallback)".
    """
    all_symbols = list(dict.fromkeys(tickers + [benchmark]))
    try:
        import yfinance as yf

        raw = yf.download(
            all_symbols,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw is None or raw.empty:
            raise ValueError("Empty dataframe returned from yfinance.")

        if isinstance(raw.columns, pd.MultiIndex):
            if "Close" in raw.columns.get_level_values(0):
                closes = raw["Close"].copy()
            else:
                closes = raw.xs(raw.columns.levels[0][0], axis=1, level=0).copy()
        else:
            if "Close" in raw.columns:
                closes = raw[["Close"]].rename(columns={"Close": all_symbols[0]})
            else:
                closes = raw.copy()

        closes = closes.ffill().dropna(how="all")
        missing = [t for t in tickers if t not in closes.columns or closes[t].dropna().empty]
        if missing:
            raise ValueError(f"Missing price history for: {', '.join(missing)}")

        prices = sanitize_split_glitches(closes[tickers].dropna())
        if benchmark in closes.columns and not closes[benchmark].dropna().empty:
            bench = sanitize_split_glitches(
                closes[[benchmark]].reindex(prices.index).ffill().bfill()
            )[benchmark]
        else:
            bench = prices.mean(axis=1)

        if len(prices) < 60:
            raise ValueError("Not enough overlapping trading days (< 60).")

        return prices, bench, "Yahoo Finance (Live)"
    except Exception:
        if not use_demo_fallback:
            raise
        prices, bench = generate_demo_market_data(tickers, benchmark, start_date, end_date)
        return prices, bench, "Synthetic Demo Data (Offline Fallback)"


def generate_demo_market_data(
    tickers: List[str],
    benchmark: str = "SPY",
    start_date: str = "2018-01-01",
    end_date: str | None = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Generate realistic multi-asset prices with regime shifts and crash periods.

    Includes simulated 2020 COVID-style shock and 2022 rate-hike volatility regime
    so every risk metric, GARCH model, HMM regime detector, and stress test works
    realistically even without internet access.
    """
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(end_date) if end_date else pd.Timestamp.today().normalize()
    dates = pd.bdate_range(start=pd.Timestamp(start_date), end=end)
    if len(dates) < 252:
        dates = pd.bdate_range(end=end, periods=1260)

    n_days = len(dates)
    n_assets = len(tickers)

    # Identify defensive assets (bonds / gold) vs equities by common ticker hints
    def _profile(sym: str) -> Tuple[float, float, float]:
        s = sym.upper()
        if any(k in s for k in ("TLT", "BND", "IEF", "AGG", "GILT")):
            return (0.03, 0.13, -0.25)  # annual drift, annual vol, market beta
        if any(k in s for k in ("GLD", "GOLD", "IAU")):
            return (0.08, 0.15, 0.10)
        if any(k in s for k in ("NVDA", "TSLA", "META")):
            return (0.24, 0.42, 1.55)
        return (0.13, 0.24, 1.05)

    # Market factor with regime-dependent volatility & realistic crisis episodes
    market_vol = np.full(n_days, 0.14 / np.sqrt(252))
    market_drift = np.full(n_days, 0.10 / 252)

    covid_mask = (dates >= "2020-02-19") & (dates <= "2020-03-23")
    post_covid_mask = (dates > "2020-03-23") & (dates <= "2020-06-30")
    rate_hike_mask = (dates >= "2022-01-03") & (dates <= "2022-10-14")

    market_vol[covid_mask] = 0.62 / np.sqrt(252)
    market_drift[covid_mask] = -0.014
    market_vol[post_covid_mask] = 0.28 / np.sqrt(252)
    market_drift[post_covid_mask] = 0.0022
    market_vol[rate_hike_mask] = 0.25 / np.sqrt(252)
    market_drift[rate_hike_mask] = -0.0010

    # Fat-tailed Student-t shocks for the market factor
    t_shocks = rng.standard_t(df=6, size=n_days) / np.sqrt(6 / 4)
    market_ret = market_drift + market_vol * t_shocks

    bench_prices = pd.Series(
        100.0 * np.exp(np.cumsum(market_ret)), index=dates, name=benchmark
    )

    asset_prices = {}
    for i, sym in enumerate(tickers):
        mu, ann_vol, beta = _profile(sym)
        idio_vol = max(ann_vol * 0.65, 0.08) / np.sqrt(252)
        # Increase idiosyncratic vol slightly during crisis periods
        regime_mult = np.where(covid_mask, 2.2, np.where(rate_hike_mask, 1.35, 1.0))
        idio = rng.standard_t(df=7, size=n_days) / np.sqrt(7 / 5) * idio_vol * regime_mult
        ret = (mu / 252) + beta * (market_ret - market_drift) + idio
        # Bond selloff during 2022 inflation/rate hikes
        if beta < 0:
            ret[rate_hike_mask] -= 0.0012
        start_px = 100.0 + i * 25.0
        asset_prices[sym] = start_px * np.exp(np.cumsum(ret))

    return pd.DataFrame(asset_prices, index=dates), bench_prices
