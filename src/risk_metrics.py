"""Core financial market risk metrics, attribution, and performance ratios."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def normalize_weights(weights: List[float] | np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    total = np.sum(w)
    if total <= 0:
        return np.ones_like(w) / len(w)
    return w / total


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute simple daily percentage returns."""
    return prices.pct_change().dropna()


def compute_portfolio_returns(
    asset_returns: pd.DataFrame, weights: List[float] | np.ndarray
) -> pd.Series:
    w = normalize_weights(weights)
    port_ret = asset_returns.values @ w
    return pd.Series(port_ret, index=asset_returns.index, name="Portfolio")


def historical_var_es(
    returns: pd.Series, confidence: float = 0.95, horizon_days: int = 1
) -> Tuple[float, float]:
    """Historical Simulation VaR and Expected Shortfall (positive loss %)."""
    alpha = 1.0 - confidence
    q = float(np.percentile(returns, alpha * 100))
    tail = returns[returns <= q]
    var_1d = max(0.0, -q)
    es_1d = max(0.0, float(-tail.mean())) if len(tail) > 0 else var_1d
    scale = np.sqrt(horizon_days)
    return var_1d * scale, es_1d * scale


def parametric_var_es(
    returns: pd.Series, confidence: float = 0.95, horizon_days: int = 1
) -> Tuple[float, float]:
    """Gaussian Variance-Covariance VaR and Expected Shortfall (positive loss %)."""
    mu = float(returns.mean())
    sigma = float(returns.std(ddof=1))
    alpha = 1.0 - confidence
    z = stats.norm.ppf(alpha)  # negative number
    var_1d = max(0.0, -(mu + z * sigma))
    # Analytical ES for normal distribution: -mu + sigma * phi(z) / alpha
    es_1d = max(0.0, -mu + sigma * stats.norm.pdf(z) / alpha)
    scale = np.sqrt(horizon_days)
    return var_1d * scale, es_1d * scale


def cornish_fisher_var(
    returns: pd.Series, confidence: float = 0.95, horizon_days: int = 1
) -> float:
    """Cornish-Fisher Modified VaR accounting for skewness and excess kurtosis (fat tails)."""
    mu = float(returns.mean())
    sigma = float(returns.std(ddof=1))
    s = float(stats.skew(returns, bias=False))
    k = float(stats.kurtosis(returns, fisher=True, bias=False))  # excess kurtosis

    alpha = 1.0 - confidence
    z = stats.norm.ppf(alpha)
    # Clamp extreme skewness/kurtosis to keep the Cornish-Fisher expansion monotonic
    s_clamped = float(np.clip(s, -3.0, 3.0))
    k_clamped = float(np.clip(k, -2.0, 20.0))
    z_cf = (
        z
        + (z**2 - 1.0) * s_clamped / 6.0
        + (z**3 - 3.0 * z) * k_clamped / 24.0
        - (2.0 * z**3 - 5.0 * z) * (s_clamped**2) / 36.0
    )
    if z_cf > 0:
        z_cf = z
    var_1d = max(0.0, -(mu + z_cf * sigma))
    return var_1d * np.sqrt(horizon_days)


def monte_carlo_var_es(
    asset_returns: pd.DataFrame,
    weights: List[float] | np.ndarray,
    confidence: float = 0.95,
    horizon_days: int = 1,
    n_simulations: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, np.ndarray]:
    """Correlated Monte Carlo VaR and Expected Shortfall using Cholesky decomposition."""
    w = normalize_weights(weights)
    mu = asset_returns.mean().values
    cov = asset_returns.cov().values

    # Ensure positive semi-definite covariance matrix
    cov = cov + np.eye(len(w)) * 1e-10
    rng = np.random.default_rng(seed)

    sim_asset_rets = rng.multivariate_normal(
        mean=mu * horizon_days,
        cov=cov * horizon_days,
        size=n_simulations,
    )
    sim_port_rets = sim_asset_rets @ w

    alpha = 1.0 - confidence
    q = float(np.percentile(sim_port_rets, alpha * 100))
    tail = sim_port_rets[sim_port_rets <= q]
    var_mc = max(0.0, -q)
    es_mc = max(0.0, float(-tail.mean())) if len(tail) > 0 else var_mc
    return var_mc, es_mc, sim_port_rets


def compute_var_summary(
    asset_returns: pd.DataFrame,
    weights: List[float] | np.ndarray,
    portfolio_value: float,
    confidence: float = 0.95,
    horizon_days: int = 1,
    n_simulations: int = 10000,
) -> Dict[str, object]:
    """Compute all 4 VaR methods + Expected Shortfall in both % and currency terms."""
    port_ret = compute_portfolio_returns(asset_returns, weights)
    h_var, h_es = historical_var_es(port_ret, confidence, horizon_days)
    p_var, p_es = parametric_var_es(port_ret, confidence, horizon_days)
    cf_var = cornish_fisher_var(port_ret, confidence, horizon_days)
    mc_var, mc_es, sim_rets = monte_carlo_var_es(
        asset_returns, weights, confidence, horizon_days, n_simulations
    )

    table = pd.DataFrame(
        [
            {
                "Method": "Historical Simulation",
                "VaR (%)": h_var,
                "VaR Amount": h_var * portfolio_value,
                "Expected Shortfall (%)": h_es,
                "ES Amount": h_es * portfolio_value,
            },
            {
                "Method": "Parametric (Normal)",
                "VaR (%)": p_var,
                "VaR Amount": p_var * portfolio_value,
                "Expected Shortfall (%)": p_es,
                "ES Amount": p_es * portfolio_value,
            },
            {
                "Method": "Cornish-Fisher (Fat-Tail)",
                "VaR (%)": cf_var,
                "VaR Amount": cf_var * portfolio_value,
                "Expected Shortfall (%)": np.nan,
                "ES Amount": np.nan,
            },
            {
                "Method": f"Monte Carlo ({n_simulations:,} paths)",
                "VaR (%)": mc_var,
                "VaR Amount": mc_var * portfolio_value,
                "Expected Shortfall (%)": mc_es,
                "ES Amount": mc_es * portfolio_value,
            },
        ]
    )

    return {
        "table": table,
        "historical_var": h_var,
        "historical_es": h_es,
        "parametric_var": p_var,
        "parametric_es": p_es,
        "cornish_fisher_var": cf_var,
        "monte_carlo_var": mc_var,
        "monte_carlo_es": mc_es,
        "simulated_returns": sim_rets,
    }


def compute_component_var(
    asset_returns: pd.DataFrame,
    weights: List[float] | np.ndarray,
    portfolio_value: float,
    confidence: float = 0.95,
    horizon_days: int = 1,
) -> pd.DataFrame:
    """Compute Marginal VaR, Component VaR, and % Risk Contribution per asset."""
    w = normalize_weights(weights)
    cov = asset_returns.cov().values
    port_var = float(w.T @ cov @ w)
    port_vol = np.sqrt(max(port_var, 1e-12))

    z = abs(stats.norm.ppf(1.0 - confidence))
    scale = np.sqrt(horizon_days)

    # Marginal VaR = z * (Cov @ w) / port_vol
    marginal_vol = (cov @ w) / port_vol
    marginal_var = z * marginal_vol * scale
    component_var = w * marginal_var
    total_cvar = float(np.sum(component_var))
    pct_contrib = component_var / total_cvar if total_cvar > 0 else w

    indiv_vol = asset_returns.std(ddof=1).values * np.sqrt(TRADING_DAYS)

    df = pd.DataFrame(
        {
            "Ticker": asset_returns.columns,
            "Weight (%)": w * 100.0,
            "Annual Vol (%)": indiv_vol * 100.0,
            "Marginal VaR (%)": marginal_var * 100.0,
            "Component VaR (%)": component_var * 100.0,
            "Component VaR Amount": component_var * portfolio_value,
            "Risk Contribution (%)": pct_contrib * 100.0,
        }
    )
    return df.sort_values("Risk Contribution (%)", ascending=False).reset_index(drop=True)


def compute_drawdown_stats(returns: pd.Series) -> Dict[str, object]:
    """Compute cumulative wealth, drawdown series, max drawdown, and recovery days."""
    wealth = (1.0 + returns).cumprod()
    running_max = wealth.cummax()
    drawdown = (wealth / running_max) - 1.0

    trough_date = drawdown.idxmin()
    max_dd = float(drawdown.loc[trough_date])
    peak_date = wealth.loc[:trough_date].idxmax()

    post_trough = wealth.loc[trough_date:]
    recovered = post_trough[post_trough >= wealth.loc[peak_date]]
    if len(recovered) > 0:
        recovery_date = recovered.index[0]
        recovery_days = int((recovery_date - trough_date).days)
    else:
        recovery_date = None
        recovery_days = None

    return {
        "wealth": wealth,
        "drawdown": drawdown,
        "max_drawdown": max_dd,
        "peak_date": peak_date,
        "trough_date": trough_date,
        "recovery_date": recovery_date,
        "recovery_days": recovery_days,
    }


def compute_performance_and_benchmark_metrics(
    asset_returns: pd.DataFrame,
    weights: List[float] | np.ndarray,
    benchmark_returns: pd.Series,
    risk_free_rate: float = 0.04,
) -> Dict[str, float]:
    """Compute Sharpe, Sortino, Calmar, Beta, Alpha, R², Diversification Ratio, Skew & Kurtosis."""
    w = normalize_weights(weights)
    port_ret = compute_portfolio_returns(asset_returns, w)

    # Align with benchmark
    aligned = pd.concat([port_ret, benchmark_returns.rename("Benchmark")], axis=1).dropna()
    p = aligned["Portfolio"]
    b = aligned["Benchmark"]

    ann_return = float((1.0 + p.mean()) ** TRADING_DAYS - 1.0)
    ann_vol = float(p.std(ddof=1) * np.sqrt(TRADING_DAYS))

    excess_daily = p - (risk_free_rate / TRADING_DAYS)
    sharpe = (
        float(excess_daily.mean() / p.std(ddof=1) * np.sqrt(TRADING_DAYS))
        if p.std(ddof=1) > 0
        else 0.0
    )

    downside = excess_daily[excess_daily < 0]
    downside_std = float(np.sqrt(np.mean(downside**2)) * np.sqrt(TRADING_DAYS)) if len(downside) > 0 else 1e-9
    sortino = (ann_return - risk_free_rate) / downside_std if downside_std > 0 else 0.0

    dd_stats = compute_drawdown_stats(p)
    max_dd = abs(dd_stats["max_drawdown"])
    calmar = ann_return / max_dd if max_dd > 0 else 0.0

    # Beta, Alpha, R-squared via OLS
    cov_pb = float(np.cov(p, b, ddof=1)[0, 1])
    var_b = float(np.var(b, ddof=1))
    beta = cov_pb / var_b if var_b > 0 else 1.0
    bench_ann_ret = float((1.0 + b.mean()) ** TRADING_DAYS - 1.0)
    alpha = ann_return - (risk_free_rate + beta * (bench_ann_ret - risk_free_rate))
    corr_pb = float(p.corr(b)) if len(p) > 2 else 0.0
    r_squared = corr_pb**2

    # Diversification Ratio = (w^T sigma_i) / sigma_p
    indiv_vols = asset_returns.std(ddof=1).values * np.sqrt(TRADING_DAYS)
    weighted_avg_vol = float(np.dot(w, indiv_vols))
    diversification_ratio = weighted_avg_vol / ann_vol if ann_vol > 0 else 1.0

    skewness = float(stats.skew(p, bias=False))
    excess_kurtosis = float(stats.kurtosis(p, fisher=True, bias=False))

    return {
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": dd_stats["max_drawdown"],
        "beta": beta,
        "alpha": alpha,
        "r_squared": r_squared,
        "diversification_ratio": diversification_ratio,
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
    }
