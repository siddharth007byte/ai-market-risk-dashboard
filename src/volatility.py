"""Dynamic volatility modeling (EWMA, GARCH(1,1)) and Basel VaR backtesting (Kupiec POF)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy import optimize, stats

TRADING_DAYS = 252


def compute_ewma_volatility(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA annualized volatility series."""
    r = returns.values.astype(float)
    n = len(r)
    var = np.zeros(n)
    var[0] = np.var(r[: min(30, n)], ddof=1) if n > 1 else 1e-4
    for t in range(1, n):
        var[t] = lam * var[t - 1] + (1.0 - lam) * (r[t - 1] ** 2)
    ann_vol = np.sqrt(np.maximum(var, 1e-12) * TRADING_DAYS)
    return pd.Series(ann_vol, index=returns.index, name="EWMA Vol")


def fit_garch_11(returns: pd.Series) -> Dict[str, object]:
    """Fit a GARCH(1,1) model via Maximum Likelihood Estimation (MLE).

    Model: sigma_t^2 = omega + alpha * eps_{t-1}^2 + beta * sigma_{t-1}^2
    Returns parameters, conditional annualized volatility, and multi-step forecasts.
    """
    # Scale to percentage returns for numerical stability
    r_pct = (returns.values.astype(float) - float(returns.mean())) * 100.0
    n = len(r_pct)
    sample_var = float(np.var(r_pct, ddof=1)) if n > 1 else 1.0

    def _neg_log_likelihood(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 1e-8 or alpha < 0 or beta < 0 or (alpha + beta) >= 0.999:
            return 1e12
        sigma2 = np.empty(n)
        sigma2[0] = sample_var
        for t in range(1, n):
            sigma2[t] = omega + alpha * (r_pct[t - 1] ** 2) + beta * sigma2[t - 1]
        sigma2 = np.maximum(sigma2, 1e-8)
        nll = 0.5 * np.sum(np.log(2.0 * np.pi * sigma2) + (r_pct**2) / sigma2)
        return float(nll)

    init = np.array([sample_var * 0.05, 0.08, 0.87])
    bounds = [(1e-6, sample_var * 2.0), (0.001, 0.50), (0.30, 0.985)]
    res = optimize.minimize(
        _neg_log_likelihood,
        init,
        method="L-BFGS-B",
        bounds=bounds,
    )

    if res.success and (res.x[1] + res.x[2] < 0.999):
        omega, alpha, beta = map(float, res.x)
    else:
        omega, alpha, beta = float(sample_var * 0.05), 0.08, 0.87

    sigma2 = np.empty(n)
    sigma2[0] = sample_var
    for t in range(1, n):
        sigma2[t] = omega + alpha * (r_pct[t - 1] ** 2) + beta * sigma2[t - 1]

    # Convert back from %^2 to decimal annualized volatility
    cond_vol_ann = pd.Series(
        np.sqrt(np.maximum(sigma2, 1e-10)) / 100.0 * np.sqrt(TRADING_DAYS),
        index=returns.index,
        name="GARCH(1,1) Vol",
    )

    persistence = alpha + beta
    long_run_var_pct = omega / max(1.0 - persistence, 1e-4)
    long_run_vol_ann = float(np.sqrt(long_run_var_pct) / 100.0 * np.sqrt(TRADING_DAYS))

    # Multi-step variance forecasts
    last_var = float(omega + alpha * (r_pct[-1] ** 2) + beta * sigma2[-1])
    forecasts_ann = {}
    for h in (1, 5, 21):
        # Average variance over next h days
        v_h = last_var
        total_v = 0.0
        for _ in range(h):
            total_v += v_h
            v_h = omega + persistence * v_h
        avg_daily_vol = np.sqrt(total_v / h) / 100.0
        forecasts_ann[f"{h}d"] = float(avg_daily_vol * np.sqrt(TRADING_DAYS))

    return {
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "persistence": persistence,
        "long_run_vol": long_run_vol_ann,
        "current_vol": float(cond_vol_ann.iloc[-1]),
        "forecasts": forecasts_ann,
        "conditional_vol": cond_vol_ann,
    }


def kupiec_backtest(
    returns: pd.Series,
    confidence: float = 0.95,
    window: int = 250,
    method: str = "historical",
) -> Dict[str, object]:
    """Rolling VaR backtest + Kupiec POF (Proportion of Failures) test & Basel Traffic Light."""
    n = len(returns)
    eff_window = min(window, max(60, n // 3))
    alpha = 1.0 - confidence

    var_series = pd.Series(index=returns.index, dtype=float)
    z = stats.norm.ppf(alpha)

    for i in range(eff_window, n):
        hist = returns.iloc[i - eff_window : i]
        if method == "parametric":
            mu = float(hist.mean())
            sig = float(hist.std(ddof=1))
            var_val = max(0.0, -(mu + z * sig))
        else:
            var_val = max(0.0, -float(np.percentile(hist, alpha * 100)))
        var_series.iloc[i] = var_val

    valid = pd.DataFrame({"Return": returns, "VaR": var_series}).dropna()
    valid["Exception"] = valid["Return"] < -valid["VaR"]

    n_obs = len(valid)
    n_exc = int(valid["Exception"].sum())
    expected_exc = n_obs * alpha
    exc_rate = n_exc / n_obs if n_obs > 0 else 0.0

    # Kupiec Proportion of Failures Likelihood Ratio test
    if n_exc == 0:
        lr_pof = -2.0 * (n_obs * np.log(1.0 - alpha))
    elif n_exc == n_obs:
        lr_pof = -2.0 * (n_obs * np.log(alpha))
    else:
        p_hat = n_exc / n_obs
        ll_null = (n_obs - n_exc) * np.log(1.0 - alpha) + n_exc * np.log(alpha)
        ll_alt = (n_obs - n_exc) * np.log(1.0 - p_hat) + n_exc * np.log(p_hat)
        lr_pof = float(-2.0 * (ll_null - ll_alt))

    p_value = float(1.0 - stats.chi2.cdf(max(lr_pof, 0.0), df=1))

    # Basel Traffic Light Zone (scaled to 250 trading days equivalent)
    # Standard Basel thresholds at 99% over 250 days: 0-4 Green, 5-9 Yellow, 10+ Red.
    # Generalized via binomial CDF for any confidence level:
    cum_prob = float(stats.binom.cdf(n_exc, n_obs, alpha)) if n_obs > 0 else 0.0
    if p_value >= 0.05 and cum_prob < 0.95:
        zone = "Green"
        zone_desc = "Model well-calibrated (passes Kupiec POF test)"
    elif cum_prob < 0.9999:
        zone = "Yellow"
        zone_desc = "Caution: elevated VaR exceptions (review volatility reactivity)"
    else:
        zone = "Red"
        zone_desc = "Model underestimates risk (too many tail breaches)"

    return {
        "backtest_df": valid,
        "n_obs": n_obs,
        "n_exceptions": n_exc,
        "expected_exceptions": expected_exc,
        "exception_rate": exc_rate,
        "expected_rate": alpha,
        "lr_pof": float(lr_pof),
        "p_value": p_value,
        "basel_zone": zone,
        "zone_description": zone_desc,
    }
