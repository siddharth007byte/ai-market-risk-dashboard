"""Unit and financial sanity tests for the AI Market Risk Engine."""

from __future__ import annotations

import numpy as np
import pytest

from src.ai_brief import generate_risk_brief
from src.data import PRESETS, generate_demo_market_data, sanitize_split_glitches
from src.ml_regime import detect_market_regimes
from src.risk_metrics import (
    compute_component_var,
    compute_drawdown_stats,
    compute_performance_and_benchmark_metrics,
    compute_portfolio_returns,
    compute_returns,
    compute_var_summary,
)
from src.stress_test import run_custom_shock, run_historical_stress_tests
from src.volatility import compute_ewma_volatility, fit_garch_11, kupiec_backtest


@pytest.fixture(scope="module")
def sample_data():
    preset = PRESETS["US Balanced Growth"]
    prices, bench = generate_demo_market_data(
        preset.tickers, preset.benchmark, start_date="2019-01-01", end_date="2025-12-31"
    )
    asset_ret = compute_returns(prices)
    bench_ret = bench.pct_change().dropna().reindex(asset_ret.index).fillna(0.0)
    weights = np.array(preset.weights)
    port_ret = compute_portfolio_returns(asset_ret, weights)
    return asset_ret, bench_ret, weights, port_ret, preset


def test_var_and_expected_shortfall_ordering(sample_data):
    asset_ret, _, weights, _, _ = sample_data
    res = compute_var_summary(asset_ret, weights, portfolio_value=100_000, confidence=0.95, horizon_days=1)

    # Expected Shortfall must always be >= VaR
    assert res["historical_es"] >= res["historical_var"] > 0
    assert res["parametric_es"] >= res["parametric_var"] > 0
    assert res["monte_carlo_es"] >= res["monte_carlo_var"] > 0
    assert res["cornish_fisher_var"] > 0
    assert len(res["table"]) == 4


def test_component_var_sums_to_100_percent(sample_data):
    asset_ret, _, weights, _, _ = sample_data
    df = compute_component_var(asset_ret, weights, portfolio_value=100_000, confidence=0.95)
    assert np.isclose(df["Weight (%)"].sum(), 100.0, atol=1e-4)
    assert np.isclose(df["Risk Contribution (%)"].sum(), 100.0, atol=1e-4)


def test_performance_and_drawdown(sample_data):
    asset_ret, bench_ret, weights, port_ret, _ = sample_data
    perf = compute_performance_and_benchmark_metrics(asset_ret, weights, bench_ret)
    dd = compute_drawdown_stats(port_ret)

    assert perf["ann_vol"] > 0
    assert perf["diversification_ratio"] >= 1.0
    assert -1.0 < dd["max_drawdown"] <= 0.0
    assert 0.0 <= perf["r_squared"] <= 1.0


def test_garch_ewma_and_kupiec_backtest(sample_data):
    _, _, _, port_ret, _ = sample_data
    ewma = compute_ewma_volatility(port_ret)
    garch = fit_garch_11(port_ret)
    bt = kupiec_backtest(port_ret, confidence=0.95, window=250)

    assert len(ewma) == len(port_ret)
    assert 0 < garch["persistence"] < 1.0
    assert garch["forecasts"]["1d"] > 0
    assert garch["forecasts"]["5d"] > 0
    assert garch["forecasts"]["21d"] > 0
    assert bt["basel_zone"] in {"Green", "Yellow", "Red"}
    assert 0.0 <= bt["p_value"] <= 1.0


def test_stress_tests(sample_data):
    asset_ret, _, weights, _, preset = sample_data
    hist_df = run_historical_stress_tests(asset_ret, weights, portfolio_value=100_000)
    assert len(hist_df) == 4

    custom = run_custom_shock(
        preset.tickers, weights, portfolio_value=100_000,
        equity_shock_pct=-20.0, tech_shock_pct=-30.0, bond_shock_pct=5.0, gold_shock_pct=8.0,
    )
    assert custom["total_pnl_impact"] < 0
    assert np.isclose(
        custom["post_shock_value"], 100_000 + custom["total_pnl_impact"], atol=1e-2
    )


def test_ml_regime_and_ai_brief(sample_data):
    asset_ret, bench_ret, weights, port_ret, _ = sample_data
    reg = detect_market_regimes(port_ret, asset_ret, bench_ret)
    assert reg["current_regime"] in {"Calm (Low-Vol)", "Volatile (Transitional)", "Crisis (High-Vol)"}
    assert len(reg["regime_summary"]) >= 2

    # End-to-end AI brief test
    var_res = compute_var_summary(asset_ret, weights, 100_000)
    comp_df = compute_component_var(asset_ret, weights, 100_000)
    perf = compute_performance_and_benchmark_metrics(asset_ret, weights, bench_ret)
    garch = fit_garch_11(port_ret)
    bt = kupiec_backtest(port_ret)
    stress = run_historical_stress_tests(asset_ret, weights, 100_000)

    brief = generate_risk_brief(
        "$", 100_000, 0.95, 1, var_res, perf, comp_df, garch, bt, stress, reg
    )
    assert "Executive Daily Risk Desk Brief" in brief["summary_markdown"]
    assert len(brief["flags"]) >= 3


def test_sanitize_split_glitches():
    import pandas as pd

    dates = pd.bdate_range("2019-12-15", periods=10)
    # Simulate an unadjusted 100x split jump on day 5
    px = pd.DataFrame({"GOLDBEES.NS": [32.0, 32.2, 32.1, 32.5, 32.4, 3240.0, 3250.0, 3245.0, 3260.0, 3270.0]}, index=dates)
    cleaned = sanitize_split_glitches(px)
    rets = cleaned["GOLDBEES.NS"].pct_change().dropna()
    assert rets.abs().max() < 0.05

