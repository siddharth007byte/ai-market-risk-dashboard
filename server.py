"""Lightweight Starlette + Uvicorn API server for the Market Risk Desk UI."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from src.ai_brief import generate_risk_brief
from src.data import PRESETS, fetch_market_data, generate_demo_market_data
from src.ml_regime import detect_market_regimes
from src.risk_metrics import (
    compute_component_var,
    compute_drawdown_stats,
    compute_performance_and_benchmark_metrics,
    compute_portfolio_returns,
    compute_returns,
    compute_var_summary,
    normalize_weights,
)
from src.stress_test import run_custom_shock, run_historical_stress_tests
from src.volatility import compute_ewma_volatility, fit_garch_11, kupiec_backtest

FRONTEND_DIR = Path(__file__).parent / "frontend"
_DATA_CACHE: Dict[Tuple[Tuple[str, ...], str, str, bool], Tuple[pd.DataFrame, pd.Series, str]] = {}


def _safe(val: Any) -> Any:
    if isinstance(val, (float, np.floating)):
        if math.isnan(val) or math.isinf(val):
            return None
        return float(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, pd.Timestamp):
        return val.strftime("%Y-%m-%d")
    return val


def _df_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records = []
    for row in df.to_dict(orient="records"):
        records.append({k: _safe(v) for k, v in row.items()})
    return records


def _get_market_data(
    tickers: List[str], benchmark: str, start_date: str, demo_only: bool
) -> Tuple[pd.DataFrame, pd.Series, str]:
    key = (tuple(tickers), benchmark, start_date, demo_only)
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]
    if demo_only:
        prices, bench = generate_demo_market_data(tickers, benchmark, start_date)
        res = (prices, bench, "Simulated Market Data")
    else:
        res = fetch_market_data(tickers, benchmark, start_date=start_date, use_demo_fallback=True)
    _DATA_CACHE[key] = res
    return res


async def index(request: Request) -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


async def api_presets(request: Request) -> JSONResponse:
    data = {}
    for key, p in PRESETS.items():
        data[key] = {
            "name": p.name,
            "description": p.description,
            "currency": p.currency,
            "tickers": p.tickers,
            "weights": p.weights,
            "benchmark": p.benchmark,
            "benchmark_name": p.benchmark_name,
        }
    return JSONResponse(data)


async def api_analyze(request: Request) -> JSONResponse:
    body = await request.json()
    tickers = [str(t).strip().upper() for t in body.get("tickers", ["AAPL", "NVDA", "MSFT", "JPM", "TLT", "GLD"]) if str(t).strip()]
    if len(tickers) < 2:
        return JSONResponse({"error": "Please provide at least 2 tickers."}, status_code=400)

    raw_weights = body.get("weights") or [1.0 / len(tickers)] * len(tickers)
    if len(raw_weights) != len(tickers):
        raw_weights = [1.0 / len(tickers)] * len(tickers)
    weights = normalize_weights(raw_weights)

    benchmark = str(body.get("benchmark", "SPY")).strip().upper() or "SPY"
    benchmark_name = str(body.get("benchmark_name", benchmark))
    currency = str(body.get("currency", "$"))
    portfolio_value = float(body.get("portfolio_value", 100000))
    confidence = float(body.get("confidence", 0.95))
    horizon_days = int(body.get("horizon_days", 1))
    start_date = str(body.get("start_date", "2018-01-01"))
    risk_free_rate = float(body.get("risk_free_rate", 0.045))
    n_sims = int(body.get("n_sims", 10000))
    demo_only = bool(body.get("demo_only", False))

    prices, bench_prices, data_source = _get_market_data(tickers, benchmark, start_date, demo_only)
    asset_returns = compute_returns(prices)
    bench_returns = bench_prices.pct_change().dropna().reindex(asset_returns.index).fillna(0.0)
    port_returns = compute_portfolio_returns(asset_returns, weights)

    var_summary = compute_var_summary(
        asset_returns, weights, portfolio_value, confidence=confidence, horizon_days=horizon_days, n_simulations=n_sims
    )
    comp_var_df = compute_component_var(
        asset_returns, weights, portfolio_value, confidence=confidence, horizon_days=horizon_days
    )
    perf = compute_performance_and_benchmark_metrics(
        asset_returns, weights, bench_returns, risk_free_rate=risk_free_rate
    )
    dd_stats = compute_drawdown_stats(port_returns)
    ewma_vol = compute_ewma_volatility(port_returns)
    garch_res = fit_garch_11(port_returns)
    backtest_res = kupiec_backtest(port_returns, confidence=confidence, window=250, method="historical")
    stress_df = run_historical_stress_tests(asset_returns, weights, portfolio_value)
    regime_res = detect_market_regimes(port_returns, asset_returns, bench_returns)
    brief = generate_risk_brief(
        currency=currency,
        portfolio_value=portfolio_value,
        confidence=confidence,
        horizon_days=horizon_days,
        var_summary=var_summary,
        perf=perf,
        comp_var_df=comp_var_df,
        garch_res=garch_res,
        backtest_res=backtest_res,
        stress_df=stress_df,
        regime_res=regime_res,
    )

    # Series for charts
    dates_str = [d.strftime("%Y-%m-%d") for d in asset_returns.index]
    port_growth = ((1.0 + port_returns).cumprod() * portfolio_value).tolist()
    bench_growth = ((1.0 + bench_returns).cumprod() * portfolio_value).tolist()
    drawdown_pct = (dd_stats["drawdown"] * 100.0).tolist()
    roll_20_vol = (port_returns.rolling(20).std(ddof=1) * np.sqrt(252) * 100.0).tolist()

    # Backtest series
    bt_df = backtest_res["backtest_df"]
    bt_dates = [d.strftime("%Y-%m-%d") for d in bt_df.index]
    bt_exc = bt_df[bt_df["Exception"]]

    # Correlation matrix
    corr_df = asset_returns.corr()

    # Regime aligned wealth
    reg_series = regime_res["regime_series"]
    reg_dates = [d.strftime("%Y-%m-%d") for d in reg_series.index]
    reg_wealth = (dd_stats["wealth"].reindex(reg_series.index) * portfolio_value).tolist()

    # Downsample Monte Carlo histogram slightly for fast payload if huge
    sim_pnl = (var_summary["simulated_returns"] * portfolio_value)
    if len(sim_pnl) > 6000:
        sim_pnl = sim_pnl[:6000]

    payload = {
        "meta": {
            "data_source": data_source,
            "start_date": dates_str[0],
            "end_date": dates_str[-1],
            "trading_days": len(dates_str),
            "currency": currency,
            "portfolio_value": portfolio_value,
            "confidence": confidence,
            "horizon_days": horizon_days,
            "benchmark_name": benchmark_name,
            "tickers": tickers,
            "weights": [float(w) for w in weights],
        },
        "kpis": {
            "hist_var_pct": _safe(var_summary["historical_var"] * 100.0),
            "hist_var_amt": _safe(var_summary["historical_var"] * portfolio_value),
            "hist_es_pct": _safe(var_summary["historical_es"] * 100.0),
            "hist_es_amt": _safe(var_summary["historical_es"] * portfolio_value),
            "cf_var_pct": _safe(var_summary["cornish_fisher_var"] * 100.0),
            "mc_var_amt": _safe(var_summary["monte_carlo_var"] * portfolio_value),
            "current_regime": regime_res["current_regime"],
            "regime_confidence": _safe(regime_res["current_probabilities"][regime_res["current_regime"]]),
            "garch_1d_vol": _safe(garch_res["forecasts"]["1d"] * 100.0),
            "garch_5d_vol": _safe(garch_res["forecasts"]["5d"] * 100.0),
            "garch_21d_vol": _safe(garch_res["forecasts"]["21d"] * 100.0),
            "garch_lr_vol": _safe(garch_res["long_run_vol"] * 100.0),
            "garch_alpha": _safe(garch_res["alpha"]),
            "garch_beta": _safe(garch_res["beta"]),
            "garch_persistence": _safe(garch_res["persistence"]),
            "max_drawdown": _safe(perf["max_drawdown"] * 100.0),
            "recovery_days": dd_stats["recovery_days"],
            "ann_return": _safe(perf["ann_return"] * 100.0),
            "ann_vol": _safe(perf["ann_vol"] * 100.0),
            "sharpe": _safe(perf["sharpe"]),
            "sortino": _safe(perf["sortino"]),
            "calmar": _safe(perf["calmar"]),
            "beta": _safe(perf["beta"]),
            "alpha": _safe(perf["alpha"] * 100.0),
            "r_squared": _safe(perf["r_squared"]),
            "diversification_ratio": _safe(perf["diversification_ratio"]),
            "skewness": _safe(perf["skewness"]),
            "excess_kurtosis": _safe(perf["excess_kurtosis"]),
            "basel_zone": backtest_res["basel_zone"],
            "basel_desc": backtest_res["zone_description"],
            "n_exceptions": backtest_res["n_exceptions"],
            "expected_exceptions": _safe(backtest_res["expected_exceptions"]),
            "lr_pof": _safe(backtest_res["lr_pof"]),
            "kupiec_p_value": _safe(backtest_res["p_value"]),
        },
        "brief": brief,
        "tables": {
            "var_methods": _df_records(var_summary["table"]),
            "component_var": _df_records(comp_var_df),
            "stress_tests": _df_records(stress_df),
            "regime_summary": _df_records(regime_res["regime_summary"]),
        },
        "charts": {
            "dates": dates_str,
            "port_growth": [_safe(v) for v in port_growth],
            "bench_growth": [_safe(v) for v in bench_growth],
            "drawdown_pct": [_safe(v) for v in drawdown_pct],
            "daily_returns_pct": [_safe(v * 100.0) for v in port_returns.tolist()],
            "var_1d_pct": _safe(var_summary["historical_var"] / math.sqrt(horizon_days) * 100.0),
            "cf_1d_pct": _safe(var_summary["cornish_fisher_var"] / math.sqrt(horizon_days) * 100.0),
            "es_1d_pct": _safe(var_summary["historical_es"] / math.sqrt(horizon_days) * 100.0),
            "sim_pnl": [_safe(v) for v in sim_pnl.tolist()],
            "corr_labels": list(corr_df.columns),
            "corr_values": [[_safe(v) for v in row] for row in corr_df.values.tolist()],
            "roll_20_vol": [_safe(v) for v in roll_20_vol],
            "ewma_vol": [_safe(v * 100.0) for v in ewma_vol.tolist()],
            "garch_vol": [_safe(v * 100.0) for v in garch_res["conditional_vol"].tolist()],
            "bt_dates": bt_dates,
            "bt_returns": [_safe(v * 100.0) for v in bt_df["Return"].tolist()],
            "bt_var": [_safe(-v * 100.0) for v in bt_df["VaR"].tolist()],
            "bt_exc_dates": [d.strftime("%Y-%m-%d") for d in bt_exc.index],
            "bt_exc_returns": [_safe(v * 100.0) for v in bt_exc["Return"].tolist()],
            "reg_dates": reg_dates,
            "reg_wealth": [_safe(v) for v in reg_wealth],
            "reg_labels": reg_series.tolist(),
            "trans_labels": list(regime_res["transition_matrix"].columns),
            "trans_values": [
                [_safe(v) for v in row] for row in regime_res["transition_matrix"].values.tolist()
            ],
        },
    }
    return JSONResponse(payload)


async def api_custom_shock(request: Request) -> JSONResponse:
    body = await request.json()
    res = run_custom_shock(
        tickers=body["tickers"],
        weights=body["weights"],
        portfolio_value=float(body["portfolio_value"]),
        equity_shock_pct=float(body.get("equity_shock", -20.0)),
        tech_shock_pct=float(body.get("tech_shock", -30.0)),
        bond_shock_pct=float(body.get("bond_shock", 5.0)),
        gold_shock_pct=float(body.get("gold_shock", 8.0)),
    )
    return JSONResponse(
        {
            "total_pct_impact": _safe(res["total_pct_impact"]),
            "total_pnl_impact": _safe(res["total_pnl_impact"]),
            "post_shock_value": _safe(res["post_shock_value"]),
            "breakdown": _df_records(res["breakdown"]),
        }
    )


app = Starlette(
    debug=False,
    routes=[
        Route("/", index, methods=["GET"]),
        Route("/api/presets", api_presets, methods=["GET"]),
        Route("/api/analyze", api_analyze, methods=["POST"]),
        Route("/api/custom-shock", api_custom_shock, methods=["POST"]),
    ],
)


if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
