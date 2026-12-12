"""AI-Enhanced Market Risk & Crash-Testing Dashboard (Streamlit + Plotly)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ai_brief import generate_risk_brief
from src.data import PRESETS, fetch_market_data
from src.ml_regime import REGIME_COLORS, detect_market_regimes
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

st.set_page_config(
    page_title="AI Market Risk & Crash-Testing Desk",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for institutional finance look
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
      div[data-testid="stMetric"] {
        background-color: rgba(30, 58, 138, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.25);
        padding: 12px 14px;
        border-radius: 10px;
      }
      .flag-card {
        padding: 10px 14px;
        border-radius: 8px;
        margin-bottom: 8px;
        border-left: 4px solid;
      }
      .flag-HIGH { background: rgba(220, 38, 38, 0.08); border-color: #dc2626; }
      .flag-MEDIUM { background: rgba(217, 119, 6, 0.08); border-color: #d97706; }
      .flag-LOW { background: rgba(22, 163, 74, 0.08); border-color: #16a34a; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False, ttl=3600)
def load_cached_data(tickers_tuple: tuple[str, ...], benchmark: str, start_date: str, demo_only: bool):
    return fetch_market_data(
        list(tickers_tuple),
        benchmark=benchmark,
        start_date=start_date,
        use_demo_fallback=True,
    ) if not demo_only else (*__import__("src.data", fromlist=["generate_demo_market_data"]).generate_demo_market_data(list(tickers_tuple), benchmark, start_date), "Synthetic Demo Data (Selected)")


# ── Sidebar Controls ──────────────────────────────────────────────────────────
st.sidebar.title("Risk Desk Controls")
preset_choice = st.sidebar.selectbox(
    "Portfolio Preset",
    list(PRESETS.keys()) + ["Custom Tickers"],
    index=0,
)

if preset_choice != "Custom Tickers":
    preset = PRESETS[preset_choice]
    tickers = list(preset.tickers)
    default_weights = list(preset.weights)
    benchmark = preset.benchmark
    benchmark_name = preset.benchmark_name
    currency = preset.currency
else:
    raw_tickers = st.sidebar.text_input("Tickers (comma-separated)", "AAPL, NVDA, MSFT, TLT, GLD")
    tickers = [t.strip().upper() for t in raw_tickers.split(",") if t.strip()]
    if len(tickers) < 2:
        tickers = ["AAPL", "SPY"]
    default_weights = [round(1.0 / len(tickers), 3)] * len(tickers)
    benchmark = st.sidebar.text_input("Benchmark Ticker", "SPY").strip().upper() or "SPY"
    benchmark_name = benchmark
    currency = st.sidebar.selectbox("Currency Symbol", ["$", "₹", "€", "£"], index=0)

default_val = 1000000 if currency == "₹" else 100000
portfolio_value = st.sidebar.number_input(
    f"Portfolio Value ({currency})",
    min_value=1000,
    max_value=1_000_000_000,
    value=default_val,
    step=10000,
)

st.sidebar.subheader("Asset Weights")
raw_weights = []
for t, dw in zip(tickers, default_weights):
    w_val = st.sidebar.slider(f"{t}", 0.0, 100.0, float(round(dw * 100, 1)), 1.0)
    raw_weights.append(w_val)
weights = normalize_weights(raw_weights)

st.sidebar.subheader("Risk Parameters")
confidence = st.sidebar.select_slider("VaR Confidence Level", options=[0.90, 0.95, 0.99], value=0.95)
horizon_days = st.sidebar.selectbox("Holding Horizon (Trading Days)", [1, 5, 10], index=0)
start_year = st.sidebar.selectbox("History Start Year", ["2018-01-01", "2019-01-01", "2020-01-01", "2021-01-01"], index=0)
risk_free_rate = st.sidebar.slider("Risk-Free Rate (%)", 0.0, 10.0, 4.5, 0.25) / 100.0
n_sims = st.sidebar.select_slider("Monte Carlo Paths", options=[2000, 5000, 10000, 25000], value=10000)
demo_only = st.sidebar.toggle("Use Offline Demo Data", value=False, help="Skip Yahoo Finance and use realistic simulated market data.")

# ── Load Data & Run All Risk Engines ──────────────────────────────────────────
with st.spinner("Loading market data and running risk, GARCH & ML regime engines..."):
    prices, bench_prices, data_source = load_cached_data(tuple(tickers), benchmark, start_year, demo_only)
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

# ── Header & Top KPI Strip ────────────────────────────────────────────────────
conf_pct = int(round(confidence * 100))
st.title("AI-Enhanced Market Risk & Crash-Testing Dashboard")
st.caption(
    f"Data Source: **{data_source}** | Period: **{asset_returns.index[0].strftime('%Y-%m-%d')} → {asset_returns.index[-1].strftime('%Y-%m-%d')}** ({len(asset_returns):,} trading days) | Benchmark: **{benchmark_name}**"
)

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric(
    f"{horizon_days}D {conf_pct}% VaR (Hist)",
    f"{currency}{var_summary['historical_var']*portfolio_value:,.0f}",
    f"{var_summary['historical_var']*100:.2f}%",
    delta_color="inverse",
)
k2.metric(
    f"{horizon_days}D {conf_pct}% ES (CVaR)",
    f"{currency}{var_summary['historical_es']*portfolio_value:,.0f}",
    f"{var_summary['historical_es']*100:.2f}%",
    delta_color="inverse",
)
k3.metric(
    "ML Market Regime",
    regime_res["current_regime"].split(" ")[0],
    f"{regime_res['current_probabilities'][regime_res['current_regime']]:.0f}% confidence",
)
k4.metric(
    "GARCH 5D Vol Forecast",
    f"{garch_res['forecasts']['5d']*100:.1f}%",
    f"LR: {garch_res['long_run_vol']*100:.1f}%",
)
k5.metric(
    "Max Drawdown",
    f"{perf['max_drawdown']*100:.1f}%",
    f"Beta: {perf['beta']:.2f}",
)
k6.metric(
    "Sharpe / Sortino",
    f"{perf['sharpe']:.2f} / {perf['sortino']:.2f}",
    f"Basel: {backtest_res['basel_zone']}",
)

# ── Main Tabs ─────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "AI Risk Brief & Overview",
        "VaR & Tail Risk",
        "Risk Attribution & Correlation",
        "GARCH Vol & Basel Backtest",
        "Crash & Stress Testing",
        "ML Regimes & Glossary",
    ]
)

# ── TAB 1: AI Brief & Overview ────────────────────────────────────────────────
with tab1:
    c_left, c_right = st.columns([1.45, 1.0])
    with c_left:
        st.markdown(brief["summary_markdown"])
    with c_right:
        st.subheader("Risk Desk Alerts")
        for flag in brief["flags"]:
            st.markdown(
                f"""<div class="flag-card flag-{flag['level']}">
                <strong>[{flag['level']}] {flag['title']}</strong><br/>
                <span style="font-size: 0.92rem;">{flag['detail']}</span>
                </div>""",
                unsafe_allow_html=True,
            )

    st.divider()
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.subheader("Cumulative Growth vs. Benchmark")
        port_growth = (1.0 + port_returns).cumprod() * portfolio_value
        bench_growth = (1.0 + bench_returns).cumprod() * portfolio_value
        fig_growth = go.Figure()
        fig_growth.add_trace(go.Scatter(x=port_growth.index, y=port_growth, name="Portfolio", line=dict(width=2.3, color="#2563eb")))
        fig_growth.add_trace(go.Scatter(x=bench_growth.index, y=bench_growth, name=benchmark_name, line=dict(width=1.8, color="#64748b", dash="dot")))
        fig_growth.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), yaxis_title=f"Value ({currency})", legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig_growth, width="stretch")

    with col_g2:
        st.subheader("Underwater Drawdown Chart")
        dd = dd_stats["drawdown"] * 100.0
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(x=dd.index, y=dd, fill="tozeroy", name="Drawdown (%)", line=dict(color="#dc2626", width=1.6), fillcolor="rgba(220,38,38,0.18)"))
        fig_dd.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Drawdown (%)")
        st.plotly_chart(fig_dd, width="stretch")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Annualized Return", f"{perf['ann_return']*100:.2f}%")
    m2.metric("Annualized Volatility", f"{perf['ann_vol']*100:.2f}%")
    m3.metric("Calmar Ratio", f"{perf['calmar']:.2f}")
    rec_text = f"{dd_stats['recovery_days']} days" if dd_stats["recovery_days"] is not None else "Not yet recovered"
    m4.metric("Max DD Recovery Time", rec_text)

# ── TAB 2: VaR & Tail Risk ────────────────────────────────────────────────────
with tab2:
    st.subheader(f"4-Method Value at Risk (VaR) & Expected Shortfall ({horizon_days}D, {conf_pct}%)")
    tbl = var_summary["table"].copy()
    tbl["VaR (%)"] = tbl["VaR (%)"].map(lambda x: f"{x*100:.2f}%")
    tbl["VaR Amount"] = tbl["VaR Amount"].map(lambda x: f"{currency}{x:,.0f}")
    tbl["Expected Shortfall (%)"] = tbl["Expected Shortfall (%)"].map(lambda x: f"{x*100:.2f}%" if pd.notna(x) else "—")
    tbl["ES Amount"] = tbl["ES Amount"].map(lambda x: f"{currency}{x:,.0f}" if pd.notna(x) else "—")
    st.dataframe(tbl, width="stretch", hide_index=True)

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        st.subheader("Portfolio Return Distribution & Tail Risk Cutoffs")
        ret_pct = port_returns * 100.0
        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(x=ret_pct, nbinsx=65, name="Daily Returns", marker_color="#3b82f6", opacity=0.75))
        var_1d = var_summary["historical_var"] / np.sqrt(horizon_days) * 100.0
        es_1d = var_summary["historical_es"] / np.sqrt(horizon_days) * 100.0
        cf_1d = var_summary["cornish_fisher_var"] / np.sqrt(horizon_days) * 100.0
        fig_dist.add_vline(x=-var_1d, line_dash="dash", line_color="#d97706", annotation_text=f"Hist VaR (-{var_1d:.2f}%)")
        fig_dist.add_vline(x=-cf_1d, line_dash="dot", line_color="#7c3aed", annotation_text=f"CF VaR (-{cf_1d:.2f}%)", annotation_position="top left")
        fig_dist.add_vline(x=-es_1d, line_dash="solid", line_color="#dc2626", annotation_text=f"ES/CVaR (-{es_1d:.2f}%)", annotation_position="bottom left")
        fig_dist.update_layout(height=380, margin=dict(l=10, r=10, t=25, b=10), xaxis_title="Daily Return (%)", yaxis_title="Frequency")
        st.plotly_chart(fig_dist, width="stretch")

    with c2:
        st.subheader(f"Monte Carlo Simulated P&L ({n_sims:,} Paths)")
        sim_pnl = var_summary["simulated_returns"] * portfolio_value
        fig_mc = go.Figure()
        fig_mc.add_trace(go.Histogram(x=sim_pnl, nbinsx=60, marker_color="#0ea5e9", opacity=0.8, name="Simulated P&L"))
        mc_var_amt = var_summary["monte_carlo_var"] * portfolio_value
        fig_mc.add_vline(x=-mc_var_amt, line_dash="dash", line_color="#dc2626", annotation_text=f"MC VaR (-{currency}{mc_var_amt:,.0f})")
        fig_mc.update_layout(height=380, margin=dict(l=10, r=10, t=25, b=10), xaxis_title=f"{horizon_days}D P&L ({currency})", yaxis_title="Paths")
        st.plotly_chart(fig_mc, width="stretch")

    s1, s2, s3 = st.columns(3)
    s1.metric("Return Skewness", f"{perf['skewness']:.2f}", "Negative = left crash tail")
    s2.metric("Excess Kurtosis (Fat Tails)", f"{perf['excess_kurtosis']:.2f}", "> 0 = fatter tails than Normal")
    s3.metric("Alpha vs. Benchmark", f"{perf['alpha']*100:+.2f}%", f"R²: {perf['r_squared']:.2f}")

# ── TAB 3: Risk Attribution & Correlation ─────────────────────────────────────
with tab3:
    c_attr1, c_attr2 = st.columns([1.2, 1.0])
    with c_attr1:
        st.subheader("Capital Weight vs. Component VaR Risk Contribution")
        fig_attr = go.Figure()
        fig_attr.add_trace(go.Bar(x=comp_var_df["Ticker"], y=comp_var_df["Weight (%)"], name="Capital Weight (%)", marker_color="#94a3b8"))
        fig_attr.add_trace(go.Bar(x=comp_var_df["Ticker"], y=comp_var_df["Risk Contribution (%)"], name="Component VaR Share (%)", marker_color="#2563eb"))
        fig_attr.update_layout(barmode="group", height=360, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Percentage (%)")
        st.plotly_chart(fig_attr, width="stretch")

    with c_attr2:
        st.subheader("Cross-Asset Correlation Heatmap")
        corr = asset_returns.corr()
        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig_corr.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_corr, width="stretch")

    st.subheader("Marginal & Component VaR Breakdown")
    disp_attr = comp_var_df.copy()
    disp_attr["Component VaR Amount"] = disp_attr["Component VaR Amount"].map(lambda x: f"{currency}{x:,.0f}")
    for col in ["Weight (%)", "Annual Vol (%)", "Marginal VaR (%)", "Component VaR (%)", "Risk Contribution (%)"]:
        disp_attr[col] = disp_attr[col].map(lambda x: f"{x:.2f}%")
    st.dataframe(disp_attr, width="stretch", hide_index=True)

    st.info(
        f"**Diversification Ratio = {perf['diversification_ratio']:.2f}x** "
        "(> 1.0x means combining your assets lowers overall portfolio volatility compared to holding them separately)."
    )

# ── TAB 4: GARCH Volatility & Basel Backtest ──────────────────────────────────
with tab4:
    st.subheader("Dynamic Volatility: GARCH(1,1) vs. EWMA vs. 20D Realized")
    roll_20 = port_returns.rolling(20).std(ddof=1) * np.sqrt(252) * 100.0
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Scatter(x=roll_20.index, y=roll_20, name="20D Realized Vol", line=dict(color="#94a3b8", width=1.2)))
    fig_vol.add_trace(go.Scatter(x=ewma_vol.index, y=ewma_vol * 100.0, name="EWMA (λ=0.94)", line=dict(color="#0ea5e9", width=1.6, dash="dot")))
    fig_vol.add_trace(go.Scatter(x=garch_res["conditional_vol"].index, y=garch_res["conditional_vol"] * 100.0, name="GARCH(1,1)", line=dict(color="#2563eb", width=2.2)))
    fig_vol.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Annualized Volatility (%)", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig_vol, width="stretch")

    g1, g2, g3, g4, g5 = st.columns(5)
    g1.metric("GARCH α (Shock)", f"{garch_res['alpha']:.3f}")
    g2.metric("GARCH β (Memory)", f"{garch_res['beta']:.3f}")
    g3.metric("Persistence (α+β)", f"{garch_res['persistence']:.3f}")
    g4.metric("1D / 5D Forecast", f"{garch_res['forecasts']['1d']*100:.1f}% / {garch_res['forecasts']['5d']*100:.1f}%")
    g5.metric("21D Forecast", f"{garch_res['forecasts']['21d']*100:.1f}%")

    st.divider()
    st.subheader(f"VaR Model Validation: Rolling Backtest & Kupiec POF Test ({conf_pct}% VaR)")
    bt_df = backtest_res["backtest_df"]
    exc = bt_df[bt_df["Exception"]]

    fig_bt = go.Figure()
    fig_bt.add_trace(go.Scatter(x=bt_df.index, y=bt_df["Return"] * 100.0, name="Actual Daily Return", line=dict(color="#64748b", width=1.0)))
    fig_bt.add_trace(go.Scatter(x=bt_df.index, y=-bt_df["VaR"] * 100.0, name=f"Rolling {conf_pct}% VaR Limit", line=dict(color="#2563eb", width=1.8)))
    fig_bt.add_trace(go.Scatter(x=exc.index, y=exc["Return"] * 100.0, mode="markers", name="VaR Exception (Breach)", marker=dict(color="#dc2626", size=7, symbol="x")))
    fig_bt.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Daily Return (%)", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig_bt, width="stretch")

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Basel Traffic Light", backtest_res["basel_zone"])
    b2.metric("Exceptions (Actual / Expected)", f"{backtest_res['n_exceptions']} / {backtest_res['expected_exceptions']:.1f}")
    b3.metric("Kupiec LR Statistic", f"{backtest_res['lr_pof']:.2f}")
    b4.metric("Kupiec p-value", f"{backtest_res['p_value']:.3f}", "Pass if p ≥ 0.05")
    st.caption(backtest_res["zone_description"])

# ── TAB 5: Crash & Stress Testing ─────────────────────────────────────────────
with tab5:
    st.subheader("Historical Crisis Replay")
    fig_stress = px.bar(
        stress_df,
        x="Scenario",
        y="Portfolio Impact (%)",
        color="Portfolio Impact (%)",
        color_continuous_scale="RdYlGn",
        text_auto=".1f",
    )
    fig_stress.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig_stress, width="stretch")

    disp_stress = stress_df.copy()
    disp_stress["Portfolio Impact (%)"] = disp_stress["Portfolio Impact (%)"].map(lambda x: f"{x:+.2f}%")
    disp_stress["P&L Impact"] = disp_stress["P&L Impact"].map(lambda x: f"{currency}{x:+,.0f}")
    disp_stress["Worst Day (%)"] = disp_stress["Worst Day (%)"].map(lambda x: f"{x:.2f}%")
    disp_stress["Max Drawdown (%)"] = disp_stress["Max Drawdown (%)"].map(lambda x: f"{x:.2f}%")
    st.dataframe(disp_stress, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Custom Hypothetical Shock Simulator (What-If Sliders)")
    sc1, sc2, sc3, sc4 = st.columns(4)
    eq_shock = sc1.slider("Broad Equities Shock (%)", -50.0, 20.0, -20.0, 1.0)
    tech_shock = sc2.slider("Tech / High-Beta Shock (%)", -60.0, 20.0, -30.0, 1.0)
    bond_shock = sc3.slider("Bonds / Treasuries Shock (%)", -30.0, 25.0, 5.0, 1.0)
    gold_shock = sc4.slider("Gold Shock (%)", -25.0, 30.0, 8.0, 1.0)

    custom_res = run_custom_shock(
        tickers, weights, portfolio_value, eq_shock, tech_shock, bond_shock, gold_shock
    )
    r1, r2, r3 = st.columns(3)
    r1.metric("Simulated Portfolio Impact", f"{custom_res['total_pct_impact']:+.2f}%")
    r2.metric("Projected P&L", f"{currency}{custom_res['total_pnl_impact']:+,.0f}")
    r3.metric("Post-Shock Portfolio Value", f"{currency}{custom_res['post_shock_value']:,.0f}")

    brk = custom_res["breakdown"].copy()
    brk["P&L Impact"] = brk["P&L Impact"].map(lambda x: f"{currency}{x:+,.0f}")
    for col in ["Weight (%)", "Applied Shock (%)", "Portfolio Impact (%)"]:
        brk[col] = brk[col].map(lambda x: f"{x:+.2f}%" if col != "Weight (%)" else f"{x:.1f}%")
    st.dataframe(brk, width="stretch", hide_index=True)

# ── TAB 6: ML Regime Detection & Glossary ─────────────────────────────────────
with tab6:
    st.subheader("ML Market Regime Timeline (Calm / Volatile / Crisis)")
    reg_series = regime_res["regime_series"]
    wealth_aligned = dd_stats["wealth"].reindex(reg_series.index) * portfolio_value

    fig_reg = go.Figure()
    for reg_name, color in REGIME_COLORS.items():
        mask = reg_series == reg_name
        if mask.any():
            fig_reg.add_trace(
                go.Scatter(
                    x=wealth_aligned.index[mask],
                    y=wealth_aligned[mask],
                    mode="markers",
                    name=reg_name,
                    marker=dict(color=color, size=4.5, opacity=0.85),
                )
            )
    fig_reg.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), yaxis_title=f"Portfolio Value ({currency})", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig_reg, width="stretch")

    rc1, rc2 = st.columns([1.3, 1.0])
    with rc1:
        st.subheader("Regime-Conditional Risk (Watch Correlation Breakdown)")
        rs = regime_res["regime_summary"].copy()
        for col in ["Days (%)", "Annual Vol (%)", "Daily 95% VaR (%)", "Daily 95% ES (%)"]:
            rs[col] = rs[col].map(lambda x: f"{x:.2f}%")
        rs["Avg Asset Corr"] = rs["Avg Asset Corr"].map(lambda x: f"{x:.2f}")
        rs["Regime Beta"] = rs["Regime Beta"].map(lambda x: f"{x:.2f}")
        st.dataframe(rs, width="stretch", hide_index=True)

    with rc2:
        st.subheader("Markov Regime Transition Probabilities (%)")
        fig_tr = px.imshow(
            regime_res["transition_matrix"],
            text_auto=".1f",
            color_continuous_scale="Blues",
            aspect="auto",
        )
        fig_tr.update_layout(height=270, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_tr, width="stretch")

    st.divider()
    with st.expander("Plain-English Financial Risk Glossary (Great for Interviews & Presentations)", expanded=True):
        st.markdown(
            """
            - **Value at Risk (VaR):** The maximum loss expected over a set time horizon at a given confidence level (e.g., 95% 1-day VaR = loss you should only exceed on 1 out of 20 trading days).
            - **Expected Shortfall (ES / CVaR):** The *average* loss on those worst-case days that go beyond VaR. Required by Basel III banking rules.
            - **Cornish-Fisher VaR:** An upgraded statistical VaR that adjusts for **Skewness** (lopsided crashes) and **Excess Kurtosis** ("Fat Tails" — extreme crashes happening more often than a normal bell curve predicts).
            - **Component VaR & Marginal VaR:** Breaks total portfolio risk down by individual stock so you can see hidden risk concentration.
            - **GARCH(1,1) Volatility:** A dynamic volatility model that reacts to recent market shocks ("volatility clustering") instead of assuming flat risk.
            - **Kupiec POF Backtest & Basel Traffic Light:** Tests whether a VaR model's historical failure rate matches its promise, grading it **Green / Yellow / Red**.
            - **ML Market Regime Detection:** Unsupervised machine learning that automatically classifies the market into *Calm*, *Volatile*, or *Crisis* states and exposes **Correlation Breakdown** (assets crashing together during panics).
            """
        )
