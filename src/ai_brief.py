"""Executive Daily Risk Desk Brief generator (plain-English synthesis of all metrics)."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd


def generate_risk_brief(
    currency: str,
    portfolio_value: float,
    confidence: float,
    horizon_days: int,
    var_summary: Dict[str, object],
    perf: Dict[str, float],
    comp_var_df: pd.DataFrame,
    garch_res: Dict[str, object],
    backtest_res: Dict[str, object],
    stress_df: pd.DataFrame,
    regime_res: Dict[str, object],
) -> Dict[str, object]:
    """Synthesize all risk metrics into an executive morning risk memo + severity alerts."""
    conf_pct = int(round(confidence * 100))
    hist_var_amt = var_summary["historical_var"] * portfolio_value
    hist_es_amt = var_summary["historical_es"] * portfolio_value
    cf_var = var_summary["cornish_fisher_var"]
    param_var = var_summary["parametric_var"]
    fat_tail_gap = (cf_var - param_var) / max(param_var, 1e-6) * 100.0

    top_asset = comp_var_df.iloc[0]
    top_ticker = str(top_asset["Ticker"])
    top_weight = float(top_asset["Weight (%)"])
    top_risk_pct = float(top_asset["Risk Contribution (%)"])

    current_regime = str(regime_res["current_regime"])
    garch_cur = float(garch_res["current_vol"]) * 100.0
    garch_lr = float(garch_res["long_run_vol"]) * 100.0
    basel_zone = str(backtest_res["basel_zone"])

    worst_stress = stress_df.loc[stress_df["Portfolio Impact (%)"].idxmin()]
    worst_name = str(worst_stress["Scenario"])
    worst_pct = float(worst_stress["Portfolio Impact (%)"])
    worst_amt = float(worst_stress["P&L Impact"])

    # Determine overall risk rating & actionable flags
    flags: List[Dict[str, str]] = []

    if "Crisis" in current_regime:
        flags.append(
            {
                "level": "HIGH",
                "title": "Crisis Volatility Regime Detected",
                "detail": f"ML regime model places the market in {current_regime}. Expect wider daily swings and higher cross-asset correlations.",
            }
        )
    elif "Volatile" in current_regime:
        flags.append(
            {
                "level": "MEDIUM",
                "title": "Elevated Market Volatility",
                "detail": f"Current regime is {current_regime}; GARCH(1,1) spot volatility is {garch_cur:.1f}% vs. {garch_lr:.1f}% long-run average.",
            }
        )
    else:
        flags.append(
            {
                "level": "LOW",
                "title": "Calm Market Regime",
                "detail": f"ML regime detector classifies current conditions as {current_regime} (GARCH vol: {garch_cur:.1f}%).",
            }
        )

    if top_risk_pct > top_weight * 1.4 and top_risk_pct > 30.0:
        flags.append(
            {
                "level": "HIGH",
                "title": f"Risk Concentration in {top_ticker}",
                "detail": f"{top_ticker} is only {top_weight:.1f}% of capital, but drives {top_risk_pct:.1f}% of total Component VaR. Trimming or hedging this position would sharply reduce downside risk.",
            }
        )
    else:
        flags.append(
            {
                "level": "LOW",
                "title": "Balanced Risk Contribution",
                "detail": f"Top risk driver is {top_ticker} ({top_risk_pct:.1f}% of total risk vs. {top_weight:.1f}% capital weight).",
            }
        )

    if fat_tail_gap > 10.0 or perf["excess_kurtosis"] > 3.0:
        flags.append(
            {
                "level": "MEDIUM",
                "title": "Significant Fat-Tail Risk",
                "detail": f"Excess kurtosis is {perf['excess_kurtosis']:.2f} (skew: {perf['skewness']:.2f}). Cornish-Fisher VaR is {fat_tail_gap:+.1f}% vs. Normal VaR — standard bell-curve models underestimate crash losses.",
            }
        )

    if basel_zone != "Green":
        flags.append(
            {
                "level": "HIGH" if basel_zone == "Red" else "MEDIUM",
                "title": f"Basel Backtest Zone: {basel_zone}",
                "detail": f"Kupiec POF test recorded {backtest_res['n_exceptions']} exceptions vs. {backtest_res['expected_exceptions']:.1f} expected (p = {backtest_res['p_value']:.3f}). Consider switching to GARCH-scaled or Cornish-Fisher VaR.",
            }
        )
    else:
        flags.append(
            {
                "level": "LOW",
                "title": "VaR Model Validated (Basel Green Zone)",
                "detail": f"Backtest passed Kupiec POF test ({backtest_res['n_exceptions']} exceptions vs. {backtest_res['expected_exceptions']:.1f} expected, p = {backtest_res['p_value']:.3f}).",
            }
        )

    # Check correlation breakdown between Calm and Crisis regimes if available
    reg_df: pd.DataFrame = regime_res["regime_summary"]
    corr_note = ""
    if len(reg_df) >= 2:
        calm_rows = reg_df[reg_df["Regime"].str.contains("Calm")]
        crisis_rows = reg_df[reg_df["Regime"].str.contains("Crisis")]
        if not calm_rows.empty and not crisis_rows.empty:
            c_calm = float(calm_rows.iloc[0]["Avg Asset Corr"])
            c_crisis = float(crisis_rows.iloc[0]["Avg Asset Corr"])
            corr_note = (
                f" Notice how average cross-asset correlation shifts from **{c_calm:.2f}** in Calm markets "
                f"to **{c_crisis:.2f}** during Crisis periods (classic diversification breakdown)."
            )

    summary_markdown = f"""
### Executive Daily Risk Desk Brief

- **Headline Downside Exposure:** On a **{currency}{portfolio_value:,.0f}** portfolio, the **{horizon_days}-day {conf_pct}% Historical VaR** is **{currency}{hist_var_amt:,.0f}** ({var_summary['historical_var']*100:.2f}%). If a worst-{100-conf_pct}% tail event hits, the **Expected Shortfall (CVaR)** averages **{currency}{hist_es_amt:,.0f}** ({var_summary['historical_es']*100:.2f}%).
- **Market Regime & Volatility Outlook:** The ML Regime Detector currently classifies the market as **{current_regime}**. GARCH(1,1) forecasts **{garch_res['forecasts']['5d']*100:.1f}%** annualized volatility over the next 5 trading days (vs. **{garch_lr:.1f}%** long-run equilibrium).{corr_note}
- **Top Risk Driver (Attribution):** **{top_ticker}** accounts for **{top_risk_pct:.1f}%** of total portfolio risk while representing **{top_weight:.1f}%** of portfolio capital. Overall portfolio **Beta** is **{perf['beta']:.2f}** with a **Diversification Ratio** of **{perf['diversification_ratio']:.2f}x**.
- **Worst Historical Stress Test:** Under a **{worst_name}** scenario, this portfolio is projected to lose **{worst_pct:.1f}%** (**{currency}{abs(worst_amt):,.0f}**).
- **Model Governance (Basel Backtest):** The VaR model sits in the **Basel {basel_zone} Zone** (Kupiec POF p-value: **{backtest_res['p_value']:.3f}**).
""".strip()

    return {
        "summary_markdown": summary_markdown,
        "flags": flags,
    }
