"""ML Market Regime Detection (3-State Volatility Regime Classifier + Markov Transitions)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

TRADING_DAYS = 252
REGIME_NAMES = {0: "Calm (Low-Vol)", 1: "Volatile (Transitional)", 2: "Crisis (High-Vol)"}
REGIME_COLORS = {
    "Calm (Low-Vol)": "#16a34a",
    "Volatile (Transitional)": "#d97706",
    "Crisis (High-Vol)": "#dc2626",
}


def detect_market_regimes(
    portfolio_returns: pd.Series,
    asset_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    window: int = 20,
    seed: int = 42,
) -> Dict[str, object]:
    """Detect Calm / Volatile / Crisis market regimes using a multi-feature GMM + Markov smoothing.

    Features:
    - 20-day rolling realized volatility
    - 20-day rolling downside semi-volatility
    - 20-day rolling return (momentum)
    """
    roll_vol = portfolio_returns.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS)
    neg_ret = portfolio_returns.clip(upper=0.0)
    roll_down = np.sqrt((neg_ret**2).rolling(window).mean()) * np.sqrt(TRADING_DAYS)
    roll_ret = portfolio_returns.rolling(window).mean() * TRADING_DAYS

    features = pd.DataFrame(
        {"vol": roll_vol, "down_vol": roll_down, "ret": roll_ret},
        index=portfolio_returns.index,
    ).dropna()

    scaler = StandardScaler()
    X = scaler.fit_transform(features.values)

    gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=seed, n_init=5)
    raw_states = gmm.fit_predict(X)
    probs = gmm.predict_proba(X)

    # Order states strictly from lowest average volatility -> highest average volatility
    state_vols = [features["vol"].values[raw_states == s].mean() for s in range(3)]
    order = np.argsort(state_vols)
    remap = {old: new for new, old in enumerate(order)}

    ordered_states = np.array([remap[s] for s in raw_states])
    ordered_probs = probs[:, order]

    # Temporal exponential smoothing of probabilities (prevents 1-day flicker like an HMM)
    smooth_probs = np.zeros_like(ordered_probs)
    smooth_probs[0] = ordered_probs[0]
    for t in range(1, len(ordered_probs)):
        smooth_probs[t] = 0.70 * smooth_probs[t - 1] + 0.30 * ordered_probs[t]
    smooth_states = np.argmax(smooth_probs, axis=1)

    regime_series = pd.Series(
        [REGIME_NAMES[s] for s in smooth_states],
        index=features.index,
        name="Regime",
    )

    # Empirical Markov transition matrix
    trans = np.zeros((3, 3))
    for t in range(len(smooth_states) - 1):
        trans[smooth_states[t], smooth_states[t + 1]] += 1.0
    row_sums = trans.sum(axis=1, keepdims=True)
    trans_probs = np.divide(trans, np.maximum(row_sums, 1.0))
    trans_df = pd.DataFrame(
        trans_probs * 100.0,
        index=[REGIME_NAMES[i] for i in range(3)],
        columns=[REGIME_NAMES[i] for i in range(3)],
    )

    # Regime-conditional risk statistics (shows Correlation Breakdown & VaR jump!)
    aligned_port = portfolio_returns.reindex(features.index)
    aligned_assets = asset_returns.reindex(features.index)
    aligned_bench = benchmark_returns.reindex(features.index)

    summary_rows = []
    for s in range(3):
        name = REGIME_NAMES[s]
        mask = smooth_states == s
        sub_p = aligned_port[mask]
        sub_a = aligned_assets[mask]
        sub_b = aligned_bench[mask]
        if len(sub_p) < 5:
            continue

        ann_vol = float(sub_p.std(ddof=1) * np.sqrt(TRADING_DAYS))
        var_95 = max(0.0, -float(np.percentile(sub_p, 5)))
        tail = sub_p[sub_p <= -var_95]
        es_95 = max(0.0, float(-tail.mean())) if len(tail) > 0 else var_95

        # Average pairwise asset correlation inside this regime
        corr_mat = sub_a.corr().values
        if corr_mat.shape[0] > 1:
            tri = corr_mat[np.triu_indices_from(corr_mat, k=1)]
            avg_corr = float(np.nanmean(tri))
        else:
            avg_corr = 1.0

        var_b = float(np.var(sub_b, ddof=1))
        beta = float(np.cov(sub_p, sub_b, ddof=1)[0, 1] / var_b) if var_b > 0 else 1.0

        summary_rows.append(
            {
                "Regime": name,
                "Days (%)": float(mask.mean() * 100.0),
                "Annual Vol (%)": ann_vol * 100.0,
                "Daily 95% VaR (%)": var_95 * 100.0,
                "Daily 95% ES (%)": es_95 * 100.0,
                "Avg Asset Corr": avg_corr,
                "Regime Beta": beta,
            }
        )

    current_state = int(smooth_states[-1])
    current_regime = REGIME_NAMES[current_state]
    current_probs = {
        REGIME_NAMES[i]: float(smooth_probs[-1, i] * 100.0) for i in range(3)
    }

    return {
        "regime_series": regime_series,
        "state_ids": pd.Series(smooth_states, index=features.index),
        "probabilities": pd.DataFrame(
            smooth_probs * 100.0,
            index=features.index,
            columns=[REGIME_NAMES[i] for i in range(3)],
        ),
        "current_regime": current_regime,
        "current_probabilities": current_probs,
        "transition_matrix": trans_df,
        "regime_summary": pd.DataFrame(summary_rows),
    }
