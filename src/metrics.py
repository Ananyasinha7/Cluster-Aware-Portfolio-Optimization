"""
Performance and Risk Metrics Module for Portfolio Analytics.
Computes CAGR, Volatility, Sharpe, Sortino, Downside Deviation,
Maximum Drawdown, Calmar Ratio, Turnover, and Cluster Concentration (HHI).
"""

from typing import Dict, Union
import numpy as np
import pandas as pd


def calculate_cumulative_wealth(returns: Union[np.ndarray, pd.Series], initial_value: float = 1.0) -> np.ndarray:
    """Calculate cumulative wealth trajectory from periodic returns."""
    rets = np.asarray(returns, dtype=float)
    wealth = np.empty(len(rets) + 1, dtype=float)
    wealth[0] = initial_value
    for t in range(len(rets)):
        wealth[t + 1] = wealth[t] * (1.0 + rets[t])
    return wealth


def calculate_cagr(returns: Union[np.ndarray, pd.Series], periods_per_year: int = 12) -> float:
    """
    Calculate Compound Annual Growth Rate (CAGR).
    CAGR = (Product(1 + r_t))^(periods_per_year / T) - 1
    """
    rets = np.asarray(returns, dtype=float)
    if len(rets) == 0:
        return 0.0
    cum_factor = np.prod(1.0 + rets)
    if cum_factor <= 0:
        return -1.0
    n_years = len(rets) / float(periods_per_year)
    if n_years <= 0:
        return 0.0
    return float(cum_factor ** (1.0 / n_years) - 1.0)


def calculate_annualized_volatility(returns: Union[np.ndarray, pd.Series], periods_per_year: int = 12) -> float:
    """Annualized standard deviation of returns."""
    rets = np.asarray(returns, dtype=float)
    if len(rets) < 2:
        return 0.0
    return float(np.std(rets, ddof=1) * np.sqrt(periods_per_year))


def calculate_downside_deviation(
    returns: Union[np.ndarray, pd.Series],
    mar_annual: float = 0.06,
    periods_per_year: int = 12
) -> float:
    """
    Annualized downside deviation relative to Minimum Acceptable Return (MAR).
    """
    rets = np.asarray(returns, dtype=float)
    if len(rets) == 0:
        return 0.0
    mar_period = (1.0 + mar_annual) ** (1.0 / periods_per_year) - 1.0
    underperform = np.minimum(0.0, rets - mar_period)
    downside_var = np.mean(underperform ** 2)
    return float(np.sqrt(downside_var) * np.sqrt(periods_per_year))


def calculate_sharpe_ratio(
    returns: Union[np.ndarray, pd.Series],
    risk_free_rate: float = 0.06,
    periods_per_year: int = 12
) -> float:
    """Annualized Sharpe ratio = (CAGR - Rf) / Annualized Volatility."""
    cagr = calculate_cagr(returns, periods_per_year)
    vol = calculate_annualized_volatility(returns, periods_per_year)
    if vol < 1e-8:
        return 0.0
    return float((cagr - risk_free_rate) / vol)


def calculate_sortino_ratio(
    returns: Union[np.ndarray, pd.Series],
    risk_free_rate: float = 0.06,
    periods_per_year: int = 12
) -> float:
    """Annualized Sortino ratio = (CAGR - Rf) / Downside Deviation."""
    cagr = calculate_cagr(returns, periods_per_year)
    down_dev = calculate_downside_deviation(returns, mar_annual=risk_free_rate, periods_per_year=periods_per_year)
    if down_dev < 1e-8:
        return 0.0
    return float((cagr - risk_free_rate) / down_dev)


def calculate_max_drawdown(returns: Union[np.ndarray, pd.Series]) -> float:
    """
    Maximum peak-to-trough drawdown of cumulative wealth.
    Returns a negative float (e.g. -0.15 for 15% drawdown).
    """
    rets = np.asarray(returns, dtype=float)
    if len(rets) == 0:
        return 0.0
    wealth = calculate_cumulative_wealth(rets)
    running_max = np.maximum.accumulate(wealth)
    drawdowns = (wealth - running_max) / running_max
    return float(np.min(drawdowns))


def calculate_calmar_ratio(
    returns: Union[np.ndarray, pd.Series],
    periods_per_year: int = 12
) -> float:
    """Calmar ratio = CAGR / |Maximum Drawdown|."""
    cagr = calculate_cagr(returns, periods_per_year)
    mdd = calculate_max_drawdown(returns)
    if abs(mdd) < 1e-8:
        return 0.0
    return float(cagr / abs(mdd))


def calculate_var_cvar(returns: Union[np.ndarray, pd.Series], alpha: float = 0.05) -> Dict[str, float]:
    """Value-at-Risk (VaR) and Conditional Value-at-Risk (CVaR) at significance alpha."""
    rets = np.asarray(returns, dtype=float)
    if len(rets) == 0:
        return {"var_95": 0.0, "cvar_95": 0.0}
    var = -np.percentile(rets, alpha * 100)
    tail_losses = rets[rets <= -var]
    cvar = -np.mean(tail_losses) if len(tail_losses) > 0 else var
    return {"var_95": float(var), "cvar_95": float(cvar)}


def calculate_turnover(
    target_weights: np.ndarray,
    prior_drifted_weights: np.ndarray
) -> float:
    """
    Portfolio turnover: 0.5 * sum(|w_target - w_prior_drifted|).
    Bounded in [0, 1].
    """
    w_t = np.asarray(target_weights, dtype=float)
    w_prior = np.asarray(prior_drifted_weights, dtype=float)
    if len(w_t) != len(w_prior):
        raise ValueError("Weight vector dimensions do not match.")
    return float(0.5 * np.sum(np.abs(w_t - w_prior)))


def calculate_cluster_hhi(weights: np.ndarray, cluster_labels: np.ndarray) -> Dict[str, float]:
    """
    Calculate cluster concentration using Herfindahl-Hirschman Index (HHI).
    Cluster weight W_c = sum_{i in c} w_i.
    HHI = sum_c (W_c)^2.
    Effective number of clusters = 1 / HHI.
    """
    w = np.asarray(weights, dtype=float)
    clusters = np.asarray(cluster_labels)
    unique_clusters = np.unique(clusters)
    cluster_weights = {}
    for c in unique_clusters:
        cluster_weights[c] = float(np.sum(w[clusters == c]))
    
    hhi = float(sum(cw ** 2 for cw in cluster_weights.values()))
    eff_n = float(1.0 / hhi) if hhi > 1e-8 else 0.0
    return {
        "cluster_weights": cluster_weights,
        "hhi": hhi,
        "effective_clusters": eff_n
    }


def compute_full_performance_report(
    returns: Union[np.ndarray, pd.Series],
    weights_history: Union[list, np.ndarray] = None,
    cluster_labels: np.ndarray = None,
    turnover_history: Union[list, np.ndarray] = None,
    transaction_cost_bps: float = 30.0,
    risk_free_rate: float = 0.06,
    periods_per_year: int = 12
) -> Dict[str, Union[float, dict]]:
    """
    Consolidated performance and risk analytics report.
    """
    rets = np.asarray(returns, dtype=float)
    cagr = calculate_cagr(rets, periods_per_year)
    ann_vol = calculate_annualized_volatility(rets, periods_per_year)
    down_dev = calculate_downside_deviation(rets, mar_annual=risk_free_rate, periods_per_year=periods_per_year)
    sharpe = calculate_sharpe_ratio(rets, risk_free_rate, periods_per_year)
    sortino = calculate_sortino_ratio(rets, risk_free_rate, periods_per_year)
    mdd = calculate_max_drawdown(rets)
    calmar = calculate_calmar_ratio(rets, periods_per_year)
    cum_return = float(np.prod(1.0 + rets) - 1.0) if len(rets) > 0 else 0.0
    var_metrics = calculate_var_cvar(rets, alpha=0.05)

    avg_turnover = 0.0
    total_cost_drag = 0.0
    if turnover_history is not None and len(turnover_history) > 0:
        avg_turnover = float(np.mean(turnover_history))
        total_cost_drag = float(np.sum(turnover_history) * (transaction_cost_bps / 10000.0))

    avg_hhi = 0.0
    avg_eff_clusters = 0.0
    if weights_history is not None and cluster_labels is not None and len(weights_history) > 0:
        hhis = [calculate_cluster_hhi(w, cluster_labels)["hhi"] for w in weights_history]
        avg_hhi = float(np.mean(hhis))
        avg_eff_clusters = float(1.0 / avg_hhi) if avg_hhi > 0 else 0.0

    return {
        "cumulative_return": cum_return,
        "cagr": cagr,
        "annualized_volatility": ann_vol,
        "downside_deviation": down_dev,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": mdd,
        "calmar_ratio": calmar,
        "var_95": var_metrics["var_95"],
        "cvar_95": var_metrics["cvar_95"],
        "avg_turnover": avg_turnover,
        "total_cost_drag": total_cost_drag,
        "cluster_hhi": avg_hhi,
        "effective_clusters": avg_eff_clusters,
    }
