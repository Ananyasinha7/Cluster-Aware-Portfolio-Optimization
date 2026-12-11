"""
Rolling-Window Out-of-Sample Backtesting Engine.
Provides leakage-free rolling optimization, weight drift tracking,
turnover computation, transaction cost deduction, and comparative performance reporting.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from .metrics import (
    calculate_cluster_hhi,
    calculate_turnover,
    compute_full_performance_report,
)
from .optimization import (
    optimize_cluster_aware_max_sharpe,
    optimize_cluster_aware_min_variance,
    optimize_cluster_risk_parity,
    optimize_equal_weight,
    optimize_max_sharpe,
    optimize_minimum_variance,
)
from .returns_model import estimate_expected_returns_and_covariance


@dataclass
class BacktestResult:
    strategies: List[str]
    dates: pd.DatetimeIndex
    net_returns: pd.DataFrame
    gross_returns: pd.DataFrame
    cumulative_wealth: pd.DataFrame
    turnovers: pd.DataFrame
    transaction_costs: pd.DataFrame
    weights_history: Dict[str, List[np.ndarray]]
    metrics_summary: pd.DataFrame
    cluster_exposures: Dict[str, pd.DataFrame]


def run_rolling_backtest(
    returns_df: pd.DataFrame,
    cluster_labels: np.ndarray,
    train_window: int = 18,
    rebalance_step: int = 1,
    transaction_cost_bps: float = 30.0,
    max_fund_weight: float = 0.25,
    max_cluster_weight: float = 0.35,
    min_cluster_weight: float = 0.05,
    risk_free_rate: float = 0.06,
    periods_per_year: int = 12,
    selected_strategies: Optional[List[str]] = None
) -> BacktestResult:
    """
    Executes a leakage-free rolling-window backtest across historical periods.
    """
    if selected_strategies is None:
        selected_strategies = [
            "Equal Weight",
            "Minimum Variance",
            "Maximum Sharpe",
            "Cluster-Aware Min Variance",
            "Cluster-Aware Max Sharpe",
            "Cluster Risk Parity"
        ]

    T, N = returns_df.shape
    if train_window >= T:
        train_window = max(6, T // 2)

    eval_dates = returns_df.index[train_window:]
    cost_rate = transaction_cost_bps / 10000.0

    # Containers for results per strategy
    gross_dict = {strat: [] for strat in selected_strategies}
    net_dict = {strat: [] for strat in selected_strategies}
    turnover_dict = {strat: [] for strat in selected_strategies}
    cost_dict = {strat: [] for strat in selected_strategies}
    weights_hist = {strat: [] for strat in selected_strategies}
    prior_drifted_w = {strat: None for strat in selected_strategies}

    # Rolling evaluation loop
    for t in range(train_window, T):
        # In-sample window: ONLY historical data up to t (leakage-free)
        train_slice = returns_df.iloc[t - train_window : t]
        out_returns = returns_df.iloc[t].values

        # Estimate parameters using strictly past observations
        mu_t, cov_t = estimate_expected_returns_and_covariance(
            train_slice, method="ledoit_wolf", periods_per_year=periods_per_year
        )

        for strat in selected_strategies:
            # Solve optimization
            if strat == "Equal Weight":
                w_t = optimize_equal_weight(N)
            elif strat == "Minimum Variance":
                w_t = optimize_minimum_variance(cov_t, max_fund_weight=max_fund_weight)
            elif strat in ("Maximum Sharpe", "Max Sharpe"):
                w_t = optimize_max_sharpe(mu_t, cov_t, risk_free_rate=risk_free_rate, max_fund_weight=max_fund_weight)
            elif strat == "Cluster-Aware Min Variance":
                w_t = optimize_cluster_aware_min_variance(
                    cov_t, cluster_labels,
                    max_cluster_weight=max_cluster_weight,
                    min_cluster_weight=min_cluster_weight,
                    max_fund_weight=max_fund_weight
                )
            elif strat == "Cluster-Aware Max Sharpe":
                w_t = optimize_cluster_aware_max_sharpe(
                    mu_t, cov_t, cluster_labels,
                    risk_free_rate=risk_free_rate,
                    max_cluster_weight=max_cluster_weight,
                    min_cluster_weight=min_cluster_weight,
                    max_fund_weight=max_fund_weight
                )
            elif strat == "Cluster Risk Parity":
                w_t = optimize_cluster_risk_parity(cov_t, cluster_labels, max_fund_weight=max_fund_weight)
            else:
                w_t = optimize_equal_weight(N)

            # Turnover & Transaction Cost
            if prior_drifted_w[strat] is None:
                # Initial allocation
                to_val = 1.0
                t_cost = to_val * cost_rate
            else:
                to_val = calculate_turnover(w_t, prior_drifted_w[strat])
                t_cost = to_val * cost_rate

            gross_r = float(np.sum(w_t * out_returns))
            net_r = gross_r - t_cost

            gross_dict[strat].append(gross_r)
            net_dict[strat].append(net_r)
            turnover_dict[strat].append(to_val)
            cost_dict[strat].append(t_cost)
            weights_hist[strat].append(w_t)

            # Calculate drifted weights at the end of period t
            denom = float(np.sum(w_t * (1.0 + out_returns)))
            if denom > 1e-8:
                prior_drifted_w[strat] = (w_t * (1.0 + out_returns)) / denom
            else:
                prior_drifted_w[strat] = w_t

    # Convert to DataFrames
    gross_df = pd.DataFrame(gross_dict, index=eval_dates)
    net_df = pd.DataFrame(net_dict, index=eval_dates)
    turnover_df = pd.DataFrame(turnover_dict, index=eval_dates)
    cost_df = pd.DataFrame(cost_dict, index=eval_dates)

    # Cumulative wealth (start at 100.0)
    cum_wealth_df = (1.0 + net_df).cumprod() * 100.0
    start_row = pd.DataFrame({col: [100.0] for col in net_df.columns}, index=[returns_df.index[train_window - 1]])
    cum_wealth_df = pd.concat([start_row, cum_wealth_df])

    # Cluster exposure history per strategy
    unique_clusters = np.unique(cluster_labels)
    cluster_exposures = {}
    for strat in selected_strategies:
        c_records = []
        for w in weights_hist[strat]:
            c_weights = {f"Cluster {c}": float(np.sum(w[cluster_labels == c])) for c in unique_clusters}
            c_records.append(c_weights)
        cluster_exposures[strat] = pd.DataFrame(c_records, index=eval_dates)

    # Compute comprehensive performance summary
    summary_rows = {}
    for strat in selected_strategies:
        rep = compute_full_performance_report(
            net_df[strat].values,
            weights_history=weights_hist[strat],
            cluster_labels=cluster_labels,
            turnover_history=turnover_df[strat].values,
            transaction_cost_bps=transaction_cost_bps,
            risk_free_rate=risk_free_rate,
            periods_per_year=periods_per_year
        )
        summary_rows[strat] = {
            "CAGR": f"{rep['cagr']:.2%}",
            "Ann. Volatility": f"{rep['annualized_volatility']:.2%}",
            "Sharpe Ratio": f"{rep['sharpe_ratio']:.2f}",
            "Sortino Ratio": f"{rep['sortino_ratio']:.2f}",
            "Max Drawdown": f"{rep['max_drawdown']:.2%}",
            "Calmar Ratio": f"{rep['calmar_ratio']:.2f}",
            "Total Cost Drag": f"{rep['total_cost_drag']:.2%}",
            "Avg Turnover": f"{rep['avg_turnover']:.2%}",
            "Cluster HHI": f"{rep['cluster_hhi']:.3f}",
            "Effective Clusters": f"{rep['effective_clusters']:.2f}"
        }

    summary_df = pd.DataFrame(summary_rows).T

    return BacktestResult(
        strategies=selected_strategies,
        dates=eval_dates,
        net_returns=net_df,
        gross_returns=gross_df,
        cumulative_wealth=cum_wealth_df,
        turnovers=turnover_df,
        transaction_costs=cost_df,
        weights_history=weights_hist,
        metrics_summary=summary_df,
        cluster_exposures=cluster_exposures
    )
