"""
Cluster-Aware Portfolio Optimization Package for Indian Mutual Funds.
"""

from .metrics import (
    calculate_cagr,
    calculate_annualized_volatility,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_downside_deviation,
    calculate_max_drawdown,
    calculate_calmar_ratio,
    calculate_turnover,
    calculate_cluster_hhi,
    compute_full_performance_report,
)
from .clustering import (
    preprocess_fund_data,
    compute_optimal_k_metrics,
    run_kmeans_clustering,
    run_hierarchical_clustering,
    assign_cluster_archetypes,
)
from .returns_model import (
    prepare_fund_universe,
    build_aligned_return_panel,
    estimate_expected_returns_and_covariance,
)
from .optimization import (
    optimize_equal_weight,
    optimize_minimum_variance,
    optimize_max_sharpe,
    optimize_cluster_aware_min_variance,
    optimize_cluster_aware_max_sharpe,
    optimize_cluster_risk_parity,
    generate_efficient_frontier,
)
from .backtest import (
    run_rolling_backtest,
    BacktestResult,
)

__all__ = [
    "calculate_cagr",
    "calculate_annualized_volatility",
    "calculate_sharpe_ratio",
    "calculate_sortino_ratio",
    "calculate_downside_deviation",
    "calculate_max_drawdown",
    "calculate_calmar_ratio",
    "calculate_turnover",
    "calculate_cluster_hhi",
    "compute_full_performance_report",
    "preprocess_fund_data",
    "compute_optimal_k_metrics",
    "run_kmeans_clustering",
    "run_hierarchical_clustering",
    "assign_cluster_archetypes",
    "prepare_fund_universe",
    "build_aligned_return_panel",
    "estimate_expected_returns_and_covariance",
    "optimize_equal_weight",
    "optimize_minimum_variance",
    "optimize_max_sharpe",
    "optimize_cluster_aware_min_variance",
    "optimize_cluster_aware_max_sharpe",
    "optimize_cluster_risk_parity",
    "generate_efficient_frontier",
    "run_rolling_backtest",
    "BacktestResult",
]
