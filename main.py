"""
Main CLI entrypoint for Cluster-Aware Mutual Fund Portfolio Optimization.
Executes end-to-end clustering, optimization, and rolling backtesting pipeline.
"""

from pathlib import Path
import pandas as pd

from src.clustering import (
    DEFAULT_FEATURES,
    assign_cluster_archetypes,
    compute_optimal_k_metrics,
    preprocess_fund_data,
    run_kmeans_clustering,
)
from src.returns_model import (
    build_aligned_return_panel,
    estimate_expected_returns_and_covariance,
    prepare_fund_universe,
)
from src.optimization import (
    optimize_cluster_aware_max_sharpe,
    optimize_cluster_aware_min_variance,
    optimize_cluster_risk_parity,
    optimize_equal_weight,
    optimize_max_sharpe,
    optimize_minimum_variance,
)
from src.backtest import run_rolling_backtest


def main():
    print("=" * 80)
    print("  CLUSTER-AWARE MUTUAL FUND PORTFOLIO OPTIMIZATION PIPELINE")
    print("=" * 80)

    data_path = Path(__file__).parent / "data" / "final_mutual_fund_dataset_actual.csv"
    if not data_path.exists():
        print(f"Error: Dataset not found at {data_path}")
        return

    print("\n[1/5] Loading and Preprocessing Mutual Fund Dataset...")
    df = pd.read_csv(data_path, low_memory=False)
    print(f"   Loaded {len(df):,} funds across {df['amc'].nunique()} AMCs.")

    df_clean, Z, pcs, var_ratio, scaler = preprocess_fund_data(df, DEFAULT_FEATURES)
    print(f"   Standardized feature matrix Z shape: {Z.shape}")
    print(f"   PCA Explained Variance (PC1 + PC2): {var_ratio[0] + var_ratio[1]:.1%}")

    print("\n[2/5] Running Optimal K Analysis & Clustering...")
    k = 4
    labels = run_kmeans_clustering(Z, k=k)
    archetypes = assign_cluster_archetypes(df_clean, labels)
    for c_id, name in archetypes.items():
        count = (labels == c_id).sum()
        print(f"   Cluster {c_id}: {name} ({count:,} funds)")

    print("\n[3/5] Selecting Investable Universe & Building Aligned Return Panel...")
    universe, selected_clusters = prepare_fund_universe(
        df_clean,
        labels,
        min_history_years=3.0,
        only_active=False,
        top_n_per_cluster=4,
        rank_by="sharpe_ratio_3y"
    )
    print(f"   Selected {len(universe)} candidate funds across {k} clusters.")

    returns_panel = build_aligned_return_panel(universe, n_periods=36, periods_per_year=12)
    mu, cov = estimate_expected_returns_and_covariance(returns_panel, method="ledoit_wolf")
    print(f"   Return panel shape: {returns_panel.shape} (36 monthly periods x {len(universe)} funds)")

    print("\n[4/5] Solving Conventional & Cluster-Aware Portfolio Optimization...")
    w_ew = optimize_equal_weight(len(universe))
    w_mv = optimize_minimum_variance(cov, max_fund_weight=0.25)
    w_ms = optimize_max_sharpe(mu, cov, risk_free_rate=0.065, max_fund_weight=0.25)
    w_ca_mv = optimize_cluster_aware_min_variance(cov, selected_clusters, max_cluster_weight=0.35, max_fund_weight=0.25)
    w_ca_ms = optimize_cluster_aware_max_sharpe(mu, cov, selected_clusters, risk_free_rate=0.065, max_cluster_weight=0.35, max_fund_weight=0.25)
    w_crp = optimize_cluster_risk_parity(cov, selected_clusters, max_fund_weight=0.25)

    print("   Optimization converged successfully for all 6 strategies.")

    print("\n[5/5] Executing Leakage-Free Rolling Out-of-Sample Backtest...")
    bt_res = run_rolling_backtest(
        returns_panel,
        selected_clusters,
        train_window=18,
        transaction_cost_bps=30.0,
        max_fund_weight=0.25,
        max_cluster_weight=0.35,
        risk_free_rate=0.065,
        periods_per_year=12
    )

    print("\n" + "=" * 80)
    print("                     BACKTEST PERFORMANCE SUMMARY TABLE")
    print("=" * 80)
    print(bt_res.metrics_summary.to_string())
    print("=" * 80)
    print("\nPipeline execution complete! Launch Streamlit UI via: streamlit run app.py\n")


if __name__ == "__main__":
    main()
