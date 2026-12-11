"""
Unit Tests for Cluster-Aware Portfolio Optimization System.
"""

import unittest
import numpy as np
import pandas as pd

from src.metrics import (
    calculate_cagr,
    calculate_annualized_volatility,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_downside_deviation,
    calculate_max_drawdown,
    calculate_turnover,
    calculate_cluster_hhi,
    compute_full_performance_report,
)
from src.clustering import (
    preprocess_fund_data,
    compute_optimal_k_metrics,
    run_kmeans_clustering,
    run_hierarchical_clustering,
    assign_cluster_archetypes,
)
from src.returns_model import (
    build_aligned_return_panel,
    estimate_expected_returns_and_covariance,
)
from src.optimization import (
    optimize_equal_weight,
    optimize_minimum_variance,
    optimize_max_sharpe,
    optimize_cluster_aware_min_variance,
    optimize_cluster_aware_max_sharpe,
    optimize_cluster_risk_parity,
    generate_efficient_frontier,
)
from src.backtest import run_rolling_backtest


class TestPortfolioSystem(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        # Mock dataset with 12 funds across 3 clusters
        self.n_funds = 12
        self.k = 3
        self.cluster_labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
        
        self.mock_df = pd.DataFrame({
            "scheme_code": [1000 + i for i in range(self.n_funds)],
            "scheme_name": [f"Fund_{i}" for i in range(self.n_funds)],
            "amc": [f"AMC_{i % 3}" for i in range(self.n_funds)],
            "category_group_clean": ["Equity Scheme" if i < 4 else ("Debt Scheme" if i < 8 else "Hybrid Scheme") for i in range(self.n_funds)],
            "category": ["Growth" for _ in range(self.n_funds)],
            "nav": np.random.uniform(20, 200, self.n_funds),
            "aaum_cr_quarterly_avg": np.random.uniform(500, 10000, self.n_funds),
            "nav_obs_count": [1200] * self.n_funds,
            "fund_age_years": [5.0] * self.n_funds,
            "return_1m": np.random.normal(0.01, 0.03, self.n_funds),
            "return_3m": np.random.normal(0.03, 0.05, self.n_funds),
            "return_6m": np.random.normal(0.06, 0.08, self.n_funds),
            "return_1y": np.random.normal(0.12, 0.10, self.n_funds),
            "return_3y": np.random.normal(0.40, 0.20, self.n_funds),
            "return_5y": np.random.normal(0.80, 0.30, self.n_funds),
            "cagr_3y": [0.15, 0.14, 0.16, 0.13, 0.07, 0.08, 0.06, 0.07, 0.11, 0.12, 0.10, 0.11],
            "cagr_5y": [0.14] * self.n_funds,
            "volatility_1y": [0.16, 0.17, 0.15, 0.18, 0.03, 0.04, 0.03, 0.04, 0.09, 0.10, 0.08, 0.09],
            "volatility_3y": [0.16, 0.17, 0.15, 0.18, 0.03, 0.04, 0.03, 0.04, 0.09, 0.10, 0.08, 0.09],
            "downside_deviation_3y": [0.10] * self.n_funds,
            "max_drawdown_3y": [-0.15] * self.n_funds,
            "sharpe_ratio_3y": [0.6, 0.5, 0.7, 0.4, 0.8, 0.7, 0.6, 0.7, 0.6, 0.7, 0.5, 0.6],
            "sortino_ratio_3y": [0.9] * self.n_funds,
            "momentum_3m": [0.03] * self.n_funds,
            "momentum_6m": [0.06] * self.n_funds,
            "momentum_12m": [0.12] * self.n_funds,
            "cluster": self.cluster_labels
        })

    def test_metrics(self):
        # 12 months with constant 1% monthly return
        rets = np.full(12, 0.01)
        cagr = calculate_cagr(rets, periods_per_year=12)
        expected_cagr = (1.01 ** 12) - 1.0
        self.assertAlmostEqual(cagr, expected_cagr, places=5)

        # Volatility of constant returns should be zero
        vol = calculate_annualized_volatility(rets, periods_per_year=12)
        self.assertAlmostEqual(vol, 0.0, places=5)

        # Maximum drawdown
        drawdown_rets = np.array([0.10, -0.20, 0.05])
        mdd = calculate_max_drawdown(drawdown_rets)
        self.assertLess(mdd, 0.0)

        # Turnover
        w1 = np.array([0.5, 0.5])
        w2 = np.array([0.2, 0.8])
        to = calculate_turnover(w2, w1)
        self.assertAlmostEqual(to, 0.3, places=5)

        # HHI
        w = np.array([0.25, 0.25, 0.25, 0.25])
        clusters = np.array([0, 0, 1, 1])
        hhi_info = calculate_cluster_hhi(w, clusters)
        # Cluster 0 has 0.5, Cluster 1 has 0.5 => HHI = 0.5^2 + 0.5^2 = 0.5
        self.assertAlmostEqual(hhi_info["hhi"], 0.5, places=5)
        self.assertAlmostEqual(hhi_info["effective_clusters"], 2.0, places=5)

    def test_clustering_and_optimal_k(self):
        features = ["nav", "aaum_cr_quarterly_avg", "cagr_3y", "volatility_3y"]
        df_proc, Z, pcs, var_ratio, scaler = preprocess_fund_data(self.mock_df, features)
        self.assertEqual(Z.shape[0], self.n_funds)
        self.assertEqual(pcs.shape[1], 2)

        # Test optimal k metrics
        metrics = compute_optimal_k_metrics(Z, k_range=range(2, 4), sample_size=10)
        self.assertEqual(len(metrics["k"]), 2)
        self.assertTrue(all(val > 0 for val in metrics["inertia"]))

        # Test KMeans and Hierarchical
        km_labels = run_kmeans_clustering(Z, k=3)
        self.assertEqual(len(km_labels), self.n_funds)

        hier_labels, link = run_hierarchical_clustering(Z, k=3, micro_clusters=6)
        self.assertEqual(len(hier_labels), self.n_funds)

        archetypes = assign_cluster_archetypes(df_proc, km_labels)
        self.assertEqual(len(archetypes), len(np.unique(km_labels)))

    def test_returns_and_covariance(self):
        returns_panel = build_aligned_return_panel(self.mock_df, n_periods=24, periods_per_year=12)
        self.assertEqual(returns_panel.shape, (24, self.n_funds))

        mu, sigma = estimate_expected_returns_and_covariance(returns_panel, method="ledoit_wolf")
        self.assertEqual(len(mu), self.n_funds)
        self.assertEqual(sigma.shape, (self.n_funds, self.n_funds))

        # Check positive semi-definiteness: all eigenvalues >= 0
        eigenvalues = np.linalg.eigvalsh(sigma)
        self.assertTrue(np.all(eigenvalues > 0))

    def test_optimizers(self):
        returns_panel = build_aligned_return_panel(self.mock_df, n_periods=24, periods_per_year=12)
        mu, sigma = estimate_expected_returns_and_covariance(returns_panel)

        # 1. Equal weight
        w_ew = optimize_equal_weight(self.n_funds)
        self.assertAlmostEqual(np.sum(w_ew), 1.0, places=5)
        self.assertEqual(len(w_ew), self.n_funds)

        # 2. Min Variance
        w_mv = optimize_minimum_variance(sigma, max_fund_weight=0.30)
        self.assertAlmostEqual(np.sum(w_mv), 1.0, places=4)
        self.assertTrue(np.all(w_mv <= 0.3001))
        self.assertTrue(np.all(w_mv >= -1e-6))

        # 3. Max Sharpe
        w_ms = optimize_max_sharpe(mu, sigma, risk_free_rate=0.06, max_fund_weight=0.30)
        self.assertAlmostEqual(np.sum(w_ms), 1.0, places=4)
        self.assertTrue(np.all(w_ms <= 0.3001))

        # 4. Cluster-Aware Min Variance
        max_c = 0.45
        w_ca_mv = optimize_cluster_aware_min_variance(
            sigma, self.cluster_labels, max_cluster_weight=max_c, max_fund_weight=0.30
        )
        self.assertAlmostEqual(np.sum(w_ca_mv), 1.0, places=4)
        for c in np.unique(self.cluster_labels):
            c_weight = np.sum(w_ca_mv[self.cluster_labels == c])
            self.assertLessEqual(c_weight, max_c + 0.01)

        # 5. Cluster-Aware Max Sharpe
        w_ca_ms = optimize_cluster_aware_max_sharpe(
            mu, sigma, self.cluster_labels, risk_free_rate=0.06,
            max_cluster_weight=max_c, max_fund_weight=0.30
        )
        self.assertAlmostEqual(np.sum(w_ca_ms), 1.0, places=4)
        for c in np.unique(self.cluster_labels):
            c_weight = np.sum(w_ca_ms[self.cluster_labels == c])
            self.assertLessEqual(c_weight, max_c + 0.01)

        # 6. Cluster Risk Parity
        w_crp = optimize_cluster_risk_parity(sigma, self.cluster_labels, max_fund_weight=0.30)
        self.assertAlmostEqual(np.sum(w_crp), 1.0, places=4)

        # 7. Efficient Frontier
        ef = generate_efficient_frontier(mu, sigma, self.cluster_labels, max_cluster_weight=max_c, n_points=5)
        self.assertTrue(len(ef["unconstrained_vol"]) > 0)
        self.assertTrue(len(ef["random_vol"]) > 0)

    def test_rolling_backtest(self):
        returns_panel = build_aligned_return_panel(self.mock_df, n_periods=24, periods_per_year=12)
        res = run_rolling_backtest(
            returns_panel,
            self.cluster_labels,
            train_window=12,
            transaction_cost_bps=25.0,
            max_fund_weight=0.30,
            max_cluster_weight=0.45
        )
        self.assertIsInstance(res.metrics_summary, pd.DataFrame)
        self.assertEqual(len(res.dates), 12)
        self.assertTrue("CAGR" in res.metrics_summary.columns)
        self.assertTrue("Sharpe Ratio" in res.metrics_summary.columns)
        self.assertTrue("Cluster HHI" in res.metrics_summary.columns)


if __name__ == "__main__":
    unittest.main()
