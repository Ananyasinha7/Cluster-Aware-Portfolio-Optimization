"""
Portfolio Optimization Module.
Implements:
1. Equal Weight (1/N)
2. Global Minimum Variance (Conventional)
3. Maximum Sharpe Ratio / Tangency Portfolio (Markowitz)
4. Cluster-Aware Minimum Variance (with cluster exposure caps)
5. Cluster-Aware Maximum Sharpe
6. Two-Tier Cluster Risk Parity (HRP-inspired)
7. Efficient Frontier generation with random simulation cloud
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize


def optimize_equal_weight(n_assets: int) -> np.ndarray:
    """Equal Weight allocation: 1 / N."""
    if n_assets <= 0:
        return np.array([])
    return np.ones(n_assets) / float(n_assets)


def optimize_minimum_variance(
    cov_matrix: np.ndarray,
    max_fund_weight: float = 0.25,
    min_fund_weight: float = 0.0
) -> np.ndarray:
    """
    Global Minimum Variance Portfolio:
      min_w w^T Sigma w
      s.t. sum(w) = 1, min_w <= w_i <= max_w
    """
    n = cov_matrix.shape[0]
    w0 = np.ones(n) / n
    bounds = [(min_fund_weight, max_fund_weight) for _ in range(n)]
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def objective(w):
        return float(w.T @ cov_matrix @ w)

    def jacobian(w):
        return 2.0 * cov_matrix @ w

    res = minimize(
        objective, w0, method="SLSQP", jac=jacobian,
        bounds=bounds, constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 500}
    )
    if res.success:
        w = np.clip(res.x, 0, 1)
        return w / np.sum(w)
    return w0


def optimize_max_sharpe(
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    risk_free_rate: float = 0.06,
    max_fund_weight: float = 0.25,
    min_fund_weight: float = 0.0
) -> np.ndarray:
    """
    Maximum Sharpe Ratio Portfolio:
      max_w (w^T mu - Rf) / sqrt(w^T Sigma w)
    """
    n = len(mu)
    w0 = np.ones(n) / n
    bounds = [(min_fund_weight, max_fund_weight) for _ in range(n)]
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def neg_sharpe(w):
        port_return = float(np.sum(w * mu))
        port_vol = float(np.sqrt(np.maximum(1e-8, w.T @ cov_matrix @ w)))
        return -(port_return - risk_free_rate) / port_vol

    res = minimize(
        neg_sharpe, w0, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 500}
    )
    if res.success:
        w = np.clip(res.x, 0, 1)
        return w / np.sum(w)
    return w0


def optimize_cluster_aware_min_variance(
    cov_matrix: np.ndarray,
    cluster_labels: np.ndarray,
    max_cluster_weight: float = 0.35,
    min_cluster_weight: float = 0.05,
    max_fund_weight: float = 0.20,
    min_fund_weight: float = 0.0
) -> np.ndarray:
    """
    Cluster-Aware Minimum Variance Portfolio:
      min_w w^T Sigma w
      s.t. sum(w) = 1
           min_w <= w_i <= max_w
           min_cluster <= sum_{i in c} w_i <= max_cluster  for all c
    """
    n = cov_matrix.shape[0]
    clusters = np.asarray(cluster_labels)
    unique_clusters = np.unique(clusters)
    w0 = np.ones(n) / n
    bounds = [(min_fund_weight, max_fund_weight) for _ in range(n)]
    
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    # Validate feasibility of min cluster weight
    k = len(unique_clusters)
    actual_min_c = min_cluster_weight if (min_cluster_weight * k) <= 0.95 else 0.0

    for c in unique_clusters:
        mask = (clusters == c)
        # Upper bound: sum_{i in c} w_i <= max_cluster  =>  max_cluster - sum >= 0
        constraints.append({
            "type": "ineq",
            "fun": lambda w, m=mask: max_cluster_weight - float(np.sum(w[m]))
        })
        # Lower bound: sum_{i in c} w_i >= min_cluster  =>  sum - min_cluster >= 0
        if actual_min_c > 0:
            constraints.append({
                "type": "ineq",
                "fun": lambda w, m=mask: float(np.sum(w[m])) - actual_min_c
            })

    def objective(w):
        return float(w.T @ cov_matrix @ w)

    def jacobian(w):
        return 2.0 * cov_matrix @ w

    res = minimize(
        objective, w0, method="SLSQP", jac=jacobian,
        bounds=bounds, constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 500}
    )
    if res.success:
        w = np.clip(res.x, 0, 1)
        return w / np.sum(w)
    
    # Fallback to unconstrained min-variance if cluster constraint was infeasible
    return optimize_minimum_variance(cov_matrix, max_fund_weight=max_fund_weight)


def optimize_cluster_aware_max_sharpe(
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    cluster_labels: np.ndarray,
    risk_free_rate: float = 0.06,
    max_cluster_weight: float = 0.35,
    min_cluster_weight: float = 0.05,
    max_fund_weight: float = 0.20,
    min_fund_weight: float = 0.0
) -> np.ndarray:
    """
    Cluster-Aware Maximum Sharpe Ratio Portfolio:
      max_w (w^T mu - Rf) / sqrt(w^T Sigma w)
      s.t. sum(w) = 1
           min_w <= w_i <= max_w
           min_cluster <= sum_{i in c} w_i <= max_cluster  for all c
    """
    n = len(mu)
    clusters = np.asarray(cluster_labels)
    unique_clusters = np.unique(clusters)
    w0 = np.ones(n) / n
    bounds = [(min_fund_weight, max_fund_weight) for _ in range(n)]
    
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    k = len(unique_clusters)
    actual_min_c = min_cluster_weight if (min_cluster_weight * k) <= 0.95 else 0.0

    for c in unique_clusters:
        mask = (clusters == c)
        constraints.append({
            "type": "ineq",
            "fun": lambda w, m=mask: max_cluster_weight - float(np.sum(w[m]))
        })
        if actual_min_c > 0:
            constraints.append({
                "type": "ineq",
                "fun": lambda w, m=mask: float(np.sum(w[m])) - actual_min_c
            })

    def neg_sharpe(w):
        port_return = float(np.sum(w * mu))
        port_vol = float(np.sqrt(np.maximum(1e-8, w.T @ cov_matrix @ w)))
        return -(port_return - risk_free_rate) / port_vol

    res = minimize(
        neg_sharpe, w0, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 500}
    )
    if res.success:
        w = np.clip(res.x, 0, 1)
        return w / np.sum(w)
    
    # Fallback to unconstrained max Sharpe if infeasible
    return optimize_max_sharpe(mu, cov_matrix, risk_free_rate, max_fund_weight)


def optimize_cluster_risk_parity(
    cov_matrix: np.ndarray,
    cluster_labels: np.ndarray,
    max_fund_weight: float = 0.25
) -> np.ndarray:
    """
    Two-Tier Cluster Risk Parity Allocation:
    1. Allocate capital across clusters inversely proportional to cluster-level volatility:
       W_c = (1 / sigma_c) / sum_j (1 / sigma_j)
    2. Within each cluster, allocate capital inversely proportional to individual fund volatilities.
    """
    n = cov_matrix.shape[0]
    clusters = np.asarray(cluster_labels)
    unique_clusters = np.unique(clusters)
    vols = np.sqrt(np.maximum(1e-8, np.diag(cov_matrix)))

    # Compute cluster volatility as average volatility of constituent assets
    cluster_vols = {}
    for c in unique_clusters:
        c_vols = vols[clusters == c]
        cluster_vols[c] = float(np.mean(c_vols)) if len(c_vols) > 0 else 0.10

    # Inverse volatility weights across clusters
    inv_c_vols = {c: 1.0 / v for c, v in cluster_vols.items()}
    sum_inv_c = sum(inv_c_vols.values())
    W_cluster = {c: inv_c_vols[c] / sum_inv_c for c in unique_clusters}

    weights = np.zeros(n)
    for c in unique_clusters:
        idx = np.where(clusters == c)[0]
        intra_inv_vols = 1.0 / vols[idx]
        intra_weights = intra_inv_vols / np.sum(intra_inv_vols)
        weights[idx] = intra_weights * W_cluster[c]

    # Clip at max_fund_weight and re-normalize
    weights = np.clip(weights, 0, max_fund_weight)
    return weights / np.sum(weights)


def generate_efficient_frontier(
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    cluster_labels: Optional[np.ndarray] = None,
    max_cluster_weight: float = 0.35,
    max_fund_weight: float = 0.25,
    n_points: int = 25,
    n_random_portfolios: int = 500
) -> Dict[str, np.ndarray]:
    """
    Computes points along the unconstrained and cluster-aware Efficient Frontiers,
    along with Monte Carlo simulated portfolios for comparison.
    """
    n = len(mu)
    min_ret = float(np.min(mu))
    max_ret = float(np.max(mu))
    target_returns = np.linspace(min_ret * 0.95, max_ret * 0.95, n_points)

    unconstrained_vols = []
    unconstrained_rets = []
    
    cluster_vols = []
    cluster_rets = []

    bounds = [(0.0, max_fund_weight) for _ in range(n)]

    for tr in target_returns:
        # 1. Unconstrained Frontier Point
        cons_base = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, target=tr: np.sum(w * mu) - target}
        ]
        res = minimize(
            lambda w: float(w.T @ cov_matrix @ w),
            np.ones(n) / n, method="SLSQP", bounds=bounds, constraints=cons_base
        )
        if res.success:
            w = res.x / np.sum(res.x)
            v = np.sqrt(max(1e-8, w.T @ cov_matrix @ w))
            unconstrained_vols.append(float(v))
            unconstrained_rets.append(float(np.sum(w * mu)))

        # 2. Cluster-Aware Frontier Point
        if cluster_labels is not None:
            cons_clust = list(cons_base)
            for c in np.unique(cluster_labels):
                m = (cluster_labels == c)
                cons_clust.append({
                    "type": "ineq",
                    "fun": lambda w, mask=m: max_cluster_weight - float(np.sum(w[mask]))
                })
            res_c = minimize(
                lambda w: float(w.T @ cov_matrix @ w),
                np.ones(n) / n, method="SLSQP", bounds=bounds, constraints=cons_clust
            )
            if res_c.success:
                wc = res_c.x / np.sum(res_c.x)
                vc = np.sqrt(max(1e-8, wc.T @ cov_matrix @ wc))
                cluster_vols.append(float(vc))
                cluster_rets.append(float(np.sum(wc * mu)))

    # Monte Carlo Cloud
    np.random.seed(42)
    rand_weights = np.random.dirichlet(np.ones(n), size=n_random_portfolios)
    rand_rets = rand_weights @ mu
    rand_vols = np.sqrt(np.einsum("ij,jk,ik->i", rand_weights, cov_matrix, rand_weights))

    return {
        "unconstrained_vol": np.array(unconstrained_vols),
        "unconstrained_ret": np.array(unconstrained_rets),
        "cluster_aware_vol": np.array(cluster_vols),
        "cluster_aware_ret": np.array(cluster_rets),
        "random_vol": rand_vols,
        "random_ret": rand_rets
    }
