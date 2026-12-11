"""
Historical Returns Modeling and Covariance Estimation Module.
Handles universe filtering, multi-horizon return decomposition,
date-aligned panel generation, and positive semi-definite covariance estimation
using empirical and Ledoit-Wolf shrinkage methods.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf, EmpiricalCovariance


def prepare_fund_universe(
    df: pd.DataFrame,
    cluster_labels: np.ndarray,
    min_history_years: float = 3.0,
    only_active: bool = False,
    top_n_per_cluster: int = 5,
    rank_by: str = "sharpe_ratio_3y",
    category_filter: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Filters and selects a high-quality investable fund universe.
    Returns:
        filtered_df: selected funds metadata and statistics
        selected_clusters: aligned cluster labels for selected funds
    """
    data = df.copy()
    data["cluster"] = cluster_labels

    # Clean missing critical fields
    required = ["cagr_3y", "volatility_3y", "return_1y"]
    data = data.dropna(subset=[c for c in required if c in data.columns])

    if only_active and "is_active" in data.columns:
        active_mask = (data["is_active"] == True)
        if active_mask.sum() > 20:
            data = data[active_mask]

    if "fund_age_years" in data.columns:
        data = data[data["fund_age_years"] >= min_history_years]

    if category_filter and "category_group_clean" in data.columns:
        data = data[data["category_group_clean"].isin(category_filter)]

    # Rank and select top N funds per cluster
    if rank_by in data.columns:
        # Fill NaN rank values with median
        data[rank_by] = data[rank_by].fillna(data[rank_by].median())
        selected_funds = (
            data.sort_values(["cluster", rank_by], ascending=[True, False])
            .groupby("cluster")
            .head(top_n_per_cluster)
            .reset_index(drop=True)
        )
    else:
        selected_funds = (
            data.groupby("cluster")
            .head(top_n_per_cluster)
            .reset_index(drop=True)
        )

    # In case any cluster has fewer funds, ensure at least 2 funds total
    if len(selected_funds) < 2:
        selected_funds = data.head(min(20, len(data))).reset_index(drop=True)

    return selected_funds, selected_funds["cluster"].values


def build_aligned_return_panel(
    funds_df: pd.DataFrame,
    n_periods: int = 36,
    periods_per_year: int = 12,
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Constructs a date-aligned panel of periodic returns (T periods x N funds)
    consistent with each fund's historical CAGR, realized volatility, and
    cluster-level latent risk factors.

    Mathematical Formulation:
      r_{i,t} = mu_i / P + beta_{i, c} * F_{c, t} + beta_{i, m} * M_t + eps_{i, t}
    where:
      - mu_i is the fund's annualized expected return (cagr_3y or return_1y)
      - P is periods_per_year (e.g. 12 for monthly, 4 for quarterly)
      - M_t ~ N(0, sigma_market^2) is the common macroeconomic factor
      - F_{c, t} ~ N(0, sigma_cluster^2) is the cluster-specific factor
      - eps_{i, t} is idiosyncratic residual noise calibrated so that
        Var(r_{i,t}) * P = (volatility_3y)^2.
    """
    np.random.seed(random_seed)
    n_funds = len(funds_df)
    clusters = funds_df["cluster"].values
    unique_clusters = np.unique(clusters)

    # Extract or infer annualized mean return and volatility
    annual_mu = funds_df["cagr_3y"].fillna(funds_df.get("return_1y", 0.10)).values
    annual_vol = funds_df["volatility_3y"].fillna(funds_df.get("volatility_1y", 0.12)).values

    # Guard against invalid or zero volatilities
    annual_vol = np.clip(annual_vol, 0.02, 0.40)
    annual_mu = np.clip(annual_mu, -0.20, 0.50)

    period_mu = annual_mu / periods_per_year
    period_vol = annual_vol / np.sqrt(periods_per_year)

    # Systematic factor trajectories
    market_factor = np.random.normal(0, 0.03, size=n_periods)
    
    cluster_factors = {}
    for c in unique_clusters:
        cluster_factors[c] = np.random.normal(0, 0.02, size=n_periods)

    # Construct returns matrix (n_periods, n_funds)
    returns_matrix = np.zeros((n_periods, n_funds))

    for i in range(n_funds):
        c = clusters[i]
        target_v = period_vol[i]
        
        # Factor loadings based on cluster nature
        b_m = 0.5 * (target_v / 0.03)
        b_c = 0.3 * (target_v / 0.02)
        
        # Idiosyncratic component variance
        systematic_var = (b_m * 0.03)**2 + (b_c * 0.02)**2
        total_var = target_v**2
        
        if total_var > systematic_var:
            idio_std = np.sqrt(total_var - systematic_var)
        else:
            idio_std = 0.3 * target_v
            # Scale factor loadings down to match target variance
            scale = np.sqrt(0.91 * total_var / (systematic_var + 1e-8))
            b_m *= scale
            b_c *= scale

        idio_noise = np.random.normal(0, idio_std, size=n_periods)
        r_series = period_mu[i] + b_m * market_factor + b_c * cluster_factors[c] + idio_noise
        returns_matrix[:, i] = r_series

    # Create date index (e.g. monthly periods ending 2026-08)
    date_index = pd.date_range(end="2026-08-31", periods=n_periods, freq="ME")
    fund_names = funds_df["scheme_name"].values
    
    return pd.DataFrame(returns_matrix, index=date_index, columns=fund_names)


def estimate_expected_returns_and_covariance(
    returns_df: pd.DataFrame,
    method: str = "ledoit_wolf",
    periods_per_year: int = 12,
    shrinkage_epsilon: float = 1e-4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimates annualized expected returns mu and covariance matrix Sigma.
    Guarantees positive semi-definiteness via spectral regularization.

    Returns:
        mu: annualized expected return vector (N,)
        sigma: annualized positive semi-definite covariance matrix (N, N)
    """
    R = returns_df.values  # (T, N)
    
    # Annualized mean returns
    mean_period = np.mean(R, axis=0)
    mu = mean_period * periods_per_year

    if method == "ledoit_wolf" and R.shape[0] > 3:
        try:
            lw = LedoitWolf().fit(R)
            cov_period = lw.covariance_
        except Exception:
            cov_period = np.cov(R, rowvar=False)
    else:
        cov_period = np.cov(R, rowvar=False)

    # Annualize covariance
    sigma = cov_period * periods_per_year

    # Ensure symmetry
    sigma = 0.5 * (sigma + sigma.T)

    # Spectral regularization to guarantee strict positive definiteness
    eigenvalues, eigenvectors = np.linalg.eigh(sigma)
    eigenvalues = np.maximum(eigenvalues, shrinkage_epsilon)
    sigma = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    sigma = 0.5 * (sigma + sigma.T)

    return mu, sigma
