"""
Clustering Module for Mutual Fund Analytics.
Implements data preprocessing, Elbow & Silhouette optimal K analysis,
K-Means, Two-stage Hierarchical clustering, and automated cluster profiling.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

DEFAULT_FEATURES = [
    "nav", "aaum_cr_quarterly_avg", "nav_obs_count", "fund_age_years",
    "return_1m", "return_3m", "return_6m", "return_1y", "return_3y", "return_5y",
    "cagr_3y", "cagr_5y", "volatility_1y", "volatility_3y", "downside_deviation_3y",
    "max_drawdown_3y", "sharpe_ratio_3y", "sortino_ratio_3y",
    "momentum_3m", "momentum_6m", "momentum_12m"
]
LOG_FEATURES = ["nav", "aaum_cr_quarterly_avg"]


def preprocess_fund_data(
    df: pd.DataFrame,
    features: List[str] = None
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Cleans, imputes, log-transforms, winsorizes, and standardizes fund features.
    Returns:
        processed_df: metadata + selected features
        Z: standardized feature matrix (N, d)
        pcs: first 2 principal components
        var_ratio: explained variance ratio of PC1, PC2
        scaler: fitted StandardScaler instance
    """
    if features is None:
        features = DEFAULT_FEATURES

    # Keep relevant metadata
    meta_cols = ["scheme_code", "scheme_name", "amc", "category_group_clean", "category"]
    available_meta = [c for c in meta_cols if c in df.columns]

    X = df[features].copy()
    
    # Log transform positive skew fields
    for col in LOG_FEATURES:
        if col in features:
            X[col] = np.log1p(np.maximum(0, X[col].fillna(0)))

    # 1st - 99th percentile winsorization / clipping to suppress extreme outliers
    q01 = X.quantile(0.01)
    q99 = X.quantile(0.99)
    X = X.clip(q01, q99, axis=1)

    # Impute missing values with median
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)

    # Standardize
    scaler = StandardScaler()
    Z = scaler.fit_transform(X_imp)

    # PCA 2D projection
    pca = PCA(n_components=2, random_state=42)
    pcs = pca.fit_transform(Z)
    var_ratio = pca.explained_variance_ratio_

    result_df = df[available_meta + features].copy()
    return result_df, Z, pcs, var_ratio, scaler


def compute_optimal_k_metrics(
    Z: np.ndarray,
    k_range: range = range(2, 11),
    sample_size: int = 4000,
    random_state: int = 42
) -> Dict[str, list]:
    """
    Computes Elbow (inertia) and Silhouette metrics for a range of k.
    """
    inertias = []
    silhouettes = []
    davies_bouldins = []
    k_list = list(k_range)

    # Use subsample for silhouette if dataset is large for computational efficiency
    np.random.seed(random_state)
    n_samples = Z.shape[0]
    sample_indices = np.random.choice(n_samples, min(sample_size, n_samples), replace=False)
    Z_sub = Z[sample_indices]

    for k in k_list:
        km = KMeans(n_clusters=k, n_init=5, random_state=random_state)
        labels = km.fit_predict(Z)
        inertias.append(float(km.inertia_))
        
        # Subsample silhouette
        sub_labels = labels[sample_indices]
        # Check if at least 2 clusters present in subsample
        if len(np.unique(sub_labels)) > 1:
            sil = float(silhouette_score(Z_sub, sub_labels))
        else:
            sil = 0.0
        silhouettes.append(sil)
        davies_bouldins.append(float(davies_bouldin_score(Z, labels)))

    return {
        "k": k_list,
        "inertia": inertias,
        "silhouette": silhouettes,
        "davies_bouldin": davies_bouldins
    }


def run_kmeans_clustering(Z: np.ndarray, k: int = 4, random_state: int = 42) -> np.ndarray:
    """Run K-Means clustering and return 0-indexed cluster labels."""
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    return km.fit_predict(Z)


def run_hierarchical_clustering(
    Z: np.ndarray,
    k: int = 4,
    method: str = "ward",
    micro_clusters: int = 3000,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scalable Two-Stage Hierarchical Clustering:
    1. Group N funds into micro-clusters using fast KMeans.
    2. Run linkage on micro-cluster centroids.
    3. Map back to fund-level cluster assignments.
    """
    m = min(micro_clusters, max(k * 10, Z.shape[0] // 5))
    km = KMeans(n_clusters=m, n_init=1, random_state=random_state).fit(Z)
    link = linkage(km.cluster_centers_, method=method)
    micro_labels = fcluster(link, k, criterion="maxclust") - 1
    fund_labels = micro_labels[km.labels_]
    return fund_labels, link


def assign_cluster_archetypes(
    df: pd.DataFrame,
    labels: np.ndarray
) -> Dict[int, str]:
    """
    Assign financial archetype names to clusters based on median risk-return profiles
    and dominant asset categories.
    """
    df_clust = df.copy()
    df_clust["cluster"] = labels

    archetypes = {}
    for c in np.unique(labels):
        sub = df_clust[df_clust["cluster"] == c]
        dom_cat = sub["category_group_clean"].mode().iloc[0] if "category_group_clean" in sub.columns else "Asset"
        
        med_vol = sub["volatility_3y"].median() if "volatility_3y" in sub.columns else 0.10
        med_cagr = sub["cagr_3y"].median() if "cagr_3y" in sub.columns else 0.10

        if "Debt" in str(dom_cat):
            if med_vol < 0.04:
                desc = f"Cluster {c}: Ultra-Low Volatility Debt & Liquid"
            else:
                desc = f"Cluster {c}: Accrual / Credit & Medium Duration Debt"
        elif "Equity" in str(dom_cat):
            if med_vol > 0.18 or med_cagr > 0.18:
                desc = f"Cluster {c}: High-Beta / Growth Equity (Mid/Small/Thematic)"
            else:
                desc = f"Cluster {c}: Core / Quality Equity (Large & Multi-Cap)"
        elif "Hybrid" in str(dom_cat):
            desc = f"Cluster {c}: Balanced Allocation & Dynamic Hybrid"
        else:
            desc = f"Cluster {c}: Multi-Asset & Solution Oriented"
            
        archetypes[int(c)] = desc

    return archetypes
