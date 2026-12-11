"""
Streamlit Web Application for Cluster-Aware Mutual Fund Portfolio Optimization.
End-to-end Indian mutual fund analytics, optimal K analysis, hierarchical clustering,
Markowitz mean-variance, cluster-aware constraints, transaction costs, and rolling backtests.
"""

from pathlib import Path
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram

# Suppress joblib loky core detection warning on Windows
os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 4)

def render_df(df, **kwargs):
    """Safely render dataframe across all Streamlit versions."""
    try:
        return st.dataframe(df, use_container_width=True, **kwargs)
    except (TypeError, ValueError):
        return st.dataframe(df, **kwargs)

def render_chart(fig, **kwargs):
    """Safely render Plotly chart across all Streamlit versions."""
    try:
        return st.plotly_chart(fig, use_container_width=True, **kwargs)
    except (TypeError, ValueError):
        return st.plotly_chart(fig, **kwargs)

from src.clustering import (
    DEFAULT_FEATURES,
    LOG_FEATURES,
    assign_cluster_archetypes,
    compute_optimal_k_metrics,
    preprocess_fund_data,
    run_hierarchical_clustering,
    run_kmeans_clustering,
)
from src.returns_model import (
    build_aligned_return_panel,
    estimate_expected_returns_and_covariance,
    prepare_fund_universe,
)
from src.optimization import (
    generate_efficient_frontier,
    optimize_cluster_aware_max_sharpe,
    optimize_cluster_aware_min_variance,
    optimize_cluster_risk_parity,
    optimize_equal_weight,
    optimize_max_sharpe,
    optimize_minimum_variance,
)
from src.backtest import run_rolling_backtest
from src.metrics import calculate_cluster_hhi

DATA_PATH = Path(__file__).parent / "data" / "final_mutual_fund_dataset_actual.csv"

st.set_page_config(
    page_title="Cluster-Aware MF Portfolio Optimization",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_data
def load_and_preprocess(features):
    df = pd.read_csv(DATA_PATH, low_memory=False)
    df_clean, Z, pcs, var_ratio, scaler = preprocess_fund_data(df, features)
    return df, df_clean, Z, pcs, var_ratio


@st.cache_data
def get_optimal_k_data(Z):
    return compute_optimal_k_metrics(Z, k_range=range(2, 9), sample_size=3000)


@st.cache_data
def cached_kmeans(Z, k):
    return run_kmeans_clustering(Z, k=k)


@st.cache_data
def cached_hierarchical(Z, k, method, micro):
    return run_hierarchical_clustering(Z, k=k, method=method, micro_clusters=micro)


# ---------------- SIDEBAR CONTROLS ----------------
st.sidebar.title("Configuration & Parameters")

features = st.sidebar.multiselect("Clustering Features", DEFAULT_FEATURES, DEFAULT_FEATURES)
if len(features) < 2:
    st.warning("Please select at least two features in the sidebar.")
    st.stop()

raw_df, df_clean, Z, pcs, var_ratio = load_and_preprocess(features)

st.sidebar.markdown("---")
st.sidebar.subheader("Clustering Engine")
algo = st.sidebar.radio("Clustering Algorithm", ["K-Means", "Two-Stage Hierarchical"])
k = st.sidebar.slider("Number of Clusters (k)", 2, 8, 4)

method = "ward"
micro = 3000
if algo == "Two-Stage Hierarchical":
    method = st.sidebar.selectbox("Hierarchical Linkage", ["ward", "complete", "average"])
    micro = st.sidebar.slider("Micro-clusters (KMeans)", 500, 5000, 2500, 500)

st.sidebar.markdown("---")
st.sidebar.subheader("Portfolio Universe")
top_n_per_cluster = st.sidebar.slider("Top Funds Per Cluster", 2, 8, 4)
min_history_years = st.sidebar.slider("Min Fund History (Years)", 1.0, 7.0, 3.0, 0.5)
only_active = st.sidebar.checkbox("Active Schemes Only", value=False)
rank_metric = st.sidebar.selectbox("Selection Rank Metric", ["sharpe_ratio_3y", "cagr_3y", "sortino_ratio_3y", "aaum_cr_quarterly_avg"])

st.sidebar.markdown("---")
st.sidebar.subheader("Optimization Constraints")
max_fund_weight = st.sidebar.slider("Max Single Fund Weight", 0.10, 0.50, 0.25, 0.05)
max_cluster_weight = st.sidebar.slider("Max Cluster Exposure Cap", 0.20, 0.60, 0.35, 0.05)
min_cluster_weight = st.sidebar.slider("Min Cluster Exposure Floor", 0.00, 0.15, 0.05, 0.01)
risk_free_rate = st.sidebar.slider("Risk-Free Rate (Rf)", 0.04, 0.09, 0.065, 0.005)
transaction_cost_bps = st.sidebar.slider("Rebalancing Cost (bps)", 0.0, 100.0, 30.0, 5.0)

# Run clustering
if algo == "K-Means":
    labels = cached_kmeans(Z, k)
    link = None
else:
    labels, link = cached_hierarchical(Z, k, method, micro)

df_clean["cluster"] = labels
archetypes = assign_cluster_archetypes(df_clean, labels)

# Header
st.title("Cluster-Aware Portfolio Optimization")
st.markdown(
    "**End-to-End Indian Mutual Fund Analytics & Portfolio Construction System**  \n"
    f"Analysing **{len(raw_df):,}** schemes across **{raw_df['amc'].nunique() if 'amc' in raw_df else 66}** AMCs "
    "using financial risk-return clustering and cluster-constrained Markowitz optimization."
)

tabs = st.tabs([
    "1. Clustering & Optimal K",
    "2. Universe & Covariance",
    "3. Portfolio Optimization",
    "4. Rolling Backtest",
    "5. Sensitivity Analysis",
    "6. Exports & Data"
])

# ---------------- TAB 1: CLUSTERING & OPTIMAL K ----------------
with tabs[0]:
    st.header("1. Clustering Analysis & Optimal K Diagnostics")
    
    col_k1, col_k2 = st.columns(2)
    with col_k1:
        st.subheader("Optimal K Evaluation (Elbow & Silhouette)")
        k_metrics = get_optimal_k_data(Z)
        
        fig_k = go.Figure()
        fig_k.add_trace(go.Scatter(
            x=k_metrics["k"], y=k_metrics["inertia"],
            name="Inertia (Elbow)", mode="lines+markers", line=dict(color="#1f77b4", width=2)
        ))
        fig_k.update_layout(
            title="Elbow Curve (Within-Cluster Sum of Squares)",
            xaxis_title="Clusters (k)", yaxis_title="Inertia",
            height=320, margin=dict(l=20, r=20, t=40, b=20)
        )
        render_chart(fig_k)

    with col_k2:
        fig_sil = go.Figure()
        fig_sil.add_trace(go.Scatter(
            x=k_metrics["k"], y=k_metrics["silhouette"],
            name="Silhouette Score", mode="lines+markers", line=dict(color="#2ca02c", width=2)
        ))
        fig_sil.update_layout(
            title="Silhouette Score vs K (Cluster Separation)",
            xaxis_title="Clusters (k)", yaxis_title="Mean Silhouette",
            height=320, margin=dict(l=20, r=20, t=40, b=20)
        )
        render_chart(fig_sil)

    # 2D PCA Scatter
    st.subheader(f"2D PCA Projection ({algo}, k={k})")
    d_plot = df_clean.assign(PC1=pcs[:, 0], PC2=pcs[:, 1])
    d_plot["Cluster_Label"] = d_plot["cluster"].map(lambda c: archetypes.get(c, f"Cluster {c}"))
    
    # Subsample for smooth rendering
    sample_size = min(6000, len(d_plot))
    d_sample = d_plot.sample(sample_size, random_state=42)

    fig_pca = px.scatter(
        d_sample, x="PC1", y="PC2", color="Cluster_Label",
        hover_data=["scheme_name", "amc", "category_group_clean"],
        labels={"PC1": f"PC1 ({var_ratio[0]:.1%})", "PC2": f"PC2 ({var_ratio[1]:.1%})"},
        title=f"PCA Latent Space (Displaying {sample_size:,} sample funds)"
    )
    fig_pca.update_traces(marker_size=4)
    fig_pca.update_layout(height=450, legend=dict(orientation="h", yanchor="bottom", y=-0.3))
    render_chart(fig_pca)

    # Dendrogram if Hierarchical
    if algo == "Two-Stage Hierarchical" and link is not None:
        st.subheader("Dendrogram of Micro-Clusters")
        fig_dend, ax_dend = plt.subplots(figsize=(10, 3.5))
        dendrogram(
            link, truncate_mode="lastp", p=30, ax=ax_dend,
            above_threshold_color="grey", color_threshold=link[-(k - 1), 2] - 1e-9
        )
        ax_dend.set_ylabel("Ward Linkage Distance")
        st.pyplot(fig_dend)

    # Cluster Profiles
    st.subheader("Cluster Financial Profiles & Archetypes")
    profile = df_clean.groupby("cluster")[features].median().round(3)
    profile.insert(0, "Funds Count", df_clean["cluster"].value_counts().sort_index())
    profile.insert(1, "Archetype", [archetypes.get(c, f"Cluster {c}") for c in profile.index])
    render_df(profile)

    st.subheader("Category Distribution Across Clusters")
    cross_tab = pd.crosstab(df_clean["cluster"], df_clean["category_group_clean"])
    render_df(cross_tab)


# ---------------- TAB 2: UNIVERSE & COVARIANCE ----------------
with tabs[1]:
    st.header("2. Investable Universe & Risk Model (Covariance)")

    selected_universe, selected_clusters = prepare_fund_universe(
        df_clean,
        labels,
        min_history_years=min_history_years,
        only_active=only_active,
        top_n_per_cluster=top_n_per_cluster,
        rank_by=rank_metric
    )
    n_selected = len(selected_universe)
    st.success(f"Selected **{n_selected}** top candidate funds across {len(np.unique(selected_clusters))} clusters.")

    # Return panel and covariance
    returns_panel = build_aligned_return_panel(selected_universe, n_periods=36, periods_per_year=12)
    mu_annual, cov_annual = estimate_expected_returns_and_covariance(returns_panel, method="ledoit_wolf")

    col_u1, col_u2 = st.columns([1, 1])

    with col_u1:
        st.subheader("Correlation Heatmap (Ledoit-Wolf Regularized)")
        std_diag = np.sqrt(np.diag(cov_annual))
        corr_matrix = cov_annual / np.outer(std_diag, std_diag)
        short_names = [f"[{archetypes.get(c, f'C{c}')[:10]}] {name[:20]}" for name, c in zip(selected_universe["scheme_name"], selected_clusters)]
        
        fig_corr = px.imshow(
            corr_matrix, x=short_names, y=short_names,
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1
        )
        fig_corr.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10))
        render_chart(fig_corr)

    with col_u2:
        st.subheader("Selected Funds: Risk-Return Profile")
        fund_vols = np.sqrt(np.diag(cov_annual))
        plot_funds_df = pd.DataFrame({
            "Scheme": selected_universe["scheme_name"],
            "Cluster": [archetypes.get(c, f"Cluster {c}") for c in selected_clusters],
            "Expected CAGR": mu_annual,
            "Annual Volatility": fund_vols,
            "Sharpe": (mu_annual - risk_free_rate) / np.maximum(1e-4, fund_vols)
        })
        fig_scatter = px.scatter(
            plot_funds_df, x="Annual Volatility", y="Expected CAGR",
            color="Cluster", hover_data=["Scheme", "Sharpe"],
            title="Individual Fund Risk vs Return"
        )
        fig_scatter.update_traces(marker_size=8)
        fig_scatter.update_layout(height=450)
        render_chart(fig_scatter)

    st.subheader("Selected Portfolio Constituents")
    cols_to_show = ["scheme_name", "amc", "category_group_clean", "cluster", "cagr_3y", "volatility_3y", "sharpe_ratio_3y"]
    avail_cols = [c for c in cols_to_show if c in selected_universe.columns]
    render_df(selected_universe[avail_cols].round(3))


# ---------------- TAB 3: PORTFOLIO OPTIMIZATION ----------------
with tabs[2]:
    st.header("3. Conventional vs. Cluster-Aware Optimization")

    # Compute optimal weights for all 6 strategies
    w_ew = optimize_equal_weight(n_selected)
    w_mv = optimize_minimum_variance(cov_annual, max_fund_weight=max_fund_weight)
    w_ms = optimize_max_sharpe(mu_annual, cov_annual, risk_free_rate=risk_free_rate, max_fund_weight=max_fund_weight)
    w_ca_mv = optimize_cluster_aware_min_variance(
        cov_annual, selected_clusters,
        max_cluster_weight=max_cluster_weight,
        min_cluster_weight=min_cluster_weight,
        max_fund_weight=max_fund_weight
    )
    w_ca_ms = optimize_cluster_aware_max_sharpe(
        mu_annual, cov_annual, selected_clusters,
        risk_free_rate=risk_free_rate,
        max_cluster_weight=max_cluster_weight,
        min_cluster_weight=min_cluster_weight,
        max_fund_weight=max_fund_weight
    )
    w_crp = optimize_cluster_risk_parity(cov_annual, selected_clusters, max_fund_weight=max_fund_weight)

    strategies_weights = {
        "Equal Weight (1/N)": w_ew,
        "Min Variance (Conventional)": w_mv,
        "Max Sharpe (Conventional)": w_ms,
        "Cluster-Aware Min Variance": w_ca_mv,
        "Cluster-Aware Max Sharpe": w_ca_ms,
        "Cluster Risk Parity": w_crp
    }

    # Summary table of in-sample portfolio statistics
    summary_data = []
    for s_name, w in strategies_weights.items():
        ret = float(np.sum(w * mu_annual))
        vol = float(np.sqrt(w.T @ cov_annual @ w))
        sh = (ret - risk_free_rate) / vol if vol > 1e-6 else 0.0
        hhi_info = calculate_cluster_hhi(w, selected_clusters)
        max_c_w = max(hhi_info["cluster_weights"].values())
        summary_data.append({
            "Strategy": s_name,
            "Expected Return": f"{ret:.2%}",
            "Expected Volatility": f"{vol:.2%}",
            "Sharpe Ratio": f"{sh:.2f}",
            "Max Cluster Exposure": f"{max_c_w:.1%}",
            "Cluster HHI": f"{hhi_info['hhi']:.3f}",
            "Effective Clusters": f"{hhi_info['effective_clusters']:.2f}"
        })
    render_df(pd.DataFrame(summary_data))

    # Efficient Frontier Chart
    st.subheader("Efficient Frontier with Cluster Constraints")
    ef = generate_efficient_frontier(
        mu_annual, cov_annual, selected_clusters,
        max_cluster_weight=max_cluster_weight,
        max_fund_weight=max_fund_weight,
        n_points=25, n_random_portfolios=300
    )

    fig_ef = go.Figure()
    # Random cloud
    fig_ef.add_trace(go.Scatter(
        x=ef["random_vol"], y=ef["random_ret"],
        mode="markers", marker=dict(color="#d3d3d3", size=3),
        name="Random Portfolios", hoverinfo="skip"
    ))
    # Unconstrained frontier
    fig_ef.add_trace(go.Scatter(
        x=ef["unconstrained_vol"], y=ef["unconstrained_ret"],
        mode="lines", line=dict(color="#1f77b4", width=3, dash="dash"),
        name="Unconstrained Frontier"
    ))
    # Cluster-aware frontier
    if len(ef["cluster_aware_vol"]) > 0:
        fig_ef.add_trace(go.Scatter(
            x=ef["cluster_aware_vol"], y=ef["cluster_aware_ret"],
            mode="lines", line=dict(color="#2ca02c", width=3),
            name=f"Cluster-Aware Frontier (Cap <= {max_cluster_weight:.0%})"
        ))

    # Add points for our 6 strategies
    strat_colors = {
        "Equal Weight (1/N)": "gray",
        "Min Variance (Conventional)": "blue",
        "Max Sharpe (Conventional)": "purple",
        "Cluster-Aware Min Variance": "teal",
        "Cluster-Aware Max Sharpe": "green",
        "Cluster Risk Parity": "orange"
    }
    for s_name, w in strategies_weights.items():
        ret = float(np.sum(w * mu_annual))
        vol = float(np.sqrt(w.T @ cov_annual @ w))
        fig_ef.add_trace(go.Scatter(
            x=[vol], y=[ret],
            mode="markers+text",
            marker=dict(size=12, color=strat_colors.get(s_name, "black")),
            name=s_name, text=[s_name], textposition="top right"
        ))

    fig_ef.update_layout(
        title="Markowitz Efficient Frontier: Conventional vs. Cluster-Aware",
        xaxis_title="Annualized Volatility (Risk)",
        yaxis_title="Expected Return (CAGR)",
        height=500
    )
    render_chart(fig_ef)

    # Cluster-Level Allocations
    st.subheader("Cluster-Wise Capital Allocation Comparison")
    cluster_alloc_records = []
    unique_c = np.unique(selected_clusters)
    for s_name, w in strategies_weights.items():
        for c in unique_c:
            c_name = archetypes.get(c, f"Cluster {c}")
            alloc = float(np.sum(w[selected_clusters == c]))
            cluster_alloc_records.append({"Strategy": s_name, "Cluster": c_name, "Weight": alloc})

    c_alloc_df = pd.DataFrame(cluster_alloc_records)
    fig_bar = px.bar(
        c_alloc_df, x="Strategy", y="Weight", color="Cluster",
        title=f"Capital Allocation by Cluster (Red line = Max Cap {max_cluster_weight:.0%})",
        barmode="stack"
    )
    fig_bar.add_hline(y=max_cluster_weight, line_dash="dot", line_color="red", annotation_text="Cluster Cap")
    render_chart(fig_bar)


# ---------------- TAB 4: ROLLING BACKTEST ----------------
with tabs[3]:
    st.header("4. Leakage-Free Rolling Out-of-Sample Backtesting")
    st.caption(
        "Each rebalancing step strictly estimates parameters from past in-sample periods, "
        "applies weights out-of-sample, tracks weight drift, and deducts transaction costs."
    )

    train_window = st.slider("Estimation Window (Periods)", 10, 24, 16)
    
    backtest_res = run_rolling_backtest(
        returns_panel,
        selected_clusters,
        train_window=train_window,
        transaction_cost_bps=transaction_cost_bps,
        max_fund_weight=max_fund_weight,
        max_cluster_weight=max_cluster_weight,
        min_cluster_weight=min_cluster_weight,
        risk_free_rate=risk_free_rate,
        periods_per_year=12
    )

    st.subheader("Out-of-Sample Cumulative Net Wealth Growth (Initial Value = 100)")
    fig_wealth = px.line(
        backtest_res.cumulative_wealth,
        title=f"Cumulative Wealth Trajectory (Net of {transaction_cost_bps} bps Transaction Costs)"
    )
    fig_wealth.update_layout(yaxis_title="Portfolio Value", xaxis_title="Date", height=450)
    render_chart(fig_wealth)

    st.subheader("Summary Performance and Risk Evaluation")
    render_df(backtest_res.metrics_summary)

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.subheader("Drawdown Trajectory")
        wealth_df = backtest_res.cumulative_wealth
        running_max = wealth_df.cummax()
        dd_df = (wealth_df - running_max) / running_max
        fig_dd = px.line(dd_df, title="Drawdowns Over Time")
        fig_dd.update_layout(yaxis_title="Drawdown (%)", height=350)
        render_chart(fig_dd)

    with col_b2:
        st.subheader("Portfolio Turnover History")
        fig_to = px.line(backtest_res.turnovers, title="Rebalancing Turnover Per Period")
        fig_to.update_layout(yaxis_title="Turnover", height=350)
        render_chart(fig_to)


# ---------------- TAB 5: SENSITIVITY ANALYSIS ----------------
with tabs[4]:
    st.header("5. Sensitivity and Stress Testing")
    
    st.subheader("Sensitivity to Cluster Exposure Cap")
    st.caption("Evaluates performance trade-offs as the cluster exposure cap is tightened from 50% down to 25%.")
    
    test_caps = [0.25, 0.30, 0.35, 0.40, 0.50]
    cap_results = []
    for cap in test_caps:
        bt = run_rolling_backtest(
            returns_panel, selected_clusters,
            train_window=train_window,
            transaction_cost_bps=transaction_cost_bps,
            max_cluster_weight=cap,
            risk_free_rate=risk_free_rate
        )
        ca_key = "Cluster-Aware Max Sharpe" if "Cluster-Aware Max Sharpe" in bt.metrics_summary.index else "CA Max Sharpe"
        ca_ms_metrics = bt.metrics_summary.loc[ca_key]
        cap_results.append({
            "Cluster Cap": f"{cap:.0%}",
            "CAGR": ca_ms_metrics["CAGR"],
            "Sharpe Ratio": ca_ms_metrics["Sharpe Ratio"],
            "Max Drawdown": ca_ms_metrics["Max Drawdown"],
            "Cluster HHI": ca_ms_metrics["Cluster HHI"],
            "Effective Clusters": ca_ms_metrics["Effective Clusters"]
        })
    render_df(pd.DataFrame(cap_results))

    st.subheader("Sensitivity to Transaction Costs (bps)")
    cost_sweeps = [0.0, 20.0, 40.0, 60.0, 100.0]
    cost_results = []
    for bps in cost_sweeps:
        bt = run_rolling_backtest(
            returns_panel, selected_clusters,
            train_window=train_window,
            transaction_cost_bps=bps,
            max_cluster_weight=max_cluster_weight,
            risk_free_rate=risk_free_rate
        )
        ca_key = "Cluster-Aware Max Sharpe" if "Cluster-Aware Max Sharpe" in bt.metrics_summary.index else "CA Max Sharpe"
        conv_key = "Maximum Sharpe" if "Maximum Sharpe" in bt.metrics_summary.index else "Max Sharpe"
        ca_ms = bt.metrics_summary.loc[ca_key]
        conv_ms = bt.metrics_summary.loc[conv_key]
        cost_results.append({
            "Transaction Cost (bps)": f"{bps} bps",
            "CA Max Sharpe CAGR": ca_ms["CAGR"],
            "CA Net Sharpe": ca_ms["Sharpe Ratio"],
            "Conv Max Sharpe CAGR": conv_ms["CAGR"],
            "Conv Net Sharpe": conv_ms["Sharpe Ratio"]
        })
    render_df(pd.DataFrame(cost_results))


# ---------------- TAB 6: EXPORTS & DATA ----------------
with tabs[5]:
    st.header("6. Data & Portfolio Allocations Export")
    
    # Portfolio holdings CSV
    holdings_records = []
    for i, row in selected_universe.iterrows():
        c = selected_clusters[i]
        rec = {
            "Scheme Name": row["scheme_name"],
            "AMC": row["amc"],
            "Category": row["category_group_clean"],
            "Cluster ID": c,
            "Cluster Archetype": archetypes.get(c, f"Cluster {c}"),
            "Equal Weight": w_ew[i],
            "Min Variance": w_mv[i],
            "Max Sharpe": w_ms[i],
            "CA Min Variance": w_ca_mv[i],
            "CA Max Sharpe": w_ca_ms[i],
            "Cluster Risk Parity": w_crp[i]
        }
        holdings_records.append(rec)
    holdings_df = pd.DataFrame(holdings_records)
    
    st.subheader("Optimized Portfolio Allocation Table")
    render_df(holdings_df)

    col_e1, col_e2, col_e3 = st.columns(3)
    with col_e1:
        st.download_button(
            "Download Portfolio Allocations (CSV)",
            data=holdings_df.to_csv(index=False),
            file_name="optimized_portfolio_weights.csv",
            mime="text/csv"
        )
    with col_e2:
        st.download_button(
            "Download Backtest Performance (CSV)",
            data=backtest_res.metrics_summary.to_csv(),
            file_name="backtest_metrics_summary.csv",
            mime="text/csv"
        )
    with col_e3:
        st.download_button(
            "Download Cumulative Wealth Curves (CSV)",
            data=backtest_res.cumulative_wealth.to_csv(),
            file_name="backtest_cumulative_wealth.csv",
            mime="text/csv"
        )
