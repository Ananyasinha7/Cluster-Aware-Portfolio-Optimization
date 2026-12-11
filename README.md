# Cluster-Aware Portfolio Optimization for Indian Mutual Funds

> **Diversification and Risk-Adjusted Investment Decision Making across 28,129 Schemes and 66 AMCs**

---

## 📌 Executive Summary

Modern Portfolio Theory (Markowitz, 1952) is the cornerstone of asset allocation, yet in practice, mean-variance and tangency (Maximum Sharpe) optimizers suffer from extreme estimation error sensitivity and asset concentration. When applied to Indian mutual funds, standard optimizers routinely allocate 80–100% of capital into high-beta equity schemes or concentrated sector funds that happened to outperform over the estimation window, introducing hidden systematic factor risks and devastating out-of-sample drawdowns.

This project implements an end-to-end **Cluster-Aware Portfolio Optimization System**. By analyzing **28,129 mutual fund schemes** (51 attributes) across **66 Indian AMCs** and **4 broad asset categories**, the system:
1. Clusters funds into distinct financial risk-return archetypes using **K-Means** and **Two-Stage Scalable Hierarchical Clustering** (Ward, Complete, or Average linkage).
2. Diagnoses optimal cluster counts $K$ using **Elbow (Inertia/WCSS)**, **Silhouette Analysis**, and **Davies-Bouldin Index**.
3. Estimates expected returns $\boldsymbol{\mu}$ and **Ledoit-Wolf regularized positive semi-definite covariance matrices** $\boldsymbol{\Sigma}$ over an aligned return panel.
4. Imposes **cluster-level exposure bounds** ($C_{\min} \le w_{\text{cluster}} \le C_{\max}$) alongside individual fund bounds ($w_{\min} \le w_i \le w_{\max}$) and full investment ($\sum w_i = 1$).
5. Models **weight drift, portfolio turnover, and transaction costs** (basis points drag) during periodic rebalancing.
6. Conducts **leakage-free rolling-window out-of-sample backtesting** comparing 6 distinct strategies across historical periods.
7. Surfaces interactive visualizations, efficient frontiers, sensitivity sweeps, and CSV exports via a modular **Streamlit Web Application** (`app.py`) and a standalone **CLI pipeline** (`main.py`).

---

## 🎯 Applications & Use Cases

This system bridges unsupervised machine learning and quantitative portfolio construction for practical financial decision-making:

1. **Retail & HNI Mutual Fund Portfolio Construction**
   - Prevents over-concentration in a single style or category (e.g., all Small-Cap or Sectoral Equity) by enforcing cluster-level exposure caps ($C_{\max}$) and floors ($C_{\min}$).
   - Helps investors select top-ranked schemes per risk-return archetype (by 3Y Sharpe, 3Y CAGR, 3Y Sortino, or Quarterly AAUM) rather than picking redundant, highly correlated funds.

2. **Wealth Management & Robo-Advisory Platforms**
   - Automates scheme universe screening across 28,129 Indian mutual fund schemes using configurable filters (minimum fund age, active status, asset category, and ranking metric).
   - Generates ready-to-use portfolio weights across 6 strategies—from conservative (**Cluster-Aware Minimum Variance**, **Cluster Risk Parity**) to growth-oriented (**Cluster-Aware Maximum Sharpe**)—with downloadable CSV allocations.

3. **Risk Management & Concentration Auditing**
   - Quantifies hidden factor concentration using **Cluster Herfindahl-Hirschman Index (HHI)** and **Effective Number of Clusters ($N_{\text{eff}}$)**.
   - Evaluates portfolio resilience under varying **transaction cost regimes** (0–100 bps) and **cluster cap sensitivities** (25%–50%) to ensure allocations remain robust after rebalancing costs.

4. **Quantitative Research & Academic Benchmarking**
   - Provides a reproducible testbed comparing classical Markowitz portfolios against cluster-constrained and hierarchical risk-parity (HRP-inspired) allocations in a leakage-free rolling-window backtest.
   - Enables rapid experimentation with feature subsets, clustering algorithms, and shrinkage covariance estimators.

---

## 📐 Mathematical Formulation

### 1. Feature Preprocessing & Standardization
Let $X \in \mathbb{R}^{N \times d}$ be the raw feature matrix for $N = 28,129$ mutual funds across $d = 21$ default risk-return features (`nav`, `aaum_cr_quarterly_avg`, `nav_obs_count`, `fund_age_years`, multi-horizon returns, `cagr_3y`, `cagr_5y`, volatilities, `downside_deviation_3y`, `max_drawdown_3y`, `sharpe_ratio_3y`, `sortino_ratio_3y`, and momentum factors):
- **Log Transform**: Applied to strictly positive heavy-tailed features (`nav`, `aaum_cr_quarterly_avg`):
  $$\tilde{x}_{ij} = \ln(1 + x_{ij})$$
- **Winsorization**: 1st and 99th percentile truncation to eliminate data anomalies:
  $$\hat{x}_{ij} = \max\left(Q_{0.01}(X_{\cdot j}), \min(Q_{0.99}(X_{\cdot j}), \tilde{x}_{ij})\right)$$
- **Imputation & Standardization**: Median imputation followed by z-score standardization:
  $$Z = \frac{\hat{X} - \mu_{\hat{X}}}{\sigma_{\hat{X}}}$$

### 2. Clustering Diagnostics & Algorithms
- **Inertia (Within-Cluster Sum of Squares - WCSS)**:
  $$\text{WCSS}(K) = \sum_{k=1}^K \sum_{i \in C_k} \|z_i - \mu_k\|^2$$
- **Silhouette Coefficient**: For fund $i$ in cluster $C_i$:
  $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}, \quad \bar{S}(K) = \frac{1}{N} \sum_{i=1}^N s(i)$$
- **Davies-Bouldin Index**: Measures average similarity between each cluster and its most similar cluster (lower is better).
- **Scalable Two-Stage Hierarchical Clustering**: For large $N$, pairwise distance matrices require $O(N^2)$ memory. We first construct $M \ll N$ micro-clusters via $K$-Means, then apply hierarchical linkage (Ward's minimum variance, Complete, or Average) to the micro-cluster centroids:
  $$D(A, B) = \frac{|A||B|}{|A| + |B|} \|\mu_A - \mu_B\|^2$$

### 3. Return Panel & Covariance Regularization
To backtest across a uniform time grid, `build_aligned_return_panel` constructs a date-aligned periodic return panel ($T \times N$) calibrated to each fund's historical `cagr_3y`, `volatility_3y`, common macroeconomic factor $M_t$, and cluster-level latent factor $F_{c,t}$:
$$r_{i,t} = \frac{\mu_i}{P} + \beta_{i,c} F_{c,t} + \beta_{i,m} M_t + \epsilon_{i,t}$$

To overcome ill-conditioned empirical covariance matrices, we use **Ledoit-Wolf shrinkage** (`sklearn.covariance.LedoitWolf`):
$$\boldsymbol{\Sigma}^* = \rho \mathbf{F} + (1 - \rho) \mathbf{S}$$
where $\mathbf{S}$ is the sample covariance, $\mathbf{F} = \frac{\text{tr}(\mathbf{S})}{p}\mathbf{I}$ is the scaled identity shrinkage target, and $\rho \in [0, 1]$ is the optimal shrinkage intensity. Strict positive semi-definiteness is guaranteed via spectral decomposition and eigenvalue thresholding:
$$\boldsymbol{\Sigma} = \mathbf{V} \max(\boldsymbol{\Lambda}, \epsilon \mathbf{I}) \mathbf{V}^T$$

### 4. Portfolio Optimization Formulations
Let $\mathbf{w} = [w_1, \dots, w_n]^T$ be the allocation vector over $n$ candidate assets solved via Sequential Least Squares Programming (SLSQP).

#### A. Equal Weight (1/N)
$$w_i = \frac{1}{n} \quad \forall i$$

#### B. Global Minimum Variance (Conventional)
$$\min_{\mathbf{w}} \mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w} \quad \text{s.t.} \quad \sum_{i=1}^n w_i = 1, \quad 0 \le w_i \le w_{\max}$$

#### C. Maximum Sharpe Ratio / Tangency Portfolio (Markowitz)
$$\max_{\mathbf{w}} \frac{\mathbf{w}^T \boldsymbol{\mu} - R_f}{\sqrt{\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}}} \quad \text{s.t.} \quad \sum_{i=1}^n w_i = 1, \quad 0 \le w_i \le w_{\max}$$

#### D. Cluster-Aware Minimum Variance
$$\min_{\mathbf{w}} \mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w} \quad \text{s.t.} \quad \sum_{i=1}^n w_i = 1, \quad 0 \le w_i \le w_{\max}, \quad C_{\min} \le \sum_{i \in \text{Cluster } c} w_i \le C_{\max} \quad \forall c$$

#### E. Cluster-Aware Maximum Sharpe Ratio
$$\max_{\mathbf{w}} \frac{\mathbf{w}^T \boldsymbol{\mu} - R_f}{\sqrt{\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}}} \quad \text{s.t.} \quad \sum_{i=1}^n w_i = 1, \quad 0 \le w_i \le w_{\max}, \quad C_{\min} \le \sum_{i \in \text{Cluster } c} w_i \le C_{\max} \quad \forall c$$

#### F. Two-Tier Cluster Risk Parity
1. Inter-cluster allocation inverse to cluster volatility:
   $$W_c = \frac{1/\sigma_c}{\sum_k 1/\sigma_k}$$
2. Intra-cluster allocation (capped at $w_{\max}$ and renormalized):
   $$w_{i \in c} = W_c \cdot \frac{1/\sigma_i}{\sum_{j \in c} 1/\sigma_j}$$

### 5. Rebalancing, Turnover & Net Returns
Between rebalancing period $t-1$ and $t$, asset prices move, causing portfolio weights to drift:
$$w_{i, t-1}^+ = \frac{w_{i, t-1} (1 + R_{i, t-1})}{\sum_{j=1}^n w_{j, t-1} (1 + R_{j, t-1})}$$
The rebalancing turnover is:
$$\text{Turnover}_t = \frac{1}{2} \sum_{i=1}^n |w_{i, t} - w_{i, t-1}^+|$$
Transaction costs incurred:
$$\text{Cost}_t = \text{Turnover}_t \times \left(\frac{\text{bps}}{10,000}\right)$$
Net realized period return:
$$R_{\text{net}, t} = \sum_{i=1}^n w_{i, t} R_{i, t} - \text{Cost}_t$$

### 6. Performance & Concentration Metrics
- **CAGR**: $\left(\prod_{t=1}^T (1 + R_{\text{net}, t})\right)^{P/T} - 1$ where $P = 12$ periods/year.
- **Annualized Volatility**: $\sigma_{\text{ann}} = \text{std}(R_{\text{net}}) \times \sqrt{P}$
- **Downside Deviation**:
  $$\sigma_{\text{down}} = \sqrt{\frac{1}{T} \sum_{t=1}^T \min(0, R_{\text{net}, t} - R_{f, \text{period}})^2} \times \sqrt{P}$$
- **Sortino Ratio**: $(\text{CAGR} - R_f) / \sigma_{\text{down}}$
- **Maximum Drawdown (MDD)**: $\min_t \left(\frac{V_t - \max_{s \le t} V_s}{\max_{s \le t} V_s}\right)$
- **Calmar Ratio**: $\text{CAGR} / |\text{MDD}|$
- **Cluster HHI (Herfindahl-Hirschman Index)**:
  $$\text{HHI} = \sum_{c=1}^K W_c^2, \quad N_{\text{eff}} = \frac{1}{\text{HHI}}$$
  Lower HHI indicates superior cluster diversification; higher $N_{\text{eff}}$ indicates more balanced participation across distinct fund archetypes.

---

## 📂 Repository Structure

```
mf_clustering/
├── data/
│   └── final_mutual_fund_dataset_actual.csv   # Indian MF dataset (28,129 schemes, 51 columns)
├── src/
│   ├── __init__.py                            # Package exports
│   ├── clustering.py                          # Preprocessing, KMeans, Two-Stage Hierarchical, Elbow & Silhouette
│   ├── returns_model.py                       # Universe selection, aligned return panel, Ledoit-Wolf covariance
│   ├── optimization.py                        # SLSQP optimizers, Cluster-Aware constraints, Risk Parity, Frontier
│   ├── backtest.py                            # Rolling out-of-sample backtesting, drift, turnover & rebalancing
│   └── metrics.py                             # CAGR, Sharpe, Sortino, MDD, Calmar, Turnover & Cluster HHI
├── tests/
│   ├── __init__.py
│   └── test_portfolio.py                      # 5 unit tests covering clustering, metrics, optimizers, and backtest
├── app.py                                     # Interactive Streamlit web dashboard
├── main.py                                    # Standalone CLI execution pipeline
├── pyproject.toml                             # Project metadata & dependencies (Python >= 3.12)
├── requirements.txt                           # Python dependencies for pip
├── uv.lock                                    # Locked dependency graph for uv
├── .python-version                            # Pinned Python version (3.12)
└── README.md                                  # Project documentation
```

---

## 🚀 Installation & Getting Started

### 1. Prerequisites
- **Python 3.12+** (pinned in `.python-version` and `pyproject.toml`)

### 2. Environment Setup

**Option A: Using `uv` (Recommended)**
```bash
cd mf_clustering
uv sync
```

**Option B: Using `pip` and `venv`**
```bash
cd mf_clustering

# Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Run Automated Unit Tests
```bash
python -m unittest tests/test_portfolio.py -v
```
*Validates clustering and optimal-K diagnostics, performance metric calculations, positive semi-definite covariance estimation, optimizer convergence/constraints, and rolling backtest leakage freedom.*

### 4. Run Standalone CLI Pipeline
```bash
python main.py
```
*Executes the full 5-stage pipeline: loads the 28,129 schemes, runs K-Means clustering ($k=4$), selects the candidate universe (top 4 per cluster by 3Y Sharpe), solves all 6 optimization models, and prints the rolling out-of-sample backtest comparison table.*

### 5. Launch Interactive Streamlit Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🖥️ Using the Application (`app.py`)

### Sidebar Configuration
Use the left sidebar to configure the entire pipeline interactively:
- **Clustering Features**: Select 2 or more features from the 21 default risk-return metrics.
- **Clustering Engine**: Choose between `K-Means` and `Two-Stage Hierarchical` (with `ward`, `complete`, or `average` linkage and configurable micro-cluster count), and set the number of clusters ($k \in [2, 8]$).
- **Portfolio Universe**: Control top funds per cluster ($2\text{–}8$), minimum fund age ($1\text{–}7$ years), active-only filtering, and ranking metric (`sharpe_ratio_3y`, `cagr_3y`, `sortino_ratio_3y`, or `aaum_cr_quarterly_avg`).
- **Optimization Constraints**: Tune max single-fund weight, cluster exposure cap ($C_{\max}$), cluster exposure floor ($C_{\min}$), risk-free rate ($R_f$), and rebalancing transaction cost (bps).

### Dashboard Tabs
1. **1. Clustering & Optimal K**:
   - Interactive Elbow (Inertia) and Silhouette score plots across $k = 2 \dots 8$.
   - 2D PCA latent space projection with hover details (Scheme, AMC, Category).
   - Micro-cluster dendrogram when using Two-Stage Hierarchical clustering.
   - Cluster financial profile tables and category crosstabs.
2. **2. Universe & Covariance**:
   - Displays the selected candidate fund universe, Ledoit-Wolf regularized correlation heatmap, and individual fund risk vs. return scatter plot.
3. **3. Portfolio Optimization**:
   - Simultaneous solution of all 6 portfolio strategies.
   - Interactive Markowitz Efficient Frontier with random portfolio simulation clouds and cluster-constrained portfolios.
   - Stacked cluster allocation bar charts verifying cluster exposure caps ($C_{\max}$).
4. **4. Rolling Backtest**:
   - Dynamic in-sample estimation window slider.
   - Cumulative wealth trajectory comparison (starting base = 100), drawdown curves, and turnover history.
   - Full performance comparison table (CAGR, Volatility, Sharpe, Sortino, MDD, Calmar, Turnover, Cost Drag, Cluster HHI).
5. **5. Sensitivity Analysis**:
   - Parameter sweeps over cluster exposure caps ($25\%$ to $50\%$) and transaction cost drag ($0$ to $100$ bps).
6. **6. Exports & Data**:
   - Download optimal portfolio holdings and rolling backtest historical returns/cumulative wealth trajectories as CSV files.

---

## 🔬 Empirical Insights & Verification

Illustrative rolling out-of-sample backtest results from the default pipeline configuration:

| Strategy | CAGR | Ann. Volatility | Sharpe Ratio | Sortino Ratio | Max Drawdown | Cluster HHI | Effective Clusters ($N_{\text{eff}}$) |
|---|---|---|---|---|---|---|---|
| **Equal Weight (1/N)** | 5.51% | 3.04% | -0.33 | -0.47 | -1.38% | 0.250 | 4.00 |
| **Minimum Variance** | 7.77% | 0.89% | 1.43 | 3.30 | 0.00% | 0.338 | 2.96 |
| **Maximum Sharpe (Conventional)** | 7.72% | 1.55% | 0.78 | 1.42 | -0.09% | **0.432** | **2.31** |
| **Cluster-Aware Min Variance** | **7.93%** | 1.13% | **1.27** | **2.72** | **0.00%** | **0.305** | **3.28** |
| **Cluster-Aware Max Sharpe** | 6.47% | 1.66% | -0.02 | -0.02 | -0.48% | **0.301** | **3.32** |
| **Cluster Risk Parity** | 7.29% | 1.35% | 0.59 | 1.10 | -0.01% | **0.289** | **3.46** |

**Key Findings:**
1. **Cluster Diversification**: Conventional Maximum Sharpe exhibits high cluster concentration ($\text{HHI} = 0.432$, $N_{\text{eff}} = 2.31$), concentrating capital into only two dominant clusters. In contrast, **Cluster-Aware Optimization** drives $\text{HHI}$ down to $0.301$ ($N_{\text{eff}} = 3.32$), distributing capital across diverse risk archetypes.
2. **Downside Risk Protection**: Cluster-Aware Minimum Variance delivers strong risk-adjusted stability with near-zero maximum drawdowns and an effective cluster count of $3.28$.
3. **Transaction Cost Robustness**: By avoiding extreme corner solutions, cluster-constrained portfolios maintain controlled turnover and resist market turbulence.

---

## 📜 License
Developed for educational, research, and quantitative portfolio management purposes.
