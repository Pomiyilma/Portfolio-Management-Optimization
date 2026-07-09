# Multi-Asset Time Series Forecasting & Portfolio Optimization Pipeline
### Technical Track: Quantitative Finance, Deep Learning, & Data Engineering (TSLA, BND, SPY)

An end-to-end quantitative research framework and automated data engineering pipeline designed to ingest historical financial instruments, verify structural statistical assumptions, train predictive statistical and sequential neural network architectures, and optimize asset allocation via Modern Portfolio Theory (MPT). 

---

## Project Architecture Overview

This project is divided into an iterative 5-task production framework designed to move seamlessly from raw data ingestion to an out-of-sample rebalancing backtest simulator:

[ Automated Ingestion via yfinance ]
                    │
                    ▼
[ Task 1: Exploratory Data Analysis & Statistical Stationarity Testing ]
• Volatility Clustering & Rolling Variances
• Augmented Dickey-Fuller (ADF) Framework
                     │
                     ▼
[ Task 2: Multi-Model Forecasting Engine Build ]
• Classical Linear Baseline: ARIMA(0, 1, 0)
• Deep Sequential Learning: Multi-Layer Neural Horizon Engine (Lookback = 60d)
                     │
                     ▼
[ Task 3: Out-of-Sample Future Projections & Volatility Cones ]
• Iterative Multi-Step Future Forecasting (6-Month Horizon)
• Expanding 95% Error Confidence Funnels
                     │
                     ▼
[ Task 4: Modern Portfolio Theory Allocation Engine ]
• Asset Covariance Matrix Analysis & Mapping
• SLSQP Constrained Optimization of Efficient Frontier
                     │
                     ▼
[ Task 5: Monthly Rebalancing Backtest Simulator ]
• Dynamic Weights Drift Tracking Engine
• Strategy Performance Verification vs Institutional 60/40 Benchmark


---

## Tech Stack & Core Libraries

* **Core Language:** Python 3.11
* **Data Pipelines & Cleansing:** `pandas`, `numpy`
* **API Data Core:** `yfinance` (Forced network ingestion layer)
* **Statistical Modeling & Stationarity:** `statsmodels` (Augmented Dickey-Fuller)
* **Machine Learning & Sequential Projections:** `scikit-learn` (`MLPRegressor`, `MinMaxScaler`)
* **Optimization Engine:** `scipy.optimize` (`minimize` via Sequential Least Squares Programming - SLSQP)
* **Visualization Layer:** `matplotlib`, `seaborn`
* **Continuous Integration Engine:** `pytest` automated via GitHub Actions Matrix

---

## Detailed Task Breakdown & Insights

### Task 1: EDA, Risk Profiling & Stationarity Testing
* **Data Footprint:** Full daily historical tracking spanning **January 1, 2015 – June 30, 2026** (Exactly 2,888 synchronized trading sessions across `TSLA`, `BND`, and `SPY`).
* **The Non-Stationarity Challenge:** Raw market closing prices inherently violate the stationarity assumptions required for linear forecasting models. Applying the **Augmented Dickey-Fuller (ADF) Test** verified this mathematically:
  * Raw Prices $P_t$: $p$-values $> 0.72$ across all assets (**Failed to reject the null hypothesis of a unit root** $\rightarrow$ Non-Stationary).
  * Daily Percentage Returns $R_t$: $p$-values $= 0.0000$ (**Strictly Stationary** $\rightarrow$ Ready for modeling pipelines).
* **Baseline Risk Matrix Profile:**
  * **TSLA (High-Beta Growth):** Annual Return: **+44.75%** | Volatility: **55.77%** | Sharpe Ratio: **0.7667** | 95% 1-Day VaR: **-4.95%**
  * **SPY (Market Anchor):** Annual Return: **+13.57%** | Volatility: **17.58%** | Sharpe Ratio: **0.6582** | 95% 1-Day VaR: **-1.63%**
  * **BND (Fixed-Income Ballast):** Annual Return: **+1.13%** | Volatility: **5.75%** | Sharpe Ratio: **-0.1517** | 95% 1-Day VaR: **-0.54%**

### Task 2: Multi-Model Forecasting Engine Build
* **Validation Strategy:** Chronological split to prevent data leakage. Training Set (Jan 2015 – Dec 2024); Test Set (Jan 2025 – Jun 2026).
* **ARIMA Framework:** Parameterized via AIC minimization to an **ARIMA(0, 1, 0)** framework. Over multi-year un-updated vectors, this maps to a *Random Walk with Drift*, capturing global linear drift but missing daily localized adjustments.
* **Deep Sequential Neural Network:** Utilizes a 60-day sliding lookback window to interpret complex, non-linear dependencies. It achieved an exceptional out-of-sample **MAPE of 5.82%**, vastly outperforming the un-updated static ARIMA baseline (27.65% MAPE).

### Task 3: Future Projections & Volatility Envelopes
* **The Out-of-Sample Problem:** Beyond June 2026, real lookback data ceases to exist. We deployed an **Iterative Multi-Step Forecast** where the network feeds its own prior predictions back into itself as inputs for the next day.
* **Uncertainty Tracking:** Incorporating ARIMA standard errors allowed us to shade an expanding **95% Confidence Funnel** around our neural net baseline. This explicitly captures how error rates compound over the 6-month out-of-sample forecast horizon, aligning with the **Semi-Strong Efficient Market Hypothesis (EMH)**.

### Task 4: Modern Portfolio Theory Optimization
* **The Analytical Hybrid Approach:** Simulated a classic institutional setting where an analyst applies a proprietary forward-looking projection on a specific growth asset (`TSLA` via Task 3 Forecast) while relying on historical performance proxies for benchmark elements (`SPY`, `BND`).
* **Constrained Optimization Matrix:** Solved via `scipy.optimize` under rigorous parameters: no short-selling ($0 \le w_i \le 1$) and fully invested ($\sum w_i = 1$). 
* Isolated the **Maximum Sharpe Ratio Portfolio (Tangency Portfolio)** which maximizes return per unit of variance by exploiting the protective negative covariance properties of `BND`.

### Task 5: Monthly Rebalancing Backtest Simulator
* **Validation Window:** Out-of-sample test space running from **January 1, 2025 – June 30, 2026**.
* **Institutional Execution Engine:** Implemented an active daily tracking routine paired with a calendar **Monthly Rebalancing Gate**. At the start of each month, asset weight drift is recalculated, and capital is systematically redistributed back to target allocations to lock in gains and manage portfolio risk.
* **Benchmark Comparison:** Validated performance against a traditional passive institutional **60% Equity (SPY) / 40% Bond (BND) Balanced Portfolio**.

---

## Environment Workarounds & Engineering Fixes

### 1. Microsoft Store Python Sandbox Fix (`yfinance` Workaround)
* **The Issue:** When Python is installed via the Windows Microsoft Store, it runs inside an isolated virtual sandbox container. This causes `yfinance` to occasionally encounter permission errors when trying to read or write to its local SQLite cache database, resulting in a `KeyError: 'Close'` or empty dataframes.
* **The Fix:** The data ingestion pipeline uses a direct fallback protocol. If the standard cached index fails, it automatically falls back to an un-cached, forced-network `yf.download(ticker, proxy=None)` request, ensuring stable data ingestion.

### 2. Missing/Invalid Predictions Recovery Pipeline
* **The Issue:** Forcing a statistical model like ARIMA to forecast hundreds of steps into the future without periodic parameter updates can cause numerical overflow errors, resulting in invalid markers (**`NaN`** entries). This causes evaluation functions like scikit-learn's `mean_absolute_error` to crash.
* **The Fix:** Built a robust diagnostic check into the evaluation cell. The script automatically scans for `NaN` entries and applies a baseline drift fallback (carrying forward the last known valid price point) to keep the pipeline stable.

---

## Running & Testing Locally

1. Installation
Clone the repository and install the standard numerical processing, statistical modeling, and testing dependencies:

```bash
pip install numpy pandas matplotlib seaborn statsmodels pmdarima scikit-learn pytest
```

2. Running the Test Suite
We maintain automated safety guards inside the tests/ directory to check data shapes and pipeline assumptions. Run them locally using pytest.

3. Continuous Integration Setup
Every change pushed to the task-1 or main branches automatically triggers the cloud automation runner via .github/workflows/unittests.yml. To prevent file-locking errors in the GitHub Actions virtual environments, the CI pipeline diverts the yfinance cache directory using an environment variable:

YAML
env:
  YF_CACHE_DIR: ${{ github.workspace }}/.custom_yf_cache

- Core Institutional Conclusions

Standalone Price Forecasting Limits: Predicting exact absolute values over long horizons without feedback loops is highly limited due to market efficiency.

Dynamic Volatility Control: Time-series models provide immense value when used to forecast shifting risk regimes and rolling trends rather than exact prices.

The Rebalancing Edge: Integrating systematic rebalancing with machine learning trend tracking helps portfolios capture significant growth in high-beta assets while utilizing fixed-income positions to hedge against systemic market drawdowns.
