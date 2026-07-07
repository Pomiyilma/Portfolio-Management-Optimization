# Time Series Forecasting for Portfolio Management & Optimization

An automated data-engineering pipeline and quantitative forecasting exploration built to ingest historical financial instruments (`TSLA`, `BND`, `SPY`), analyze volatility anomalies, verify statistical stationarity, and evaluate forecasting models.

## 🛠️ Project Stack & Environment Core
* **Language:** Python 3.11
* **Data Core:** `pandas`, `numpy`, `yfinance`
* **Statistical Analysis:** `statsmodels` (Augmented Dickey-Fuller Test)
* **Modeling Models:** Classical `pmdarima` (ARIMA Baseline) & Deep Layer Sequential Regression (`scikit-learn` MLP Horizon Engine)
* **Testing Gate:** `pytest` orchestrated via GitHub Actions CI

## 📊 Key Analytical Insights (Task 1 & 2 Findings)
1. **Statistical Stationarity:** The Augmented Dickey-Fuller (ADF) test mathematically confirmed that raw asset prices are **non-stationary** (p-values > 0.72), while Daily Percentage Changes are cleanly **stationary** (p-values = 0.0000), making them ready for forecasting.
2. **Extreme Outliers:** Outlier filtering captured the multi-asset March 2020 liquidity event where `SPY` dipped -10.94% and even defensive bonds (`BND`) dropped -5.44% simultaneously due to structural volatility.
3. **Forecasting Performance Comparison:** * Standalone price prediction over multi-year horizons encounters massive structural limitations due to the **Efficient Market Hypothesis**.
   * While classical ARIMA traces global multi-year drift baselines, the sliding-window Sequential Neural Network adapts closely to rolling volatility shifts.

## ⚙️ CI/CD Activation
To review tests locally:
```bash
pip install pytest pmdarima scikit-learn
pytest tests/
